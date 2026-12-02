"""Container defaults: the image, the compose recipe, the image workflow and the
documented ``docker run`` commands.

The container image must open no network listener unless the operator selects
a network transport, and every published port in the repository's own recipes
and documentation must be bound to the host's loopback interface. The server
authenticates no client, so these defaults are the boundary.

Each guard is a pure checker over text or parsed data, a test that runs that
same checker on the real file, and tests on synthetic inputs that must each be
reported. A checker rule that already holds on the real file stays wired to it
because the real-file test calls the very function the synthetic tests drive.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

import pytest
import yaml
from _workflows import load_workflows
from test_install_docs import Command, shell_commands

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Transports that open a socket. Every other accepted value is stdio.
NETWORK_TRANSPORTS = ("sse", "streamable-http")

#: The only host address a published port may be bound to.
LOOPBACK = "127.0.0.1"

#: The bind address a container needs so a published port and the proxy
#: container reach it; the host-side mapping limits who can connect.
CONTAINER_BIND = "0.0.0.0"

#: The image's entrypoint: the server alone, so that its transport and bind
#: address come from the environment. argparse accepts abbreviated options
#: (``--trans``) and a shell can wrap the program, so the rule admits no
#: argument at all rather than listing forbidden ones.
SERVER_ENTRYPOINT = ["predictive-maintenance-mcp"]

#: Short options of ``docker run`` that take no value; any other letter in a
#: cluster takes the rest of the cluster, or the next word, as its value.
RUN_BOOLEAN_SHORT = frozenset("ditP")

#: Documents whose shell blocks may show a ``docker run``.
DOCUMENTS = ("README.md", "INSTALL.md", "docs/DEPLOYMENT.md")


def _read(relative: str) -> str:
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


def _words(value: Any) -> list[str]:
    """The words of a compose ``command`` or ``entrypoint``, list or string."""
    if isinstance(value, list):
        return [str(word) for word in value]
    return shlex.split(str(value or ""))


# ---------------------------------------------------------------------------
# The image: transport default and bind address
# ---------------------------------------------------------------------------


def runtime_instructions(dockerfile: str) -> list[str]:
    """Instructions of the last stage, continuation lines joined, comments
    and blank lines dropped."""
    logical: list[str] = []
    pending = ""
    for raw in dockerfile.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\"):
            pending += line[:-1].rstrip() + " "
            continue
        logical.append(pending + line)
        pending = ""
    if pending:
        logical.append(pending.rstrip())
    starts = [i for i, line in enumerate(logical) if line.upper().startswith("FROM ")]
    return logical[starts[-1] + 1 :] if starts else logical


def _env_assignments(arguments: str) -> list[tuple[str, str]]:
    """``ENV KEY=VALUE ...`` or the legacy ``ENV KEY VALUE`` form."""
    words = shlex.split(arguments)
    if words and "=" in words[0]:
        return [tuple(word.split("=", 1)) for word in words]  # type: ignore[misc]
    key, _, value = arguments.partition(" ")
    return [(key, value.strip())]


def _exec_words(arguments: str) -> list[str]:
    """Words of an ``ENTRYPOINT`` or ``CMD``, exec (JSON) or shell form."""
    if arguments.startswith("["):
        try:
            return [str(word) for word in json.loads(arguments)]
        except json.JSONDecodeError:
            pass
    return shlex.split(arguments)


def declared_transports(server_json: str) -> list[str]:
    """The transport each published package of ``server.json`` declares."""
    packages = json.loads(server_json).get("packages", [])
    return [package["transport"]["type"] for package in packages]


def image_default_violations(dockerfile: str, declared: list[str]) -> list[str]:
    """What keeps the image from starting over the declared transport, with a
    non-loopback bind ready for an explicitly selected network transport."""
    problems: list[str] = []
    env: dict[str, str] = {}
    entrypoint: Optional[list[str]] = None
    cmd: list[str] = []
    for line in runtime_instructions(dockerfile):
        keyword, _, arguments = line.partition(" ")
        keyword = keyword.upper()
        if keyword == "ENV":
            env.update(_env_assignments(arguments.strip()))
        elif keyword == "ENTRYPOINT":
            entrypoint = _exec_words(arguments.strip())
        elif keyword == "CMD":
            cmd = _exec_words(arguments.strip())
    # Docker runs the last ENTRYPOINT and the last CMD of the stage.
    if entrypoint is None:
        problems.append("the runtime stage sets no ENTRYPOINT")
    elif entrypoint != SERVER_ENTRYPOINT:
        problems.append(
            f"ENTRYPOINT runs {' '.join(entrypoint)}, not the server alone: arguments "
            f"can override the transport or bind address the environment sets"
        )
    if cmd:
        problems.append(
            f"CMD passes {' '.join(cmd)}: arguments can override the transport or "
            f"bind address the environment sets"
        )
    transport = env.get("MCP_TRANSPORT")
    if transport is None:
        problems.append("the runtime stage sets no MCP_TRANSPORT")
    elif not declared or any(transport != expected for expected in declared):
        problems.append(
            f"MCP_TRANSPORT={transport!r}, while server.json declares {declared}"
        )
    host = env.get("MCP_HOST")
    if host != CONTAINER_BIND:
        problems.append(
            f"MCP_HOST={host!r}: a container switched to a network transport must "
            f"bind {CONTAINER_BIND}, so the file-access guard keeps treating its "
            f"calls as network calls"
        )
    return problems


_DOCKERFILE_HEAD = "FROM base AS builder\nRUN build\nFROM base\n"
_DOCKERFILE_GOOD = (
    _DOCKERFILE_HEAD + "ENV MCP_TRANSPORT=stdio\nENV MCP_HOST=0.0.0.0\n"
    'ENV MCP_PORT=8000\nENTRYPOINT ["predictive-maintenance-mcp"]\n'
)


class TestImageDefault:
    def test_the_image_starts_over_the_transport_server_json_declares(self):
        problems = image_default_violations(
            _read("Dockerfile"), declared_transports(_read("server.json"))
        )
        assert problems == []

    def test_a_correct_image_is_accepted(self):
        assert image_default_violations(_DOCKERFILE_GOOD, ["stdio"]) == []

    @pytest.mark.parametrize(
        "change, expected",
        [
            (
                ("ENV MCP_TRANSPORT=stdio", "ENV MCP_TRANSPORT=sse"),
                "MCP_TRANSPORT='sse'",
            ),
            (
                ("ENV MCP_TRANSPORT=stdio", "ENV MCP_TRANSPORT=streamable-http"),
                "MCP_TRANSPORT='streamable-http'",
            ),
            (("ENV MCP_TRANSPORT=stdio\n", ""), "sets no MCP_TRANSPORT"),
            (
                ("ENV MCP_TRANSPORT=stdio", "ENV MCP_TRANSPORT sse"),
                "MCP_TRANSPORT='sse'",
            ),
            (("ENV MCP_HOST=0.0.0.0\n", ""), "MCP_HOST=None"),
            (
                ("ENV MCP_HOST=0.0.0.0", "ENV MCP_HOST=127.0.0.1"),
                "MCP_HOST='127.0.0.1'",
            ),
            (
                (
                    'ENTRYPOINT ["predictive-maintenance-mcp"]',
                    'CMD ["--transport", "sse"]',
                ),
                "CMD passes --transport",
            ),
            (
                ('ENTRYPOINT ["predictive-maintenance-mcp"]', "CMD --host=127.0.0.1"),
                "CMD passes --host=127.0.0.1",
            ),
            (
                (
                    'ENTRYPOINT ["predictive-maintenance-mcp"]',
                    'ENTRYPOINT ["predictive-maintenance-mcp"]\nCMD ["--trans", "sse"]',
                ),
                "CMD passes --trans sse",
            ),
            (
                (
                    'ENTRYPOINT ["predictive-maintenance-mcp"]',
                    'ENTRYPOINT ["predictive-maintenance-mcp", "-tsse"]',
                ),
                "ENTRYPOINT runs predictive-maintenance-mcp -tsse",
            ),
            (
                (
                    'ENTRYPOINT ["predictive-maintenance-mcp"]',
                    'ENTRYPOINT ["sh", "-c", "predictive-maintenance-mcp --transport sse"]',
                ),
                "ENTRYPOINT runs sh -c",
            ),
            (
                ('ENTRYPOINT ["predictive-maintenance-mcp"]\n', ""),
                "sets no ENTRYPOINT",
            ),
        ],
    )
    def test_each_wrong_default_is_reported(self, change, expected):
        old, new = change
        mutated = _DOCKERFILE_GOOD.replace(old, new)
        assert mutated != _DOCKERFILE_GOOD
        problems = image_default_violations(mutated, ["stdio"])
        assert any(expected in problem for problem in problems), problems

    def test_only_the_runtime_stage_counts(self):
        builder_only = _DOCKERFILE_GOOD.replace(
            "RUN build", "ENV MCP_TRANSPORT=stdio"
        ).replace("FROM base\nENV MCP_TRANSPORT=stdio\n", "FROM base\n")
        problems = image_default_violations(builder_only, ["stdio"])
        assert problems == ["the runtime stage sets no MCP_TRANSPORT"]


# ---------------------------------------------------------------------------
# The image health check
# ---------------------------------------------------------------------------

_HEALTHCHECK_RE = re.compile(
    r'HEALTHCHECK\b.*?\bCMD\s+python\s+-c\s+"(?P<program>(?:[^"\\]|\\.)*)"', re.S
)


#: The one form whose status Docker reports as the program's own: Docker runs
#: the shell form through /bin/sh, so the tail after the program decides it.
_HEALTHCHECK_FORM_RE = re.compile(
    r'^HEALTHCHECK\b.*?\bCMD\s+python\s+-c\s+"(?:[^"\\]|\\.)*"\s*\|\|\s*exit\s+1$', re.S
)


def _healthchecks(dockerfile: str) -> list[str]:
    return [
        line
        for line in runtime_instructions(dockerfile)
        if line.upper().startswith("HEALTHCHECK")
    ]


def healthcheck_form_violations(dockerfile: str) -> list[str]:
    """What keeps Docker from reporting the program's exit status: it uses the
    last HEALTHCHECK of the image, so the runtime stage must hold exactly one,
    of the form ``CMD python -c "<program>" || exit 1``."""
    checks = _healthchecks(dockerfile)
    if len(checks) != 1:
        return [
            f"the runtime stage holds {len(checks)} HEALTHCHECK instructions; "
            f"Docker uses only the last"
        ]
    if not _HEALTHCHECK_FORM_RE.match(checks[0]):
        return [
            'the HEALTHCHECK is not `CMD python -c "..." || exit 1`: its shell '
            "form decides the status Docker reports"
        ]
    return []


def healthcheck_program(dockerfile: str) -> str:
    """The ``python -c`` program of the runtime stage's last ``HEALTHCHECK``."""
    checks = _healthchecks(dockerfile)
    found = _HEALTHCHECK_RE.search(checks[-1]) if checks else None
    if found is None:
        raise AssertionError("the Dockerfile has no HEALTHCHECK that runs python -c")
    return found.group("program")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((LOOPBACK, 0))
        return probe.getsockname()[1]


def _run_health(program: str, transport: Optional[str], port: int) -> int:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("MCP_TRANSPORT", "MCP_PORT", "MCP_HOST")
    }
    if transport is not None:
        env["MCP_TRANSPORT"] = transport
    env["MCP_PORT"] = str(port)
    completed = subprocess.run(
        [sys.executable, "-c", program], env=env, capture_output=True, timeout=60
    )
    return completed.returncode


def health_violations(program: str) -> list[str]:
    """Where the health check does not probe exactly when a network transport
    is selected. Unset and empty count as stdio, as they do for the server."""
    problems: list[str] = []
    closed = _free_port()
    for transport in (None, "stdio", ""):
        if _run_health(program, transport, closed) != 0:
            problems.append(
                f"transport {transport!r}: the check fails although stdio opens no port"
            )
    for transport in NETWORK_TRANSPORTS:
        if _run_health(program, transport, closed) == 0:
            problems.append(
                f"transport {transport!r}: the check passes with nothing listening"
            )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind((LOOPBACK, 0))
        listener.listen(1)
        if _run_health(program, "sse", listener.getsockname()[1]) != 0:
            problems.append("transport 'sse': the check fails while the port listens")
    return problems


_PROBE_ONLY_PROGRAM = (
    "import os, socket; socket.create_connection(('127.0.0.1', "
    "int(os.environ.get('MCP_PORT', '8000'))), timeout=3)"
)
_NO_EMPTY_HANDLING_PROGRAM = (
    "import os, socket; t = os.environ.get('MCP_TRANSPORT', 'stdio'); "
    "t == 'stdio' or socket.create_connection(('127.0.0.1', "
    "int(os.environ.get('MCP_PORT', '8000'))), timeout=3)"
)


class TestHealthCheck:
    def test_the_check_probes_the_port_only_for_a_network_transport(self):
        assert health_violations(healthcheck_program(_read("Dockerfile"))) == []

    def test_docker_reports_the_programs_own_status(self):
        assert healthcheck_form_violations(_read("Dockerfile")) == []

    @pytest.mark.parametrize(
        "change, expected",
        [
            (("|| exit 1", "|| exit 0"), "is not `CMD python -c"),
            (("|| exit 1", "|| true"), "is not `CMD python -c"),
            (
                ('ENTRYPOINT ["predictive-maintenance-mcp"]', "HEALTHCHECK CMD true"),
                "holds 2 HEALTHCHECK instructions",
            ),
        ],
    )
    def test_a_form_that_hides_the_status_is_reported(self, change, expected):
        old, new = change
        real = _read("Dockerfile")
        mutated = real.replace(old, new)
        assert mutated != real
        problems = healthcheck_form_violations(mutated)
        assert any(expected in problem for problem in problems), problems

    def test_a_disabled_check_is_reported(self):
        problems = healthcheck_form_violations(_DOCKERFILE_GOOD + "HEALTHCHECK NONE\n")
        assert any("is not `CMD python -c" in problem for problem in problems), problems

    def test_a_check_that_always_probes_is_reported(self):
        problems = health_violations(_PROBE_ONLY_PROGRAM)
        assert any("transport None" in problem for problem in problems), problems
        assert any("transport 'stdio'" in problem for problem in problems), problems

    def test_a_check_that_treats_empty_as_a_transport_is_reported(self):
        problems = health_violations(_NO_EMPTY_HANDLING_PROGRAM)
        assert problems == [
            "transport '': the check fails although stdio opens no port"
        ]

    def test_a_check_that_never_probes_is_reported(self):
        problems = health_violations("pass")
        assert any(
            "transport 'sse': the check passes with nothing listening" == problem
            for problem in problems
        ), problems

    def test_a_check_that_always_fails_is_reported(self):
        problems = health_violations("import sys; sys.exit(1)")
        assert "transport 'sse': the check fails while the port listens" in problems


# ---------------------------------------------------------------------------
# The compose recipe
# ---------------------------------------------------------------------------


def _builds_from_repository(service: dict) -> bool:
    build = service.get("build")
    if isinstance(build, dict):
        build = build.get("context")
    return isinstance(build, str) and build.rstrip("/") in (".", "./")


def _env_mapping(environment: Any) -> dict[str, str]:
    if isinstance(environment, dict):
        return {str(key): str(value) for key, value in environment.items()}
    mapping: dict[str, str] = {}
    for entry in environment or []:
        key, _, value = str(entry).partition("=")
        mapping[key] = value
    return mapping


def published_host_ip(entry: Any) -> Optional[str]:
    """The host address a published port is bound to, or None when it is
    bound to every interface. Accepts compose short and long syntax and a
    ``docker run -p`` value."""
    if isinstance(entry, dict):
        return entry.get("host_ip")
    text = str(entry).split("/", 1)[0]
    if text.startswith("["):
        return text[1 : text.index("]")]
    parts = text.split(":")
    return parts[0] if len(parts) == 3 else None


def _port_problem(where: str, entry: Any) -> Optional[str]:
    host_ip = published_host_ip(entry)
    if host_ip == LOOPBACK:
        return None
    bound = "every interface" if host_ip in (None, "", "0.0.0.0", "::") else host_ip
    return f"{where} publishes {entry!r} on {bound}, not on {LOOPBACK}"


def _repository_services(compose: dict) -> dict[str, dict]:
    return {
        name: service
        for name, service in (compose.get("services") or {}).items()
        if isinstance(service, dict) and _builds_from_repository(service)
    }


def compose_violations(compose: dict) -> list[str]:
    """What keeps the service built from the repository from running a network
    transport through explicit settings, bound for its container network, and
    published on the host's loopback only."""
    services = _repository_services(compose)
    if not services:
        return ["no service is built from the repository"]
    problems: list[str] = []
    for name, service in services.items():
        env = _env_mapping(service.get("environment"))
        if env.get("MCP_TRANSPORT") not in NETWORK_TRANSPORTS:
            problems.append(
                f"{name}: MCP_TRANSPORT={env.get('MCP_TRANSPORT')!r}; the recipe must "
                f"select a network transport explicitly"
            )
        if env.get("MCP_HOST") != CONTAINER_BIND:
            problems.append(
                f"{name}: MCP_HOST={env.get('MCP_HOST')!r}; a published port reaches "
                f"the server only on {CONTAINER_BIND} inside the container"
            )
        if service.get("network_mode") == "host":
            problems.append(f"{name}: network_mode host bypasses the port mapping")
        for key in ("command", "entrypoint"):
            words = _words(service.get(key))
            if words:
                problems.append(
                    f"{name}: {key} passes {' '.join(words)}: arguments can override "
                    f"the transport or bind address the environment sets"
                )
        for entry in service.get("ports") or []:
            problem = _port_problem(name, entry)
            if problem:
                problems.append(problem)
    return problems


def _compose(**service_fields: Any) -> dict:
    service = {
        "build": ".",
        "environment": ["MCP_TRANSPORT=sse", "MCP_HOST=0.0.0.0", "MCP_PORT=8000"],
        "ports": ["127.0.0.1:8000:8000"],
    }
    service.update(service_fields)
    return {"services": {"mcp-server": service}}


class TestComposeRecipe:
    def test_the_recipe_publishes_on_loopback_and_selects_a_network_transport(self):
        assert compose_violations(yaml.safe_load(_read("docker-compose.yml"))) == []

    def test_a_correct_recipe_is_accepted(self):
        assert compose_violations(_compose()) == []

    @pytest.mark.parametrize(
        "fields, expected",
        [
            ({"ports": ["8000:8000"]}, "on every interface"),
            ({"ports": ["0.0.0.0:8000:8000"]}, "on every interface"),
            ({"ports": ["[::]:8000:8000"]}, "on every interface"),
            ({"ports": [{"target": 8000, "published": 8000}]}, "on every interface"),
            ({"environment": ["MCP_TRANSPORT=sse"]}, "MCP_HOST=None"),
            ({"environment": ["MCP_HOST=0.0.0.0"]}, "MCP_TRANSPORT=None"),
            ({"network_mode": "host"}, "network_mode host"),
            ({"command": "--host 127.0.0.1"}, "command passes --host"),
            ({"command": ["--trans", "sse"]}, "command passes --trans sse"),
            (
                {"entrypoint": "sh -c 'predictive-maintenance-mcp --transport sse'"},
                "entrypoint passes sh -c",
            ),
        ],
    )
    def test_each_exposure_is_reported(self, fields, expected):
        problems = compose_violations(_compose(**fields))
        assert any(expected in problem for problem in problems), problems

    def test_a_proxy_service_from_another_image_is_outside_the_rule(self):
        recipe = _compose()
        recipe["services"]["caddy"] = {"image": "caddy:2", "ports": ["80:80"]}
        assert compose_violations(recipe) == []


# ---------------------------------------------------------------------------
# The image workflow
# ---------------------------------------------------------------------------


def _image_workflow_runs() -> list[str]:
    steps = load_workflows()["docker-image.yml"]["jobs"]["image"]["steps"]
    return [str(step.get("run", "")) for step in steps]


def _env_flags(words: list[str]) -> dict[str, str]:
    values: dict[str, str] = {}
    for index, word in enumerate(words):
        if word in ("-e", "--env") and index + 1 < len(words):
            assignment = words[index + 1]
        elif word.startswith("--env="):
            assignment = word[len("--env=") :]
        else:
            continue
        key, _, value = assignment.partition("=")
        values[key] = value
    return values


def health_start_violations(runs: list[str]) -> list[str]:
    """The workflow's health-check run must start the server over a network
    transport through explicit settings and still require a healthy status."""
    steps = [run for run in runs if "pmm-f1" in run]
    if len(steps) != 1:
        return [f"expected one step that runs the pmm-f1 container, found {len(steps)}"]
    step = steps[0]
    starts = [
        line
        for line in step.splitlines()
        if re.search(r"docker run\b.*--name pmm-f1\b", line)
    ]
    problems: list[str] = []
    if len(starts) != 1:
        problems.append("the step has no single docker run that starts pmm-f1")
    else:
        env = _env_flags(starts[0].split())
        if env.get("MCP_TRANSPORT") not in NETWORK_TRANSPORTS:
            problems.append(
                "the health-check run does not select a network transport; the image "
                "default is stdio, which opens no port"
            )
        if env.get("MCP_HOST") != CONTAINER_BIND:
            problems.append(
                f"the health-check run does not set MCP_HOST={CONTAINER_BIND}"
            )
    if 'test "$status" = healthy' not in step:
        problems.append("the step no longer requires a healthy status")
    return problems


def stdio_check_violations(runs: list[str]) -> list[str]:
    """The workflow must start the image with no settings over stdio and read
    an MCP initialize answer from it."""
    steps = [run for run in runs if '"method":"initialize"' in run]
    if len(steps) != 1:
        return [
            f"expected one step that sends an initialize request, found {len(steps)}"
        ]
    step = steps[0]
    problems: list[str] = []
    starts = [
        line.split()
        for line in step.splitlines()
        if re.search(r"docker run\b.*\bpmm-image-check\b", line)
    ]
    if not starts:
        problems.append("the step does not start pmm-image-check")
    elif not any("-i" in words and "-d" not in words for words in starts):
        problems.append("the step does not attach standard input with -i")
    elif any(_env_flags(words) for words in starts):
        problems.append("the stdio check must start the image with no settings")
    if not ("'result' in m" in step and "m.get('id') == 1" in step):
        problems.append("the step does not check for a result with id 1")
    return problems


_HEALTH_STEP = (
    "docker run -d --name pmm-f1 -e MCP_TRANSPORT=sse -e MCP_HOST=0.0.0.0 pmm-image-check\n"
    "status=starting\n"
    'test "$status" = healthy\n'
)
_STDIO_STEP = (
    '{ printf \'%s\\n\' \'{"jsonrpc":"2.0","id":1,"method":"initialize"}\'; sleep 20; } \\\n'
    "  | timeout 120 docker run -i --rm pmm-image-check > out.txt\n"
    "python -c \"import json; m = json.loads(open('out.txt').readline()); "
    "assert m.get('id') == 1 and 'result' in m, m\"\n"
)


class TestImageWorkflow:
    def test_the_health_check_run_selects_sse_through_explicit_settings(self):
        assert health_start_violations(_image_workflow_runs()) == []

    def test_a_stdio_run_reads_an_initialize_answer(self):
        assert stdio_check_violations(_image_workflow_runs()) == []

    def test_correct_steps_are_accepted(self):
        assert health_start_violations([_HEALTH_STEP]) == []
        assert stdio_check_violations([_STDIO_STEP]) == []

    @pytest.mark.parametrize(
        "old, new, expected",
        [
            ("-e MCP_TRANSPORT=sse ", "", "does not select a network transport"),
            ("-e MCP_HOST=0.0.0.0 ", "", "does not set MCP_HOST"),
            ('test "$status" = healthy\n', "", "no longer requires a healthy status"),
        ],
    )
    def test_each_health_run_defect_is_reported(self, old, new, expected):
        problems = health_start_violations([_HEALTH_STEP.replace(old, new)])
        assert any(expected in problem for problem in problems), problems

    @pytest.mark.parametrize(
        "steps, expected",
        [
            ([], "found 0"),
            ([_STDIO_STEP.replace("docker run -i --rm", "docker run --rm")], "with -i"),
            ([_STDIO_STEP.replace(" and 'result' in m", "")], "result with id 1"),
            (
                [
                    _STDIO_STEP.replace(
                        "docker run -i", "docker run -i -e MCP_TRANSPORT=sse"
                    )
                ],
                "with no settings",
            ),
        ],
    )
    def test_each_stdio_check_defect_is_reported(self, steps, expected):
        problems = stdio_check_violations(steps)
        assert any(expected in problem for problem in problems), problems


# ---------------------------------------------------------------------------
# Documented docker run commands and the compose port mapping
# ---------------------------------------------------------------------------


_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")


def _docker_run_args(argv: tuple[str, ...]) -> Optional[list[str]]:
    """The arguments after ``docker run`` (or ``docker container run``), past a
    leading ``sudo``, its options and ``NAME=value`` assignments; None for any
    other command."""
    words = list(argv)
    while (
        words
        and words[0] != "docker"
        and (
            words[0] == "sudo"
            or words[0].startswith("-")
            or _ASSIGNMENT_RE.match(words[0])
        )
    ):
        words.pop(0)
    if words[:2] == ["docker", "run"]:
        return words[2:]
    if words[:3] == ["docker", "container", "run"]:
        return words[3:]
    return None


def _short_cluster(word: str, following: Optional[str]) -> tuple[Optional[str], bool]:
    """For a short-option word (``-p``, ``-p8000``, ``-dp``, ``-itp``, ``-dP``):
    the ``-p`` value it carries, if any, and whether it holds ``-P``. As in the
    docker CLI, letters that take no value may be grouped; the first letter
    that takes one consumes the rest of the word, or else the next word."""
    publish_all = False
    letters = word[1:]
    for position, letter in enumerate(letters):
        if letter in RUN_BOOLEAN_SHORT:
            publish_all = publish_all or letter == "P"
            continue
        if letter == "p":
            return letters[position + 1 :] or following, publish_all
        break
    return None, publish_all


def docker_publish_violations(commands: list[Command]) -> tuple[list[str], int]:
    """Problems with the publish options of every documented ``docker run``,
    and how many of those commands publish a port at all."""
    problems: list[str] = []
    publishing = 0
    for command in commands:
        argv = _docker_run_args(command.argv)
        if argv is None:
            continue
        where = f"{command.file}:{command.line}"
        publishes = False
        for index, word in enumerate(argv):
            value = None
            following = argv[index + 1] if index + 1 < len(argv) else None
            if word == "--publish":
                value = following
            elif word.startswith("--publish="):
                value = word[len("--publish=") :]
            elif word.startswith("-") and not word.startswith("--") and len(word) > 1:
                value, publish_all = _short_cluster(word, following)
                if publish_all:
                    publishes = True
                    problems.append(
                        f"{where}: {word} publishes every exposed port on every interface"
                    )
            elif word == "--publish-all":
                publishes = True
                problems.append(
                    f"{where}: {word} publishes every exposed port on every interface"
                )
            elif word in ("--network=host", "--net=host") or (
                word in ("--network", "--net")
                and index + 1 < len(argv)
                and argv[index + 1] == "host"
            ):
                publishes = True
                problems.append(
                    f"{where}: host networking binds the server on every host interface"
                )
            if value is not None:
                publishes = True
                problem = _port_problem(where, value)
                if problem:
                    problems.append(problem)
        publishing += publishes
    return problems, publishing


def _documented_commands(documents: Iterable[str] = DOCUMENTS) -> list[Command]:
    commands: list[Command] = []
    for document in documents:
        commands.extend(shell_commands(_read(document), document))
    return commands


def _compose_port_problems(compose: dict) -> list[str]:
    problems: list[str] = []
    for name, service in _repository_services(compose).items():
        for entry in service.get("ports") or []:
            problem = _port_problem(f"docker-compose.yml {name}", entry)
            if problem:
                problems.append(problem)
    return problems


class TestDocumentedPublishing:
    def test_every_documented_publish_is_bound_to_loopback(self):
        problems, _ = docker_publish_violations(_documented_commands())
        problems += _compose_port_problems(yaml.safe_load(_read("docker-compose.yml")))
        assert problems == []

    def test_the_deployment_guide_shows_a_published_docker_run(self):
        _, publishing = docker_publish_violations(
            _documented_commands(["docs/DEPLOYMENT.md"])
        )
        assert publishing >= 1, (
            "the deployment guide shows no docker run that publishes a port, so the "
            "loopback rule has nothing to check there"
        )

    def test_a_docker_run_without_a_published_port_passes(self):
        text = "```bash\ndocker run -i --rm predictive-maintenance-mcp\n```\n"
        assert docker_publish_violations(shell_commands(text, "fixture.md")) == ([], 0)

    def test_commands_that_are_not_docker_run_are_outside_the_rule(self):
        text = (
            "```bash\naz container create --ports 8000\n"
            "predictive-maintenance-mcp --transport sse --host 0.0.0.0 -p 8000\n```\n"
        )
        assert docker_publish_violations(shell_commands(text, "fixture.md")) == ([], 0)

    @pytest.mark.parametrize(
        "line, expected",
        [
            ("docker run -p 8000:8000 x", "on every interface"),
            ("docker run --publish 0.0.0.0:8000:8000 x", "on every interface"),
            ("docker run --publish=8000:8000 x", "on every interface"),
            ("docker container run -p 8000 x", "on every interface"),
            ("docker run -P x", "publishes every exposed port"),
            ("docker run --network host x", "host networking"),
            ("docker run --net=host x", "host networking"),
            ("docker run -dp 8000:8000 x", "on every interface"),
            ("docker run -itp 8000:8000 x", "on every interface"),
            ("docker run -dp8000:8000 x", "on every interface"),
            ("docker run -dP x", "publishes every exposed port"),
            ("docker run --publish-all x", "publishes every exposed port"),
            ("sudo docker run -p 8000:8000 x", "on every interface"),
            ("sudo -E docker run -p 8000:8000 x", "on every interface"),
            (
                "DOCKER_HOST=unix:///run/docker.sock docker run -p 8000 x",
                "on every interface",
            ),
        ],
    )
    def test_each_exposed_publish_is_reported(self, line, expected):
        text = f"```bash\n{line}\n```\n"
        problems, publishing = docker_publish_violations(
            shell_commands(text, "fixture.md")
        )
        assert publishing == 1
        assert any(expected in problem for problem in problems), problems

    def test_a_loopback_publish_with_continuation_lines_passes(self):
        text = (
            "```bash\ndocker run -d -e MCP_TRANSPORT=sse -p 127.0.0.1:8000:8000 \\\n"
            '  -v "$PWD/models:/app/models" \\\n  predictive-maintenance-mcp\n```\n'
        )
        assert docker_publish_violations(shell_commands(text, "fixture.md")) == ([], 1)

    @pytest.mark.parametrize(
        "line",
        [
            "docker run -dp 127.0.0.1:8000:8000 x",
            "docker run -e MCP_TRANSPORT=sse -p 127.0.0.1:8000:8000 x",
            "sudo docker run -it --rm -p127.0.0.1:8000:8000 x",
        ],
    )
    def test_a_clustered_loopback_publish_passes(self, line):
        text = f"```bash\n{line}\n```\n"
        assert docker_publish_violations(shell_commands(text, "fixture.md")) == ([], 1)

    def test_a_compose_port_on_every_interface_is_reported(self):
        problems = _compose_port_problems(_compose(ports=["8000:8000"]))
        assert problems and "on every interface" in problems[0]
