"""Decide whether a pull request may take the routine merge path.

Runs from the base branch only (the workflows check out the base or the default branch, never the pull request's
head), reads the pull request through the GitHub REST API, and never executes anything from the pull request.
Standard library only.

The gate fails closed: it passes only a routine pull request, that is one with the routine label, opened by the
agent identity while the owner has the routine path switched on, and holding to every rule below. Every other pull
request fails it, and the owner merges those through the ruleset's pull request bypass. Every failed rule is reported.

Usage (in a workflow): ``python3 mandate_gate.py gate`` or ``python3 mandate_gate.py automerge``. Environment:
``GITHUB_EVENT_PATH``, ``GITHUB_REPOSITORY``, ``GITHUB_API_URL``, ``GH_TOKEN``, ``MANDATE_ACTIVE`` and
``MANDATE_APP_LOGIN`` (repository variables only the owner sets), and optionally ``GITHUB_OUTPUT`` and
``GITHUB_STEP_SUMMARY``.
"""

import fnmatch
import json
import os
import re
import sys
import urllib.request
from typing import NamedTuple

LABEL = "mandate:R"
BRANCH_PREFIX = "mandate/"
BASE_BRANCH = "main"
MAX_FILES = 12
MAX_LINES = 600
MAX_PAGES = 31  # the files API lists at most 3000 files, 100 per page

#: Paths the routine path may change: a trailing "/" means everything under that folder.
ALLOWED = ("src/", "tests/", "CHANGELOG.md")

#: Paths the routine path never changes, whatever the allowlist says. ".github/CODEOWNERS" gives each of them to
#: the owner, line for line (a test keeps the two lists equal). A trailing "/" means everything under that folder;
#: "*" matches within a name, and across folders, so "src/path_safety*" also covers a package or a compiled module
#: of that name, which Python would import before the file. Letter case is ignored, because Windows and macOS
#: read "src/Path_Safety.py" as "src/path_safety.py".
EXCLUDED = (
    # Scientific criteria and evidence
    "benchmarks/",
    "src/asset_ledger/assessment*",
    "src/asset_ledger/comparability*",
    "src/decision_support/advisory*",
    "src/decision_support/alerts*",
    "src/decision_support/diagnosis_pipeline*",
    "src/decision_support/statements*",
    "src/diagnostics/",
    "src/prognostics/trend_analyzer*",
    "tests/fixtures/t2/",
    "tests/test_diagnostic_invariants.py",
    # Security: package entry points, path handling and the modules that call it, call origin, network, file
    # access, agent configuration, and the tests that hold them
    ".claude/",
    "src/__init__*",
    "src/__main__*",
    "src/asset_ledger/service*",
    "src/asset_ledger/store*",
    "src/config*",
    "src/document_reader*",
    "src/file_text*",
    "src/mcp_tools/",
    "src/path_safety*",
    "src/rag*",
    "src/report_generator*",
    "src/server*",
    "src/signal_acquisition/",
    "src/signal_import/",
    "tests/test_audit_security.py",
    "tests/test_document_reader.py",
    "tests/test_file_text.py",
    "tests/test_network_file_access.py",
    "tests/test_security_paths.py",
    # CI, release and supply chain
    ".dockerignore",
    ".github/",
    "Caddyfile",
    "Dockerfile*",
    "MANIFEST.in",
    "codecov.yml",
    "docker-compose.yml",
    "docker/",
    "pyproject.toml",
    "scripts/",
    "server.json",
    "setup_claude.ps1",
    "setup_venv.py",
    "smithery.yaml",
    "tests/conftest*",
    "tests/test_ci_gates.py",
    "tests/test_workflow_policy.py",
    "tests/test_workflows.py",
    "tools/",
    "uv.lock",
    "validate_server.py",
    # Public contract and model-facing text
    ".claude-plugin/",
    "EXAMPLES.md",
    "INSTALL.md",
    "README.md",
    "docs/",
    "plugin/",
    "src/models*",
    "tests/fixtures/plugin_content_digest.json",
    "tests/fixtures/plugin_frozen/",
    "tests/fixtures/tool_output_schemas.json",
    # Disclosure, publication and data
    "SECURITY.md",
    "data/",
    "models/",
    "resources/",
    # This gate's own tests
    "tests/test_mandate_gate.py",
    "tests/test_mandate_workflows.py",
)

#: File names and kinds the routine path never changes anywhere, in any letter case: package and test-session hooks
#: that run on import, agent instructions, and compiled or binary code that Python or the runner would load
#: (".pyw" is a Python source suffix on Windows).
REFUSED_NAMES = (
    "__init__.py",
    "conftest.py",
    "claude.md",
    "claude.local.md",
    "agents.md",
    "gemini.md",
)
REFUSED_SUFFIXES = (
    ".so",
    ".pyd",
    ".pyc",
    ".pyo",
    ".pyw",
    ".pth",
    ".dll",
    ".dylib",
    ".exe",
)

#: A path component the routine path may write: ASCII letters, digits, "_", "." and "-", neither starting nor
#: ending with ".". This leaves out hidden configuration folders and every name Windows or macOS could read as
#: another file ("~" short names, trailing dots and spaces, ":" streams, letters that normalise to others).
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*(?<!\.)")
#: Under these folders the routine path uses lower case only, so no new name can stand for an existing one on a
#: file system that ignores letter case.
LOWER_CASE = ("src/", "tests/")
#: The only Python files the routine path writes under tests/: top-level test modules. A helper module, or a
#: module in a folder pytest puts on the import path, could shadow an import for the whole test run.
TEST_MODULE = re.compile(r"tests/test_[a-z0-9_]+\.py")

SEAL_LINE = re.compile(
    r"^Verification-Seal:[ \t]*(?:sha256:)?([0-9a-f]{64})[ \t]*$", re.MULTILINE
)
SEAL_ANY = re.compile(r"^Verification-Seal:", re.MULTILINE)
RECORD_LINE = re.compile(
    r"^Verification-Record:[ \t]*([A-Za-z0-9][A-Za-z0-9._-]*)[ \t]*$", re.MULTILINE
)
RECORD_ANY = re.compile(r"^Verification-Record:", re.MULTILINE)
HEAD_LINE = re.compile(r"^Verified-Head:[ \t]*([0-9a-f]{40})[ \t]*$", re.MULTILINE)
HEAD_ANY = re.compile(r"^Verified-Head:", re.MULTILINE)
SHA = re.compile(r"[0-9a-f]{40}")


class Decision(NamedTuple):
    """``outcome`` is "pass" or "refuse"; ``reasons`` lists every rule a refused pull request breaks."""

    outcome: str
    reasons: tuple


def _matches(path: str, pattern: str) -> bool:
    if pattern.endswith("/"):
        return path.startswith(pattern)
    if "*" in pattern:
        return fnmatch.fnmatchcase(path, pattern)
    return path == pattern


def _plain(path: object) -> bool:
    return (
        isinstance(path, str)
        and bool(path)
        and not path.startswith("/")
        and "\\" not in path
        and all(part not in ("", ".", "..") for part in path.split("/"))
    )


def _refused_kind(path: str) -> bool:
    parts = path.casefold().split("/")
    return (
        parts[-1] in REFUSED_NAMES
        or "__pycache__" in parts
        or parts[-1].endswith(REFUSED_SUFFIXES)
    )


def _path_reasons(path) -> list:
    if not _plain(path):
        return [f"path {path!r} is not a plain repository path"]
    if any(_matches(path.casefold(), pattern.casefold()) for pattern in EXCLUDED):
        return [f"path {path!r} is excluded"]
    if _refused_kind(path):
        return [f"path {path!r} is a kind of file the routine path never changes"]
    if not all(NAME.fullmatch(part) for part in path.split("/")):
        return [
            f"path {path!r} has a name the routine path does not use (ASCII letters, digits, '_', '.' and '-',"
            " not starting or ending with '.')"
        ]
    if path.startswith(LOWER_CASE) and path != path.lower():
        return [
            f"path {path!r} has a capital letter (under src/ and tests/ the routine path uses lower case only)"
        ]
    if (
        path.startswith("tests/")
        and path.endswith(".py")
        and not TEST_MODULE.fullmatch(path)
    ):
        return [f"path {path!r} is not a top-level tests/test_*.py module"]
    if not any(_matches(path, pattern) for pattern in ALLOWED):
        return [f"path {path!r} is outside the allowlist"]
    return []


def _single(body: str, line: re.Pattern, any_line: re.Pattern):
    """The one value of a body field, or None when it is missing, malformed or repeated."""
    found = line.findall(body)
    return found[0] if len(found) == 1 and len(any_line.findall(body)) == 1 else None


def decide(pr: dict, files: list, *, active: bool, agent_login) -> Decision:
    """Apply the routine-path rules to a pull request and its changed files (REST API shapes).

    ``active`` is whether the owner has turned the routine path on; ``agent_login`` is the agent identity's
    login (None when the owner has not named one).
    """
    labels = {label.get("name") for label in pr.get("labels") or []}
    if LABEL not in labels:
        return Decision(
            "refuse",
            (
                f"no {LABEL!r} label: not a routine pull request (the owner merges it through the bypass)",
            ),
        )

    reasons = []
    if not active:
        reasons.append("the routine path is not active (MANDATE_ACTIVE is not 'true')")
    author = (pr.get("user") or {}).get("login")
    if not (
        agent_login
        and isinstance(author, str)
        and author.lower() == agent_login.lower()
    ):
        reasons.append(f"author {author!r} is not the agent identity {agent_login!r}")
    head = pr.get("head") or {}
    base = pr.get("base") or {}
    ref = head.get("ref")
    if not (isinstance(ref, str) and ref.startswith(BRANCH_PREFIX)):
        reasons.append(f"branch {ref!r} does not start with {BRANCH_PREFIX!r}")
    if base.get("ref") != BASE_BRANCH:
        reasons.append(f"base branch {base.get('ref')!r} is not {BASE_BRANCH!r}")
    head_repo = (head.get("repo") or {}).get("full_name")
    base_repo = (base.get("repo") or {}).get("full_name")
    if not head_repo or head_repo != base_repo:
        reasons.append(
            f"head repository {head_repo!r} is not this repository {base_repo!r}"
        )

    for entry in files:
        reasons += _path_reasons(entry.get("filename"))
        if entry.get("previous_filename") is not None:
            reasons += _path_reasons(entry["previous_filename"])
        changes = int(entry.get("additions", 0)) + int(entry.get("deletions", 0))
        if "patch" not in entry and not (
            entry.get("status") == "renamed" and changes == 0
        ):
            reasons.append(
                f"path {entry.get('filename')!r} has no text diff (binary, or too large to show)"
            )

    if len(files) > MAX_FILES:
        reasons.append(f"{len(files)} files changed, more than {MAX_FILES}")
    lines = sum(
        int(entry.get("additions", 0)) + int(entry.get("deletions", 0))
        for entry in files
    )
    if lines > MAX_LINES:
        reasons.append(f"{lines} lines changed, more than {MAX_LINES}")
    if pr.get("changed_files") != len(files):
        reasons.append(
            f"the file list has {len(files)} entries but the pull request reports {pr.get('changed_files')}"
        )

    text = (pr.get("body") or "").replace("\r\n", "\n").replace("\r", "\n")
    if _single(text, SEAL_LINE, SEAL_ANY) is None:
        reasons.append("body: no single 'Verification-Seal: <64 lowercase hex>' line")
    if _single(text, RECORD_LINE, RECORD_ANY) is None:
        reasons.append("body: no single 'Verification-Record: <identifier>' line")
    verified = _single(text, HEAD_LINE, HEAD_ANY)
    if verified is None:
        reasons.append("body: no single 'Verified-Head: <40 lowercase hex>' line")
    elif verified != head.get("sha"):
        reasons.append(
            f"Verified-Head {verified} is not the pull request head {head.get('sha')}"
        )

    return Decision("refuse", tuple(reasons)) if reasons else Decision("pass", ())


def fetch_json(url: str, token: str):
    """GET one GitHub REST API resource (the only network call the gate makes)."""
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


#: The verdict when a push lands while the gate reads the pull request: its files may belong to another head.
MOVED = Decision(
    "refuse",
    ("the head changed while the gate read it: the run for the new head decides",),
)


def _load(api: str, repo: str, number: int, token: str):
    """The pull request and its files, read twice around the file list: None when the head moved meanwhile."""
    url = f"{api}/repos/{repo}/pulls/{number}"
    pr = fetch_json(url, token)
    files = []
    for page in range(1, MAX_PAGES + 1):
        batch = fetch_json(f"{url}/files?per_page=100&page={page}", token)
        files.extend(batch)
        if len(batch) < 100:
            break
    again = fetch_json(url, token)
    if (again.get("head") or {}).get("sha") != (pr.get("head") or {}).get("sha"):
        return None
    return pr, files


def _pr_number(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"not a pull request number: {value!r}")
    return value


def _append(variable: str, text: str) -> None:
    path = os.environ.get(variable)
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text)


def _report(number: int, decision: Decision) -> None:
    lines = [f"Routine-path gate, pull request {number}: **{decision.outcome}**", ""]
    lines += [f"- {reason}" for reason in decision.reasons]
    _append("GITHUB_STEP_SUMMARY", "\n".join(lines) + "\n")
    print(f"{decision.outcome}: " + ("; ".join(decision.reasons) or "all rules hold"))


def main(argv: list) -> int:
    mode = argv[1] if len(argv) == 2 else ""
    if mode not in ("gate", "automerge"):
        print("usage: mandate_gate.py gate|automerge", file=sys.stderr)
        return 2
    with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as handle:
        event = json.load(handle)
    repo = os.environ["GITHUB_REPOSITORY"]
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    token = os.environ["GH_TOKEN"]
    rules = {
        "active": os.environ.get("MANDATE_ACTIVE") == "true",
        "agent_login": os.environ.get("MANDATE_APP_LOGIN") or None,
    }

    if mode == "gate":
        number = _pr_number(event["pull_request"]["number"])
        loaded = _load(api, repo, number, token)
        decision = decide(*loaded, **rules) if loaded else MOVED
        event_head = (event["pull_request"].get("head") or {}).get("sha")
        if (
            decision.outcome == "pass"
            and (loaded[0].get("head") or {}).get("sha") != event_head
        ):
            decision = Decision(
                "refuse",
                (
                    "the head changed after this event: the run for the new head decides",
                ),
            )
        _report(number, decision)
        return 0 if decision.outcome == "pass" else 1

    run = event["workflow_run"]
    prs = run.get("pull_requests") or []
    if len(prs) != 1:
        print(f"auto-merge stays off: the gate run names {len(prs)} pull requests")
        _append("GITHUB_OUTPUT", "enable=false\n")
        return 0
    number = _pr_number(prs[0]["number"])
    loaded = _load(api, repo, number, token)
    decision = decide(*loaded, **rules) if loaded else MOVED
    _report(number, decision)
    head = (loaded[0].get("head") or {}).get("sha") if loaded else None
    if (
        decision.outcome == "pass"
        and isinstance(head, str)
        and SHA.fullmatch(head)
        and head == run.get("head_sha")
    ):
        _append("GITHUB_OUTPUT", f"enable=true\nnumber={number}\nhead={head}\n")
    else:
        print(
            "auto-merge stays off: the pull request does not pass at the head the gate checked"
        )
        _append("GITHUB_OUTPUT", "enable=false\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
