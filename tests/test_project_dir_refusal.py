"""A data folder that was set but does not exist stops the server.

PDM_PROJECT_DIR is the user's explicit choice of folder. When it names no
existing folder, the server used to fall back without a message to the folder
it was started in, or to the clone for an editable install, and to read and
write signals, reports and the asset history there. It now refuses to start,
says why, and creates nothing. An unset or empty setting keeps the documented
search.

Over stdio the server answers from a prepared list before its tools load, so
the check has to come before any answer. It must not load the tools either:
that would take away the fast start from everyone whose folder is right.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import SUBPROCESS_PIN
from predictive_maintenance_mcp import config

TEXT = (
    'PDM_PROJECT_DIR is set to "{value}", which is not an existing folder, so the '
    "server did not start. Create the folder or correct the setting, then start "
    "the server again. Leave the setting out to let the server find its folder "
    "itself."
)

TRANSPORTS = ("stdio", "sse", "streamable-http")

#: What a client sends first. The server answers both before its tools load.
FIRST_REQUESTS = [
    {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    },
    {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
]

#: Runs the entry point and reports, whatever happens, which of the slow
#: modules were imported. A network transport opens no socket: it says so
#: instead, on the channel the test reads as "the server answered".
RUN_MAIN = """
import json, sys
sys.argv = ["predictive-maintenance-mcp", "--transport", {transport!r}]
import predictive_maintenance_mcp.server as server
if {transport!r} != "stdio":
    server._server.run = lambda **options: print("listening", options, flush=True)
try:
    server.main()
finally:
    slow = ("numpy", "scipy", "pandas", "sklearn")
    tools = "predictive_maintenance_mcp.mcp_tools"
    loaded = [m for m in sys.modules if m in slow or m.startswith(tools)]
    print("LOADED", json.dumps(sorted(loaded)), file=sys.stderr, flush=True)
"""


def _start(
    cwd: Path, value: str | None, transport: str = "stdio", requests: list | None = None
) -> subprocess.CompletedProcess[str]:
    """Run the server's entry point; its input ends after *requests*."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PMM_", "PDM_", "MCP_"))
    }
    if value is not None:
        env["PDM_PROJECT_DIR"] = value
    return subprocess.run(
        [sys.executable, "-c", SUBPROCESS_PIN + RUN_MAIN.format(transport=transport)],
        cwd=cwd,
        env=env,
        input="".join(json.dumps(request) + "\n" for request in requests or []),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )


#: What a start folder holds before the run. With it, the search would pick the
#: start folder, so whatever a server that did not stop creates shows up there.
SEARCHED = ["data", "data/signals"]


def _start_folder(tmp_path: Path) -> Path:
    start = tmp_path / "start"
    (start / "data" / "signals").mkdir(parents=True)
    return start


def _holds(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))


# ---------------------------------------------------------------------------
# The check itself
# ---------------------------------------------------------------------------


def test_a_missing_folder_is_refused_with_the_exact_text(tmp_path):
    missing = str(tmp_path / "no-such-folder")
    assert config.project_dir_refusal({"PDM_PROJECT_DIR": missing}) == TEXT.format(
        value=missing
    )


def test_a_file_is_refused_like_a_missing_folder(tmp_path):
    file = tmp_path / "a-file.txt"
    file.write_text("not a folder", encoding="utf-8")
    assert config.project_dir_refusal({"PDM_PROJECT_DIR": str(file)}) == TEXT.format(
        value=str(file)
    )


@pytest.mark.parametrize("value", [None, "", "   "])
def test_an_unset_or_empty_setting_keeps_the_search(value):
    environ = {} if value is None else {"PDM_PROJECT_DIR": value}
    assert config.project_dir_refusal(environ) is None


def test_an_existing_folder_is_accepted(tmp_path):
    assert config.project_dir_refusal({"PDM_PROJECT_DIR": str(tmp_path)}) is None


def test_the_check_reads_the_environment_at_each_call(tmp_path, monkeypatch):
    monkeypatch.setenv("PDM_PROJECT_DIR", str(tmp_path / "gone"))
    assert config.project_dir_refusal() is not None
    monkeypatch.setenv("PDM_PROJECT_DIR", str(tmp_path))
    assert config.project_dir_refusal() is None


# ---------------------------------------------------------------------------
# Its place in main()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_main_checks_the_folder_before_everything_else(
    tmp_path, monkeypatch, transport
):
    """Every later step of main() is recorded: none may have run."""
    from predictive_maintenance_mcp import server

    missing = str(tmp_path / "no-such-folder")
    steps: list[str] = []

    class Loader:
        ready, error = False, None

        def load(self, *args, **kwargs):
            steps.append("load the tools")

    def step(name, result=None):
        def record(*args, **kwargs):
            steps.append(name)
            return result

        return record

    monkeypatch.setenv("PDM_PROJECT_DIR", missing)
    monkeypatch.setattr(sys, "argv", ["pmm", "--transport", transport])
    monkeypatch.setattr(server, "_tools", Loader())
    monkeypatch.setattr(server._prepared, "refusal", step("read the list", "unusable"))
    monkeypatch.setattr(server, "_setup_environment", step("create the folders"))
    monkeypatch.setattr(server, "_preload_forecast_model", step("load the model"))
    monkeypatch.setattr(server._server, "run", step("serve"))
    # main() may end the process itself, which would end this test run too,
    # with status 0.
    monkeypatch.setattr(server.os, "_exit", step("end the process"))

    stopped = None
    try:
        server.main()
    except SystemExit as exc:
        stopped = exc.code

    assert (stopped, steps) == (TEXT.format(value=missing), [])


# ---------------------------------------------------------------------------
# The server process
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_the_server_stops_before_it_answers_loads_or_creates(tmp_path, transport):
    start = _start_folder(tmp_path)
    missing = str(tmp_path / "no-such-folder")

    run = _start(start, missing, transport, FIRST_REQUESTS)

    lines = run.stderr.strip().splitlines()
    assert {
        "exit status": run.returncode,
        "answered": run.stdout,
        "last lines of the log": lines[-2:],
        "in the start folder": _holds(start),
        "created the missing folder": Path(missing).exists(),
    } == {
        "exit status": 1,
        "answered": "",
        "last lines of the log": ["LOADED []", TEXT.format(value=missing)],
        "in the start folder": SEARCHED,
        "created the missing folder": False,
    }


def test_the_server_starts_in_an_existing_folder(tmp_path):
    start, chosen = _start_folder(tmp_path), tmp_path / "chosen"
    chosen.mkdir()
    run = _start(start, str(chosen))
    assert run.returncode == 0, run.stderr[-2000:]
    assert _holds(start) == SEARCHED
    assert {"data", "models", "reports", "resources"} <= set(_holds(chosen))


def test_an_empty_setting_still_searches_from_the_start_folder(tmp_path):
    start = _start_folder(tmp_path)
    run = _start(start, "")
    assert run.returncode == 0, run.stderr[-2000:]
    assert {"models", "reports", "resources"} <= set(_holds(start))
