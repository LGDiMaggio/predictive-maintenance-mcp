"""Over stdio, the server answers the client and lists its tools before they load.

The tool modules import NumPy, SciPy, pandas and scikit-learn, which can take
longer on a cold start than an MCP client waits. When the prepared catalog
matches the installation, ``server.main`` answers the handshake and the tool,
prompt and resource lists from it at once, and loads the tools in a background
thread; calls wait for them. These tests start the real server process and talk
JSON-RPC to it. An import hook in the child holds the tool modules back until
the test creates a file, so "while the tools are loading" is a state the test
controls, not a race it hopes to win.

What has to hold: the handshake and the lists do not wait, and the lists are the
real ones; calls wait and run in arrival order; the file-access rules are
recorded before any tool runs; a failed load, or a catalog that differs from the
real lists, is reported to the first call and ends the server; without a usable
catalog the server loads everything before it answers, as before; a missing
library stops it before it answers; a cancelled request or a closed connection
does not wait for the load; and the network transports still load everything
before they listen.
"""

import asyncio
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from conftest import SUBPROCESS_PIN

#: Generous: importing the tool modules can take a minute on a cold runner.
LOAD_TIMEOUT_S = 240
#: Long enough to notice an answer that should not come yet.
SILENCE_S = 1.5

SCIENTIFIC = ("numpy", "scipy", "pandas", "sklearn")

META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientInfo": {"name": "test", "version": "0"},
    "io.modelcontextprotocol/clientCapabilities": {},
}
INITIALIZE = {
    "protocolVersion": "2025-11-25",
    "capabilities": {},
    "clientInfo": {"name": "test", "version": "0"},
}
MEMORY = {"name": "list_signals", "arguments": {"scope": "memory"}}

#: Holds the tool package's own code until the gate file exists; with
#: ``broken`` it then fails as a damaged scientific library would. It waits in
#: exec_module, not in find_spec: Python calls finders under its global import
#: lock, so waiting there would stop every other import in the process.
HELD_IMPORT = """
import importlib.util, pathlib, sys, time
class Held:
    def find_spec(self, name, path=None, target=None):
        if name != "predictive_maintenance_mcp.mcp_tools":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        execute = spec.loader.exec_module
        def held(module):
            while not pathlib.Path({gate!r}).exists():
                time.sleep(0.02)
            if {broken!r}:
                raise ImportError("DLL load failed while importing _stats")
            execute(module)
        spec.loader.exec_module = held
        return spec
sys.meta_path.insert(0, Held())
"""

#: Holds the recording of the transport, which the file-access rules read.
HELD_TRANSPORT = """
import pathlib, time
from predictive_maintenance_mcp.mcp_tools import _call_origin, import_tools
record = _call_origin.configure_server_transport
def held(*args):
    while not pathlib.Path({gate!r}).exists():
        time.sleep(0.02)
    record(*args)
import_tools.configure_server_transport = held
"""

#: Shows that the server ended the process itself: with a library half
#: imported in another thread, normal interpreter shutdown can crash.
SHOW_EXIT = """
import os, sys
end = os._exit
def shown(code):
    print("ENDED WITH", code, file=sys.stderr, flush=True)
    end(code)
os._exit = shown
"""

#: A library the tools need is not installed.
MISSING_SCIPY = """
import importlib.util
find = importlib.util.find_spec
importlib.util.find_spec = lambda name, *a: None if name == "scipy" else find(name, *a)
"""

#: The catalog the child reads, instead of the generated module.
CATALOG = """
import pathlib
import predictive_maintenance_mcp.server as _server
_server._prepared.source = pathlib.Path({catalog!r})
"""

RUN_MAIN = """
import sys
sys.argv = ["predictive-maintenance-mcp"]
from predictive_maintenance_mcp.server import main
main()
"""


class ServerProcess:
    """The server in a child process, spoken to in raw JSON-RPC lines."""

    def __init__(self, tmp_path, catalog, setup: str = HELD_IMPORT, broken=False):
        self.gate = tmp_path / "gate"
        self.stderr_path = tmp_path / "stderr.txt"
        env = {k: v for k, v in os.environ.items() if not k.startswith("MCP_")}
        env["PDM_PROJECT_DIR"] = str(tmp_path)
        code = setup.format(gate=str(self.gate), broken=broken)
        if catalog is not None:
            code += CATALOG.format(catalog=str(catalog))
        with open(self.stderr_path, "wb") as stderr:
            self.process = subprocess.Popen(
                [sys.executable, "-c", SUBPROCESS_PIN + code + RUN_MAIN],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr,
                env=env,
            )
        self.replies: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.process.stdout:
            self.replies.put(json.loads(line))

    def send(self, method: str, params: dict, request_id=None) -> None:
        message = {"jsonrpc": "2.0", "method": method, "params": params}
        if request_id is not None:
            message["id"] = request_id
        self.process.stdin.write((json.dumps(message) + "\n").encode())
        self.process.stdin.flush()

    def reply(self, timeout: float = LOAD_TIMEOUT_S) -> dict:
        return self.replies.get(timeout=timeout)

    def ask(self, method: str, params: dict, request_id: int) -> dict:
        """Send a request and return its reply, which must come at once."""
        self.send(method, params, request_id)
        reply = self.reply(SILENCE_S * 4)
        assert reply["id"] == request_id
        return reply

    def initialize(self) -> dict:
        self.send("initialize", INITIALIZE, 1)
        reply = self.reply()
        self.send("notifications/initialized", {})
        assert reply["id"] == 1
        return reply["result"]

    def assert_silent(self) -> None:
        with pytest.raises(queue.Empty):
            pytest.fail(f"answered too early: {self.reply(SILENCE_S)}")

    def release(self) -> None:
        self.gate.touch()

    @property
    def stderr(self) -> str:
        return self.stderr_path.read_text(encoding="utf-8", errors="replace")


@pytest.fixture(scope="module")
def live():
    """The real lists, from the server object with every tool registered."""
    from predictive_maintenance_mcp import mcp, server  # noqa: F401

    return {"key": server.catalog_key(), **asyncio.run(server.live_catalog())}


@pytest.fixture(scope="module")
def catalog(live, tmp_path_factory):
    """A catalog generated here, so these tests run with any installed versions."""
    path = tmp_path_factory.mktemp("catalog") / "catalog.json"
    path.write_text(json.dumps(live), encoding="utf-8")
    return path


def _catalog_with(live, tmp_path, change) -> Path:
    data = json.loads(json.dumps(live))
    change(data)
    path = tmp_path / "changed-catalog.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def start(tmp_path, catalog):
    started = []

    def _start(**kwargs) -> ServerProcess:
        kwargs.setdefault("catalog", catalog)
        started.append(ServerProcess(tmp_path, **kwargs))
        return started[-1]

    yield _start
    for server in started:
        server.process.kill()
        server.process.wait()
        server.process.stdin.close()


def _run_child(code: str) -> dict:
    done = subprocess.run(
        [sys.executable, "-c", SUBPROCESS_PIN + code],
        capture_output=True,
        text=True,
        timeout=LOAD_TIMEOUT_S,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.splitlines()[-1])


def test_importing_the_server_loads_no_scientific_library_until_mcp_is_used():
    seen = _run_child(
        "import json, sys\n"
        "import predictive_maintenance_mcp.server as server\n"
        "from predictive_maintenance_mcp import _prepared_catalog\n"
        "server._prepared.refusal()\n"
        f"early = [m for m in {SCIENTIFIC} if m in sys.modules]\n"
        "from predictive_maintenance_mcp import mcp\n"
        "print(json.dumps({'early': early, 'same': mcp is server.mcp,\n"
        "    'late': [m for m in " + repr(SCIENTIFIC) + " if m in sys.modules]}))\n"
    )

    assert seen == {"early": [], "same": True, "late": list(SCIENTIFIC)}


#: The tool loader fails as it does with mismatched NumPy and SciPy versions.
MISMATCHED_LIBRARIES = """
import json
import predictive_maintenance_mcp.server as server
def broken(transport=None, verify=None):
    raise AttributeError("module 'numpy' has no attribute 'long'")
server._tools.load = broken
try:
    from predictive_maintenance_mcp import mcp
except ImportError as exc:
    print(json.dumps(str(exc)))
"""


def test_a_library_that_fails_with_an_attribute_error_is_named():
    """Python drops an AttributeError raised while it looks up a module
    attribute, and would only say that ``mcp`` cannot be imported."""
    assert _run_child(MISMATCHED_LIBRARIES) == (
        "The server could not load its tools and cannot run. "
        "AttributeError: module 'numpy' has no attribute 'long'"
    )


def test_the_installer_check_fails_when_a_scientific_library_is_broken():
    """setup_claude.ps1 runs this line before it writes the Claude config."""
    script = Path(__file__).resolve().parents[1] / "setup_claude.ps1"
    (check,) = re.findall(
        r'\$importResult = .+ @\("-c", "(.+)"\)', script.read_text(encoding="utf-8")
    )
    broken = "import sys; sys.modules['scipy'] = None; "

    healthy, damaged = (
        subprocess.run(
            [sys.executable, "-c", SUBPROCESS_PIN + setup + check],
            capture_output=True,
            text=True,
            timeout=LOAD_TIMEOUT_S,
        )
        for setup in ("", broken)
    )

    assert (healthy.returncode, healthy.stdout.split()) == (0, ["OK"])
    assert damaged.returncode == 1
    assert "scipy" in damaged.stderr


@pytest.mark.parametrize("handshake", ["initialize", "server/discover"])
def test_the_handshake_and_the_real_lists_come_while_the_tools_load(
    start, handshake, live
):
    server = start()
    modern = handshake == "server/discover"
    params = {"_meta": META} if modern else {}

    server.send(handshake, {"_meta": META} if modern else INITIALIZE, 1)
    # The process may still be starting; the tools stay held whatever it takes.
    answer = server.reply()
    assert answer["id"] == 1
    tools = server.ask("tools/list", params, 2)["result"]["tools"]
    prompts = server.ask("prompts/list", params, 3)["result"]["prompts"]
    server.send("tools/call", {**MEMORY, **params}, 4)

    capabilities = answer["result"]["capabilities"]
    assert "tools" in capabilities and "prompts" in capabilities
    assert "Evidence-based inference policy" in answer["result"]["instructions"]
    assert tools == live["tools"] and len(tools) == 44
    assert prompts == live["prompts"]
    server.assert_silent()
    server.release()
    called = server.reply()
    assert called["id"] == 4 and not called["result"].get("isError")


def test_a_change_stream_is_acknowledged_while_the_tools_load(start):
    """A 2026-07-28 client may wait for the acknowledgement of its
    ``subscriptions/listen`` before it counts the server as connected."""
    server = start()
    server.send("server/discover", {"_meta": META}, 1)
    assert server.reply()["id"] == 1

    listen = {"_meta": META, "notifications": {"toolsListChanged": True}}
    server.send("subscriptions/listen", listen, 2)
    acknowledged = server.reply(SILENCE_S * 4)
    server.send("tools/call", {**MEMORY, "_meta": META}, 3)

    assert acknowledged["method"] == "notifications/subscriptions/acknowledged"
    server.assert_silent()
    server.release()
    called = server.reply()
    assert called["id"] == 3 and not called["result"].get("isError")


def test_requests_sent_while_loading_are_all_answered_in_full(start, live):
    server = start()
    server.initialize()

    server.send("tools/call", MEMORY, 2)
    server.send("tools/list", {}, 3)
    server.send("resources/list", {}, 4)
    report = {"name": "quick_diagnostic_report", "arguments": {"signal_id": "s"}}
    server.send("prompts/get", report, 5)
    server.send("ping", {}, 6)

    early = {
        r["id"]: r["result"] for r in (server.reply(), server.reply(), server.reply())
    }
    assert set(early) == {3, 4, 6}
    assert early[3]["tools"] == live["tools"]
    assert early[4]["resources"] == live["resources"]
    server.assert_silent()
    server.release()
    later = {r["id"]: r for r in (server.reply(), server.reply())}
    assert not later[2]["result"].get("isError")
    assert "signal_id" in json.dumps(later[5]["result"]["messages"])


def test_calls_sent_while_loading_run_in_the_order_they_arrived(start, tmp_path):
    """Each second call needs the signal the call before it loads."""
    signals = tmp_path / "data" / "signals"
    signals.mkdir(parents=True)
    server = start()
    server.initialize()
    for number in range(8):
        (signals / f"s{number}.csv").write_text("0.1\n-0.1\n" * 600, "utf-8")
        load = {
            "filepath": f"s{number}.csv",
            "signal_id": f"s{number}",
            "sampling_rate": 1000,
        }
        server.send("tools/call", {"name": "load_signal", "arguments": load}, 2)
        info = {"signal_id": f"s{number}"}
        server.send("tools/call", {"name": "get_signal_info", "arguments": info}, 3)
    server.assert_silent()

    server.release()

    replies = [server.reply()["result"] for _ in range(16)]
    assert [r["content"] for r in replies if r.get("isError")] == []


def test_a_request_cancelled_while_loading_does_not_disturb_the_server(start):
    server = start()
    server.initialize()

    server.send("tools/call", MEMORY, 2)
    server.send("notifications/cancelled", {"requestId": 2})
    server.send("ping", {}, 3)
    early = [server.reply()]
    while early[-1]["id"] != 3:
        early.append(server.reply())
    server.release()
    server.send("tools/call", MEMORY, 4)

    replies = [*early, server.reply()]
    assert replies[-1]["id"] == 4
    assert not replies[-1]["result"].get("isError")
    assert not [r for r in replies if r["id"] == 2 and "result" in r]


def test_closing_the_connection_while_loading_ends_the_server_at_once(start):
    server = start(setup=HELD_IMPORT + SHOW_EXIT)
    server.initialize()
    server.send("tools/call", MEMORY, 2)
    server.assert_silent()

    server.process.stdin.close()

    assert server.process.wait(timeout=30) == 0
    assert not server.gate.exists()
    assert "ENDED WITH 0" in server.stderr
    assert "Traceback" not in server.stderr
    assert server.replies.empty() or "result" not in server.reply(0)


def _failure_of_the_first_call(server: ServerProcess) -> str:
    server.initialize()
    server.send("tools/call", MEMORY, 2)
    server.assert_silent()
    server.release()
    failure = server.reply()
    assert failure["id"] == 2 and "result" not in failure
    assert server.process.wait(timeout=30) == 1
    return failure["error"]["message"]


def test_a_failed_load_is_reported_and_ends_the_server(start):
    server = start(broken=True)

    message = _failure_of_the_first_call(server)

    assert message == (
        "The server could not load its tools and cannot run. "
        "ImportError: DLL load failed while importing _stats"
    )
    assert "could not load its tools" in server.stderr
    assert "DLL load failed while importing _stats" in server.stderr


def test_a_catalog_that_differs_from_the_real_tools_stops_the_first_call(
    start, live, tmp_path
):
    def change(data):
        data["tools"][0]["description"] += " (changed)"

    server = start(catalog=_catalog_with(live, tmp_path, change))

    message = _failure_of_the_first_call(server)

    assert message == (
        "The server could not load its tools and cannot run. RuntimeError: the "
        "prepared catalog does not match the server's tools. Reinstall the "
        "package; after changing its tools, regenerate the catalog with python -m "
        "tools.prepared_catalog"
    )


def _wait_for_log(server: ServerProcess, text: str) -> None:
    deadline = time.monotonic() + LOAD_TIMEOUT_S
    while text not in server.stderr:
        assert time.monotonic() < deadline, server.stderr[-2000:]
        time.sleep(0.1)


@pytest.mark.parametrize(
    ("catalog_kind", "logged"),
    [
        ("other_versions", "generated for other versions of pydantic"),
        ("unreadable", "the prepared catalog cannot be read"),
    ],
)
def test_without_a_usable_catalog_everything_loads_before_the_handshake(
    start, live, tmp_path, catalog_kind, logged
):
    if catalog_kind == "unreadable":
        catalog = tmp_path / "no-such-catalog.json"
    else:
        catalog = _catalog_with(
            live, tmp_path, lambda data: data["key"].update(pydantic="0.0.0")
        )
    server = start(catalog=catalog)

    server.send("initialize", INITIALIZE, 1)
    # The server logs its decision just before it would answer; silence from
    # then on is the eager load, not a process that has not started yet.
    _wait_for_log(server, "Loading the tools before answering: the prepared catalog")
    server.assert_silent()
    server.release()

    assert server.reply()["id"] == 1
    server.send("notifications/initialized", {})
    assert server.ask("tools/list", {}, 2)["result"]["tools"] == live["tools"]
    assert logged in server.stderr


def test_a_missing_library_stops_the_server_before_it_answers(start):
    server = start(setup=HELD_IMPORT + MISSING_SCIPY)
    server.send("initialize", INITIALIZE, 1)

    assert server.process.wait(timeout=60) == 1
    assert server.replies.empty()
    assert (
        "The server cannot start: scipy not installed. Reinstall the package with "
        "its dependencies." in server.stderr
    )


def test_no_tool_runs_before_the_transport_is_recorded(start):
    """``_call_origin`` decides from the recorded transport which local files a
    call may read."""
    server = start(setup=HELD_TRANSPORT)
    server.initialize()

    server.send(
        "tools/call", {"name": "list_signals", "arguments": {"scope": "disk"}}, 3
    )

    server.assert_silent()
    server.release()
    assert server.reply()["id"] == 3


@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
def test_a_network_transport_loads_everything_before_it_listens(transport):
    seen = _run_child(
        "import asyncio, json, sys, threading\n"
        "import predictive_maintenance_mcp.server as server\n"
        "served = server._server\n"
        "def run(**options):\n"
        "    from predictive_maintenance_mcp.mcp_tools._call_origin import _SERVER\n"
        "    print(json.dumps({'options': options, 'recorded': _SERVER,\n"
        "        'tools': len(asyncio.run(served.list_tools())),\n"
        "        'catalog_used': server._prepared.active,\n"
        "        'threads': [t.name for t in threading.enumerate()\n"
        "                    if t.name == server.LOADING_THREAD]}))\n"
        "served.run = run\n"
        "server._setup_environment = lambda: None\n"
        f"sys.argv = ['pmm', '--transport', {transport!r}, '--port', '8123']\n"
        "server.main()\n"
    )

    assert seen["options"] == {
        "transport": transport,
        "host": "127.0.0.1",
        "port": 8123,
    }
    assert seen["recorded"] == {"transport": transport, "host": "127.0.0.1"}
    assert seen["tools"] == 44
    assert seen["catalog_used"] is False
    assert seen["threads"] == []
