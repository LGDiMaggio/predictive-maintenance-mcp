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
import logging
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


# ---------------------------------------------------------------------------
# The same decisions, driven directly in this process: the loader, the wait,
# the background load and main's choice of start, with fakes in place of the
# tool modules and of the server's run loop.
# ---------------------------------------------------------------------------


class _Request:
    def __init__(self, request_id, method):
        self.request_id = request_id
        self.method = method


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def records():
    from predictive_maintenance_mcp import server

    handler = _Records()
    server.logger.addHandler(handler)
    yield handler.messages
    server.logger.removeHandler(handler)


@pytest.fixture
def no_tool_modules(monkeypatch):
    """Registration and the transport record, observed instead of done."""
    from predictive_maintenance_mcp import mcp_tools
    from predictive_maintenance_mcp.mcp_tools import import_tools

    events: list = []
    monkeypatch.setattr(
        import_tools,
        "configure_server_transport",
        lambda *args: events.append(("transport", args)),
    )
    monkeypatch.setattr(
        mcp_tools, "register_all", lambda target: events.append(("register", target))
    )
    return events


def test_the_loader_records_the_transport_then_registers_then_verifies(
    no_tool_modules,
):
    from predictive_maintenance_mcp import server

    loader = server._ToolLoader()
    loader.load(("stdio", "127.0.0.1"), verify=lambda: no_tool_modules.append("verify"))
    loader.load(("stdio", "127.0.0.1"), verify=lambda: no_tool_modules.append("again"))

    assert no_tool_modules == [
        ("transport", ("stdio", "127.0.0.1")),
        ("register", server._server),
        "verify",
    ]
    assert loader.ready and loader.error is None


def test_a_failed_load_is_final_and_raised_again(no_tool_modules):
    from predictive_maintenance_mcp import server

    failure = RuntimeError("the prepared catalog does not match the server's tools")

    def verify():
        raise failure

    loader = server._ToolLoader()
    with pytest.raises(RuntimeError) as first:
        loader.load(("stdio", "127.0.0.1"), verify=verify)
    with pytest.raises(RuntimeError) as second:
        loader.load(("stdio", "127.0.0.1"), verify=lambda: None)

    assert first.value is failure and second.value is failure
    assert loader.error is failure and not loader.ready
    assert [event[0] for event in no_tool_modules] == ["transport", "register"]


def test_an_attribute_error_while_loading_mcp_is_named_as_a_load_failure(monkeypatch):
    from predictive_maintenance_mcp import server

    class Mismatched:
        def load(self, transport=None, verify=None):
            raise AttributeError("module 'numpy' has no attribute 'float'")

    monkeypatch.setattr(server, "_tools", Mismatched())
    with pytest.raises(ImportError) as failed:
        server.__getattr__("mcp")

    assert str(failed.value) == (
        "The server could not load its tools and cannot run. "
        "AttributeError: module 'numpy' has no attribute 'float'"
    )
    assert isinstance(failed.value.__cause__, AttributeError)


def test_a_call_waits_for_the_tools_and_a_change_stream_does_not(monkeypatch):
    import anyio

    from predictive_maintenance_mcp import server

    loader = server._ToolLoader()
    monkeypatch.setattr(server, "_tools", loader)
    ran: list = []

    async def call_next(request):
        ran.append(request.method)
        return request.request_id

    async def scenario():
        monkeypatch.setattr(server, "_arrival_order", anyio.Lock())
        answers: list = []

        async def call():
            answers.append(
                await server._wait_for_tools(_Request(3, "tools/call"), call_next)
            )

        with anyio.fail_after(10):
            async with anyio.create_task_group() as group:
                group.start_soon(call)
                await anyio.sleep(SILENCE_S)
                assert ran == []
                listen = _Request(4, "subscriptions/listen")
                assert await server._wait_for_tools(listen, call_next) == 4
                assert ran == ["subscriptions/listen"]
                loader.ready = True
        return answers

    assert anyio.run(scenario) == [3]
    assert ran == ["subscriptions/listen", "tools/call"]


def test_a_failed_load_is_the_error_of_a_waiting_call(monkeypatch):
    import anyio

    from predictive_maintenance_mcp import server

    loader = server._ToolLoader()
    loader.error = ImportError("DLL load failed while importing _stats")
    monkeypatch.setattr(server, "_tools", loader)

    async def call_next(request):
        pytest.fail("a call ran after a failed load")

    async def scenario():
        monkeypatch.setattr(server, "_arrival_order", anyio.Lock())
        with anyio.fail_after(10), pytest.raises(server.MCPError) as failed:
            await server._wait_for_tools(_Request(3, "tools/call"), call_next)
        return failed.value

    error = anyio.run(scenario)
    assert error.error.code == server.INTERNAL_ERROR
    assert str(error) == (
        "The server could not load its tools and cannot run. "
        "ImportError: DLL load failed while importing _stats"
    )


def test_a_failed_background_load_is_logged_and_ends_the_process(monkeypatch, records):
    from predictive_maintenance_mcp import server

    seen: list = []
    exits: list = []

    class Failing:
        def load(self, transport=None, verify=None):
            seen.append((transport, verify))
            raise ImportError("DLL load failed while importing _stats")

    class Ended(BaseException):
        pass

    def end(code):
        exits.append(code)
        raise Ended

    monkeypatch.setattr(server, "_tools", Failing())
    monkeypatch.setattr(server, "_FAILURE_NOTICE_S", 0)
    monkeypatch.setattr(server.os, "_exit", end)
    monkeypatch.setattr(
        server,
        "_preload_forecast_model",
        lambda: pytest.fail("preloaded after a failure"),
    )
    with pytest.raises(Ended):
        server._load_in_background("127.0.0.1")

    assert exits == [1]
    assert seen == [(("stdio", "127.0.0.1"), server._prepared.verify)]
    assert records == [
        "The server could not load its tools and cannot run. "
        "ImportError: DLL load failed while importing _stats"
    ]


def test_a_background_load_is_followed_by_the_optional_preload(monkeypatch):
    from predictive_maintenance_mcp import server

    order: list = []

    class Loads:
        def load(self, transport=None, verify=None):
            order.append("load")

    monkeypatch.setattr(server, "_tools", Loads())
    monkeypatch.setattr(
        server, "_preload_forecast_model", lambda: order.append("preload")
    )
    server._load_in_background("127.0.0.1")

    assert order == ["load", "preload"]


@pytest.mark.parametrize("ready", [False, True])
def test_while_loading_from_a_catalog_the_lists_come_from_it(
    monkeypatch, live, tmp_path, ready
):
    from predictive_maintenance_mcp import server

    def mark(data):
        for kind in ("tools", "prompts"):
            data[kind][0]["title"] = "FROM THE CATALOG"
        for kind in ("resources", "resource_templates"):
            data[kind] = [{"name": "from-catalog", "uri": "file:///from-catalog"}]
        data["resource_templates"] = [
            {"name": "from-catalog", "uriTemplate": "file:///{name}"}
        ]

    catalog = server._PreparedCatalog()
    catalog.source = _catalog_with(live, tmp_path, mark)
    catalog.active = True
    loader = server._ToolLoader()
    loader.ready = ready
    monkeypatch.setattr(server, "_prepared", catalog)
    monkeypatch.setattr(server, "_tools", loader)

    async def lists():
        served = server._server
        return {
            "tools": await served.list_tools(),
            "prompts": await served.list_prompts(),
            "resources": await served.list_resources(),
            "resource_templates": await served.list_resource_templates(),
        }

    got = asyncio.run(lists())
    from_catalog = [
        got["tools"][0].title,
        got["prompts"][0].title,
        [r.name for r in got["resources"]],
        [t.name for t in got["resource_templates"]],
    ]
    if ready:
        assert from_catalog != [
            "FROM THE CATALOG",
            "FROM THE CATALOG",
            ["from-catalog"],
            ["from-catalog"],
        ]
        assert len(got["tools"]) == len(live["tools"])
    else:
        assert from_catalog == [
            "FROM THE CATALOG",
            "FROM THE CATALOG",
            ["from-catalog"],
            ["from-catalog"],
        ]


def test_a_missing_package_or_parent_is_not_installed():
    from predictive_maintenance_mcp import server

    assert server._installed("json")
    assert not server._installed("pmm_no_such_module")
    assert not server._installed("pmm_no_such_parent.child")


@pytest.fixture
def main_here(monkeypatch, no_tool_modules):
    """main() in this process: the run loop, the thread and the exit observed."""
    from predictive_maintenance_mcp import server

    seen: dict = {"events": no_tool_modules, "runs": [], "exits": [], "thread": []}
    catalog = server._PreparedCatalog()
    monkeypatch.setattr(server, "_prepared", catalog)
    monkeypatch.setattr(sys, "argv", ["predictive-maintenance-mcp"])
    for name in ("MCP_TRANSPORT", "MCP_HOST", "MCP_PORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(server, "_setup_environment", lambda: None)
    monkeypatch.setattr(
        server, "_preload_forecast_model", lambda: seen["events"].append("preload")
    )
    loaded = threading.Event()

    def in_background(host):
        seen["thread"].append((threading.current_thread().name, host))
        loaded.set()

    monkeypatch.setattr(server, "_load_in_background", in_background)
    monkeypatch.setattr(server.os, "_exit", lambda code: seen["exits"].append(code))
    seen["catalog"], seen["loaded"] = catalog, loaded
    return seen


def _with_loader(monkeypatch, server, ready=False):
    loader = server._ToolLoader()
    loader.ready = ready
    monkeypatch.setattr(server, "_tools", loader)
    return loader


@pytest.mark.parametrize("failed", [False, True])
def test_with_a_usable_catalog_main_serves_first_and_loads_in_a_thread(
    monkeypatch, main_here, failed
):
    from predictive_maintenance_mcp import server

    loader = _with_loader(monkeypatch, server)
    monkeypatch.setattr(main_here["catalog"], "refusal", lambda: None)

    def run(**options):
        assert main_here["loaded"].wait(10)
        main_here["runs"].append(options)
        if failed:
            loader.error = ImportError("DLL load failed while importing _stats")

    monkeypatch.setattr(server._server, "run", run)
    server.main()

    assert main_here["catalog"].active
    assert main_here["thread"] == [(server.LOADING_THREAD, server.DEFAULT_HOST)]
    assert main_here["runs"] == [{"transport": "stdio"}]
    # The client left while the tools were still loading: the process ends.
    assert main_here["exits"] == [1 if failed else 0]
    assert main_here["events"] == []


def test_without_a_usable_catalog_main_loads_everything_first(
    monkeypatch, main_here, records
):
    from predictive_maintenance_mcp import server

    loads: list = []

    class Loader:
        ready, error = False, None

        def load(self, transport=None, verify=None):
            loads.append((transport, verify))
            self.ready = True

    monkeypatch.setattr(server, "_tools", Loader())
    reason = "the prepared catalog was generated for other versions of pydantic"
    monkeypatch.setattr(main_here["catalog"], "refusal", lambda: reason)
    monkeypatch.setattr(
        server._server, "run", lambda **options: main_here["runs"].append(options)
    )
    server.main()

    assert loads == [(None, None)]
    assert not main_here["catalog"].active
    assert main_here["thread"] == []
    assert main_here["events"] == [
        ("transport", ("stdio", server.DEFAULT_HOST)),
        "preload",
    ]
    assert main_here["runs"] == [{"transport": "stdio"}]
    assert main_here["exits"] == []
    assert f"Loading the tools before answering: {reason}." in records


def test_with_a_missing_library_main_stops_before_it_answers(monkeypatch, main_here):
    from predictive_maintenance_mcp import server

    _with_loader(monkeypatch, server)
    monkeypatch.setattr(main_here["catalog"], "refusal", lambda: None)
    monkeypatch.setattr(server, "_installed", lambda name: name != "scipy")
    monkeypatch.setattr(
        server._server, "run", lambda **options: pytest.fail("the server answered")
    )
    with pytest.raises(SystemExit) as stopped:
        server.main()

    assert str(stopped.value) == (
        "The server cannot start: scipy not installed. "
        "Reinstall the package with its dependencies."
    )
    assert not main_here["catalog"].active
    assert main_here["thread"] == []
