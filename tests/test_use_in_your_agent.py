"""The developer entry runs as written.

``docs/USE_IN_YOUR_AGENT.md`` and the Python client of ``docs/OLLAMA_GUIDE.md`` are read as a user reads them: the
code blocks are taken from the page and executed against the real server over stdio, and the results the page quotes
are compared with what the server returns. ``examples/own_agent/follow_a_point.py`` runs on a copy of the pump example.

No AI model runs. The Ollama client talks to a local stand-in that answers with one tool call.
"""

import asyncio
import json
import re
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
import test_first_value_chain as chain
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client

REPO_ROOT = Path(__file__).resolve().parents[1]
PAGE = REPO_ROOT / "docs" / "USE_IN_YOUR_AGENT.md"
OLLAMA_GUIDE = REPO_ROOT / "docs" / "OLLAMA_GUIDE.md"
FOLLOW = REPO_ROOT / "examples" / "own_agent" / "follow_a_point.py"

#: Generous: the server's first start imports the scientific stack.
RUN_TIMEOUT_S = 900


def _blocks(page: Path, language: str) -> list[str]:
    return re.findall(
        rf"^```{language}\n(.*?)^```$",
        page.read_text(encoding="utf-8"),
        re.MULTILINE | re.DOTALL,
    )


def _run(script: Path, *arguments: str, cwd: Path, env: dict, code: int = 0) -> str:
    done = subprocess.run(
        [sys.executable, str(script), *arguments],
        capture_output=True, text=True, encoding="utf-8", timeout=RUN_TIMEOUT_S, cwd=cwd, env=env,
    )  # fmt: skip
    assert done.returncode == code, done.stderr[-3000:]
    return done.stdout


def _follow(project: Path, filepath: str, env: dict, code: int = 0) -> dict:
    output = _run(FOLLOW, str(project), filepath, cwd=project, env=env, code=code)
    # Any program can read it, whatever code page the computer uses.
    assert output.isascii()
    return json.loads(output)


def _record(project: Path, name: str, samples, rate: int, unit: str, **point) -> None:
    signals = project / "data" / "signals"
    signals.mkdir(parents=True, exist_ok=True)
    np.savetxt(signals / f"{name}.csv", samples, fmt="%.6e")
    companion = {"sampling_rate": rate, "signal_unit": unit, "measurement": point}
    (signals / f"{name}_metadata.json").write_text(
        json.dumps(companion), encoding="utf-8"
    )


@pytest.fixture(scope="module")
def pump_project(demo_case_run, tmp_path_factory) -> Path:
    project = tmp_path_factory.mktemp("own_agent") / "project"
    shutil.copytree(demo_case_run / "server-project", project)
    return project


@pytest.fixture(scope="module")
def followed(pump_project, server_env) -> dict:
    return _follow(pump_project, "demo/m3.csv", server_env)


def test_the_first_call_runs_as_printed(tmp_path, server_env):
    script = tmp_path / "first_call.py"
    script.write_text(_blocks(PAGE, "python")[0], encoding="utf-8")
    velocity, zone = _run(script, cwd=tmp_path, env=server_env).split()[:2]
    assert float(velocity) == pytest.approx(chain.KNOWN_RMS_VELOCITY_MM_S, abs=0.01)
    assert zone == "D"
    signals = tmp_path / "machine-data" / "data" / "signals"
    assert list(signals.rglob("*.csv")), "the signal was written outside machine-data"


def test_follow_a_point_reports_severity_and_change(followed):
    assert followed["severity"]["rms_velocity_mm_s"] == pytest.approx(3.3792, abs=5e-4)
    assert followed["severity"]["zone"] == "C"
    assert followed["change"]["classification"] == "unconfirmed_single_acquisition"
    assert "declared healthy baseline" in followed["change"]["statement"]
    assert followed["not_answered"] == []


def test_the_page_quotes_the_server(followed):
    severity, report = (json.loads(block) for block in _blocks(PAGE, "json"))
    assert severity == followed["severity"]
    assert report["severity"].pop("...") == "..."
    assert report["severity"].items() <= followed["severity"].items()
    assert report["change"].pop("...") == "..."
    assert report["change"].items() <= followed["change"].items()
    for key in ("recording", "sources", "not_answered"):
        assert report[key] == followed[key]


def test_follow_a_point_never_passes_on_another_recordings_result(
    pump_project, followed, server_env
):
    """The point's history stays on the last comparable recording when a new one ran at another speed."""
    rate = 12800
    shaft = 2 * np.pi * 1200 / 60 * np.arange(10 * rate) / rate
    _record(
        pump_project, "other_speed", 0.03 * np.sin(shaft), rate, "g",
        asset_id="demo-pump-01", measurement_point_id="motor-de-h", rpm=1200, direction="horizontal",
        acquired_at="2026-12-07T08:00:00+00:00",
    )  # fmt: skip

    report = _follow(pump_project, "other_speed.csv", server_env)

    assert report["severity"]["rms_velocity_mm_s"] < 2
    assert report["change"] is None
    (reason,) = report["not_answered"]
    assert "not among the acquisitions" in reason


def test_follow_a_point_uses_the_speed_and_the_class_of_the_machine(
    tmp_path, server_env
):
    """At 300 rpm the vibration is below 10 Hz: with the band for faster machines it would read almost zero."""
    where = {"asset_id": "slow-fan", "measurement_point_id": "bearing-1"}
    rate = 2560
    shaft = 2 * np.pi * 5 * np.arange(20 * rate) / rate
    _record(
        tmp_path, "slow", 10 * np.sqrt(2) * np.sin(shaft), rate, "mm/s", **where, rpm=300,
        acquired_at="2026-12-07T08:00:00+00:00",
    )  # fmt: skip
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "predictive_maintenance_mcp"],
        env={**server_env, "PDM_PROJECT_DIR": str(tmp_path)},
    )

    async def declare():
        async with Client(stdio_client(server)) as client:
            return await client.call_tool(
                "declare_measurement_point",
                {**where, "machine_group": 1, "support_type": "flexible"},
            )

    assert not asyncio.run(declare()).is_error

    report = _follow(tmp_path, "slow.csv", server_env)

    assert report["severity"]["rms_velocity_mm_s"] == pytest.approx(10, rel=0.05)
    assert report["severity"]["machine_group"] == 1
    assert report["severity"]["support_type"] == "flexible"
    assert report["severity"]["zone"] == "C"
    assert "nsufficient history" in report["not_answered"][0]


def test_follow_a_point_fails_when_nothing_was_rated(tmp_path, server_env):
    report = _follow(tmp_path, "missing.csv", server_env, code=1)
    assert report["severity"] is None
    assert "missing.csv" in report["not_answered"][0]


def test_the_page_quotes_the_refusal_of_a_missing_unit(tmp_path):
    from predictive_maintenance_mcp.server import mcp

    recording = tmp_path / "no_unit.csv"
    np.savetxt(recording, np.sin(np.arange(12800) / 80.0))

    async def severity():
        async with Client(mcp) as client:
            loaded = await client.call_tool(
                "load_signal", {"filepath": str(recording), "sampling_rate": 12800}
            )
            assert not loaded.is_error, loaded.content
            return await client.call_tool("assess_severity", {"signal_id": "no_unit"})

    answer = asyncio.run(severity())
    quoted = re.search(
        r"^> (Re-load with .+)$", PAGE.read_text(encoding="utf-8"), re.MULTILINE
    ).group(1)
    assert answer.is_error
    assert answer.content[0].text.endswith(quoted)


def test_the_starter_set_is_served_and_sized_as_stated():
    from predictive_maintenance_mcp.server import mcp

    page: dict = {}
    exec(_blocks(PAGE, "python")[1], page)
    starter = set(page["STARTER"])

    async def every_tool():
        async with Client(mcp) as client:
            page["STARTER"] = {tool.name for tool in (await client.list_tools()).tools}
            return await page["tools_for_model"](client)

    everything = asyncio.run(every_tool())

    def size(tools):
        return sum(
            len(t["name"]) + len(t["description"]) + len(json.dumps(t["input_schema"]))
            for t in tools
        )

    chosen = [tool for tool in everything if tool["name"] in starter]
    assert {tool["name"] for tool in chosen} == starter
    stated = [
        int(n.replace(",", ""))
        for n in re.findall(r"about ([\d,]+)", PAGE.read_text(encoding="utf-8"))
    ]
    assert stated == pytest.approx([size(everything), size(chosen)], rel=0.1)


def test_the_model_loop_runs_as_printed():
    """A result, a refusal and an unknown name all go back to the model as text."""
    from predictive_maintenance_mcp.server import mcp

    page: dict = {}
    exec("\n\n".join(_blocks(PAGE, "python")[1:3]), page)

    async def replies():
        async with Client(mcp) as client:
            run = page["run_tool"]
            return [
                await run(client, "assess_severity", {"rms_velocity_mm_s": 3.38}),
                await run(client, "assess_severity", {"signal_id": "missing"}),
                await run(client, "clear_signals", {}),
            ]

    result, refusal, unknown = asyncio.run(replies())
    assert json.loads(result)["zone"] == "C"
    assert "missing" in refusal and not refusal.startswith("{")
    assert unknown == "There is no tool named clear_signals."


def test_the_ollama_client_runs_as_printed(tmp_path, server_env):
    offered = []

    class StandInModel(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            offered.extend(tool["function"] for tool in request["tools"])
            call = {"function": {"name": "list_signals", "arguments": {}}}
            body = json.dumps(
                {"message": {"role": "assistant", "tool_calls": [call]}}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    (code,) = _blocks(OLLAMA_GUIDE, "python")
    address = "http://localhost:11434"
    assert address in code
    with HTTPServer(("127.0.0.1", 0), StandInModel) as model:
        threading.Thread(target=model.serve_forever, daemon=True).start()
        script = tmp_path / "client.py"
        script.write_text(
            code.replace(address, f"http://127.0.0.1:{model.server_port}"),
            encoding="utf-8",
        )
        project = tmp_path / "chosen-folder"
        project.mkdir()
        output = _run(
            script, cwd=tmp_path, env={**server_env, "PDM_PROJECT_DIR": str(project)}
        )
        model.shutdown()

    assert "list_signals" in {tool["name"] for tool in offered}
    assert all(
        tool["description"] and tool["parameters"]["type"] == "object"
        for tool in offered
    )
    assert "Tool: list_signals" in output
    assert '"files"' in output
    assert (project / "data" / "signals").is_dir(), "the server used another folder"
