"""The return visit of the engineer's guide works as written.

``docs/QUICKSTART_ENGINEER.md`` tells the reader to describe a measuring point, name the machine in the companion
file, declare three healthy measurements and ask what changed, and later to ask when a rising indicator could reach a
limit. This test does the same against the real server over stdio, with the companion file and the readings taken from
the page, and compares the answers with what the page says.

The signals and the readings are synthetic.
"""

import asyncio
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client

GUIDE = (
    Path(__file__).resolve().parents[1] / "docs" / "QUICKSTART_ENGINEER.md"
).read_text(encoding="utf-8")


def _section(title: str) -> str:
    return re.search(
        rf"^## {re.escape(title)}\n(.*?)(?=^## )", GUIDE, re.MULTILINE | re.DOTALL
    ).group(1)


def _readings() -> list[float]:
    listed = re.search(
        r"velocity readings in mm/s: ([\d., ]+)\. When", _section("Time to a Limit")
    ).group(1)
    return [float(value) for value in listed.split(", ")]


@pytest.fixture(scope="module")
def answers(tmp_path_factory, server_env) -> dict:
    """Run the guide's steps in one server session: {step: (is_error, result)}."""
    project = tmp_path_factory.mktemp("guide")
    signals = project / "data" / "signals"
    signals.mkdir(parents=True)
    companion = json.loads(
        re.search(
            r"```json\n(.*?)```", _section("Measure Again and See What Changed"), re.S
        ).group(1)
    )
    rate, point = companion["sampling_rate"], companion["measurement"]
    shaft = 2 * np.pi * point["rpm"] / 60 * np.arange(4 * rate) / rate
    rng = np.random.default_rng(1)
    for month, amplitude in enumerate([0.034, 0.036, 0.035, 0.075], start=1):
        samples = amplitude * np.sin(shaft) + rng.normal(0, 0.02, shaft.size)
        np.savetxt(signals / f"visit{month}.csv", samples, fmt="%.6e")
        point["acquired_at"] = f"2026-0{month}-01T09:00:00+02:00"
        (signals / f"visit{month}_metadata.json").write_text(
            json.dumps(companion), encoding="utf-8"
        )
    where = {key: point[key] for key in ("asset_id", "measurement_point_id")}

    async def visit() -> dict:
        got = {}
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "predictive_maintenance_mcp"],
            env={**server_env, "PDM_PROJECT_DIR": str(project)},
        )
        async with Client(stdio_client(server)) as client:

            async def call(step, tool, **arguments):
                answer = await client.call_tool(tool, arguments)
                content = answer.structured_content or {}
                got[step] = (
                    answer.is_error,
                    content.get("result", content) or answer.content,
                )
                return got[step][1]

            await call(
                "point", "declare_measurement_point", **where, nominal_rpm=1480, machine_group=2,
                support_type="rigid", expected_signal_unit="g", expected_direction="horizontal",
            )  # fmt: skip
            loaded = [
                await call(f"load{i}", "load_signal", filepath=f"visit{i}.csv")
                for i in range(1, 5)
            ]
            healthy = [signal["measurement"]["measurement_id"] for signal in loaded[:3]]
            declarer = re.search(
                r"Declared by ([\w ]+)\.",
                _section("Measure Again and See What Changed"),
            ).group(1)
            await call(
                "reference",
                "declare_healthy_baseline",
                **where,
                measurement_ids=healthy,
                declared_by=declarer,
            )
            await call("change", "assess_asset_change", **where)
            readings = _readings()
            weeks = [float(week) for week in range(len(readings))]
            await call("limit", "estimate_rul", failure_threshold=4.5, timestamps=weeks, feature_values=readings,
                       time_unit="weeks")  # fmt: skip
            await call(
                "one_recording",
                "estimate_rul",
                failure_threshold=4.5,
                timestamps=[0.0],
                feature_values=[1.5],
            )
        return got

    return asyncio.run(visit())


def test_the_companion_file_of_the_guide_feeds_the_history(answers):
    failed = {
        step: result
        for step, (is_error, result) in answers.items()
        if is_error and step != "one_recording"
    }
    assert failed == {}
    _, change = answers["change"]
    assert change["reference"]["kind"] == "declared_baseline"
    assert change["reference"]["count"] == 3
    assert change["assessed"]["direction"] == "increase"
    assert change["suggested_verification"]


def test_the_readings_follow_the_line_the_guide_names():
    readings = _readings()
    weeks = np.arange(len(readings))
    noise = np.random.default_rng(20261228).normal(0, 0.05, weeks.size)
    assert readings == pytest.approx(list(1.6 + 0.12 * weeks + noise), abs=0.0051)
    known = (4.5 - 1.6) / 0.12 - weeks[-1]
    assert f"reaches 4.5 after {known:.1f} weeks" in _section("Time to a Limit")


def test_the_time_estimate_is_the_one_the_guide_prints(answers):
    _, limit = answers["limit"]
    section = _section("Time to a Limit")
    assert limit["status"] == "estimated"
    assert f"The server estimates {limit['rul']:.1f} weeks" in section
    assert (
        "its reliability is low" in limit["message"] and "reliability is low" in section
    )
    assert (
        "not a predicted component failure" in limit["message"]
        and "not a predicted failure" in section
    )


def test_a_single_recording_gives_no_time_estimate(answers):
    is_error, refusal = answers["one_recording"]
    assert is_error
    assert "at least 3" in refusal[0].text
    assert "A single recording is refused" in _section("Time to a Limit")
