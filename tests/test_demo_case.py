"""The pump example, rebuilt end to end against the real server.

``examples/demo_case/build_demo.py`` generates four synthetic measurements of one point, starts the server over
stdio and saves every tool call. These tests rebuild it once and check that

* every planned call ran and none returned an error;
* the server's results are the known ones: four severities, the change against the declared reference, the anomaly
  count and the two spectrum lines;
* the README of the example states these results, so its table cannot drift from the server.

No recording is read: the signals are generated in a fresh folder.
"""

import json
import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "examples" / "demo_case" / "README.md"

PLANNED_STEPS = [
    "declare_point", "load_0", "load_1", "load_2", "load_3", "baseline", "change",
    "severity_0", "severity_1", "severity_2", "severity_3", "spectrum", "diagnosis",
    "anomaly_train", "anomaly_score", "spectrum_report", "severity_report", "report", "history",
]  # fmt: skip


@pytest.fixture(scope="module")
def record(demo_case_run) -> dict:
    return json.loads((demo_case_run / "demo-result.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def results(record) -> dict:
    return {call["step"]: call["result"] for call in record["calls"]}


def test_every_planned_call_ran_without_error(record):
    assert [call["step"] for call in record["calls"]] == PLANNED_STEPS
    assert [call["step"] for call in record["calls"] if call["is_error"]] == []
    assert record["synthetic"] is True


def test_severity_of_each_measurement(results):
    severities = [results[f"severity_{i}"] for i in range(4)]
    assert [s["zone"] for s in severities] == ["B", "B", "B", "C"]
    assert [s["rms_velocity_mm_s"] for s in severities] == pytest.approx(
        [1.5403, 1.621, 1.5829, 3.3792], abs=5e-4
    )
    assert severities[3]["boundaries"] == {"AB": 1.4, "BC": 2.8, "CD": 4.5}
    assert (severities[3]["machine_group"], severities[3]["support_type"]) == (
        2,
        "rigid",
    )


def test_change_against_the_declared_reference(results):
    change = results["change"]
    assert (change["reference"]["kind"], change["reference"]["count"]) == (
        "declared_baseline",
        3,
    )
    assert change["assessed"]["classification"] == "unconfirmed_single_acquisition"
    assert change["assessed"]["direction"] == "increase"
    assert change["derived"]["deltas"]["iso_velocity"]["delta_pct"] == pytest.approx(
        113.68, abs=0.05
    )


def test_anomaly_and_spectrum(results):
    score = results["anomaly_score"]
    assert score["anomaly_count"] == score["num_segments"] == 199
    assert results["spectrum_report"]["peak_frequencies"] == pytest.approx(
        [24.7, 49.3], abs=0.05
    )
    assert results["diagnosis"]["bearing_check"]["status"] == "not_requested"


def test_the_readme_states_the_results_of_the_run(results):
    readme = README.read_text(encoding="utf-8")
    rows = dict(re.findall(r"^\| ([^|]+\?) \| (.+) \|$", readme, flags=re.MULTILINE))
    severity, change, score = (
        results["severity_3"],
        results["change"],
        results["anomaly_score"],
    )
    stated = {
        "How severe is the vibration?": f"{severity['rms_velocity_mm_s']:.2f} mm/s RMS, zone {severity['zone']} ",
        "Has it changed?": f"{change['derived']['deltas']['iso_velocity']['delta_pct']:.0f} % above the reference",
        "Which frequency stands out?": f"{results['spectrum_report']['peak_frequencies'][0]:.1f} Hz",
        "Is it like the healthy recordings?": f"All {score['anomaly_count']} segments",
        "What should I check next?": change["suggested_verification"],
    }
    assert set(rows) == set(stated)
    for question, value in stated.items():
        assert value in rows[question], question


def test_the_readme_labels_the_data_as_synthetic():
    first_lines = README.read_text(encoding="utf-8").split("\n\n")[1]
    assert "Synthetic data, not a real machine." in first_lines
