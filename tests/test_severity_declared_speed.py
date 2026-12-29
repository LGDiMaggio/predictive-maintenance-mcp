"""The severity uses the speed a recording declares, as the full diagnosis does.

The shaft speed selects the lower edge of the evaluation band: 2 Hz below 600 rpm, 10 Hz otherwise. A slow machine
rated without its declared speed loses its main vibration and reads far too low. ``assess_severity``,
``diagnose_vibration`` and ``generate_iso_report`` must therefore give the same severity for the same recording and
context, and say how the speed was obtained without ever calling a declared speed measured.

The signals are synthetic: a sine of 10 mm/s RMS at the shaft speed.
"""

import asyncio
import html
import json
from pathlib import Path
from typing import Any, Optional

import import_corpus as corpus
import numpy as np
import pytest

from predictive_maintenance_mcp.asset_ledger.store import (
    EVENT_MEASUREMENT_POINT_DECLARED,
    LedgerStore,
    make_event,
)
from predictive_maintenance_mcp.config import get_ledger_dir
from predictive_maintenance_mcp.mcp_tools import diagnostics_tools, report_tools
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository
from predictive_maintenance_mcp.signal_import import SignalImportService
from test_import_speed_reference import (  # noqa: F401  (write is a fixture)
    RPM as IMPORTED_RPM,
    bound_configuration,
    configuration,
    rows,
    run_as_tool_caller,
    write,
)

TRUE_MM_S = 10.0
RATE = 2560
ASSET, POINT = "fan-7", "bearing-1"
#: The machine class, passed where a tool does not read it from the point.
MACHINE = {"machine_group": 2, "support_type": "rigid"}
#: What the three tools must agree on.
COMPARED = (
    "rms_velocity_mm_s",
    "zone",
    "frequency_range",
    "operating_speed_rpm",
    "operating_speed_source",
)


@pytest.fixture(autouse=True)
def _reports_in_a_temporary_folder(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    reports.mkdir()
    monkeypatch.setattr(
        "predictive_maintenance_mcp.report_generator.REPORTS_DIR", reports
    )


@pytest.fixture
def recording(tmp_path, monkeypatch):
    """Store one recording; returns its signal id."""
    signals = tmp_path / "signals"
    signals.mkdir()
    monkeypatch.setattr(
        "predictive_maintenance_mcp.signal_acquisition.repository.DATA_DIR", signals
    )
    monkeypatch.setattr(
        "predictive_maintenance_mcp.signal_acquisition.loaders.DATA_DIR", signals
    )
    repo = get_repository()
    repo.clear_all()

    def store(
        turning_at: float, declared: Optional[float] = None, identity: bool = True
    ) -> str:
        t = np.arange(20 * RATE) / RATE
        samples = TRUE_MM_S * np.sqrt(2) * np.sin(2 * np.pi * turning_at / 60 * t)
        np.savetxt(signals / "visit.csv", samples, fmt="%.6e")
        companion: dict[str, Any] = {"sampling_rate": RATE, "signal_unit": "mm/s"}
        if identity:
            companion["measurement"] = {
                "asset_id": ASSET,
                "measurement_point_id": POINT,
                "acquired_at": "2026-12-07T08:00:00+00:00",
            }
            if declared is not None:
                companion["measurement"]["rpm"] = declared
        (signals / "visit_metadata.json").write_text(
            json.dumps(companion), encoding="utf-8"
        )
        repo.load_signal("visit.csv", overwrite=True)
        return "visit"

    yield store
    repo.clear_all()


def _declare_nominal_speed(nominal_rpm: float) -> None:
    payload = {
        "measurement_point_id": POINT,
        "declaration_version": 1,
        "bearing_id": None,
        "fault_orders": None,
        "machine_group": 2,
        "support_type": "rigid",
        "machine_power_kw": None,
        "expected_signal_unit": "mm/s",
        "expected_sensor_id": None,
        "expected_direction": None,
        "nominal_rpm": nominal_rpm,
        "declared_by": "test",
        "note": None,
        "changed": [],
    }
    LedgerStore(get_ledger_dir()).append(
        ASSET, make_event(EVENT_MEASUREMENT_POINT_DECLARED, ASSET, payload)
    )


def _severity(signal_id: str, **arguments) -> dict[str, Any]:
    result = asyncio.run(
        diagnostics_tools.assess_severity(None, signal_id=signal_id, **arguments)
    )
    return result.model_dump()


def _three_answers(signal_id: str, **speed) -> list[dict[str, Any]]:
    """The severity of one recording from the tool, the diagnosis and the ISO report."""
    diagnosis = asyncio.run(
        diagnostics_tools.diagnose_vibration(None, signal_id=signal_id, **speed)
    )
    report = asyncio.run(
        report_tools.generate_iso_report(signal_id, **MACHINE, **speed)
    )
    metadata = report["metadata"]
    answers = [
        _severity(signal_id, **MACHINE, **speed),
        diagnosis.iso_severity.model_dump(),
        {**metadata, "rms_velocity_mm_s": metadata["rms_velocity"]},
    ]
    return [{key: answer.get(key) for key in COMPARED} for answer in answers]


@pytest.mark.parametrize(
    "rpm, band",
    [(300, "2-1000 Hz"), (480, "2-1000 Hz"), (600, "10-1000 Hz"), (1480, "10-1000 Hz")],
)
def test_the_three_tools_agree_on_a_recording_that_declares_its_speed(
    recording, rpm, band
):
    severity, diagnosis, report = _three_answers(recording(rpm, declared=rpm))

    assert severity == diagnosis == report
    assert severity["frequency_range"].startswith(band)
    assert severity["operating_speed_rpm"] == rpm
    assert severity["operating_speed_source"] == "not_stated"
    if rpm != 600:  # the filter halves a line on its own edge, whatever the speed
        assert severity["rms_velocity_mm_s"] == pytest.approx(TRUE_MM_S, rel=0.01)
        assert severity["zone"] == "D"


def test_the_nominal_speed_of_the_point_is_used_and_called_nominal(recording):
    _declare_nominal_speed(300)

    severity, diagnosis, report = _three_answers(recording(300))

    assert severity == diagnosis == report
    assert severity["rms_velocity_mm_s"] == pytest.approx(TRUE_MM_S, rel=0.01)
    assert (severity["operating_speed_rpm"], severity["operating_speed_source"]) == (
        300,
        "nominal",
    )


def test_the_speed_of_the_recording_wins_over_the_nominal_speed(recording):
    _declare_nominal_speed(1480)

    severity, diagnosis, report = _three_answers(recording(300, declared=300))

    assert severity == diagnosis == report
    assert severity["operating_speed_rpm"] == 300
    assert severity["operating_speed_source"] == "not_stated"


@pytest.mark.parametrize("declared, explicit", [(300, 1480), (1480, 300)])
def test_an_explicit_speed_wins_over_the_declared_one(recording, declared, explicit):
    severity, diagnosis, report = _three_answers(
        recording(300, declared=declared), rpm=explicit
    )

    assert severity == diagnosis == report
    assert severity["operating_speed_rpm"] == explicit
    assert severity["operating_speed_source"] == "not_stated"
    assert severity["frequency_range"].startswith(
        "2-1000 Hz" if explicit < 600 else "10-1000 Hz"
    )


@pytest.mark.parametrize("identity", [False, True])
def test_without_any_speed_the_default_band_is_named_and_no_speed_is_claimed(
    recording, identity
):
    signal_id = recording(1480, identity=identity)

    severity = _severity(signal_id)

    assert (
        severity["frequency_range"] == "10-1000 Hz (default band, no shaft speed used)"
    )
    assert severity["operating_speed_rpm"] is None
    assert severity["operating_speed_source"] is None
    with pytest.raises(ValueError, match="Cannot resolve the operating speed"):
        asyncio.run(diagnostics_tools.diagnose_vibration(None, signal_id=signal_id))


@pytest.mark.parametrize("rpm", [None, 300])
def test_a_direct_reading_only_repeats_the_speed_it_was_given(rpm):
    result = asyncio.run(
        diagnostics_tools.assess_severity(None, rms_velocity_mm_s=TRUE_MM_S, rpm=rpm)
    )
    assert result.frequency_range.startswith("not applicable")
    assert result.operating_speed_rpm == rpm
    assert result.operating_speed_source is None


@pytest.fixture
def imported(write):  # noqa: F811
    """Import one file through the real service; returns the signal id of its channel."""
    repo = get_repository()
    repo.clear_all()

    def run(config: dict[str, Any]) -> str:
        lines = ["time [s],acc [g]"] + rows(51200)
        path = write("imported.csv", corpus.lines_to_bytes(lines))
        outcome = run_as_tool_caller(SignalImportService(repo), path, config)
        return outcome.channels[0].signal_id

    yield run
    repo.clear_all()


@pytest.mark.parametrize("source", ["measured", "nominal", "estimated", None])
def test_a_speed_is_called_measured_only_when_the_import_says_so(imported, source):
    stated = None if source is None else {"source": source, "accuracy_pct": "0.5"}

    severity, diagnosis, report = _three_answers(imported(bound_configuration(stated)))

    assert severity == diagnosis == report
    assert severity["operating_speed_rpm"] == float(IMPORTED_RPM)
    assert severity["operating_speed_source"] == (source or "not_stated")


def test_an_import_without_a_measuring_point_gives_neither_tool_a_speed(imported):
    """A known limit: its speed is only in the import record, which no diagnosis reads."""
    signal_id = imported(configuration({"source": "measured", "accuracy_pct": "0.5"}))

    assert "no shaft speed used" in _severity(signal_id)["frequency_range"]
    with pytest.raises(ValueError, match="Cannot resolve the operating speed"):
        asyncio.run(diagnostics_tools.diagnose_vibration(None, signal_id=signal_id))


def test_a_declared_speed_that_cannot_be_used_is_refused_as_in_the_diagnosis(recording):
    signal_id = recording(300)
    _declare_nominal_speed(-5)

    with pytest.raises(ValueError, match="cannot be used") as severity:
        _severity(signal_id)
    with pytest.raises(ValueError) as diagnosis:
        asyncio.run(diagnostics_tools.diagnose_vibration(None, signal_id=signal_id))
    assert str(severity.value) == str(diagnosis.value)
    # An explicit speed does not need the declared one.
    assert _severity(signal_id, rpm=300)["zone"] == "D"


@pytest.mark.parametrize(
    "declared, shown",
    [
        (300, "300 rpm, source not stated"),
        (None, "No speed used"),
    ],
)
def test_the_iso_report_page_shows_the_band_and_the_speed(recording, declared, shown):
    signal_id = recording(300, declared=declared)
    report = asyncio.run(report_tools.generate_iso_report(signal_id))
    page = Path(report["file_path"]).read_text(encoding="utf-8")
    assert html.escape(report["metadata"]["frequency_range"]) in page
    assert shown in page
