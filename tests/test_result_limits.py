"""Two limits that travel with the results they apply to.

* A severity assessed from a signal says that components near either edge of
  the evaluation band read too low, so the zone can be better than it should
  be. A direct RMS velocity reading passes no band filter and does not say it.
  Without a speed it also says that a slow machine can read far too low.
* A change assessment of the asset history says that it was tested only on
  synthetic, steady-speed sequences and not validated on real machines.

The first class measures what the severity sentence claims, so the sentence
cannot outlive a change of the band filter. The others go through every route
that returns such a result, and check that neither sentence is ever stored.
"""

from __future__ import annotations

import asyncio
import html
import json
from pathlib import Path
from typing import Any, Optional
from unittest.mock import AsyncMock

import numpy as np
import pytest

from predictive_maintenance_mcp.asset_ledger.assessment import CHANGE_VALIDATION_NOTE
from predictive_maintenance_mcp.asset_ledger.snapshot import compute_health_snapshot
from predictive_maintenance_mcp.diagnostics.iso20816 import (
    BAND_EDGE_NOTE,
    NO_SPEED_NOTE,
    THRESHOLD_PROVENANCE,
    assess_severity_raw,
)
from predictive_maintenance_mcp.diagnostics.shaft_fault_evidence import (
    assess_shaft_fault_evidence,
)
from predictive_maintenance_mcp.mcp_tools import diagnostics_tools, report_tools
from test_asset_ledger_assessment import RAMP, STABLE, series_events
from test_diagnosis_asset_history import (  # noqa: F401  (serve is a fixture)
    SIGNAL_ID,
    diagnose,
    identity,
    ledger_verdict,
    record,
    report,
    samples,
    serve,
)

BAND_EDGE = (
    "Components near either edge of the evaluation band read too low (about half "
    "at the edge itself), so the zone can be better than it should be."
)
NO_SPEED = (
    "No shaft speed was used, so the default band from 10 Hz applies. On a machine "
    "below 600 rpm the value can then be far too low and the zone far too good: give "
    "the speed (rpm) and assess again."
)
CHANGE_VALIDATION = (
    "The change assessment was tested only on synthetic, steady-speed sequences "
    "and has not been validated on real machines."
)
CUSTOM = {"warning": 1.0, "alarm": 2.0, "danger": 3.0}


def severity(**arguments: Any) -> dict[str, Any]:
    result = asyncio.run(diagnostics_tools.assess_severity(AsyncMock(), **arguments))
    return result.model_dump(mode="json")


def test_the_sentences():
    assert BAND_EDGE_NOTE == BAND_EDGE
    assert NO_SPEED_NOTE == NO_SPEED
    assert CHANGE_VALIDATION_NOTE == CHANGE_VALIDATION


class TestTheSeveritySentenceIsTrue:
    """A steady tone of 6 mm/s RMS, which is zone D for group 2 on rigid
    supports: what the assessment reads, per frequency and band."""

    FS = 10240.0
    TRUE_RMS = 6.0

    def read(self, frequency: float, rpm: Optional[float]) -> dict[str, Any]:
        t = np.arange(int(60 * self.FS)) / self.FS
        tone = self.TRUE_RMS * np.sqrt(2) * np.sin(2 * np.pi * frequency * t)
        return assess_severity_raw(
            tone, self.FS, 2, "rigid", signal_unit="mm/s", operating_speed_rpm=rpm
        )

    @pytest.mark.parametrize(
        ("rpm", "edge"),
        [(None, 10.0), (1500.0, 10.0), (None, 1000.0), (500.0, 2.0), (500.0, 1000.0)],
    )
    def test_about_half_at_the_edge_and_a_better_zone(self, rpm, edge):
        result = self.read(edge, rpm)

        ratio = result["rms_velocity_mm_s"] / self.TRUE_RMS
        assert ratio == pytest.approx(0.5, abs=0.02)
        assert result["zone"] == "C"

    @pytest.mark.parametrize(
        ("rpm", "near"), [(None, 12.5), (None, 900.0), (500.0, 2.5), (500.0, 900.0)]
    )
    def test_too_low_near_the_edge(self, rpm, near):
        ratio = self.read(near, rpm)["rms_velocity_mm_s"] / self.TRUE_RMS
        assert 0.5 < ratio < 0.9

    @pytest.mark.parametrize("rpm", [None, 500.0])
    def test_right_inside_the_band(self, rpm):
        result = self.read(100.0, rpm)

        assert result["rms_velocity_mm_s"] == pytest.approx(self.TRUE_RMS, rel=1e-3)
        assert result["zone"] == "D"

    def test_a_slow_machine_reads_far_too_low_without_its_speed(self):
        given, missing = self.read(5.0, 300.0), self.read(5.0, None)

        assert (given["zone"], missing["zone"]) == ("D", "A")
        assert missing["rms_velocity_mm_s"] < 0.1 * given["rms_velocity_mm_s"]

    @pytest.mark.parametrize(
        ("rpm", "band"),
        [
            (None, "10-1000 Hz (default band, no shaft speed used)"),
            (300.0, "2-1000 Hz (speed < 600 RPM)"),
            (600.0, "10-1000 Hz (speed >= 600 RPM)"),
        ],
    )
    def test_the_band_names_a_speed_only_when_one_was_used(self, rpm, band):
        assert self.read(100.0, rpm)["frequency_range"] == band


class TestEveryZoneFromASignalSaysIt:
    @pytest.mark.parametrize("rpm", [None, 1800.0, 500.0])
    def test_severity(self, serve, rpm):  # noqa: F811
        serve(None)

        note = severity(signal_id=SIGNAL_ID, rpm=rpm)["threshold_provenance"]
        limits = BAND_EDGE if rpm else f"{BAND_EDGE} {NO_SPEED}"
        assert note == f"{THRESHOLD_PROVENANCE} {limits}"

    @pytest.mark.parametrize("rpm", [None, 1800.0])
    def test_severity_with_custom_thresholds(self, serve, rpm):  # noqa: F811
        """The caller's limits replace the ISO table, not the band filter."""
        serve(None)

        result = severity(signal_id=SIGNAL_ID, thresholds=CUSTOM, rpm=rpm)
        note = result["threshold_provenance"]
        assert note.startswith("User-defined custom thresholds")
        assert note.endswith(f" {BAND_EDGE}" if rpm else f" {BAND_EDGE} {NO_SPEED}")

    def test_diagnosis(self, serve):  # noqa: F811
        serve(None)

        iso = diagnose().model_dump(mode="json")["iso_severity"]
        assert iso["threshold_provenance"].endswith(f" {BAND_EDGE}")

    def test_diagnostic_report(self, serve):  # noqa: F811
        serve(None)

        result, page = report()
        assert sum(BAND_EDGE in s for s in result["statements"]) == 1
        assert page.count(html.escape(BAND_EDGE)) == 1

    @pytest.mark.parametrize("rpm", [None, 1800.0])
    def test_iso_report(self, serve, rpm):  # noqa: F811
        serve(None)

        result = asyncio.run(report_tools.generate_iso_report(SIGNAL_ID, rpm=rpm))
        page = Path(result["file_path"]).read_text(encoding="utf-8")
        limits = BAND_EDGE if rpm else f"{BAND_EDGE} {NO_SPEED}"
        assert result["message"].endswith(f" {limits}")
        assert page.count(html.escape(BAND_EDGE)) == 1
        assert page.count(html.escape(NO_SPEED)) == (0 if rpm else 1)

    def test_shaft_evidence(self):
        channel = {
            "signal": samples(),
            "fs": 10000.0,
            "signal_id": SIGNAL_ID,
            "signal_unit": "g",
            "direction": "horizontal",
        }
        result = assess_shaft_fault_evidence(
            [channel], 1800, machine_group=2, support_type="rigid"
        )

        assert result["level_context"]["zone"] is not None
        assert sum(BAND_EDGE in s for s in result["limitations"]) == 1


class TestADirectReadingDoesNotSayIt:
    @pytest.mark.parametrize("thresholds", [None, CUSTOM])
    def test_severity(self, thresholds):
        result = severity(rms_velocity_mm_s=3.0, thresholds=thresholds)
        assert BAND_EDGE not in json.dumps(result)
        assert NO_SPEED not in json.dumps(result)


class TestEveryChangeAssessmentSaysIt:
    @pytest.mark.parametrize("values", [STABLE, STABLE + RAMP])
    def test_the_ledger_verdict(self, values):
        record(series_events(values))

        verdict = ledger_verdict()
        assert verdict["status"] == "assessed"
        assert verdict["message"].endswith(f" {CHANGE_VALIDATION}")

    def test_diagnosis(self, serve):  # noqa: F811
        record(series_events(STABLE))
        serve(identity(12))

        block = diagnose().model_dump(mode="json")["asset_history"]
        assert block["status"] == "assessed"
        assert json.dumps(block).count(CHANGE_VALIDATION) == 1
        assert block["limitation"].endswith(f" {CHANGE_VALIDATION}")

    def test_diagnostic_report(self, serve):  # noqa: F811
        record(series_events(STABLE))
        serve(identity(12))

        _, page = report()
        assert page.count(html.escape(CHANGE_VALIDATION)) == 1


def test_no_snapshot_stores_either_sentence():
    """A stored snapshot keeps values only, so neither sentence can change an
    identity, a digest or a lineage of the asset history."""
    snapshot = compute_health_snapshot(
        samples(),
        10000.0,
        declaration={"signal_unit": "g", "rpm": 1800.0},
        point={"machine_group": 2, "support_type": "rigid"},
    )

    stored = json.dumps(snapshot, default=str)
    assert snapshot["iso"]["zone"] in "ABCD"
    assert "evaluation band" not in stored
    assert "validated on real machines" not in stored
