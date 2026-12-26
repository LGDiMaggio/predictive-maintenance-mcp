"""diagnose_vibration and the diagnostic report read the asset history.

A signal that declares an asset and a measurement point gets, in its diagnosis
and in its report, the change assessment the asset history already makes of
that point (``assess_asset_change``), in compact form. These tests run the two
tool functions on a stored signal and a real ledger directory and check that

- the block is the summary of the ledger's own verdict for the point, with the
  default settings of ``assess_asset_change``;
- every case without an assessment (no identity, unknown point, too few
  acquisitions, mixed lineages, an unreadable ledger, an assessment that fails
  unexpectedly) is stated as missing and never fails the diagnosis;
- the diagnosis reads the ledger and writes nothing: the ledger directory is
  byte-identical after the call;
- nothing else in the diagnosis, and nothing else in the report's result,
  differs with and without a history;
- the report shows the same block with the same sentences.

The ledgers are built from numbers with the builders of
``test_asset_ledger_assessment`` and appended with the real store; one test
goes through ``load_signal`` end to end.
"""

from __future__ import annotations

import asyncio
import html
import json
import re
from pathlib import Path
from typing import Any, Optional
from unittest.mock import AsyncMock

import numpy as np
import pytest

from predictive_maintenance_mcp import report_generator
from predictive_maintenance_mcp.asset_ledger.assessment import (
    AssessmentParams,
    assess_change,
)
from predictive_maintenance_mcp.asset_ledger.store import LedgerError, LedgerStore
from predictive_maintenance_mcp.config import get_ledger_dir
from predictive_maintenance_mcp.decision_support import diagnosis_pipeline
from predictive_maintenance_mcp.integrated_report import (
    create_integrated_diagnostic_report,
)
from predictive_maintenance_mcp.mcp_tools import (
    acquisition_tools,
    asset_tools,
    diagnostics_tools,
    report_tools,
)
from predictive_maintenance_mcp.models import (
    DiagnosisAssetHistory,
    DiagnosisResult,
    StoredSignalInfo,
)
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository
from test_asset_ledger_assessment import (
    ASSET,
    LINEAGE_A,
    LINEAGE_B,
    POINT,
    RAMP,
    REDECLARED_AT,
    STABLE,
    acquired,
    baseline_event,
    current_events,
    measurement_event,
    mid,
    point_event,
    series_events,
    snapshot_event,
    state_block,
    supported_at,
)

FS = 10000.0
RPM = 1800.0
SIGNAL_ID = "history_probe"

NOT_ASSESSED = "No historical evidence was assessed."
SAYS_NOTHING = "This says nothing about the condition of the machine."
NO_POINT_STATEMENT = (
    "No historical evidence was assessed. The signal declares no asset_id and "
    "measurement_point_id, so it belongs to no measurement point of the asset "
    "history. This says nothing about the condition of the machine."
)
NO_POINT_REMEDY = (
    "To get a history, first declare the point with declare_measurement_point; then "
    "load each signal with load_signal from a file whose companion declares a "
    '"measurement" object (asset_id, measurement_point_id, acquired_at), which '
    "records the acquisition in the asset history; record at least 4 comparable "
    "acquisitions of the point (a reference of 3 plus one to assess)."
)
UNEXPECTED_STATEMENT = (
    "No historical evidence was assessed. The asset history could not be read: an "
    "unexpected error occurred while assessing it; the server log holds the "
    "details. This says nothing about the condition of the machine."
)
LIMITATION = (
    "This block reports the change assessment of the asset history; it does not "
    "change the bearing check, the evidence strength or the recommendations of this "
    "diagnosis, and a result of no change is not evidence that the machine is free "
    "of defects. The change assessment was tested only on synthetic, steady-speed "
    "sequences and has not been validated on real machines."
)
UNDECLARED_TEN = (
    "The reference is the first 10 comparable acquisition(s) of the point: nobody "
    "declared them healthy, so no_change means unchanged against those recordings, "
    "not a good condition."
)
#: The sentence of a history assessed on a lineage that is not the current one,
#: which every ``series_events`` fixture on LINEAGE_A is.
OTHER_LINEAGE = (
    "This assessment was made on a processing lineage of the stored snapshots "
    "other than the current one: the amplitude indicators are classified as "
    "recorded and the bearing evidence is not classified; assess_asset_change says "
    "what re-processing needs."
)
STALE_ELEVEN = (
    "Treat this classification as provisional: 11 of the 11 evaluated acquisitions "
    "were scored from snapshots computed under a previous declaration of the point "
    "or the measurement, so it does not reflect the current declaration yet; "
    "assess_asset_change says what re-processing needs."
)
CONDITION_WORDS = re.compile(r"\b(?:healthy|normal|good|no fault)\b", re.IGNORECASE)

#: The fields a diagnosis had before the asset history block.
EARLIER_FIELDS = [
    name for name in DiagnosisResult.model_fields if name != "asset_history"
]


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def samples(seed: int = 7, seconds: float = 2.0) -> np.ndarray:
    """Shaft tones and noise, in g."""
    n = int(seconds * FS)
    t = np.arange(n) / FS
    shaft = RPM / 60.0
    x = (
        0.1 * np.random.default_rng(seed).standard_normal(n)
        + 0.3 * np.sin(2 * np.pi * shaft * t)
        + 0.1 * np.sin(2 * np.pi * 2 * shaft * t)
    )
    x.setflags(write=False)
    return x


def identity(index: Optional[int], *, point: str = POINT) -> dict[str, Any]:
    """The measurement identity of a stored signal; no measurement id when
    *index* is None."""
    block: dict[str, Any] = {
        "asset_id": ASSET,
        "measurement_point_id": point,
        "acquired_at": acquired(index or 1),
    }
    if index is not None:
        block["measurement_id"] = mid(index)
    return block


@pytest.fixture
def serve(monkeypatch, tmp_path):
    """Make one stored signal resolvable by both tools, with the measurement
    identity given; reports and models go to empty folders under tmp_path."""
    reports, models = tmp_path / "reports", tmp_path / "models"
    reports.mkdir()
    models.mkdir()
    for module in (diagnosis_pipeline, diagnostics_tools, report_tools):
        monkeypatch.setattr(module, "MODELS_DIR", models)
    monkeypatch.setattr(report_tools, "REPORTS_DIR", reports)
    monkeypatch.setattr(report_generator, "REPORTS_DIR", reports)
    x = samples()

    def install(measurement: Optional[dict[str, Any]]) -> None:
        info = StoredSignalInfo(
            signal_id=SIGNAL_ID,
            filepath=f"{SIGNAL_ID}.csv",
            load_timestamp="2026-06-01T00:00:00+00:00",
            shape=[int(x.size)],
            num_samples=int(x.size),
            sampling_rate=FS,
            duration_s=x.size / FS,
            size_bytes=int(x.nbytes),
            signal_unit="g",
            measurement=measurement,
        )

        def resolve(signal_id: str, **_: Any):
            assert signal_id == SIGNAL_ID
            return x, info

        monkeypatch.setattr(diagnostics_tools, "resolve_signal", resolve)
        monkeypatch.setattr(report_tools, "resolve_signal", resolve)

    return install


def record(events: list[dict[str, Any]]) -> None:
    """Append the events to the test's ledger with the real store."""
    store = LedgerStore(get_ledger_dir())
    for event in events:
        store.append(ASSET, event)


def ledger_verdict(point: str = POINT) -> dict[str, Any]:
    """What assess_asset_change computes for the point: the real assessment on
    the recorded ledger, with its default settings."""
    store = LedgerStore(get_ledger_dir())
    return assess_change(
        store.read_view(ASSET),
        ASSET,
        point,
        params=AssessmentParams(),
        known_assets=store.list_assets(),
    )


def diagnose(**arguments: Any) -> DiagnosisResult:
    arguments = {
        "rpm": RPM,
        "bearing_id": "6205",
        "machine_group": 2,
        "support_type": "rigid",
        **arguments,
    }
    return asyncio.run(
        diagnostics_tools.diagnose_vibration(AsyncMock(), SIGNAL_ID, **arguments)
    )


def history(**arguments: Any) -> dict[str, Any]:
    block = diagnose(**arguments).asset_history
    assert isinstance(block, DiagnosisAssetHistory)
    return block.model_dump(mode="json")


def report(**arguments: Any) -> tuple[dict[str, Any], str]:
    """The report's result and its rendered page, without the metadata block."""
    result = asyncio.run(
        report_tools.generate_diagnostic_report(
            signal_id=SIGNAL_ID,
            rpm=RPM,
            bearing_id="6205",
            formats=["html"],
            **arguments,
        )
    )
    page = Path(result["files"][0]["file_path"]).read_text(encoding="utf-8")
    page = re.sub(
        r'<script type="application/json" id="report-metadata">.*?</script>',
        "",
        page,
        count=1,
        flags=re.DOTALL,
    )
    return result, page


def directory_bytes(root: Path) -> dict[str, bytes]:
    """Every file under *root* with its bytes ({} for a missing directory)."""
    if not root.exists():
        return {}
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def count_asset_listings(monkeypatch) -> list[list[str]]:
    """Record what every later ``LedgerStore.list_assets`` call returns."""
    calls: list[list[str]] = []
    original = LedgerStore.list_assets

    def listed(self: LedgerStore) -> list[str]:
        calls.append(original(self))
        return calls[-1]

    monkeypatch.setattr(LedgerStore, "list_assets", listed)
    return calls


def split_lineages() -> list[dict[str, Any]]:
    events = [point_event()]
    for index, value in enumerate(STABLE + [1.0], start=1):
        events.append(measurement_event(index))
        lineage = LINEAGE_A if index <= 6 else LINEAGE_B
        events.append(snapshot_event(index, rms=value, processing=lineage))
    return events


def in_reference_and(loud: set[int]):
    def bearing_of(index: int) -> dict[str, Any]:
        if index <= 10:
            return state_block(BPFO=("supported", 0.5))
        if index in loud:
            return state_block(BPFO=("supported", 5.0))
        return state_block()

    return bearing_of


def with_line_amplitudes(index: int) -> dict[str, Any]:
    """A quiet bearing block whose labels also hold the line amplitude."""
    block = state_block()
    for entry in block["labels"].values():
        entry["envelope_line_amplitude"] = 0.01
        entry["envelope_line_reading"] = "interpolated"
    return block


# ---------------------------------------------------------------------------
# No assessment
# ---------------------------------------------------------------------------


class TestNoAssessment:
    def test_a_signal_without_identity(self, serve, ledger_dir):
        serve(None)
        block = history()

        assert block["status"] == "no_measurement_point"
        assert (block["asset_id"], block["measurement_point_id"]) == (None, None)
        assert block["statement"] == NO_POINT_STATEMENT
        assert block["remedy"] == NO_POINT_REMEDY
        assert block["limitation"] == LIMITATION
        assert block["assessment_parameters"] is None
        assert not ledger_dir.exists()

    def test_an_asset_the_history_does_not_hold(self, serve, ledger_dir):
        serve(identity(1))
        block = history()

        assert block["status"] == "not_found"
        assert (block["asset_id"], block["measurement_point_id"]) == (ASSET, POINT)
        assert block["statement"] == (
            "No historical evidence was assessed. Asset 'P-101' has no ledger; "
            "known assets: none. This says nothing about the condition of the "
            "machine."
        )
        assert block["remedy"] == (
            "Use one of the known assets, or load a measurement whose companion "
            'declares "asset_id": "P-101".'
        )
        assert not ledger_dir.exists()

    def test_a_point_the_history_does_not_hold(self, serve):
        record(series_events(STABLE))
        serve(identity(1, point="pump_nde_v"))
        block = history()

        assert block["status"] == "not_found"
        assert block["measurement_point_id"] == "pump_nde_v"
        assert block["statement"] == (
            "No historical evidence was assessed. Measurement point 'pump_nde_v' is "
            "not declared for asset 'P-101' and no measurement names it; known "
            "points: ['motor_de_h']. This says nothing about the condition of the "
            "machine."
        )
        assert block["remedy"] == ledger_verdict("pump_nde_v")["suggestion"]
        assert block["remedy"] == (
            "Use one of the known points, declare the point via "
            "declare_measurement_point, or load a measurement whose companion "
            'declares "measurement_point_id": "pump_nde_v".'
        )

    def test_fewer_acquisitions_than_the_history_needs(self, serve):
        record(series_events(STABLE[:2]))
        serve(identity(2))
        block = history()
        verdict = ledger_verdict()

        assert block["status"] == verdict["status"] == "insufficient_history"
        assert (block["available"], block["required"]) == (2, 4)
        assert block["remedy"] == verdict["remedy"]
        assert block["statement"] == (
            "No historical evidence was assessed. Insufficient history: 2 usable "
            "acquisition slot(s) of 2; at least 4 are needed (reference of 3 plus "
            "one to assess) and the reference window asks for 10. This says nothing "
            "about the condition of the machine."
        )
        assert block["assessment_parameters"] == {
            "reference_measurements": 10,
            "last_k": 5,
        }

    def test_mixed_lineages(self, serve):
        record(split_lineages())
        serve(identity(11))
        block = history()
        verdict = ledger_verdict()

        assert block["status"] == verdict["status"] == "processing_not_homogeneous"
        assert block["remedy"] == verdict["remedy"]
        assert "reprocess=True" in block["remedy"]
        assert block["statement"] == (
            f"{NOT_ASSESSED} {verdict['message']} {SAYS_NOTHING}"
        )

    def test_an_unreadable_ledger_still_gives_the_diagnosis(
        self, serve, monkeypatch, caplog
    ):
        record(series_events(STABLE + [1.0]))
        serve(identity(11))
        reference = diagnose()

        def refuse(self, asset_id):
            raise LedgerError(
                "Cannot read ledger P-101.jsonl: Permission denied. Check that the "
                "ledger directory (PMM_LEDGER_DIR) is readable and that P-101.jsonl "
                "is a regular file."
            )

        monkeypatch.setattr(LedgerStore, "read_view", refuse)
        result = diagnose()
        block = result.asset_history.model_dump(mode="json")

        assert reference.asset_history.status == "assessed"
        assert block["status"] == "unavailable"
        assert (block["asset_id"], block["measurement_point_id"]) == (ASSET, POINT)
        assert block["statement"] == (
            "No historical evidence was assessed. The asset history could not be "
            "read: Cannot read ledger P-101.jsonl: Permission denied. Check that "
            "the ledger directory (PMM_LEDGER_DIR) is readable and that "
            "P-101.jsonl is a regular file. This says nothing about the condition "
            "of the machine."
        )
        assert block["remedy"] is None and block["assessment_parameters"] is None
        assert block["envelope_quantity"] is None
        assert result.overall_diagnosis == reference.overall_diagnosis
        assert result.recommendations == reference.recommendations
        assert result.bearing_check.status == "assessed"

    @pytest.mark.parametrize("failing", ["the assessment", "the summary", "the model"])
    def test_an_unexpected_failure_still_gives_the_diagnosis(
        self, serve, monkeypatch, caplog, failing
    ):
        """The assessment raises an error nobody foresaw, the summary does, or
        the summary returns a word the model does not list: the block says the
        history is unavailable in one fixed sentence, the failure's own text
        goes to the log only, and the rest of the diagnosis is complete."""
        record(series_events(STABLE + [1.0]))
        serve(identity(11))
        reference = diagnose()
        assert reference.asset_history.status == "assessed"
        secret = "internal detail 7f3a"

        def raise_key_error(*args, **kwargs):
            raise KeyError(secret)

        def unlisted_word(*args, **kwargs):
            block = reference.asset_history.model_dump(mode="json")
            block["classification"] = secret
            return block

        if failing == "the assessment":
            monkeypatch.setattr(diagnostics_tools, "assess_change", raise_key_error)
        elif failing == "the summary":
            monkeypatch.setattr(
                diagnostics_tools, "summarize_assessment", raise_key_error
            )
        else:
            monkeypatch.setattr(
                diagnostics_tools, "summarize_assessment", unlisted_word
            )
        with caplog.at_level("ERROR", logger=diagnostics_tools.logger.name):
            result = diagnose()
        block = result.asset_history.model_dump(mode="json")

        assert block["status"] == "unavailable"
        assert (block["asset_id"], block["measurement_point_id"]) == (ASSET, POINT)
        assert block["statement"] == UNEXPECTED_STATEMENT
        assert secret not in json.dumps(block)
        assert block["remedy"] is None and block["classification"] is None
        assert block["lineage"] is None and block["provisional"] is None
        assert block["limitation"] == LIMITATION
        logged = [
            r
            for r in caplog.records
            if r.name == diagnostics_tools.logger.name and r.levelname == "ERROR"
        ]
        assert len(logged) == 1 and logged[0].exc_info is not None
        assert "failed unexpectedly" in logged[0].getMessage()
        assert secret in str(logged[0].exc_info[1])
        earlier, later = reference.model_dump(mode="json"), result.model_dump(
            mode="json"
        )
        for name in EARLIER_FIELDS:
            assert later[name] == earlier[name], name

    def test_an_id_the_store_refuses_is_unavailable(self, serve):
        serve({"asset_id": "../evil", "measurement_point_id": POINT})
        block = history()

        assert block["status"] == "unavailable"
        assert block["statement"].startswith(
            "No historical evidence was assessed. The asset history could not be read: "
        )
        assert block["statement"].endswith(" " + SAYS_NOTHING)

    @pytest.mark.parametrize(
        "events, measurement",
        [
            (None, None),
            (None, identity(1)),
            (series_events(STABLE), identity(1, point="pump_nde_v")),
            (series_events(STABLE[:2]), identity(2)),
            (split_lineages(), identity(11)),
        ],
        ids=[
            "no_measurement_point",
            "unknown asset",
            "unknown point",
            "insufficient_history",
            "processing_not_homogeneous",
        ],
    )
    def test_a_missing_history_is_never_stated_as_a_condition(
        self, serve, events, measurement
    ):
        if events is not None:
            record(events)
        serve(measurement)
        block = history()

        assert block["status"] != "assessed"
        assert block["statement"].startswith(NOT_ASSESSED + " ")
        assert block["statement"].endswith(" " + SAYS_NOTHING)
        assert CONDITION_WORDS.search(block["statement"]) is None
        assert block["classification"] is None and block["criterion"] is None
        assert block["indicators"] == [] and block["bearing_lines"] == []
        assert block["envelope_quantity"] is None
        assert block["this_record"] is None
        assert block["suggested_verification"] is None
        assert block["limitation"] == LIMITATION


# ---------------------------------------------------------------------------
# An assessed history
# ---------------------------------------------------------------------------


class TestAssessed:
    def test_no_change_on_an_automatic_window(self, serve):
        record(series_events(STABLE + [1.0]))
        serve(identity(11))
        block = history()
        verdict = ledger_verdict()

        assert block["status"] == verdict["status"] == "assessed"
        assert block["classification"] == verdict["assessed"]["classification"]
        assert block["classification"] == "no_change"
        assert block["criterion"] == verdict["assessed"]["criterion"]
        assert block["reference"]["kind"] == "automatic_window"
        assert block["reference"]["health_declared"] is False
        assert block["this_record"] == "latest"
        assert block["statement"] == (
            "The asset history classifies measurement point motor_de_h of asset "
            "P-101 as no_change over 1 acquisition(s) after a reference of 10. "
            f"{OTHER_LINEAGE} {UNDECLARED_TEN}"
        )
        assert block["provisional"] is True
        assert block["lineage"] == {
            "is_current": False,
            "stale_context": 0,
            "covered": 11,
            "algorithm_version": 1,
        }
        assert block["limitation"] == LIMITATION
        assert block["assessment_parameters"] == {
            "reference_measurements": 10,
            "last_k": 5,
        }

    def test_a_declared_baseline(self, serve):
        record(series_events(STABLE + [1.0]) + [baseline_event(range(1, 6))])
        serve(identity(11))
        block = history()

        assert block["reference"] == {
            "kind": "declared_baseline",
            "health_declared": True,
            "count": 5,
            "acquired_from": acquired(1),
            "acquired_to": acquired(5),
            "provisional": False,
            "statistics_quality": "relative_only",
        }
        assert block["statement"] == (
            "The asset history classifies measurement point motor_de_h of asset "
            "P-101 as no_change over 6 acquisition(s) after a reference of 5. "
            f"{OTHER_LINEAGE} The "
            "reference is a declared baseline, which the asset history records as: "
            "declared healthy baseline (declared by L. Rossi on "
            "2026-03-01T00:00:00+00:00)."
        )

    def test_a_redeclared_point_is_provisional(self, serve):
        """The point is re-declared with another machine group and nothing is
        re-processed: every evaluated acquisition was scored from a snapshot of
        the previous declaration, and the block says so as the ledger does."""
        record(
            series_events(STABLE + [1.0])
            + [point_event(2, machine_group=1, recorded_at=REDECLARED_AT)]
        )
        serve(identity(11))
        block = history(machine_group=1)
        verdict = ledger_verdict()

        assert verdict["lineage"]["stale_context"] == 11
        assert verdict["message"].startswith(
            "11 of the 11 evaluated acquisition slots were scored from snapshots "
            "computed under a previous declaration"
        )
        assert block["provisional"] is True
        assert block["lineage"] == {
            "is_current": False,
            "stale_context": 11,
            "covered": 11,
            "algorithm_version": 1,
        }
        assert block["statement"] == (
            "The asset history classifies measurement point motor_de_h of asset "
            "P-101 as no_change over 1 acquisition(s) after a reference of 10. "
            f"{STALE_ELEVEN} {OTHER_LINEAGE} {UNDECLARED_TEN}"
        )
        assert block["suggested_verification"] == verdict["suggested_verification"]

    def test_a_current_history_with_nothing_stale_is_not_provisional(self, serve):
        record(current_events(STABLE + [1.0]))
        serve(identity(11))
        block = history()

        assert block["provisional"] is False
        assert block["lineage"] == {
            "is_current": True,
            "stale_context": 0,
            "covered": 11,
            "algorithm_version": 2,
        }
        assert block["statement"] == (
            "The asset history classifies measurement point motor_de_h of asset "
            "P-101 as no_change over 1 acquisition(s) after a reference of 10. "
            + UNDECLARED_TEN
        )

    def test_a_persistent_change(self, serve):
        record(series_events(STABLE + RAMP))
        serve(identity(20))
        block = history()
        verdict = ledger_verdict()

        assert verdict["assessed"]["classification"] == "persistent_change"
        for key in ("classification", "direction", "sudden", "criterion"):
            assert block[key] == verdict["assessed"][key]
        assert block["indicators_driving"] == verdict["assessed"]["indicators_driving"]
        assert block["direction"] == "increase"
        assert block["suggested_verification"] == verdict["suggested_verification"]
        assert block["suggested_verification"] == (
            "Compare the spectrum of the latest measurement with a reference "
            "measurement (diagnose_vibration) to characterize the change."
        )
        (rms,) = [entry for entry in block["indicators"] if entry["name"] == "rms"]
        statistics = verdict["observed"]["reference_statistics"]["rms"]
        assert rms["reference_mean"] == statistics["mean"]
        assert (rms["band_low"], rms["band_high"]) == (
            statistics["band"]["low"],
            statistics["band"]["high"],
        )
        assert rms["latest"] == verdict["observed"]["latest"]["rms"]
        assert rms["latest"] == pytest.approx(RAMP[-1])
        assert rms["classification"] == "persistent_change"

    @pytest.mark.parametrize(
        "bearing_of, expected",
        [
            (
                supported_at(set(range(1, 21)), envelope=0.5),
                ("reference_relative", "no_change", 10, 5, "stable"),
            ),
            (
                supported_at({16, 18, 19, 20}),
                ("reference_relative", "persistent_change", 0, 4, "emerging"),
            ),
            (
                in_reference_and({18, 19, 20}),
                ("reference_relative", "persistent_change", 10, 3, "increasing"),
            ),
            (
                supported_at({20}),
                (
                    "reference_relative",
                    "unconfirmed_single_acquisition",
                    0,
                    1,
                    "unconfirmed",
                ),
            ),
            (None, ("reference_relative", "no_change", 0, 0, "absent")),
            (
                lambda i: None if i in (17, 18) else state_block(),
                ("reference_relative", "no_change", 0, 0, "not_assessed"),
            ),
        ],
        ids=[
            "stable",
            "emerging",
            "increasing",
            "unconfirmed",
            "absent",
            "not_assessed",
        ],
    )
    def test_the_bearing_lines_of_the_current_lineage(
        self, serve, bearing_of, expected
    ):
        record(current_events(STABLE * 2, bearing_of=bearing_of))
        serve(identity(20))
        block = history()
        evidence = ledger_verdict()["assessed"]["evidence"]["BPFO"]
        (row,) = [r for r in block["bearing_lines"] if r["label"] == "BPFO"]

        assert (
            row["basis"],
            row["classification"],
            row["reference_present"],
            row["present_in_last_k"],
            row["pattern"],
        ) == expected
        assert row["criterion"] == evidence["criterion"]
        assert (row["relative_present_in_last_k"], row["relative_k"]) == (
            evidence["relative_present_in_last_k"],
            evidence["relative_k"],
        )
        presence = ledger_verdict()["observed"]["evidence_presence"]["BPFO"]
        assert (row["tested_in_last_k"], row["reference_tested"]) == (
            presence["tested_in_last_k"],
            presence["reference_tested"],
        )
        assert row["tested_in_last_k"] == (3 if expected[-1] == "not_assessed" else 5)
        assert row["latest_relative_present"] == presence["relative_presence"][-1]

    @pytest.mark.parametrize(
        "bearing_of, used",
        [
            (None, "spectrum_bin"),
            (with_line_amplitudes, "line_amplitude"),
            (lambda index: None, None),
        ],
        ids=["spectrum bin", "line amplitude", "no bearing labels"],
    )
    def test_the_envelope_quantity_is_the_ledgers(self, serve, bearing_of, used):
        record(current_events(STABLE * 2, bearing_of=bearing_of))
        serve(identity(20))
        block = history()

        assert block["status"] == "assessed"
        assert (
            block["envelope_quantity"]
            == ledger_verdict()["observed"]["envelope_quantity"]
        )
        assert block["envelope_quantity"]["used"] == used

    def test_evidence_of_an_earlier_lineage_is_not_classified(self, serve):
        record(series_events(STABLE + [1.0], bearing_of=lambda i: _detected()))
        serve(identity(11))
        block = history()
        (row,) = [r for r in block["bearing_lines"] if r["label"] == "BPFO"]

        assert (row["basis"], row["classification"]) == ("legacy", None)
        assert row["present_in_last_k"] == 1
        assert row["pattern"] == "not_classified"

    @pytest.mark.parametrize(
        "measurement, place, sentence",
        [
            (identity(20), "latest", None),
            (
                identity(17),
                "earlier",
                "The diagnosed record is an earlier acquisition of this history, "
                "which describes the point up to its latest assessed acquisition, "
                "acquired at 2026-05-18T09:00:00+01:00.",
            ),
            (
                {**identity(1), "measurement_id": "f" * 16},
                "not_among_assessed",
                "The diagnosed record is not among the acquisitions this assessment "
                "lists; the history describes the point up to its latest assessed "
                "acquisition, acquired at 2026-05-18T09:00:00+01:00.",
            ),
            (
                identity(None),
                "not_identified",
                "The diagnosed record carries no measurement id, so it is not "
                "placed in the history, which describes the point up to its latest "
                "assessed acquisition, acquired at 2026-05-18T09:00:00+01:00.",
            ),
        ],
        ids=["latest", "earlier", "not recorded", "no measurement id"],
    )
    def test_the_place_of_the_diagnosed_record(
        self, serve, measurement, place, sentence
    ):
        record(series_events(STABLE * 2))
        serve(measurement)
        block = history()
        opening = (
            "The asset history classifies measurement point motor_de_h of asset "
            "P-101 as no_change over 10 acquisition(s) after a reference of 10. "
            f"{OTHER_LINEAGE} {UNDECLARED_TEN}"
        )

        assert block["this_record"] == place
        assert block["statement"] == (
            opening if sentence is None else f"{opening} {sentence}"
        )

    def test_the_block_is_the_summary_of_what_assess_asset_change_returns(self, serve):
        record(current_events(STABLE * 2, bearing_of=supported_at({16, 18, 19, 20})))
        serve(identity(20))
        block = history()
        tool = asyncio.run(
            asset_tools.assess_asset_change(
                AsyncMock(), asset_id=ASSET, measurement_point_id=POINT
            )
        )

        assert tool.status == block["status"] == "assessed"
        assert block["classification"] == tool.assessed["classification"]
        assert block["criterion"] == tool.assessed["criterion"]
        assert block["indicators_driving"] == tool.assessed["indicators_driving"]
        assert block["suggested_verification"] == tool.suggested_verification
        assert block["reference"]["count"] == tool.reference["count"]
        assert block["comparability"]["comparable"] == tool.comparability["comparable"]


def _detected() -> dict[str, Any]:
    """A bearing block of algorithm version 1 with BPFO detected."""
    from test_asset_ledger_assessment import bearing_block

    return bearing_block(detected=True, magnitude=3.0, strength="moderate")


# ---------------------------------------------------------------------------
# The diagnosis reads and changes nothing
# ---------------------------------------------------------------------------


class TestReadOnly:
    @pytest.mark.parametrize(
        "events, measurement, status",
        [
            (
                current_events(STABLE * 2, bearing_of=supported_at({20})),
                identity(20),
                "assessed",
            ),
            (series_events(STABLE[:2]), identity(2), "insufficient_history"),
            (split_lineages(), identity(11), "processing_not_homogeneous"),
            (series_events(STABLE), identity(1, point="pump_nde_v"), "not_found"),
        ],
        ids=["assessed", "insufficient_history", "mixed lineages", "unknown point"],
    )
    def test_the_ledger_directory_is_byte_identical_after_the_call(
        self, serve, ledger_dir, events, measurement, status
    ):
        record(events)
        serve(measurement)
        before = directory_bytes(ledger_dir)
        names = sorted(p.name for p in ledger_dir.rglob("*"))

        result = diagnose()

        assert result.asset_history.status == status
        assert before and directory_bytes(ledger_dir) == before
        assert sorted(p.name for p in ledger_dir.rglob("*")) == names

    def test_no_ledger_directory_is_created(self, serve, ledger_dir):
        serve(identity(1))
        diagnose()
        assert not ledger_dir.exists()

    def test_the_store_is_only_read(self, serve, monkeypatch):
        """Every writing method of the store refuses: the diagnosis still runs."""
        record(series_events(STABLE + [1.0]))
        serve(identity(11))

        def refuse(*args, **kwargs):
            raise AssertionError("the diagnosis wrote to the ledger")

        for name in ("append", "append_versioned", "append_index_entry"):
            monkeypatch.setattr(LedgerStore, name, refuse)

        assert diagnose().asset_history.status == "assessed"

    def test_an_assessable_history_does_not_list_the_assets(self, serve, monkeypatch):
        """Listing the assets opens every ledger file of the directory."""
        record(series_events(STABLE + [1.0]))
        serve(identity(11))
        calls = count_asset_listings(monkeypatch)

        assert diagnose().asset_history.status == "assessed"
        assert calls == []

    def test_an_asset_without_a_ledger_lists_the_assets(self, serve, monkeypatch):
        record(series_events(STABLE))
        serve({**identity(1), "asset_id": "P-999"})
        calls = count_asset_listings(monkeypatch)
        block = diagnose().asset_history

        assert block.status == "not_found"
        assert "known assets: ['P-101']." in block.statement
        assert calls == [["P-101"]]


class TestNothingElseChanges:
    def test_every_earlier_field_is_equal_with_and_without_identity(self, serve):
        """The same signal and arguments: without identity, with an identity
        the history does not hold, and with a history of twenty acquisitions
        that shows a persistent change."""
        serve(None)
        without = diagnose().model_dump(mode="json")
        serve(identity(20))
        unknown = diagnose().model_dump(mode="json")
        record(series_events(STABLE + RAMP, with_point=False))
        with_history = diagnose().model_dump(mode="json")

        assert without["asset_history"]["status"] == "no_measurement_point"
        assert unknown["asset_history"]["status"] == "not_found"
        assert with_history["asset_history"]["status"] == "assessed"
        assert with_history["asset_history"]["classification"] == "persistent_change"
        assert set(EARLIER_FIELDS) == set(without) - {"asset_history"}
        assert len(EARLIER_FIELDS) == 16
        for name in EARLIER_FIELDS:
            assert unknown[name] == without[name], name
            assert with_history[name] == without[name], name
        assert without["bearing_faults"]["speed_check"] is not None
        assert without["recommendations"]

    def test_a_declared_point_gives_the_same_diagnosis_with_and_without_history(
        self, serve
    ):
        """With the point declared, the arguments come from the point in both
        runs; the second ledger adds twenty acquisitions and nothing else."""
        record([point_event()])
        serve(identity(20))
        alone = diagnose(
            rpm=None, bearing_id=None, machine_group=None, support_type=None
        )
        record(series_events(STABLE + RAMP)[1:])
        with_history = diagnose(
            rpm=None, bearing_id=None, machine_group=None, support_type=None
        )

        assert alone.asset_history.status == "insufficient_history"
        assert with_history.asset_history.status == "assessed"
        assert alone.parameter_sources["rpm"] == "point"
        first, second = alone.model_dump(mode="json"), with_history.model_dump(
            mode="json"
        )
        for name in EARLIER_FIELDS:
            assert second[name] == first[name], name

    def test_the_verification_is_not_among_the_recommendations(self, serve):
        record(series_events(STABLE + RAMP))
        serve(identity(20))
        result = diagnose()
        verification = result.asset_history.suggested_verification

        assert verification
        assert verification not in result.recommendations
        assert verification not in result.overall_diagnosis
        assert result.asset_history.statement not in result.overall_diagnosis


# ---------------------------------------------------------------------------
# End to end through load_signal
# ---------------------------------------------------------------------------


class TestThroughLoadSignal:
    def test_five_loaded_acquisitions_give_an_assessment(self, sandbox_data_dir):
        signals = sandbox_data_dir
        repository = get_repository()
        loaded: list[str] = []
        try:
            for index in range(1, 6):
                name = f"e2e_history_{index}"
                np.savetxt(signals / f"{name}.csv", samples(seed=index, seconds=1.0))
                companion = {
                    "sampling_rate": FS,
                    "signal_unit": "g",
                    "measurement": {
                        "asset_id": ASSET,
                        "measurement_point_id": POINT,
                        "acquired_at": acquired(index),
                        "rpm": RPM,
                        "direction": "horizontal",
                        "sensor_id": "ACC01",
                    },
                }
                (signals / f"{name}_metadata.json").write_text(
                    json.dumps(companion), encoding="utf-8"
                )
                info = asyncio.run(
                    acquisition_tools.load_signal(AsyncMock(), filepath=f"{name}.csv")
                )
                assert info.measurement["ledger_status"] == "recorded"
                loaded.append(info.signal_id)
                if index == 2:
                    early = asyncio.run(
                        diagnostics_tools.diagnose_vibration(AsyncMock(), loaded[-1])
                    )
            before = directory_bytes(get_ledger_dir())
            latest = asyncio.run(
                diagnostics_tools.diagnose_vibration(AsyncMock(), loaded[-1])
            )
            first = asyncio.run(
                diagnostics_tools.diagnose_vibration(AsyncMock(), loaded[0])
            )
            after = directory_bytes(get_ledger_dir())
        finally:
            for signal_id in loaded:
                repository.clear_signal(signal_id)

        assert early.asset_history.status == "insufficient_history"
        assert (early.asset_history.available, early.asset_history.required) == (2, 4)
        block = latest.asset_history
        verdict = ledger_verdict()
        assert block.status == verdict["status"] == "assessed"
        assert block.reference.kind == "automatic_window"
        assert (block.reference.count, block.reference.provisional) == (4, True)
        assert block.classification == verdict["assessed"]["classification"]
        assert block.this_record == "latest"
        assert first.asset_history.this_record == "not_among_assessed"
        assert before and after == before


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def shown(page: str, text: Optional[str]) -> bool:
    return bool(text) and html.escape(text) in page


class TestTheReport:
    def test_the_section_shows_the_block_of_the_diagnosis(self, serve):
        record(current_events(STABLE * 2, bearing_of=supported_at({16, 18, 19, 20})))
        serve(identity(17))
        block = history()
        result, page = report()

        assert result["asset_history"] == block
        assert block["status"] == "assessed" and block["this_record"] == "earlier"
        assert page.count('<h2 class="card-title">Asset history') == 1
        for key in ("statement", "criterion", "suggested_verification", "limitation"):
            assert shown(page, block[key]), key
        card = page[page.index('<h2 class="card-title">Asset history') :]
        card = card[: card.index('<div class="card">')]
        text = " ".join(re.sub(r"<[^>]+>", " ", card).split())
        assert "persistent_change" in text and "automatic_window" in text
        assert "BPFO emerging 0 of 10 4 of 5 4 of 5" in text
        assert "BPFI absent 0 of 10 0 of 5 0 of 5" in text

    @staticmethod
    def card_text(page: str) -> str:
        card = page[page.index('<h2 class="card-title">Asset history') :]
        card = card[: card.index('<div class="card">')]
        return " ".join(re.sub(r"<[^>]+>", " ", card).split())

    def test_an_undeclared_reference_shows_its_period_and_is_not_called_healthy(
        self, serve
    ):
        record(current_events(STABLE + [1.0]))
        serve(identity(11))
        result, page = report()
        text = self.card_text(page)

        assert result["asset_history"]["reference"]["health_declared"] is False
        assert "Reference automatic_window Reference acquisitions 10 " in text
        assert (
            "Reference period 2026-01-05T09:00:00+01:00 to 2026-03-09T09:00:00+01:00 "
            "Declared healthy no Envelope reading spectrum bin Criterion:"
        ) in text
        assert "Declared healthy yes" not in text

    def test_a_declared_reference_shows_its_period_and_who_declared_it(self, serve):
        record(current_events(STABLE + [1.0]) + [baseline_event(range(1, 6))])
        serve(identity(11))
        result, page = report()
        text = self.card_text(page)

        assert result["asset_history"]["reference"]["health_declared"] is True
        assert "Reference declared_baseline Reference acquisitions 5 " in text
        assert (
            "Reference period 2026-01-05T09:00:00+01:00 to 2026-02-02T09:00:00+01:00 "
            "Declared healthy yes Envelope reading spectrum bin Criterion:"
        ) in text
        assert "Declared healthy no" not in text
        assert "declared by L. Rossi" in text

    def test_a_provisional_classification_is_said_in_the_section(self, serve):
        record(
            series_events(STABLE + [1.0])
            + [point_event(2, machine_group=1, recorded_at=REDECLARED_AT)]
        )
        serve(identity(11))
        result, page = report(machine_group=1)
        block = result["asset_history"]
        text = html.unescape(self.card_text(page))

        assert block["provisional"] is True
        assert STALE_ELEVEN in block["statement"]
        assert STALE_ELEVEN in text and OTHER_LINEAGE in text
        assert shown(page, block["statement"])

    def test_a_line_that_was_not_tested_is_shown_as_not_assessed(self, serve):
        record(
            current_events(
                STABLE * 2,
                bearing_of=lambda i: None if i in (17, 18) else state_block(),
            )
        )
        serve(identity(20))
        result, page = report()
        text = self.card_text(page)

        rows = result["asset_history"]["bearing_lines"]
        assert {row["pattern"] for row in rows} == {"not_assessed"}
        assert "BPFO not_assessed 0 of 10 0 of 5 0 of 3" in text
        assert " absent " not in text

    @pytest.mark.parametrize(
        "bearing_of, value",
        [
            (None, "spectrum bin"),
            (with_line_amplitudes, "line amplitude"),
            (lambda index: None, None),
        ],
        ids=["spectrum bin", "line amplitude", "no bearing labels"],
    )
    def test_the_section_names_the_envelope_reading(self, serve, bearing_of, value):
        record(current_events(STABLE * 2, bearing_of=bearing_of))
        serve(identity(20))
        result, page = report()

        assert result["asset_history"]["status"] == "assessed"
        if value is None:
            assert "Envelope reading" not in page
        else:
            assert page.count("Envelope reading") == 1
            card = page[page.index('<h2 class="card-title">Asset history') :]
            card = card[: card.index('<div class="card">')]
            text = " ".join(re.sub(r"<[^>]+>", " ", card).split())
            assert f"Envelope reading {value}" in text

    def test_a_missing_history_is_stated_in_the_same_words(self, serve):
        serve(None)
        block = history()
        result, page = report()

        assert result["asset_history"] == block
        assert block["statement"] == NO_POINT_STATEMENT
        assert shown(page, NO_POINT_STATEMENT)
        assert shown(page, NO_POINT_REMEDY)
        assert shown(page, LIMITATION)
        card = page[page.index('<h2 class="card-title">Asset history') :]
        card = card[: card.index('<div class="card">')]
        assert "<table" not in card
        assert "Suggested verification" not in card
        assert "Envelope reading" not in page

    def test_too_few_acquisitions_show_the_ledgers_remedy(self, serve):
        record(series_events(STABLE[:2]))
        serve(identity(2))
        result, page = report()
        block = result["asset_history"]

        assert block["status"] == "insufficient_history"
        assert shown(page, block["statement"]) and shown(page, block["remedy"])
        assert block["remedy"] == ledger_verdict()["remedy"]

    def test_evidence_that_is_not_classified_shows_no_count_it_does_not_have(
        self, serve
    ):
        record(series_events(STABLE + [1.0], bearing_of=lambda i: _detected()))
        serve(identity(11))
        result, page = report()
        card = page[page.index('<h2 class="card-title">Asset history') :]
        card = card[: card.index('<div class="card">')]
        text = " ".join(re.sub(r"<[^>]+>", " ", card).split())

        assert "BPFO not_classified &mdash; 1 of 1 &mdash;" in text

    def test_every_earlier_key_of_the_result_is_equal_with_and_without_history(
        self, serve
    ):
        serve(None)
        without, _ = report()
        record(series_events(STABLE + RAMP, with_point=False))
        serve(identity(20))
        with_history, page = report()

        assert with_history["asset_history"]["classification"] == "persistent_change"
        assert set(with_history) == set(without)
        for key in without:
            if key not in ("asset_history", "files"):
                assert with_history[key] == without[key], key
        for sentence in with_history["statements"]:
            assert html.escape(sentence) in page

    def test_the_report_writes_nothing_to_the_ledger(self, serve, ledger_dir):
        record(series_events(STABLE + [1.0]))
        serve(identity(11))
        before = directory_bytes(ledger_dir)

        result, _ = report()

        assert result["asset_history"]["status"] == "assessed"
        assert before and directory_bytes(ledger_dir) == before

    def test_a_document_without_a_block_has_no_section(self):
        from test_advisory import _diagnosis, _iso_assessed
        from predictive_maintenance_mcp.decision_support.advisory import build_advisory

        advisory = build_advisory(_diagnosis(iso=_iso_assessed(zone="A")))
        page = create_integrated_diagnostic_report(advisory, None)

        assert "Asset history" not in page

    def test_the_section_escapes_what_the_ledger_quotes(self, serve):
        record(
            series_events(STABLE + [1.0])
            + [baseline_event(range(1, 6), declared_by="<b>R&D</b>")]
        )
        serve(identity(11))
        result, page = report()

        assert "<b>R&D</b>" in result["asset_history"]["statement"]
        assert "<b>R&D</b>" not in page
        assert "&lt;b&gt;R&amp;D&lt;/b&gt;" in page
