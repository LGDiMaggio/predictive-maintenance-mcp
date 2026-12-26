"""The asset history as a diagnosis shows it: the summary of the ledger's verdict.

``asset_ledger.history_summary`` turns the verdict of ``assess_change`` into
the compact ``asset_history`` block of a diagnosis. These tests build small
ledgers from numbers with the builders of ``test_asset_ledger_assessment``,
take the real verdict, and check that the block

- passes the ledger's classification, criterion, counts and numbers through
  unchanged (every expected value is read from the verdict, or typed here);
- states a missing history as missing, with the reason, and never as a
  condition of the machine;
- says what the reference is, and for a reference nobody declared healthy
  that no change means unchanged against those recordings;
- says when the classification is provisional, because some acquisitions were
  scored from snapshots of a previous declaration or the lineage assessed is
  not the current one, and gives the ledger's lineage facts;
- places the diagnosed record in the history;
- names each bearing label with one word that follows from the fields of its
  own row and from nothing else, and never states as absent a line that some
  of the last acquisitions did not test.

Every sentence expected below is typed here, never read from the module, so a
changed sentence fails here.
"""

from __future__ import annotations

import ast
import copy
import itertools
import re
from pathlib import Path
from typing import Any, Optional

import pytest

from predictive_maintenance_mcp.asset_ledger import assessment, history_summary
from predictive_maintenance_mcp.asset_ledger.assessment import (
    CLASSIFICATIONS,
    ENVELOPE_QUANTITIES,
    EVIDENCE_BASES,
    REFERENCE_KINDS,
    STATISTICS_QUALITIES,
    AssessmentParams,
    assess_change,
)
from predictive_maintenance_mcp.asset_ledger.history_summary import (
    HISTORY_STATUSES,
    PATTERNS,
    THIS_RECORD_VALUES,
    bearing_line_pattern,
    not_assessed_block,
    summarize_assessment,
)
from predictive_maintenance_mcp.models import DiagnosisAssetHistory
from test_asset_ledger_assessment import (
    ASSET,
    CURRENT_LINEAGE,
    EVENT_MEASUREMENT_POINT_DECLARED,
    LINEAGE_A,
    LINEAGE_B,
    POINT,
    RAMP,
    REDECLARED_AT,
    RESTORED_AT,
    STABLE,
    acquired,
    b_snapshot,
    baseline_event,
    current_events,
    measurement_event,
    mid,
    of_type,
    point_event,
    revert_events,
    series_events,
    snapshot_event,
    state_block,
    supported_at,
    view_of,
)

NOT_ASSESSED = "No historical evidence was assessed."
SAYS_NOTHING = "This says nothing about the condition of the machine."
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

#: Words a missing history must never be stated with.
CONDITION_WORDS = re.compile(r"\b(?:healthy|normal|good|no fault)\b", re.IGNORECASE)

KEYS = [
    "status",
    "asset_id",
    "measurement_point_id",
    "statement",
    "provisional",
    "reference",
    "lineage",
    "this_record",
    "classification",
    "direction",
    "sudden",
    "criterion",
    "indicators_driving",
    "indicators",
    "envelope_quantity",
    "bearing_lines",
    "comparability",
    "assessment_parameters",
    "suggested_verification",
    "remedy",
    "available",
    "required",
    "limitation",
]


def verdict_of(events: list[dict[str, Any]], point: str = POINT) -> dict[str, Any]:
    return assess_change(view_of(events), ASSET, point, known_assets=[ASSET])


def block_of(
    events: list[dict[str, Any]], measurement_id: Optional[str] = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The verdict of the real assessment and its summary."""
    verdict = verdict_of(events)
    return verdict, summarize_assessment(verdict, measurement_id=measurement_id)


def line(block: dict[str, Any], label: str = "BPFO") -> dict[str, Any]:
    (entry,) = [row for row in block["bearing_lines"] if row["label"] == label]
    return entry


def with_line_amplitudes(index: int) -> dict[str, Any]:
    """A quiet bearing block whose labels also hold the line amplitude; the
    BPFO line of the fourth acquisition could not be interpolated."""
    block = state_block()
    for label, entry in block["labels"].items():
        entry["envelope_line_amplitude"] = 0.01
        entry["envelope_line_reading"] = (
            "lower_bound" if (index, label) == (4, "BPFO") else "interpolated"
        )
    return block


def split_lineages() -> list[dict[str, Any]]:
    """Eleven acquisitions, the first six on one lineage and the rest on another."""
    events = [point_event()]
    for index, value in enumerate(STABLE + [1.0], start=1):
        events.append(measurement_event(index))
        lineage = LINEAGE_A if index <= 6 else LINEAGE_B
        events.append(snapshot_event(index, rms=value, processing=lineage))
    return events


# ---------------------------------------------------------------------------
# Shape
# ---------------------------------------------------------------------------


class TestShape:
    @pytest.mark.parametrize(
        "block",
        [
            summarize_assessment(verdict_of(series_events(STABLE + [1.0]))),
            summarize_assessment(verdict_of(series_events(STABLE[:2]))),
            summarize_assessment(verdict_of(split_lineages())),
            summarize_assessment(verdict_of(series_events(STABLE), "pump_nde_v")),
            not_assessed_block("no_measurement_point"),
            not_assessed_block(
                "unavailable", asset_id=ASSET, measurement_point_id=POINT, reason="x."
            ),
        ],
        ids=list(HISTORY_STATUSES[:1])
        + ["insufficient_history", "processing_not_homogeneous", "not_found"]
        + list(HISTORY_STATUSES[4:]),
    )
    def test_every_status_gives_the_same_keys_and_a_valid_model(self, block):
        assert list(block) == KEYS
        assert block["limitation"] == LIMITATION
        model = DiagnosisAssetHistory(**block)
        assert model.model_dump(mode="json") == block

    def test_the_vocabularies(self):
        assert HISTORY_STATUSES == (
            "assessed",
            "not_found",
            "insufficient_history",
            "processing_not_homogeneous",
            "no_measurement_point",
            "unavailable",
        )
        assert THIS_RECORD_VALUES == (
            "latest",
            "earlier",
            "not_among_assessed",
            "not_identified",
        )
        assert PATTERNS == (
            "stable",
            "emerging",
            "increasing",
            "unconfirmed",
            "absent",
            "not_assessed",
            "not_classified",
        )

    def test_the_model_takes_exactly_the_vocabularies(self):
        fields = DiagnosisAssetHistory.model_json_schema()
        assert set(fields["properties"]["status"]["enum"]) == set(HISTORY_STATUSES)
        this_record = fields["properties"]["this_record"]["anyOf"][0]["enum"]
        assert set(this_record) == set(THIS_RECORD_VALUES)
        pattern = fields["$defs"]["DiagnosisHistoryBearingLine"]["properties"][
            "pattern"
        ]
        assert set(pattern["enum"]) == set(PATTERNS)

        # A word the ledger gives and the model does not list would refuse the
        # whole block: every enum the model copies from the ledger is the
        # ledger's own tuple.
        defs = fields["$defs"]

        def enum_of(schema: dict[str, Any]) -> set[str]:
            (listed,) = [
                option["enum"]
                for option in schema.get("anyOf", [schema])
                if "enum" in option
            ]
            return set(listed)

        line = defs["DiagnosisHistoryBearingLine"]["properties"]
        reference = defs["DiagnosisHistoryReference"]["properties"]
        classified = [
            fields["properties"]["classification"],
            defs["DiagnosisHistoryIndicator"]["properties"]["classification"],
            line["classification"],
            line["envelope_classification"],
        ]
        for schema in classified:
            assert enum_of(schema) == set(CLASSIFICATIONS)
        assert enum_of(reference["kind"]) == set(REFERENCE_KINDS)
        assert enum_of(reference["statistics_quality"]) == set(STATISTICS_QUALITIES)
        assert enum_of(line["basis"]) == set(EVIDENCE_BASES)
        # A later version of the ledger names the quantity of an envelope
        # indicator; where the model lists those words, it lists all of them.
        quantities = getattr(assessment, "ENVELOPE_QUANTITIES", None)
        if quantities is not None:
            listed = [
                enum_of(schema)
                for definition in [fields, *defs.values()]
                for schema in definition.get("properties", {}).values()
                if any("enum" in option for option in schema.get("anyOf", [schema]))
            ]
            for words in listed:
                if words & set(quantities):
                    assert words == set(quantities)

    def test_the_model_takes_exactly_the_ledgers_envelope_quantities(self):
        fields = DiagnosisAssetHistory.model_json_schema()
        used = fields["$defs"]["DiagnosisHistoryEnvelopeQuantity"]["properties"]["used"]
        assert sorted(used["anyOf"][0]["enum"]) == sorted(ENVELOPE_QUANTITIES)
        assert used["anyOf"][1] == {"type": "null"}

    def test_the_summary_does_not_change_the_verdict(self):
        verdict = verdict_of(current_events(STABLE * 2, bearing_of=supported_at({20})))
        before = copy.deepcopy(verdict)
        summarize_assessment(verdict, measurement_id=mid(20))
        assert verdict == before

    def test_a_status_the_ledger_does_not_give_is_a_caller_error(self):
        with pytest.raises(ValueError, match="pass the dict assess_change returned"):
            summarize_assessment({"status": "no_measurement_point"})
        with pytest.raises(ValueError, match="go through summarize_assessment"):
            not_assessed_block("assessed")
        with pytest.raises(ValueError, match="needs its reason"):
            not_assessed_block("unavailable", asset_id=ASSET)


# ---------------------------------------------------------------------------
# No assessment: stated as missing, never as a condition
# ---------------------------------------------------------------------------


class TestNoAssessment:
    def test_a_signal_without_a_measurement_point(self):
        block = not_assessed_block("no_measurement_point")

        assert block["status"] == "no_measurement_point"
        assert (block["asset_id"], block["measurement_point_id"]) == (None, None)
        assert block["statement"] == (
            "No historical evidence was assessed. The signal declares no asset_id "
            "and measurement_point_id, so it belongs to no measurement point of the "
            "asset history. This says nothing about the condition of the machine."
        )
        assert block["remedy"] == (
            "To get a history, first declare the point with "
            "declare_measurement_point; then load each signal with load_signal "
            'from a file whose companion declares a "measurement" object '
            "(asset_id, measurement_point_id, acquired_at), which records the "
            "acquisition in the asset history; record at least 4 comparable "
            "acquisitions of the point (a reference of 3 plus one to assess)."
        )
        assert block["remedy"].index("declare_measurement_point") < block[
            "remedy"
        ].index("load_signal")
        assert block["assessment_parameters"] is None
        assert block["reference"] is None and block["comparability"] is None
        assert block["lineage"] is None and block["provisional"] is None

    def test_an_unknown_point_quotes_the_ledger(self):
        verdict = verdict_of(series_events(STABLE), "pump_nde_v")
        block = summarize_assessment(verdict)

        assert verdict["status"] == block["status"] == "not_found"
        assert (block["asset_id"], block["measurement_point_id"]) == (
            ASSET,
            "pump_nde_v",
        )
        assert block["statement"] == (
            "No historical evidence was assessed. Measurement point 'pump_nde_v' is "
            "not declared for asset 'P-101' and no measurement names it; known "
            "points: ['motor_de_h']. This says nothing about the condition of the "
            "machine."
        )
        assert block["reference"] is None and block["comparability"] is None

    def test_an_unknown_point_gives_the_ledgers_next_step(self):
        """The ledger names the next step of a miss ``suggestion``, not
        ``remedy``; the block gives it as its remedy."""
        verdict = verdict_of(series_events(STABLE), "pump_nde_v")
        block = summarize_assessment(verdict)

        assert "remedy" not in verdict
        assert block["remedy"] == verdict["suggestion"]
        assert block["remedy"] == (
            "Use one of the known points, declare the point via "
            "declare_measurement_point, or load a measurement whose companion "
            'declares "measurement_point_id": "pump_nde_v".'
        )

    def test_an_unknown_asset_gives_the_ledgers_next_step(self):
        verdict = assess_change({}, "P-999", POINT, known_assets=[ASSET])
        block = summarize_assessment(verdict)

        assert verdict["status"] == block["status"] == "not_found"
        assert block["remedy"] == verdict["suggestion"]
        assert block["remedy"] == (
            "Use one of the known assets, or load a measurement whose companion "
            'declares "asset_id": "P-999".'
        )

    def test_too_few_acquisitions_give_the_ledgers_counts_and_remedy(self):
        verdict, block = block_of(series_events(STABLE[:2]))

        assert verdict["status"] == block["status"] == "insufficient_history"
        assert (block["available"], block["required"]) == (2, 4)
        assert block["remedy"] == verdict["remedy"]
        assert "declare_healthy_baseline" in block["remedy"]
        assert block["statement"] == (
            "No historical evidence was assessed. Insufficient history: 2 usable "
            "acquisition slot(s) of 2; at least 4 are needed (reference of 3 plus "
            "one to assess) and the reference window asks for 10. This says nothing "
            "about the condition of the machine."
        )
        assert block["reference"] == {
            "kind": "automatic_window",
            "health_declared": False,
            "count": 2,
            "acquired_from": acquired(1),
            "acquired_to": acquired(2),
            "provisional": False,
            "statistics_quality": "relative_only",
        }
        assert block["comparability"]["comparable"] == 2
        assert block["comparability"]["capture_left_out"] is None

    def test_mixed_lineages_give_the_ledgers_remedy(self):
        verdict, block = block_of(split_lineages())

        assert verdict["status"] == block["status"] == "processing_not_homogeneous"
        assert block["remedy"] == verdict["remedy"]
        assert block["remedy"].startswith(
            "call assess_asset_change(asset_id='P-101', "
            "measurement_point_id='motor_de_h', reprocess=True)"
        )
        assert block["statement"] == (
            f"{NOT_ASSESSED} {verdict['message']} {SAYS_NOTHING}"
        )
        assert verdict["message"].startswith(
            "No processing lineage covers every one of the 11 evaluated acquisition"
        )
        assert (block["available"], block["required"]) == (None, None)

    def test_an_unreadable_ledger_gives_its_reason(self):
        block = not_assessed_block(
            "unavailable",
            asset_id=ASSET,
            measurement_point_id=POINT,
            reason="Cannot read ledger P-101.jsonl: Permission denied",
        )

        assert block["status"] == "unavailable"
        assert (block["asset_id"], block["measurement_point_id"]) == (ASSET, POINT)
        assert block["statement"] == (
            "No historical evidence was assessed. The asset history could not be "
            "read: Cannot read ledger P-101.jsonl: Permission denied. This says "
            "nothing about the condition of the machine."
        )
        assert block["remedy"] is None

    def test_an_unexpected_failure_gives_one_fixed_sentence(self):
        block = not_assessed_block(
            "unavailable",
            asset_id=ASSET,
            measurement_point_id=POINT,
            reason=history_summary.UNEXPECTED_ERROR_REASON,
        )

        assert block["status"] == "unavailable"
        assert block["statement"] == (
            "No historical evidence was assessed. The asset history could not be "
            "read: an unexpected error occurred while assessing it; the server log "
            "holds the details. This says nothing about the condition of the "
            "machine."
        )
        assert block["remedy"] is None

    @pytest.mark.parametrize(
        "block",
        [
            not_assessed_block("no_measurement_point"),
            not_assessed_block(
                "unavailable",
                asset_id=ASSET,
                reason=history_summary.UNEXPECTED_ERROR_REASON,
            ),
            not_assessed_block("unavailable", asset_id=ASSET, reason="No access."),
            summarize_assessment(verdict_of(series_events(STABLE), "pump_nde_v")),
            summarize_assessment(verdict_of(series_events(STABLE[:2]))),
            summarize_assessment(verdict_of(split_lineages())),
        ],
    )
    def test_a_missing_history_is_never_stated_as_a_condition(self, block):
        statement = block["statement"]
        assert statement.startswith(NOT_ASSESSED + " ")
        assert statement.endswith(" " + SAYS_NOTHING)
        assert len(statement) > len(NOT_ASSESSED) + len(SAYS_NOTHING) + 2
        assert CONDITION_WORDS.search(statement) is None
        for key in ("classification", "direction", "sudden", "criterion"):
            assert block[key] is None
        assert block["this_record"] is None
        assert block["lineage"] is None and block["provisional"] is None
        assert block["indicators_driving"] == []
        assert block["indicators"] == [] and block["bearing_lines"] == []
        assert block["envelope_quantity"] is None
        assert block["suggested_verification"] is None


# ---------------------------------------------------------------------------
# An assessed history
# ---------------------------------------------------------------------------


class TestAssessed:
    def test_no_change_on_an_automatic_window_names_the_undeclared_reference(self):
        verdict, block = block_of(series_events(STABLE + [1.0]), mid(11))

        assert verdict["status"] == block["status"] == "assessed"
        assert verdict["reference"]["health_declared"] is False
        assert block["reference"] == {
            "kind": "automatic_window",
            "health_declared": False,
            "count": 10,
            "acquired_from": acquired(1),
            "acquired_to": acquired(10),
            "provisional": False,
            "statistics_quality": "full",
        }
        assert block["this_record"] == "latest"
        assert block["statement"] == (
            "The asset history classifies measurement point motor_de_h of asset "
            "P-101 as no_change over 1 acquisition(s) after a reference of 10. "
            f"{OTHER_LINEAGE} {UNDECLARED_TEN}"
        )

    def test_the_undeclared_reference_is_named_whatever_the_classification(self):
        _, block = block_of(series_events(STABLE + RAMP), mid(20))

        assert block["reference"]["health_declared"] is False
        assert block["statement"].endswith(UNDECLARED_TEN)

    def test_a_declared_baseline_cites_its_declarer_as_the_ledger_does(self):
        events = series_events(STABLE + [1.0]) + [
            baseline_event(range(1, 6), note="after overhaul")
        ]
        verdict, block = block_of(events, mid(11))

        assert verdict["reference"]["message"] == (
            "declared healthy baseline (declared by L. Rossi on "
            "2026-03-01T00:00:00+00:00); note: after overhaul"
        )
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
            "2026-03-01T00:00:00+00:00); note: after overhaul."
        )
        assert "nobody declared" not in block["statement"]

    def test_a_persistent_change_is_passed_through_unchanged(self):
        verdict, block = block_of(series_events(STABLE + RAMP), mid(20))
        assessed = verdict["assessed"]

        assert assessed["classification"] == "persistent_change"
        assert assessed["direction"] == "increase"
        for key in ("classification", "direction", "sudden", "criterion"):
            assert block[key] == assessed[key]
        assert block["indicators_driving"] == assessed["indicators_driving"]
        assert block["indicators_driving"] == ["rms", "peak", "one_x", "iso_velocity"]
        assert block["suggested_verification"] == verdict["suggested_verification"]
        assert block["suggested_verification"] == (
            "Compare the spectrum of the latest measurement with a reference "
            "measurement (diagnose_vibration) to characterize the change."
        )
        assert block["statement"].startswith(
            "The asset history classifies measurement point motor_de_h of asset "
            "P-101 as persistent_change (increase) over 10 acquisition(s) after a "
            "reference of 10. "
        )
        assert block["assessment_parameters"] == {
            "reference_measurements": 10,
            "last_k": 5,
        }
        assert (block["remedy"], block["available"], block["required"]) == (
            None,
            None,
            None,
        )

    def test_the_parameters_reported_are_the_ones_given(self):
        params = AssessmentParams(reference_measurements=4, last_k=2)
        verdict = assess_change(
            view_of(series_events(STABLE + [1.0])), ASSET, POINT, params=params
        )
        block = summarize_assessment(verdict, params=params)

        assert block["assessment_parameters"] == {
            "reference_measurements": 4,
            "last_k": 2,
        }
        assert block["reference"]["count"] == 4

    def test_each_indicator_carries_the_ledgers_numbers(self):
        verdict, block = block_of(series_events(STABLE + RAMP), mid(20))
        statistics = verdict["observed"]["reference_statistics"]
        names = [entry["name"] for entry in block["indicators"]]

        assert names == [
            "rms",
            "peak",
            "one_x",
            "iso_velocity",
            "envelope_BPFO",
            "envelope_BPFI",
            "envelope_BSF",
            "envelope_FTF",
        ]
        assert "crest_factor" in statistics and "crest_factor" not in names
        for entry in block["indicators"]:
            stats = statistics[entry["name"]]
            assert entry == {
                "name": entry["name"],
                "available": True,
                "unit": stats["unit"],
                "reference_mean": stats["mean"],
                "reference_std": stats["std"],
                "reference_n": stats["n"],
                "band_low": stats["band"]["low"],
                "band_high": stats["band"]["high"],
                "latest": verdict["observed"]["latest"][entry["name"]],
                "classification": verdict["derived"]["per_indicator"][entry["name"]][
                    "classification"
                ],
                "unavailable_reason": None,
                "missing_in": None,
                "evaluated": None,
            }
        rms = block["indicators"][0]
        assert rms["reference_n"] == 10 and rms["unit"] == "g"
        assert rms["reference_mean"] == pytest.approx(sum(STABLE) / 10)
        assert rms["band_low"] == pytest.approx(0.75 * sum(STABLE) / 10)
        assert rms["latest"] == pytest.approx(RAMP[-1])
        assert rms["classification"] == "persistent_change"

    def test_an_unavailable_indicator_says_why_as_the_ledger_does(self):
        verdict, block = block_of(series_events(STABLE + [1.0], with_iso=False))
        unavailable = verdict["observed"]["indicators_unavailable"]["iso_velocity"]
        (iso,) = [e for e in block["indicators"] if e["name"] == "iso_velocity"]

        assert unavailable == {"missing_in": 11, "of": 11, "reason": None}
        assert iso == {
            "name": "iso_velocity",
            "available": False,
            "unit": None,
            "reference_mean": None,
            "reference_std": None,
            "reference_n": None,
            "band_low": None,
            "band_high": None,
            "latest": None,
            "classification": None,
            "unavailable_reason": None,
            "missing_in": 11,
            "evaluated": 11,
        }
        assert [e["name"] for e in block["indicators"]][:4] == [
            "rms",
            "peak",
            "one_x",
            "iso_velocity",
        ]

    @pytest.mark.parametrize(
        "bearing_of, expected",
        [
            (
                None,
                {
                    "used": "spectrum_bin",
                    "slots_with_line_amplitude": 0,
                    "slots_with_bearing_labels": 20,
                    "slots_evaluated": 20,
                    "slots_not_interpolated": None,
                },
            ),
            (
                with_line_amplitudes,
                {
                    "used": "line_amplitude",
                    "slots_with_line_amplitude": 20,
                    "slots_with_bearing_labels": 20,
                    "slots_evaluated": 20,
                    "slots_not_interpolated": {
                        "BPFO": 1,
                        "BPFI": 0,
                        "BSF": 0,
                        "FTF": 0,
                    },
                },
            ),
            (
                lambda index: None,
                {
                    "used": None,
                    "slots_with_line_amplitude": 0,
                    "slots_with_bearing_labels": 0,
                    "slots_evaluated": 20,
                    "slots_not_interpolated": None,
                },
            ),
        ],
        ids=["spectrum bin", "line amplitude", "no bearing labels"],
    )
    def test_the_envelope_quantity_is_the_ledgers(self, bearing_of, expected):
        verdict, block = block_of(current_events(STABLE * 2, bearing_of=bearing_of))

        assert block["envelope_quantity"] == verdict["observed"]["envelope_quantity"]
        assert block["envelope_quantity"] == expected
        model = DiagnosisAssetHistory(**block)
        assert model.model_dump(mode="json") == block

    def test_a_verdict_without_the_envelope_quantity_gives_none(self):
        verdict = verdict_of(series_events(STABLE + [1.0]))
        del verdict["observed"]["envelope_quantity"]
        block = summarize_assessment(verdict)

        assert block["status"] == "assessed"
        assert list(block) == KEYS
        assert block["envelope_quantity"] is None
        assert DiagnosisAssetHistory(**block).envelope_quantity is None

    def test_comparability_is_counted_per_grade_code_and_capture_reason(self):
        events = current_events(
            STABLE * 2,
            rpm_missing=(13,),
            capture_of=lambda i: (
                (10000.0, 40000) if i in (12, 14) else (10000.0, 20000)
            ),
        )
        verdict, block = block_of(events)
        ledger = verdict["comparability"]
        left_out = verdict["observed"]["capture_comparison"]["excluded"]

        assert [(e["measurement_id"], e["reasons"]) for e in left_out] == [
            (mid(12), ["capture_duration_differs"]),
            (mid(14), ["capture_duration_differs"]),
        ]
        assert block["comparability"] == {
            "comparable": ledger["comparable"],
            "qualified": ledger["qualified"],
            "non_comparable": ledger["non_comparable"],
            "qualifications": [
                {"code": q["code"], "count": q["count"]}
                for q in ledger["qualifications"]
            ],
            "capture_left_out": 2,
            "capture_reasons": {"capture_duration_differs": 2},
            "capture_list_truncated": False,
        }
        assert (ledger["comparable"], ledger["qualified"]) == (19, 1)
        assert {"code": "rpm_not_declared", "count": 1} in block["comparability"][
            "qualifications"
        ]

    def test_a_capture_list_the_ledger_cut_short_is_said_to_be_cut(self):
        """Sixty acquisitions after the reference have another capture
        duration; the ledger lists fifty of them and says it found more."""
        events = current_events(
            STABLE * 7,
            capture_of=lambda i: (10000.0, 40000) if i > 10 else (10000.0, 20000),
        )
        verdict, block = block_of(events)
        capture = verdict["observed"]["capture_comparison"]

        assert verdict["status"] == "assessed"
        assert len(capture["excluded"]) == 50
        assert capture["excluded_truncated"] is True
        summary = block["comparability"]
        assert summary["capture_list_truncated"] is True
        assert summary["capture_left_out"] == 50
        assert summary["capture_reasons"] == {"capture_duration_differs": 50}


# ---------------------------------------------------------------------------
# A provisional classification: stale snapshots, another lineage
# ---------------------------------------------------------------------------

FIRST_ELEVEN = (
    "The asset history classifies measurement point motor_de_h of asset P-101 as "
    "no_change over 1 acquisition(s) after a reference of 10."
)


def redeclared_point() -> list[dict[str, Any]]:
    """Eleven acquisitions on LINEAGE_A, then the point re-declared with
    another machine group and no snapshot computed since: every evaluated
    acquisition is scored from a snapshot of the previous declaration."""
    events = series_events(STABLE + [1.0])
    events.append(point_event(2, machine_group=1, recorded_at=REDECLARED_AT))
    return events


def one_stale_on_the_current_lineage() -> list[dict[str, Any]]:
    """Ten acquisitions on the current lineage with their snapshots under the
    point's first and second declaration, an eleventh loaded while the second
    was declared, then the first declaration restored: only the eleventh has
    no snapshot of the current declaration."""
    events, _ = revert_events(STABLE, STABLE, restore=False, processing=CURRENT_LINEAGE)
    point_b = of_type(events, EVENT_MEASUREMENT_POINT_DECLARED)[-1]
    late = measurement_event(11)
    events += [late, b_snapshot(late, point_b, 1.0, processing=CURRENT_LINEAGE)]
    events.append(point_event(3, recorded_at=RESTORED_AT))
    return events


class TestProvisional:
    def test_a_redeclared_point_is_provisional_and_says_why(self):
        verdict, block = block_of(redeclared_point(), mid(11))

        assert verdict["lineage"]["stale_context"] == 11
        assert verdict["lineage"]["is_current"] is False
        assert block["lineage"] == {
            "is_current": False,
            "stale_context": 11,
            "covered": 11,
            "algorithm_version": 1,
        }
        assert block["provisional"] is True
        assert block["statement"] == (
            f"{FIRST_ELEVEN} Treat this classification as provisional: 11 of the 11 "
            "evaluated acquisitions were scored from snapshots computed under a "
            "previous declaration of the point or the measurement, so it does not "
            "reflect the current declaration yet; assess_asset_change says what "
            f"re-processing needs. {OTHER_LINEAGE} {UNDECLARED_TEN}"
        )
        assert block["suggested_verification"] == verdict["suggested_verification"]
        assert block["suggested_verification"].startswith(
            "Treat this classification as provisional: "
        )

    def test_one_stale_acquisition_on_the_current_lineage(self):
        verdict, block = block_of(one_stale_on_the_current_lineage(), mid(11))

        assert block["lineage"] == {
            "is_current": True,
            "stale_context": 1,
            "covered": 11,
            "algorithm_version": verdict["lineage"]["algorithm_version"],
        }
        assert block["provisional"] is True
        assert block["statement"] == (
            f"{FIRST_ELEVEN} Treat this classification as provisional: 1 of the 11 "
            "evaluated acquisitions was scored from snapshots computed under a "
            "previous declaration of the point or the measurement, so it does not "
            "reflect the current declaration yet; assess_asset_change says what "
            f"re-processing needs. {UNDECLARED_TEN}"
        )
        assert "other than the current one" not in block["statement"]

    def test_a_lineage_that_is_not_the_current_one(self):
        verdict, block = block_of(series_events(STABLE + [1.0]), mid(11))

        assert block["lineage"] == {
            "is_current": False,
            "stale_context": 0,
            "covered": 11,
            "algorithm_version": 1,
        }
        assert block["provisional"] is True
        assert block["statement"] == f"{FIRST_ELEVEN} {OTHER_LINEAGE} {UNDECLARED_TEN}"
        assert "Treat this classification as provisional" not in block["statement"]

    def test_a_current_history_with_nothing_stale_is_not_provisional(self):
        verdict, block = block_of(current_events(STABLE + [1.0]), mid(11))

        assert verdict["lineage"]["processing_id"] == CURRENT_LINEAGE
        assert block["lineage"] == {
            "is_current": True,
            "stale_context": 0,
            "covered": 11,
            "algorithm_version": 2,
        }
        assert block["provisional"] is False
        assert block["statement"] == f"{FIRST_ELEVEN} {UNDECLARED_TEN}"

    def test_the_block_is_provisional_exactly_when_the_ledgers_message_opens_so(self):
        """The ledger opens its message with a sentence in the same two cases;
        the block never drops it and never adds one."""
        stable = verdict_of(current_events(STABLE + [1.0]))
        for events, opening in (
            (redeclared_point(), "11 of the 11 evaluated acquisition slots were"),
            (
                one_stale_on_the_current_lineage(),
                "1 of the 11 evaluated acquisition slots was",
            ),
            (series_events(STABLE + [1.0]), "This assessment uses lineage "),
        ):
            verdict, block = block_of(events)
            assert verdict["message"].startswith(opening)
            assert block["provisional"] is True
        assert stable["message"].startswith("no change at motor_de_h of P-101")
        assert summarize_assessment(stable)["provisional"] is False

    def test_a_version_the_snapshots_do_not_record_is_null(self):
        verdict = verdict_of(series_events(STABLE + [1.0], algorithm_version=None))
        block = summarize_assessment(verdict)

        assert verdict["lineage"]["algorithm_version"] is None
        assert block["lineage"]["algorithm_version"] is None
        DiagnosisAssetHistory(**block)


# ---------------------------------------------------------------------------
# The place of the diagnosed record
# ---------------------------------------------------------------------------

LATEST_AT = "2026-05-18T09:00:00+01:00"


class TestThisRecord:
    """Twenty weekly acquisitions: the reference is the first ten, the
    assessment lists the last five (16 to 20), the latest is the twentieth."""

    @staticmethod
    def block(measurement_id: Optional[str]) -> dict[str, Any]:
        verdict, block = block_of(series_events(STABLE * 2), measurement_id)
        assert verdict["observed"]["latest_measurement_id"] == mid(20)
        assert verdict["observed"]["latest_acquired_at"] == LATEST_AT == acquired(20)
        assert [
            ref["measurement_id"]
            for ref in verdict["observed"]["measurement_ids_assessed"]
        ] == [mid(i) for i in range(16, 21)]
        return block

    def test_the_latest_acquisition_adds_no_sentence(self):
        block = self.block(mid(20))

        assert block["this_record"] == "latest"
        assert block["statement"] == (
            "The asset history classifies measurement point motor_de_h of asset "
            "P-101 as no_change over 10 acquisition(s) after a reference of 10. "
            f"{OTHER_LINEAGE} {UNDECLARED_TEN}"
        )

    def test_an_earlier_acquisition(self):
        block = self.block(mid(17))

        assert block["this_record"] == "earlier"
        assert block["statement"].endswith(
            UNDECLARED_TEN + " The diagnosed record is an earlier acquisition of "
            "this history, which describes the point up to its latest assessed "
            f"acquisition, acquired at {LATEST_AT}."
        )

    @pytest.mark.parametrize(
        "measurement_id",
        [mid(3), mid(12), "f" * 16],
        ids=["a reference acquisition", "an older one", "a record not held"],
    )
    def test_a_record_the_assessment_does_not_list(self, measurement_id):
        block = self.block(measurement_id)

        assert block["this_record"] == "not_among_assessed"
        assert block["statement"].endswith(
            UNDECLARED_TEN + " The diagnosed record is not among the acquisitions "
            "this assessment lists; the history describes the point up to its "
            f"latest assessed acquisition, acquired at {LATEST_AT}."
        )

    def test_a_signal_without_a_measurement_id(self):
        block = self.block(None)

        assert block["this_record"] == "not_identified"
        assert block["statement"].endswith(
            UNDECLARED_TEN + " The diagnosed record carries no measurement id, so "
            "it is not placed in the history, which describes the point up to its "
            f"latest assessed acquisition, acquired at {LATEST_AT}."
        )

    def test_the_time_given_is_that_of_the_latest_assessed_acquisition(self):
        """An acquisition the ledger leaves out as not comparable is recorded
        later than the latest assessed one: the sentence gives the time of the
        assessed one and does not call it the latest recorded."""
        events = series_events(STABLE * 2)
        events += [
            measurement_event(21, unit="mm/s"),
            snapshot_event(21, rms=1.0, unit="mm/s"),
        ]
        verdict, block = block_of(events, mid(17))

        assert verdict["comparability"]["non_comparable"] == 1
        assert verdict["observed"]["latest_measurement_id"] == mid(20)
        assert acquired(21) > LATEST_AT
        assert block["this_record"] == "earlier"
        assert block["statement"].endswith(f"acquired at {LATEST_AT}.")
        assert "latest recorded" not in block["statement"]
        assert "latest assessed acquisition" in block["statement"]

    def test_the_place_changes_nothing_else(self):
        latest = self.block(mid(20))
        for measurement_id in (mid(17), mid(3), None):
            other = self.block(measurement_id)
            for key in KEYS:
                if key not in ("this_record", "statement"):
                    assert other[key] == latest[key], key


# ---------------------------------------------------------------------------
# Bearing labels: the ledger's facts and one word for them
# ---------------------------------------------------------------------------

RELATIVE = "reference_relative"
YES_NO = (True, False)
#: A fact that is given and holds, given and does not hold, or not given.
ANY = (True, False, None)
#: What the ledger can say of the indicator ``envelope_<label>``; None when it
#: classified none.
ENVELOPES = (
    "no_change",
    "isolated_episode",
    "unconfirmed_single_acquisition",
    "persistent_change",
    None,
)
CHANGED_OR_NONE = ENVELOPES[1:]

#: The word for every combination of the facts, written from the definition.
#: Each line gives, for one or several values of each fact, the word: basis,
#: classification, supported in the reference, supported in the last k
#: acquisitions, tested in every reference acquisition, tested in every one of
#: the last k, classification of the envelope indicator. ``None`` is a fact not
#: given.
PATTERN_TABLE: list[tuple[Any, ...]] = [
    # No change, supported in none of the last acquisitions: absent only when
    # every one of them tested the line.
    (RELATIVE, "no_change", YES_NO, False, ANY, True, ENVELOPES, "absent"),
    (
        RELATIVE,
        "no_change",
        YES_NO,
        False,
        ANY,
        (False, None),
        ENVELOPES,
        "not_assessed",
    ),
    # No change, supported in the last acquisitions: stable only when the
    # reference showed the line and its envelope indicator did not change.
    (RELATIVE, "no_change", True, True, ANY, ANY, "no_change", "stable"),
    (RELATIVE, "no_change", True, True, ANY, ANY, CHANGED_OR_NONE, "unconfirmed"),
    (RELATIVE, "no_change", False, True, ANY, ANY, ENVELOPES, "unconfirmed"),
    # A persistent change: increasing when the reference showed the line,
    # emerging only when every reference acquisition tested the line and none
    # supported it.
    (RELATIVE, "persistent_change", True, YES_NO, ANY, ANY, ENVELOPES, "increasing"),
    (RELATIVE, "persistent_change", False, YES_NO, True, ANY, ENVELOPES, "emerging"),
    (
        RELATIVE,
        "persistent_change",
        False,
        YES_NO,
        (False, None),
        ANY,
        ENVELOPES,
        "unconfirmed",
    ),
    (
        RELATIVE,
        ("unconfirmed_single_acquisition", "isolated_episode"),
        YES_NO,
        YES_NO,
        ANY,
        ANY,
        ENVELOPES,
        "unconfirmed",
    ),
    # Evidence the ledger did not classify.
    ("legacy", None, None, YES_NO, None, ANY, ENVELOPES, "not_classified"),
    ("unavailable", None, YES_NO, YES_NO, ANY, ANY, ENVELOPES, "not_classified"),
]


def expand(line: tuple[Any, ...]) -> list[tuple[Any, ...]]:
    """Every combination one line of the table stands for."""
    *facts, _ = line
    choices = [fact if isinstance(fact, tuple) else (fact,) for fact in facts]
    return list(itertools.product(*choices))


EXPECTED_PATTERN: dict[tuple[Any, ...], str] = {}
for _line in PATTERN_TABLE:
    for _key in expand(_line):
        assert _key not in EXPECTED_PATTERN, _key
        EXPECTED_PATTERN[_key] = _line[-1]

K = 5
REFERENCE_COUNT = 10


def word_of(key: tuple[Any, ...]) -> str:
    """The module's word for one combination, with counts that stand for it:
    seven or two acquisitions for a fact that holds, zero for one that does
    not, three of the last five tested for a line not tested in all of them,
    and nine of the ten reference acquisitions for a reference not tested in
    all of them."""
    basis, classification, in_reference, in_last, tested_before, all_tested, env = key
    return bearing_line_pattern(
        basis,
        classification,
        None if in_reference is None else (7 if in_reference else 0),
        2 if in_last else 0,
        reference_count=REFERENCE_COUNT,
        k=K,
        tested_in_last_k=None if all_tested is None else (K if all_tested else 3),
        reference_tested=(
            None if tested_before is None else (REFERENCE_COUNT if tested_before else 9)
        ),
        envelope_classification=env,
    )


def key_of(row: dict[str, Any]) -> tuple[Any, ...]:
    """The combination a row of the block stands for."""
    reference = row["reference_present"]
    tested_before = row["reference_tested"]
    return (
        row["basis"],
        row["classification"],
        None if reference is None else reference > 0,
        row["present_in_last_k"] > 0,
        None if tested_before is None else tested_before == row["reference_count"],
        row["tested_in_last_k"] == row["k"],
        row["envelope_classification"],
    )


def expected_pattern(row: dict[str, Any]) -> str:
    return EXPECTED_PATTERN[key_of(row)]


def in_reference_and(loud: set[int]):
    """BPFO supported and quiet in the ten reference acquisitions, supported
    and loud in the acquisitions *loud*, absent elsewhere."""

    def bearing_of(index: int) -> dict[str, Any]:
        if index <= 10:
            return state_block(BPFO=("supported", 0.5))
        if index in loud:
            return state_block(BPFO=("supported", 5.0))
        return state_block()

    return bearing_of


def not_tested_in(indices: set[int]):
    """``bearing_of``: every label absent, and BPFO recorded as not testable
    in the acquisitions *indices*."""

    def bearing_of(index: int) -> dict[str, Any]:
        if index in indices:
            return state_block(BPFO=("not_testable", 0.4))
        return state_block()

    return bearing_of


def untested_reference_then_loud(index: int) -> dict[str, Any]:
    """BPFO not testable in the ten reference acquisitions, then supported and
    loud in four of the last five."""
    if index <= 10:
        return state_block(BPFO=("not_testable", 0.4))
    if index in (16, 18, 19, 20):
        return state_block(BPFO=("supported", 5.0))
    return state_block()


def one_untested_reference_then_loud(index: int) -> dict[str, Any]:
    """BPFO not testable in one of the ten reference acquisitions (at the
    envelope amplitude :func:`state_block` gives it, so the band is the same),
    then supported and loud in four of the last five."""
    if index == 4:
        return state_block(BPFO=("not_testable", 0.5))
    if index in (16, 18, 19, 20):
        return state_block(BPFO=("supported", 5.0))
    return state_block()


def supported_once_then_loud_without_support(index: int) -> dict[str, Any]:
    """BPFO supported and quiet in the reference and in acquisition 16; in the
    last four its envelope amplitude is far above the band while its line is
    not supported, so the envelope indicator changes and the evidence does
    not."""
    if index <= 10 or index == 16:
        return state_block(BPFO=("supported", 0.5))
    if index >= 17:
        return state_block(BPFO=("unconfirmed", 5.0))
    return state_block()


def row_facts(
    basis: str,
    classification: Optional[str],
    reference: tuple[Optional[int], Optional[int]],
    last: tuple[int, int],
    relative: tuple[Optional[int], Optional[int]],
    latest: Optional[bool],
    envelope: Optional[str],
    pattern: str,
) -> dict[str, Any]:
    """The typed facts of one row: *reference* is (supported, tested) out of
    the ten reference acquisitions, *last* the same out of the last five, and
    *relative* is (above the reference band, compared)."""
    return {
        "basis": basis,
        "classification": classification,
        "reference_present": reference[0],
        "reference_tested": reference[1],
        "present_in_last_k": last[0],
        "tested_in_last_k": last[1],
        "relative_present_in_last_k": relative[0],
        "relative_k": relative[1],
        "latest_relative_present": latest,
        "envelope_classification": envelope,
        "pattern": pattern,
    }


SINGLE = "unconfirmed_single_acquisition"

#: name -> (events, the typed facts of the row of BPFO).
LINE_SCENARIOS = {
    "present in the reference and unchanged": (
        current_events(
            STABLE * 2, bearing_of=supported_at(set(range(1, 21)), envelope=0.5)
        ),
        row_facts(
            RELATIVE,
            "no_change",
            (10, 10),
            (5, 5),
            (0, 5),
            False,
            "no_change",
            "stable",
        ),
    ),
    "absent in the reference and persistent now": (
        current_events(STABLE * 2, bearing_of=supported_at({16, 18, 19, 20})),
        row_facts(
            RELATIVE,
            "persistent_change",
            (0, 10),
            (4, 5),
            (4, 5),
            True,
            "persistent_change",
            "emerging",
        ),
    ),
    "present in the reference and persistently above its band": (
        current_events(STABLE * 2, bearing_of=in_reference_and({18, 19, 20})),
        row_facts(
            RELATIVE,
            "persistent_change",
            (10, 10),
            (3, 5),
            (3, 5),
            True,
            "persistent_change",
            "increasing",
        ),
    ),
    "persistent in a run that ended before the latest acquisition": (
        current_events(STABLE * 2, bearing_of=supported_at({16, 17, 18})),
        row_facts(
            RELATIVE,
            "persistent_change",
            (0, 10),
            (3, 5),
            (3, 5),
            False,
            "isolated_episode",
            "emerging",
        ),
    ),
    "in the latest acquisition only": (
        current_events(STABLE * 2, bearing_of=supported_at({20})),
        row_facts(
            RELATIVE, SINGLE, (0, 10), (1, 5), (1, 5), True, SINGLE, "unconfirmed"
        ),
    ),
    "in one earlier acquisition only": (
        current_events(STABLE * 2, bearing_of=supported_at({18})),
        row_facts(
            RELATIVE,
            "isolated_episode",
            (0, 10),
            (1, 5),
            (1, 5),
            False,
            "isolated_episode",
            "unconfirmed",
        ),
    ),
    "in the reference, above its band in the latest only": (
        current_events(STABLE * 2, bearing_of=in_reference_and({20})),
        row_facts(
            RELATIVE, SINGLE, (10, 10), (1, 5), (1, 5), True, SINGLE, "unconfirmed"
        ),
    ),
    "in the reference, above its band in one earlier acquisition only": (
        current_events(STABLE * 2, bearing_of=in_reference_and({18})),
        row_facts(
            RELATIVE,
            "isolated_episode",
            (10, 10),
            (1, 5),
            (1, 5),
            False,
            "isolated_episode",
            "unconfirmed",
        ),
    ),
    "supported now, not in the reference, not above the band": (
        current_events(
            STABLE * 2, bearing_of=supported_at(set(range(11, 21)), envelope=0.5)
        ),
        row_facts(
            RELATIVE,
            "no_change",
            (0, 10),
            (5, 5),
            (0, 5),
            False,
            "no_change",
            "unconfirmed",
        ),
    ),
    "in the reference and now, with a changed envelope indicator": (
        current_events(STABLE * 2, bearing_of=supported_once_then_loud_without_support),
        row_facts(
            RELATIVE,
            "no_change",
            (10, 10),
            (1, 5),
            (0, 5),
            False,
            "persistent_change",
            "unconfirmed",
        ),
    ),
    "in the reference, not in the last acquisitions": (
        current_events(STABLE * 2, bearing_of=in_reference_and(set())),
        row_facts(
            RELATIVE,
            "no_change",
            (10, 10),
            (0, 5),
            (0, 5),
            False,
            "no_change",
            "absent",
        ),
    ),
    "never supported": (
        current_events(STABLE * 2),
        row_facts(
            RELATIVE, "no_change", (0, 10), (0, 5), (0, 5), False, "no_change", "absent"
        ),
    ),
    "two of the last acquisitions hold no bearing block": (
        current_events(
            STABLE * 2, bearing_of=lambda i: None if i in (17, 18) else state_block()
        ),
        row_facts(
            RELATIVE, "no_change", (0, 10), (0, 3), (0, 3), False, None, "not_assessed"
        ),
    ),
    "one of the last acquisitions could not test the line": (
        current_events(STABLE * 2, bearing_of=not_tested_in({19})),
        row_facts(
            RELATIVE,
            "no_change",
            (0, 10),
            (0, 4),
            (0, 5),
            False,
            "no_change",
            "not_assessed",
        ),
    ),
    "persistent now, with a reference that could not test the line": (
        current_events(STABLE * 2, bearing_of=untested_reference_then_loud),
        row_facts(
            RELATIVE,
            "persistent_change",
            (0, 0),
            (4, 5),
            (4, 5),
            True,
            "persistent_change",
            "unconfirmed",
        ),
    ),
    "persistent now, with one reference acquisition that could not test the line": (
        current_events(STABLE * 2, bearing_of=one_untested_reference_then_loud),
        row_facts(
            RELATIVE,
            "persistent_change",
            (0, 9),
            (4, 5),
            (4, 5),
            True,
            "persistent_change",
            "unconfirmed",
        ),
    ),
    "recorded on an earlier lineage": (
        series_events(
            STABLE * 2,
            bearing_of=lambda i: (
                state_block(BPFO=("supported", 5.0)) if i >= 18 else state_block()
            ),
            algorithm_version=2,
        ),
        row_facts(
            "legacy",
            None,
            (None, None),
            (3, 5),
            (None, None),
            None,
            "persistent_change",
            "not_classified",
        ),
    ),
    "latest capture not comparable": (
        current_events(
            STABLE * 2,
            bearing_of=supported_at({18, 19, 20}),
            capture_of=lambda i: (10000.0, 40000) if i == 20 else (10000.0, 20000),
        ),
        row_facts(
            "unavailable",
            None,
            (0, 10),
            (3, 5),
            (None, None),
            None,
            None,
            "not_classified",
        ),
    ),
}


class TestBearingLines:
    @pytest.mark.parametrize("name", list(LINE_SCENARIOS))
    def test_the_row_is_the_ledgers_facts_and_the_word(self, name):
        events, expected = LINE_SCENARIOS[name]
        verdict, block = block_of(events)
        evidence = verdict["assessed"]["evidence"]["BPFO"]
        presence = verdict["observed"]["evidence_presence"]["BPFO"]
        relative = presence["relative_presence"]
        envelope = verdict["derived"]["per_indicator"].get("envelope_BPFO", {})
        row = line(block)

        assert {key: row[key] for key in expected} == expected
        assert row == {
            "label": "BPFO",
            "basis": evidence["basis"],
            "classification": evidence["classification"],
            "reference_present": presence["reference_present"],
            "reference_tested": presence["reference_tested"],
            "reference_count": verdict["reference"]["count"],
            "present_in_last_k": evidence["present_in_last_k"],
            "tested_in_last_k": presence["tested_in_last_k"],
            "k": evidence["k"],
            "relative_present_in_last_k": evidence["relative_present_in_last_k"],
            "relative_k": evidence["relative_k"],
            "latest_relative_present": None if relative is None else relative[-1],
            "envelope_classification": envelope.get("classification"),
            "criterion": evidence["criterion"],
            "pattern": expected["pattern"],
        }
        assert (row["reference_count"], row["k"]) == (10, 5)

    @pytest.mark.parametrize("name", list(LINE_SCENARIOS))
    def test_the_word_follows_from_the_fields_of_its_own_row(self, name):
        events, _ = LINE_SCENARIOS[name]
        _, block = block_of(events)

        assert [row["label"] for row in block["bearing_lines"]] == [
            "BPFO",
            "BPFI",
            "BSF",
            "FTF",
        ]
        for row in block["bearing_lines"]:
            assert row["pattern"] == expected_pattern(row), row
            assert row["pattern"] == bearing_line_pattern(
                row["basis"],
                row["classification"],
                row["reference_present"],
                row["present_in_last_k"],
                reference_count=row["reference_count"],
                k=row["k"],
                tested_in_last_k=row["tested_in_last_k"],
                reference_tested=row["reference_tested"],
                envelope_classification=row["envelope_classification"],
            )

    def test_the_scenarios_reach_every_word_and_every_line_of_the_table(self):
        reached = set()
        for events, _ in LINE_SCENARIOS.values():
            _, block = block_of(events)
            reached |= {key_of(row) for row in block["bearing_lines"]}
        assert {EXPECTED_PATTERN[key] for key in reached} == set(PATTERNS)
        for table_line in PATTERN_TABLE:
            assert reached & set(expand(table_line)), table_line

    def test_the_table_gives_one_word_to_every_combination(self):
        """Nothing is left to a default: every classification of the ledger
        with every value of every fact is a key of the table."""
        classified = set(
            itertools.product(
                [RELATIVE], CLASSIFICATIONS, YES_NO, YES_NO, ANY, ANY, ENVELOPES
            )
        )
        assert len(classified) == 720
        assert classified <= set(EXPECTED_PATTERN)
        assert {key for key in EXPECTED_PATTERN if key[0] == RELATIVE} == classified
        assert set(EXPECTED_PATTERN.values()) == set(PATTERNS)

    @pytest.mark.parametrize("table_line", PATTERN_TABLE, ids=lambda entry: entry[-1])
    def test_every_line_of_the_table(self, table_line):
        for key in expand(table_line):
            assert word_of(key) == table_line[-1], key

    def test_a_line_some_acquisition_did_not_test_is_never_absent(self):
        """The middle acquisitions hold no bearing block, or one records the
        line as not testable: the line is supported in none of the last five,
        and the word says it was not assessed, not that it is absent."""
        for name in (
            "two of the last acquisitions hold no bearing block",
            "one of the last acquisitions could not test the line",
        ):
            verdict, block = block_of(LINE_SCENARIOS[name][0])
            row = line(block)
            assert row["classification"] == "no_change"
            assert row["present_in_last_k"] == 0
            assert row["tested_in_last_k"] < row["k"]
            assert row["pattern"] == "not_assessed"
        no_block = block_of(
            LINE_SCENARIOS["two of the last acquisitions hold no bearing block"][0]
        )[1]
        assert {row["pattern"] for row in no_block["bearing_lines"]} == {"not_assessed"}
        one_untested = block_of(
            LINE_SCENARIOS["one of the last acquisitions could not test the line"][0]
        )[1]
        assert [row["pattern"] for row in one_untested["bearing_lines"]] == [
            "not_assessed",
            "absent",
            "absent",
            "absent",
        ]

    def test_absent_needs_every_one_of_the_last_acquisitions_tested(self):
        for tested in (0, 1, 4, None):
            assert (
                bearing_line_pattern(
                    RELATIVE,
                    "no_change",
                    0,
                    0,
                    reference_count=10,
                    k=5,
                    tested_in_last_k=tested,
                    reference_tested=10,
                    envelope_classification="no_change",
                )
                == "not_assessed"
            )
        for scanned in (None, 0):
            assert (
                bearing_line_pattern(
                    RELATIVE,
                    "no_change",
                    0,
                    0,
                    reference_count=10,
                    k=scanned,
                    tested_in_last_k=0,
                    reference_tested=10,
                    envelope_classification="no_change",
                )
                == "not_assessed"
            )

    def test_emerging_does_not_say_the_latest_acquisition_is_above_the_band(self):
        """A run of three that ended two acquisitions ago is a persistent
        change for the ledger; the row says what the latest one holds."""
        name = "persistent in a run that ended before the latest acquisition"
        verdict, block = block_of(LINE_SCENARIOS[name][0])
        row = line(block)

        assert verdict["observed"]["evidence_presence"]["BPFO"][
            "relative_presence"
        ] == [
            True,
            True,
            True,
            False,
            False,
        ]
        assert row["pattern"] == "emerging"
        assert row["latest_relative_present"] is False

    def test_emerging_needs_every_reference_acquisition_tested(self):
        """A reference that did not test the line in every acquisition cannot
        show that the line is new; neither can one whose size is not given."""

        def word(reference_count: Any, reference_tested: Any) -> str:
            return bearing_line_pattern(
                RELATIVE,
                "persistent_change",
                0,
                4,
                reference_count=reference_count,
                k=5,
                tested_in_last_k=5,
                reference_tested=reference_tested,
                envelope_classification="persistent_change",
            )

        for count in (3, 10):
            assert word(count, count) == "emerging"
            for tested in (0, 1, count - 1, count + 1, None, True):
                assert word(count, tested) == "unconfirmed", (count, tested)
        for count in (None, 0, True, "10", 10.0):
            for tested in (0, 10, None):
                assert word(count, tested) == "unconfirmed", (count, tested)

    def test_a_reference_of_three_with_one_acquisition_that_did_not_test_the_line(
        self,
    ):
        """A declared baseline of three acquisitions, a persistent change now
        and a line the reference never supported: the line is emerging when
        all three tested it, and unconfirmed when one of them could not."""

        def events(untested: set[int]) -> list[dict[str, Any]]:
            def bearing_of(index: int) -> dict[str, Any]:
                if index in untested:
                    return state_block(BPFO=("not_testable", 0.5))
                if index in (16, 18, 19, 20):
                    return state_block(BPFO=("supported", 5.0))
                return state_block()

            return current_events(STABLE * 2, bearing_of=bearing_of) + [
                baseline_event([1, 2, 3])
            ]

        rows = {}
        for name, untested in (("all tested", set()), ("one not tested", {2})):
            verdict, block = block_of(events(untested))
            assert verdict["reference"]["kind"] == "declared_baseline"
            rows[name] = line(block)
            assert (
                rows[name]["basis"],
                rows[name]["classification"],
                rows[name]["reference_present"],
                rows[name]["reference_count"],
            ) == (RELATIVE, "persistent_change", 0, 3)
        assert rows["all tested"]["reference_tested"] == 3
        assert rows["all tested"]["pattern"] == "emerging"
        assert rows["one not tested"]["reference_tested"] == 2
        assert rows["one not tested"]["pattern"] == "unconfirmed"
        assert rows["one not tested"]["criterion"] == rows["all tested"]["criterion"]

    def test_the_word_reads_no_count_beyond_zero_or_all(self):
        """No threshold: a count is read as zero or not, or as all or not. One
        acquisition or several give the same word."""
        for classification in ("no_change", "persistent_change"):
            words = {
                bearing_line_pattern(
                    RELATIVE,
                    classification,
                    reference,
                    last,
                    reference_count=10,
                    k=5,
                    tested_in_last_k=5,
                    reference_tested=tested,
                    envelope_classification="no_change",
                )
                for reference in (1, 3, 10)
                for last in (1, 3, 5)
                for tested in (1, 3, 10)
            }
            assert len(words) == 1
        emerging = {
            bearing_line_pattern(
                RELATIVE,
                "persistent_change",
                0,
                last,
                reference_count=count,
                k=5,
                tested_in_last_k=5,
                reference_tested=count,
                envelope_classification=None,
            )
            for last in (1, 3, 5)
            for count in (3, 6, 10)
        }
        assert emerging == {"emerging"}

    @pytest.mark.parametrize(
        "facts",
        [
            (RELATIVE, "no_change", None, 3),
            (RELATIVE, "no_change", 3, None),
            (RELATIVE, "persistent_change", True, 3),
            (RELATIVE, None, 3, 3),
            (RELATIVE, "a classification of a later version", 3, 3),
            ("a basis of a later version", "no_change", 3, 3),
        ],
    )
    def test_incomplete_or_unknown_facts_are_not_classified(self, facts):
        word = bearing_line_pattern(
            *facts,
            reference_count=10,
            k=5,
            tested_in_last_k=5,
            reference_tested=10,
            envelope_classification="no_change",
        )
        assert word == "not_classified"

    def test_evidence_that_is_not_classified_is_never_a_negative_word(self):
        for name in ("recorded on an earlier lineage", "latest capture not comparable"):
            _, block = block_of(LINE_SCENARIOS[name][0])
            row = line(block)
            assert row["present_in_last_k"] == 3
            assert row["classification"] is None
            assert row["pattern"] == "not_classified"
            assert row["criterion"]
        legacy = line(block_of(LINE_SCENARIOS["recorded on an earlier lineage"][0])[1])
        assert legacy["criterion"].startswith("legacy, algorithm version 2:")


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------

SOURCE = Path(history_summary.__file__).read_text(encoding="utf-8")


class TestTheModule:
    def test_it_reads_no_file_no_ledger_no_clock_and_no_signal(self):
        tree = ast.parse(SOURCE)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add("." * node.level + (node.module or ""))
        assert imported == {"__future__", "typing", ".assessment"}
        called = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert not called & {"open", "print", "exec", "eval", "__import__"}

    def test_it_names_no_grade_of_the_evidence_strength(self):
        tree = ast.parse(SOURCE)
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        texts = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
        ]
        assert texts
        for text in texts:
            assert re.search(r"\b(?:weak|moderate|strong)\b", text) is None, text

    def test_it_is_ascii(self):
        assert SOURCE.isascii()

    def test_the_same_verdict_gives_the_same_block(self):
        verdict = verdict_of(current_events(STABLE * 2, bearing_of=supported_at({20})))
        assert summarize_assessment(verdict, measurement_id=mid(20)) == (
            summarize_assessment(copy.deepcopy(verdict), measurement_id=mid(20))
        )
