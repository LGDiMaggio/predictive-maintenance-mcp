"""The diagnosis and the report give the same recommendations, from one author.

``advisory.advisory_entries`` writes the recommendations of one acquisition.
``diagnose_vibration`` shows their actions and ``generate_diagnostic_report``
the whole entries, so for the same input the two cannot disagree. Each entry
also carries what kind of action it is and what its urgency rests on, which
no caller sees.

The grid below covers every ISO outcome, bearing claim and anomaly outcome,
with an exact expected list per part, so an entry that is added, dropped,
moved or reclassified fails here.
"""

import itertools
import logging
import re

import pytest

from _t2_matrix import CASES, store, t2_sandbox  # noqa: F401  (fixture)
from predictive_maintenance_mcp.decision_support.advisory import (
    advisory_entries,
    build_advisory,
    collect_statements,
)
from predictive_maintenance_mcp.decision_support.diagnosis_pipeline import (
    _bearing_check,
    _synthesize_diagnosis,
)
from predictive_maintenance_mcp.decision_support.recommendations import ACTION_CLASSES
from predictive_maintenance_mcp.decision_support.statements import STATEMENTS
from predictive_maintenance_mcp.diagnostics.bearing_claims import claim_actions
from predictive_maintenance_mcp.diagnostics.iso20816 import THRESHOLD_PROVENANCE
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository
from test_advisory import (
    _anomaly,
    _bearing_faults,
    _diagnosis,
    _iso_assessed,
    _iso_refused,
    _not_in_catalog_check,
)
from test_diagnosis_shaft_order_line import one_x_sentence, two_x_sentence
from test_recommendations import (
    APPROVED_ZONES,
    DECIDED_BY,
    STOP_OR_REPLACE,
    TIME_LIMIT,
)

EVIDENCE = "evidence_acquisition"
NOT_COMPUTED = {"status": "not_computed", "reason": "why", "remedy": "Do this."}

ISO = {"refused": _iso_refused(), **{z: _iso_assessed(zone=z) for z in "ABCD"}}
BEARING = {
    "not requested": (None, _bearing_check("not_requested")),
    "not computed": (None, _not_in_catalog_check()),
    "single record": (_bearing_faults(), _bearing_check("assessed")),
    "several types": (
        _bearing_faults(supported=("BPFO", "BPFI")),
        _bearing_check("assessed"),
    ),
    "inconclusive": (
        _bearing_faults(supported=(), unconfirmed=("BPFI",)),
        _bearing_check("assessed"),
    ),
    "no indication": (_bearing_faults(supported=()), _bearing_check("assessed")),
}
ANOMALY = {
    "no model": None,
    "not computed": NOT_COMPUTED,
    "Healthy": _anomaly("Healthy", 0.0),
    "Suspicious": _anomaly("Suspicious", 0.2),
    "Faulty": _anomaly("Faulty", 0.5),
}
GRID = list(itertools.product(ISO, BEARING, ANOMALY))

#: The two approved texts after an anomaly label.
LABEL_ACTIONS = {
    "Faulty": (
        "The anomaly model labels this signal 'Faulty' because many of its segments "
        "fall outside the pattern it learned. The label does not identify a fault, and "
        "a sound machine can get it too. Check whether speed, load or sensor mounting "
        "changed since training; if not, investigate the cause."
    ),
    "Suspicious": (
        "The anomaly model labels this signal 'Suspicious' because some of its "
        "segments fall outside the pattern it learned. The label does not identify a "
        "fault, and a sound machine can get it too. Check whether speed, load or "
        "sensor mounting changed since training; if not, measure more often."
    ),
}
OPTIONAL_MODEL = (
    "To add an anomaly-model check, run the same tool again with anomaly_model_name "
    "set to a model trained on healthy signals from this machine; "
    "train_anomaly_model trains one."
)


def expected_entries(iso: str, bearing: str, anomaly: str) -> list[tuple]:
    """(action, urgency, class, basis) of each entry, in order."""
    if iso == "refused":
        entries = [(ISO[iso]["remedy"], "medium", EVIDENCE, ISO[iso]["reason"])]
    else:
        action, urgency, _, action_class, basis = APPROVED_ZONES[iso]
        entries = [(action, urgency, action_class, basis)]

    faults, check = BEARING[bearing]
    if faults:
        entries += [(a, "medium", EVIDENCE, None) for a in claim_actions(faults)]
    elif check["status"] == "not_computed":
        entries.append((check["remedy"], "medium", EVIDENCE, check["reason"]))

    if anomaly == "no model":
        entries.append((OPTIONAL_MODEL, "low", EVIDENCE, None))
    elif anomaly == "not computed":
        entries.append(
            (NOT_COMPUTED["remedy"], "low", EVIDENCE, NOT_COMPUTED["reason"])
        )
    elif anomaly in LABEL_ACTIONS:
        entries.append((LABEL_ACTIONS[anomaly], "low", EVIDENCE, None))
    return entries


def entries_of(iso: str, bearing: str, anomaly: str) -> list:
    faults, check = BEARING[bearing]
    return advisory_entries(ISO[iso], faults, check, ANOMALY[anomaly])


def report_of(iso: str, bearing: str, anomaly: str) -> dict:
    faults, check = BEARING[bearing]
    return build_advisory(
        _diagnosis(
            iso=ISO[iso],
            bearing_faults=faults,
            bearing_check=check,
            anomaly=ANOMALY[anomaly],
        )
    )


def diagnosis_actions(iso: str, bearing: str, anomaly: str) -> list[str]:
    faults, check = BEARING[bearing]
    _, _, actions = _synthesize_diagnosis(
        fft_summary={"peak_frequency_hz": 157.0},
        psd_summary={},
        stft_summary={},
        bearing_faults=faults,
        bearing_check=check,
        iso_severity=ISO[iso],
        anomaly=ANOMALY[anomaly],
        rpm=1500.0,
    )
    return actions


class TestOneAuthor:
    @pytest.mark.parametrize(("iso", "bearing", "anomaly"), GRID)
    def test_each_entry_has_its_urgency_class_and_basis(self, iso, bearing, anomaly):
        assert [
            (e.action, e.urgency, e.action_class, e.urgency_basis)
            for e in entries_of(iso, bearing, anomaly)
        ] == expected_entries(iso, bearing, anomaly)

    @pytest.mark.parametrize(("iso", "bearing", "anomaly"), GRID)
    def test_the_diagnosis_and_the_report_show_the_same_list(
        self, iso, bearing, anomaly
    ):
        actions = [e[0] for e in expected_entries(iso, bearing, anomaly)]
        report = report_of(iso, bearing, anomaly)["recommendations"]

        assert diagnosis_actions(iso, bearing, anomaly) == actions
        assert [r["action"] for r in report] == actions
        assert [r["urgency"] for r in report] == [
            e[1] for e in expected_entries(iso, bearing, anomaly)
        ]

    def test_the_class_and_the_basis_reach_no_caller(self):
        for case in GRID:
            for rec in report_of(*case)["recommendations"]:
                assert list(rec) == [
                    "action",
                    "urgency",
                    "description",
                    "motivation",
                    "evidence",
                ]


#: What the server's own remedies say they replace: a stored signal or model.
REPLACES_A_FILE = (
    "because a re-load replaces the stored entry",
    "passing overwrite=True to replace it under the same name",
)


class TestNoEntryDecidesForTheReader:
    @pytest.mark.parametrize(("iso", "bearing", "anomaly"), GRID)
    def test_a_stop_is_raised_only_by_an_operational_decision(
        self, iso, bearing, anomaly
    ):
        for entry in entries_of(iso, bearing, anomaly):
            text = f"{entry.action} {entry.description}"
            for phrase in REPLACES_A_FILE:
                text = text.replace(phrase, "")
            assert entry.action_class in ACTION_CLASSES
            assert TIME_LIMIT.search(text) is None, text
            if entry.action_class == "operational_decision":
                assert entry.action.endswith(DECIDED_BY)
            else:
                assert STOP_OR_REPLACE.search(text) is None, text

    def test_only_zone_d_raises_an_operational_decision(self):
        raised = {
            iso
            for iso, bearing, anomaly in GRID
            for entry in entries_of(iso, bearing, anomaly)
            if entry.action_class == "operational_decision"
        }
        assert raised == {"D"}


class TestTheReportAfterAnAnomalyLabel:
    @pytest.mark.parametrize("health", ["Faulty", "Suspicious"])
    def test_the_entry_says_what_the_label_rests_on(self, health):
        advisory = report_of("A", "not requested", health)
        statement = advisory["anomaly"]["statement"]

        assert advisory["recommendations"][-1] == {
            "action": LABEL_ACTIONS[health],
            "urgency": "low",
            "description": (
                "This label is reported, not counted in the evidence strength."
            ),
            "motivation": statement,
            "evidence": [statement],
        }

    def test_a_healthy_label_adds_no_entry(self):
        assert len(report_of("A", "not requested", "Healthy")["recommendations"]) == 1


def _report_with_peak(peak_hz: float, rpm: float = 1500.0) -> dict:
    diagnosis = _diagnosis(iso=_iso_assessed(zone="A"))
    diagnosis["fft_summary"]["peak_frequency_hz"] = peak_hz
    diagnosis["rpm"] = rpm
    return build_advisory(diagnosis)


class TestTheReportStatesTheShaftOrderLine:
    @pytest.mark.parametrize(
        ("peak_hz", "sentence"),
        [(25.0, one_x_sentence("1.00")), (50.0, two_x_sentence("2.00"))],
    )
    def test_right_after_the_dominant_frequency(self, peak_hz, sentence):
        statements = _report_with_peak(peak_hz)["evidence"]["statements"]
        dominant = STATEMENTS["report_dominant_frequency"].format(peak_hz=peak_hz)

        assert statements[-2:] == [dominant, sentence]
        assert sentence in collect_statements(_report_with_peak(peak_hz))

    @pytest.mark.parametrize("peak_hz", [22.5, 27.5, 37.5, 47.5, 52.5, 75.0])
    def test_not_at_the_window_edges_or_outside(self, peak_hz):
        statements = _report_with_peak(peak_hz)["evidence"]["statements"]
        assert statements[-1] == STATEMENTS["report_dominant_frequency"].format(
            peak_hz=peak_hz
        )

    @pytest.mark.parametrize("rpm", [0.0, None])
    def test_not_without_a_shaft_speed(self, rpm):
        statements = _report_with_peak(25.0, rpm=rpm)["evidence"]["statements"]
        assert statements[-1].startswith("Dominant frequency")


class TestTheReportReturnsTheThresholdNote:
    @pytest.mark.parametrize("zone", ["A", "B", "C", "D"])
    def test_right_after_the_iso_statement(self, zone):
        advisory = report_of(zone, "not requested", "no model")
        statements = collect_statements(advisory)

        position = statements.index(advisory["iso"]["statement"])
        assert statements[position + 1] == THRESHOLD_PROVENANCE

    def test_not_when_the_severity_was_refused(self):
        statements = collect_statements(
            report_of("refused", "not requested", "no model")
        )
        assert THRESHOLD_PROVENANCE not in statements


@pytest.mark.asyncio
async def test_the_log_says_the_grade_follows_the_iso_zone(
    t2_sandbox, caplog  # noqa: F811  (fixture)
):
    from unittest.mock import AsyncMock

    from predictive_maintenance_mcp.mcp_tools import diagnostics_tools

    case = CASES["zone_c"]
    signal_id = store(t2_sandbox, "log_line", case)
    try:
        with caplog.at_level(logging.INFO, logger=diagnostics_tools.logger.name):
            result = await diagnostics_tools.diagnose_vibration(
                AsyncMock(), signal_id, rpm=case.rpm
            )
    finally:
        get_repository().clear_signal(signal_id)

    lines = [m for m in caplog.messages if m.startswith("Diagnosis complete")]
    assert lines == [
        f"Diagnosis complete: evidence strength {result.evidence_strength}, which "
        "follows the ISO zone"
    ]


#: Words that say how a condition changes. One pair of recordings cannot show
#: it: a change over time is judged by the ledger, from several measurements.
CHANGE_WORDS = re.compile(
    r"\b(?:stable|develop\w*|progress\w*|worsen\w*|deteriorat\w*|improv\w*"
    r"|evolv\w*|trend\w*)\b",
    re.IGNORECASE,
)
#: The uses allowed: the report says that it cannot tell.
CANNOT_TELL = re.compile(
    r"Whether this condition is new, stable, or worsening cannot be determined"
    r"|One pair of recordings does not show whether the condition is stable or "
    r"changing"
)


def change_wording(statements: dict[str, str]) -> list[str]:
    return [
        key
        for key, wording in statements.items()
        if key.startswith(("report_baseline_", "report_delta_"))
        and CHANGE_WORDS.search(CANNOT_TELL.sub("", wording))
    ]


class TestABaselineComparisonNamesNoChange:
    def test_no_statement_says_how_the_condition_changes(self):
        assert change_wording(STATEMENTS) == []
        assert CANNOT_TELL.search(STATEMENTS["report_baseline_absent"])

    def test_the_sentence_the_report_once_had_is_named(self):
        old = "The condition described above is stable, not developing."
        assert change_wording({"report_baseline_unchanged": old}) == [
            "report_baseline_unchanged"
        ]
