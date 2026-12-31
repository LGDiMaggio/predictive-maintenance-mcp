"""A bearing line from one record is reported, not counted, in the evidence strength.

A bearing in good condition can show lines at its characteristic frequencies,
so a line from one record adds no evidence point. The grade of a diagnosis
then follows the ISO zone alone:

==================  =============================  ===========================
ISO zone            grade beside a bearing finding  while the line was counted
==================  =============================  ===========================
A, B, or refused    none                            weak
C                   weak                            moderate
D                   moderate                        strong
==================  =============================  ===========================

The line itself is reported as before: its statement, its next step and its
place in the report do not depend on the grade.

Synthetic signals only. They show what the rule does, not how often a bearing
result is right.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

import test_anomaly_compatibility
from predictive_maintenance_mcp.decision_support.advisory import (
    EVIDENCE_GRADE_BOUNDS,
    EVIDENCE_POINTS,
    score_evidence_strength,
)
from predictive_maintenance_mcp.decision_support.statements import STATEMENTS
from predictive_maintenance_mcp.diagnostics.bearing_claims import (
    CLAIM_SENTENCES,
    counts_as_finding,
)
from predictive_maintenance_mcp.mcp_tools import diagnostics_tools
from predictive_maintenance_mcp.models import DiagnosisResult
from test_anomaly_compatibility import bursts, diagnose, report

#: The module-wide sandbox fixture of the compatibility tests.
sandbox = test_anomaly_compatibility.sandbox

REPO = Path(__file__).resolve().parents[1]
BEARING_SKILL = REPO / "plugin" / "skills" / "bearing-diagnosis" / "SKILL.md"

# ---------------------------------------------------------------------------
# The approved wordings
# ---------------------------------------------------------------------------

#: The last sentence of overall_diagnosis.
GRADE_SENTENCE = (
    "Combined evidence across the analyses that ran: {strength}. It counts findings, "
    "and only the ISO severity zone counts as one: bearing lines and anomaly labels "
    "are reported, not counted. It is not a probability and does not identify or "
    "confirm a fault type, and 'none' does not mean good condition."
)
#: The sentence the report shows beside the grade.
EXPLANATION = (
    "Evidence strength counts the findings of the analyses that ran, and only the ISO "
    "severity zone counts as one: bearing lines and anomaly labels are reported, not "
    "counted. It is not a confidence score, it is not a probability, and it does not "
    "identify or confirm a fault type. 'none' does not mean good condition."
)
FIELD = (
    "It counts findings, and only ISO severity zone C or D counts as one. Bearing "
    "lines and anomaly-model verdicts are reported, not counted."
)
TOOL = (
    "counts the findings of the analyses that ran, and only the ISO zone counts as "
    "one: it is not a confidence score"
)
SKILL = (
    "counts the ISO zone only, not bearing lines or anomaly labels (older servers "
    "count them): it is not a probability"
)


def plain(text: str) -> str:
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

ISO = {
    "A": {"status": "assessed", "zone": "A"},
    "B": {"status": "assessed", "zone": "B"},
    "C": {"status": "assessed", "zone": "C"},
    "D": {"status": "assessed", "zone": "D"},
    #: A zone outside A to D scores as zone D.
    "E": {"status": "assessed", "zone": "E"},
    "refused": {"status": "refused", "reason": "r", "remedy": "m"},
}
GRADE = {
    "A": "none",
    "B": "none",
    "refused": "none",
    "C": "weak",
    "D": "moderate",
    "E": "moderate",
}

#: Claims that are a finding, one per route to it.
FINDINGS = {
    "single_spectrum_evidence": {
        "level": "single_spectrum_evidence",
        "conditions": [],
    },
    "single_record": {"level": "qualified", "conditions": ["single_record"]},
    "several_types": {"level": "qualified", "conditions": ["several_types"]},
    "cage_comb_not_excluded": {
        "level": "qualified",
        "conditions": ["cage_comb_not_excluded"],
    },
    "inner_race_sideband_not_excluded": {
        "level": "qualified",
        "conditions": ["inner_race_sideband_not_excluded"],
    },
    "shaft_tests_not_run": {
        "level": "qualified",
        "conditions": ["shaft_tests_not_run"],
    },
}
LABELS = (None, "Healthy", "Suspicious", "Faulty")


def grade(zone, claim=None, label=None) -> str:
    return score_evidence_strength(
        ISO[zone],
        None if claim is None else {"claim": claim},
        None if label is None else {"overall_health": label, "anomaly_ratio": 0.5},
    )


class TestTheRule:
    def test_only_the_two_elevated_zones_have_points(self):
        assert EVIDENCE_POINTS == {"iso_zone_c": 1.0, "iso_zone_d": 2.0}
        assert EVIDENCE_GRADE_BOUNDS == (("weak", 2.0), ("moderate", 3.0))

    @pytest.mark.parametrize("claim", FINDINGS.values(), ids=FINDINGS)
    @pytest.mark.parametrize("zone", GRADE)
    def test_a_bearing_finding_leaves_the_grade_of_the_zone(self, zone, claim):
        assert counts_as_finding(claim)
        assert (grade(zone, claim), grade(zone)) == (GRADE[zone], GRADE[zone])

    def test_no_combination_reaches_strong(self):
        grades = {
            grade(zone, claim, label)
            for zone in ISO
            for claim in (None, *FINDINGS.values())
            for label in LABELS
        }
        assert grades == {"none", "weak", "moderate"}


# ---------------------------------------------------------------------------
# Through both tools
# ---------------------------------------------------------------------------

#: A catalog bearing whose outer-race line at 1800 rpm lies near the burst train
#: of the record, so the record reaches a claim that is a finding.
BEARING = "6205"
#: The amplitude that puts the record in each zone.
SCALE = {"A": 1 / 32, "C": 0.16, "D": 1.0}
#: A record of 2 s at 10 kHz.
SAMPLES = 20_000


@pytest.fixture(scope="module")
def runs(sandbox) -> dict:
    """Per zone, one record diagnosed and reported with the bearing named and
    without it."""
    found = {}
    for zone, scale in SCALE.items():
        signal_id = sandbox.load(f"line_{zone}", scale * bursts(43, SAMPLES))
        found[zone] = SimpleNamespace(
            checked=diagnose(signal_id, bearing_id=BEARING),
            unchecked=diagnose(signal_id),
            checked_report=report(signal_id, bearing_id=BEARING),
            unchecked_report=report(signal_id),
        )
    return found


@pytest.fixture(params=SCALE)
def case(request, runs):
    """One zone's runs, after checking that they reached the zone and a bearing
    claim that is a finding."""
    found = runs[request.param]
    assert (found.checked.iso_severity.zone, found.unchecked.iso_severity.zone) == (
        request.param,
        request.param,
    )
    claim = found.checked.bearing_faults.claim.model_dump(mode="json")
    assert counts_as_finding(claim), claim
    assert found.unchecked.bearing_faults is None
    found.grade = GRADE[request.param]
    return found


class TestBothTools:
    def test_the_diagnosis_grade_is_the_one_without_a_bearing_check(self, case):
        assert (case.checked.evidence_strength, case.unchecked.evidence_strength) == (
            case.grade,
            case.grade,
        )

    def test_the_report_grade_is_the_one_without_a_bearing_check(self, case):
        assert (
            case.checked_report["evidence_strength"],
            case.unchecked_report["evidence_strength"],
        ) == (case.grade, case.grade)

    def test_the_line_is_still_reported_with_its_next_step(self, case):
        """The diagnosis with the check is the one without it plus the bearing
        sentence; its bearing actions and the report's verdict stay."""
        assessment = case.checked.bearing_faults.overall_assessment
        sentence = GRADE_SENTENCE.format(strength=case.grade)
        text = case.unchecked.overall_diagnosis
        assert text.endswith(" " + sentence)
        assert case.checked.overall_diagnosis == (
            f"{text[: -len(sentence)]}Bearing analysis: {assessment} {sentence}"
        )
        actions = [
            r
            for r in case.checked.recommendations
            if r.startswith(f"Bearing {BEARING}")
        ]
        assert actions
        assert [
            r["action"]
            for r in case.checked_report["recommendations"]
            if r["action"].startswith(f"Bearing {BEARING}")
        ] == actions
        assert case.checked_report["verdict"].startswith(assessment)

    def test_the_report_explains_the_grade(self, case):
        for run in (case.checked_report, case.unchecked_report):
            assert run["evidence_strength_note"] == EXPLANATION
            assert EXPLANATION in run["statements"]


# ---------------------------------------------------------------------------
# What the server and the plugin say the grade counts
# ---------------------------------------------------------------------------


class TestWhatTheGradeSaysItCounts:
    def test_the_two_sentences_have_one_home(self):
        """They speak of every analysis, so the diagnosis's own list holds them
        and the bearing claim's list does not."""
        assert STATEMENTS["diagnosis_evidence_strength"] == GRADE_SENTENCE
        assert STATEMENTS["report_evidence_strength_explanation"] == EXPLANATION
        assert not [
            key
            for key, text in CLAIM_SENTENCES.items()
            if "vidence strength" in text or "Combined evidence" in text
        ]

    def test_the_output_field(self):
        description = DiagnosisResult.model_fields["evidence_strength"].description
        assert FIELD in description
        assert "bearing claim" not in description
        assert "bearing finding" not in description.lower()

    def test_the_tool_description(self):
        description = plain(diagnostics_tools.diagnose_vibration.__doc__)
        assert TOOL in description
        assert "bearing finding" not in description

    def test_the_plugin_skill(self):
        text = plain(BEARING_SKILL.read_text(encoding="utf-8"))
        assert text.count(SKILL) == 1
        assert "counts the ISO zone and the bearing finding" not in text
