"""An anomaly-model label is reported, and adds nothing to the evidence strength.

A "Faulty" or "Suspicious" label from the anomaly model adds no evidence
points. Many of the model's features rise with vibration amplitude, so a louder
signal raises the ISO zone and the label together, and the labels have no
calibrated false-alarm rate. The label is still reported: its sentence, its
action and, in ISO zones A and B, its disagreement entry in the report. Grades
can only fall.

The 16 grade cases with a label are checked on the scoring function. Through
``diagnose_vibration`` and ``generate_diagnostic_report``, a named model that
matches the signal gives the grade of the same run without a model, in zones
A, C and D, and for a healthy record played 16 times louder, which reaches
zone D with the label "Faulty" and is not graded "strong". Beside a bearing
finding, a "Faulty" label in zones A and C gives the grade of the run
without a model too.

The label sentences are the approved wordings, held here independently of the
server. The tool runs use the sandbox of ``test_anomaly_compatibility`` on
seeded synthetic signals, so nothing is read from or written to the checkout.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import test_anomaly_compatibility
from predictive_maintenance_mcp.decision_support.advisory import (
    EVIDENCE_GRADE_BOUNDS,
    EVIDENCE_POINTS,
    score_evidence_strength,
)
from predictive_maintenance_mcp.decision_support.statements import STATEMENTS
from predictive_maintenance_mcp.diagnostics.bearing_claims import counts_as_finding
from test_anomaly_compatibility import bursts, diagnose, report, synthetic, train
from test_anomaly_in_diagnosis import (
    ACTIONS,
    REPORT_NOT_NAMED,
    REPORT_NOT_NAMED_DESCRIPTION,
    REPORT_NOT_NAMED_REMEDY,
    with_entry,
)

#: The module-wide sandbox fixture of the compatibility tests.
sandbox = test_anomaly_compatibility.sandbox

# The approved wordings of the two label sentences.
DIAGNOSIS_LABEL = (
    "Anomaly detection: {health} ({ratio_pct:.1f}% anomalous segments). This label is "
    "reported, not counted in the evidence strength."
)
REPORT_LABEL = (
    "Anomaly model verdict: {health}. {counted} ({ratio_pct:.1f}%) fall outside the "
    "learned healthy pattern. This verdict is reported, not counted in the evidence "
    "strength."
)

# Sentences the label leaves as they are.
AGGREGATE = (
    "Combined evidence across the analyses that ran: {grade}. It counts findings, "
    "and only the ISO severity zone counts as one: bearing lines and anomaly labels "
    "are reported, not counted. It is not a probability and does not identify or "
    "confirm a fault type, and 'none' does not mean good condition."
)
DISAGREEMENT = (
    "Indicators differ. Zone {zone} describes overall vibration energy as "
    "acceptable, while the anomaly model ({health}, {ratio_pct:.0f}% of segments) "
    "places this signal outside the pattern it learned. The anomaly model does not "
    "identify a fault type or a bearing element."
)
#: What a report without a model says about the missing model: the section's
#: statement, and its recommendation's action and description.
ASKS_FOR_A_MODEL = (
    REPORT_NOT_NAMED,
    REPORT_NOT_NAMED_REMEDY,
    REPORT_NOT_NAMED_DESCRIPTION,
)
#: The description of the report's entry after a label.
LABEL_ENTRY = "This label is reported, not counted in the evidence strength."
VERDICT_FLAG = (
    " The anomaly model nonetheless flags this signal as departing from the "
    "learned healthy pattern, so a source outside the bearing's characteristic "
    "frequencies should be considered."
)

GRADES = ("none", "weak", "moderate", "strong")


# ---------------------------------------------------------------------------
# The 16 cases with a label
# ---------------------------------------------------------------------------

ISO = {
    "A": {"status": "assessed", "zone": "A"},
    "B": {"status": "assessed", "zone": "B"},
    "C": {"status": "assessed", "zone": "C"},
    "D": {"status": "assessed", "zone": "D"},
    "refused": {"status": "refused", "reason": "r", "remedy": "m"},
}
#: A bearing claim that is a finding. It adds no points either.
FINDING = {"claim": {"level": "single_spectrum_evidence", "conditions": []}}

#: (ISO zones, bearing finding, label, grade while the label and the bearing
#: finding counted, grade now). Zones A and B, and a refused ISO block, add no
#: points.
CASES = [
    (("A", "B"), False, "Faulty", "weak", "none"),
    (("A", "B"), False, "Suspicious", "weak", "none"),
    (("refused",), False, "Faulty", "weak", "none"),
    (("refused",), False, "Suspicious", "weak", "none"),
    (("C",), False, "Faulty", "moderate", "weak"),
    (("C",), False, "Suspicious", "weak", "weak"),
    (("D",), False, "Faulty", "strong", "moderate"),
    (("D",), False, "Suspicious", "moderate", "moderate"),
    (("A", "B"), True, "Faulty", "moderate", "none"),
    (("A", "B"), True, "Suspicious", "weak", "none"),
    (("refused",), True, "Faulty", "moderate", "none"),
    (("refused",), True, "Suspicious", "weak", "none"),
    (("C",), True, "Faulty", "strong", "weak"),
    (("C",), True, "Suspicious", "moderate", "weak"),
    (("D",), True, "Faulty", "strong", "moderate"),
    (("D",), True, "Suspicious", "strong", "moderate"),
]


def case_id(case) -> str:
    zones, finding, label, _, _ = case
    return f"{'_or_'.join(zones)}-{'finding' if finding else 'no_finding'}-{label}"


IDS = [case_id(case) for case in CASES]


def grade(zone: str, finding: bool, label) -> str:
    verdict = None if label is None else {"overall_health": label, "anomaly_ratio": 0.5}
    return score_evidence_strength(ISO[zone], FINDING if finding else None, verdict)


class TestTheSixteenCases:
    @pytest.mark.parametrize("zones, finding, label, before, now", CASES, ids=IDS)
    def test_each_case_has_its_grade(self, zones, finding, label, before, now):
        assert {zone: grade(zone, finding, label) for zone in zones} == {
            zone: now for zone in zones
        }

    @pytest.mark.parametrize("zones, finding, label, before, now", CASES, ids=IDS)
    def test_the_label_adds_nothing(self, zones, finding, label, before, now):
        """The grade with the label equals the grade without a verdict and the
        grade with the label "Healthy"."""
        for zone in zones:
            without = grade(zone, finding, None)
            assert (grade(zone, finding, label), grade(zone, finding, "Healthy")) == (
                without,
                without,
            ), zone

    def test_no_grade_rises_and_fourteen_fall(self):
        assert [
            case_id(c) for c in CASES if GRADES.index(c[4]) > GRADES.index(c[3])
        ] == []
        assert [case_id(c) for c in CASES if c[4] != c[3]] == [
            "A_or_B-no_finding-Faulty",
            "A_or_B-no_finding-Suspicious",
            "refused-no_finding-Faulty",
            "refused-no_finding-Suspicious",
            "C-no_finding-Faulty",
            "D-no_finding-Faulty",
            "A_or_B-finding-Faulty",
            "A_or_B-finding-Suspicious",
            "refused-finding-Faulty",
            "refused-finding-Suspicious",
            "C-finding-Faulty",
            "C-finding-Suspicious",
            "D-finding-Faulty",
            "D-finding-Suspicious",
        ]

    def test_only_the_zone_has_points(self):
        assert EVIDENCE_POINTS == {"iso_zone_c": 1.0, "iso_zone_d": 2.0}
        assert EVIDENCE_GRADE_BOUNDS == (("weak", 2.0), ("moderate", 3.0))


# ---------------------------------------------------------------------------
# Through both tools, with a named model that matches the signal
# ---------------------------------------------------------------------------

#: The amplitude of each zone's records, as a factor on the synthetic record
#: (whose RMS velocity is in zone D, about 22 mm/s).
SCALE = {"A": 1 / 32, "C": 0.16, "D": 1.0}
#: The gain that takes a zone A record to zone D.
GAIN = 16
#: A record on 10 kHz: 2 s.
SAMPLES = 20_000


@pytest.fixture(scope="module")
def zone_models(sandbox) -> dict:
    """One model per zone, trained on three healthy records at that zone's
    amplitude, in g at 10 kHz."""
    names = {}
    for zone, scale in SCALE.items():
        healthy = [
            sandbox.load(f"weight_{zone}_train{seed}", scale * synthetic(seed, SAMPLES))
            for seed in (1, 2, 3)
        ]
        names[zone] = f"weight_model_{zone}"
        train(healthy_signal_ids=healthy, model_name=names[zone])
    return names


@pytest.fixture(scope="module")
def probes(sandbox) -> dict:
    """Per zone a record with a train of bursts and a record like the training
    ones, and a healthy zone A record played 16 times louder."""
    loaded = {}
    for zone, scale in SCALE.items():
        loaded[zone, "Faulty"] = sandbox.load(
            f"weight_{zone}_bursts", scale * bursts(43, SAMPLES)
        )
        loaded[zone, "Suspicious"] = sandbox.load(
            f"weight_{zone}_like_training", scale * synthetic(44, SAMPLES)
        )
    loaded["louder"] = sandbox.load(
        "weight_louder", GAIN * SCALE["A"] * synthetic(40, SAMPLES)
    )
    return loaded


#: (model's zone, probe, ISO zone, label, grade). The grade is the one the
#: same run gets without a model.
TOOL_CASES = [
    ("A", ("A", "Faulty"), "A", "Faulty", "none"),
    ("A", ("A", "Suspicious"), "A", "Suspicious", "none"),
    ("C", ("C", "Faulty"), "C", "Faulty", "weak"),
    ("C", ("C", "Suspicious"), "C", "Suspicious", "weak"),
    ("D", ("D", "Faulty"), "D", "Faulty", "moderate"),
    ("D", ("D", "Suspicious"), "D", "Suspicious", "moderate"),
    ("A", "louder", "D", "Faulty", "moderate"),
]
TOOL_IDS = [
    "zone_A-Faulty",
    "zone_A-Suspicious",
    "zone_C-Faulty",
    "zone_C-Suspicious",
    "zone_D-Faulty",
    "zone_D-Suspicious",
    "zone_A_16_times_louder-Faulty",
]


@pytest.fixture(scope="module")
def runs(zone_models, probes) -> dict:
    """Each probe's diagnosis and report, with its zone's model named and with
    no model named."""

    def run(model_zone, probe):
        signal_id, model = probes[probe], zone_models[model_zone]
        return SimpleNamespace(
            named=diagnose(signal_id, anomaly_model_name=model),
            unnamed=diagnose(signal_id),
            named_report=report(signal_id, anomaly_model_name=model),
            unnamed_report=report(signal_id),
        )

    return {(case[0], case[1]): run(case[0], case[1]) for case in TOOL_CASES}


def the_case(runs, model_zone, probe, zone, label):
    """The case's runs, after checking that it reached its zone and label."""
    case = runs[model_zone, probe]
    section = case.named.anomaly_detection
    assert section is not None
    assert (
        case.named.iso_severity.zone,
        case.unnamed.iso_severity.zone,
        section.get("overall_health"),
    ) == (zone, zone, label), section
    return case, section


def ratio_pct(section: dict) -> float:
    return section["anomaly_ratio"] * 100


class TestANamedModelThatFlagsTheSignal:
    def test_the_label_sentences_are_the_approved_ones(self):
        assert STATEMENTS["diagnosis_anomaly"] == DIAGNOSIS_LABEL
        assert STATEMENTS["report_anomaly"] == REPORT_LABEL

    @pytest.mark.parametrize(
        "model_zone, probe, zone, label, grade", TOOL_CASES, ids=TOOL_IDS
    )
    def test_the_diagnosis_grade_is_the_one_without_a_model(
        self, runs, model_zone, probe, zone, label, grade
    ):
        case, _ = the_case(runs, model_zone, probe, zone, label)
        assert (case.named.evidence_strength, case.unnamed.evidence_strength) == (
            grade,
            grade,
        )

    @pytest.mark.parametrize(
        "model_zone, probe, zone, label, grade", TOOL_CASES, ids=TOOL_IDS
    )
    def test_the_report_grade_is_the_one_without_a_model(
        self, runs, model_zone, probe, zone, label, grade
    ):
        case, _ = the_case(runs, model_zone, probe, zone, label)
        assert (
            case.named_report["evidence_strength"],
            case.unnamed_report["evidence_strength"],
        ) == (grade, grade)

    @pytest.mark.parametrize(
        "model_zone, probe, zone, label, grade", TOOL_CASES, ids=TOOL_IDS
    )
    def test_the_diagnosis_still_reports_the_label_and_its_action(
        self, runs, model_zone, probe, zone, label, grade
    ):
        """The diagnosis text is the one without a model plus the label
        sentence before the grade sentence, and the recommendations gain the
        label's action."""
        case, section = the_case(runs, model_zone, probe, zone, label)
        aggregate = AGGREGATE.format(grade=grade)
        unnamed_text = case.unnamed.overall_diagnosis
        assert unnamed_text.endswith(" " + aggregate)
        label_sentence = DIAGNOSIS_LABEL.format(
            health=label, ratio_pct=ratio_pct(section)
        )
        assert case.named.overall_diagnosis == (
            unnamed_text[: -len(aggregate)] + label_sentence + " " + aggregate
        )
        assert case.named.recommendations == with_entry(
            case.unnamed.recommendations, ACTIONS[label]
        )

    @pytest.mark.parametrize(
        "model_zone, probe, zone, label, grade", TOOL_CASES, ids=TOOL_IDS
    )
    def test_the_report_still_reports_the_label_and_its_disagreement(
        self, runs, model_zone, probe, zone, label, grade
    ):
        """The report states the label; in zones A and B its disagreement
        entry and the verdict's flag too. The entry that asks for a model
        gives way to one of low urgency after the label. Every other statement
        and recommendation is the one without a model."""
        case, section = the_case(runs, model_zone, probe, zone, label)
        named, unnamed = case.named_report, case.unnamed_report
        label_sentence = REPORT_LABEL.format(
            health=label,
            counted=f"{section['anomaly_count']} of {section['num_segments']} segments",
            ratio_pct=ratio_pct(section),
        )
        acceptable = zone in ("A", "B")
        disagreements = (
            [DISAGREEMENT.format(zone=zone, health=label, ratio_pct=ratio_pct(section))]
            if acceptable
            else []
        )
        assert label_sentence in named["statements"]
        assert [
            s for s in named["statements"] if s.startswith("Indicators differ.")
        ] == disagreements
        assert named["verdict"] == unnamed["verdict"] + (
            VERDICT_FLAG if acceptable else ""
        )
        assert [
            s
            for s in named["statements"]
            if s
            not in (
                label_sentence,
                *disagreements,
                named["verdict"],
                ACTIONS[label],
                LABEL_ENTRY,
            )
        ] == [
            s
            for s in unnamed["statements"]
            if s not in (*ASKS_FOR_A_MODEL, unnamed["verdict"])
        ]
        assert named["recommendations"] == [
            r for r in unnamed["recommendations"] if r["motivation"] != REPORT_NOT_NAMED
        ] + [
            {
                "action": ACTIONS[label],
                "urgency": "low",
                "description": LABEL_ENTRY,
                "motivation": label_sentence,
                "evidence": [label_sentence],
            }
        ]

    def test_a_record_played_16_times_louder_is_not_strong(self, runs):
        """A pure gain raises the zone and the label together: zone D and
        "Faulty" once counted as two findings and graded "strong"."""
        case, _ = the_case(runs, "A", "louder", "D", "Faulty")
        grades = {case.named.evidence_strength, case.named_report["evidence_strength"]}
        assert grades == {"moderate"}
        assert "strong" not in grades


# ---------------------------------------------------------------------------
# Beside a bearing finding
# ---------------------------------------------------------------------------

#: A catalog bearing whose outer-race order at 1800 rpm lies near the burst
#: train, so the bursts reach a bearing claim that is a finding.
BEARING = "6205"

#: (model's zone, probe, ISO zone, grade): a "Faulty" label beside a bearing
#: finding. The grade is the one the same run gets without a model, and the one
#: of the zone alone; while the label and the finding counted it was two steps
#: higher (moderate in zone A, strong in C).
BEARING_CASES = [
    ("A", ("A", "Faulty"), "A", "none"),
    ("C", ("C", "Faulty"), "C", "weak"),
]
BEARING_IDS = ["zone_A-Faulty-finding", "zone_C-Faulty-finding"]


@pytest.fixture(scope="module")
def bearing_runs(zone_models, probes) -> dict:
    """Each case's diagnosis and report with the bearing named, with its
    zone's model named and with no model named."""

    def run(model_zone, probe):
        signal_id, model = probes[probe], zone_models[model_zone]
        return SimpleNamespace(
            named=diagnose(signal_id, anomaly_model_name=model, bearing_id=BEARING),
            unnamed=diagnose(signal_id, bearing_id=BEARING),
            named_report=report(
                signal_id, anomaly_model_name=model, bearing_id=BEARING
            ),
            unnamed_report=report(signal_id, bearing_id=BEARING),
        )

    return {(case[0], case[1]): run(case[0], case[1]) for case in BEARING_CASES}


def the_bearing_case(bearing_runs, model_zone, probe, zone):
    """The case's runs, after checking that it reached its zone, the label
    "Faulty" and, with and without the model, a claim that is a finding."""
    case = bearing_runs[model_zone, probe]
    section = case.named.anomaly_detection
    assert section is not None
    assert (
        case.named.iso_severity.zone,
        case.unnamed.iso_severity.zone,
        section.get("overall_health"),
    ) == (zone, zone, "Faulty"), section
    claims = [
        run.bearing_faults.claim.model_dump(mode="json")
        for run in (case.named, case.unnamed)
    ]
    assert [counts_as_finding(claim) for claim in claims] == [True, True], claims
    return case


class TestANamedModelBesideABearingFinding:
    @pytest.mark.parametrize(
        "model_zone, probe, zone, grade", BEARING_CASES, ids=BEARING_IDS
    )
    def test_the_diagnosis_grade_is_the_one_without_a_model(
        self, bearing_runs, model_zone, probe, zone, grade
    ):
        case = the_bearing_case(bearing_runs, model_zone, probe, zone)
        assert (case.named.evidence_strength, case.unnamed.evidence_strength) == (
            grade,
            grade,
        )

    @pytest.mark.parametrize(
        "model_zone, probe, zone, grade", BEARING_CASES, ids=BEARING_IDS
    )
    def test_the_report_grade_is_the_one_without_a_model(
        self, bearing_runs, model_zone, probe, zone, grade
    ):
        case = the_bearing_case(bearing_runs, model_zone, probe, zone)
        assert (
            case.named_report["evidence_strength"],
            case.unnamed_report["evidence_strength"],
        ) == (grade, grade)
