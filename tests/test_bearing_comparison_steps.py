"""Confirmation and comparison steps after single-spectrum envelope evidence.

On the indicated, several-types and inner-race sideband paths, the bearing
claim actions and the evidence layer's next steps ask for a comparison with a
comparable earlier measurement or an independently established reference, or
for other independent evidence. They never ask for an inspection of a bearing
element and never offer a repeated measurement as confirmation: a stationary
line from another source can reproduce in the next acquisition. Each of them
ends with one fixed first-measurement sentence, which no context selects, so a
record without an earlier measurement is kept as an initial reference that may
already contain the line and cannot corroborate itself.

These tests hold the approved wording and its single source, the paths it
covers and the ones it leaves alone (repeats stay where a line could not be
tested or the evidence is inconclusive), and that the number of actions and
the outcomes that carry a next step are unchanged. The model-facing prompt,
the diagnosis tool description and the plugin skill carry the same wording.
"""

from __future__ import annotations

import ast
import inspect
import itertools
import re
from pathlib import Path

import numpy as np
import pytest

import test_bearing_claims as claims_tests
import test_bearing_evidence as evidence_tests
from _bearing_scenarios import (
    DEFECT_SEED,
    FREQUENCIES_6205,
    REPO_ROOT,
    RPM_6205,
    defect,
)
from predictive_maintenance_mcp.decision_support.advisory import build_advisory
from predictive_maintenance_mcp.decision_support.diagnosis_pipeline import (
    diagnose_vibration,
)
from predictive_maintenance_mcp.diagnostics import bearing_claims, bearing_evidence
from predictive_maintenance_mcp.diagnostics.bearing_claims import (
    CLAIM_SENTENCES,
    claim_actions,
)
from predictive_maintenance_mcp.diagnostics.bearing_evidence import (
    Hypothesis,
    evaluate_hypotheses,
)
from predictive_maintenance_mcp.mcp_tools import diagnostics_tools
from predictive_maintenance_mcp.mcp_tools.prompts import diagnose_bearing
from test_bearing_specificity import BEARING_MAINTENANCE, FIRST_MEASUREMENT, NO_MODEL

ACTION_TEMPLATES = {
    "action_evidence": (
        "{prefix}confirm the single-spectrum indication by comparison with a "
        "comparable earlier measurement or an independently established reference "
        "of the same point, or with other independent evidence. "
    ),
    "action_evidence_label": (
        "{prefix}confirm the single-spectrum indication of the {label} line by "
        "comparison with a comparable earlier measurement or an independently "
        "established reference of the same point, or with other independent "
        "evidence. "
    ),
    "action_several_types": (
        "{prefix}compare with a comparable earlier measurement or an independently "
        "established reference of the same point, treating {elements} as equal "
        "candidates. "
    ),
    "action_several_types_label": (
        "{prefix}compare with a comparable earlier measurement or an independently "
        "established reference of the same point before acting on the {labels} "
        "lines. "
    ),
    "action_inner_race_sideband": (
        "{prefix}compare with a comparable earlier measurement or an independently "
        "established reference of the same point, treating the outer and inner "
        "races as equal candidates. "
    ),
}

REPEAT_KEYS = (
    "action_cage_comb_too_short",
    "action_cage_comb_untested",
    "action_shaft_tests_not_run",
    "action_repeat",
)

COMPARE = "an earlier measurement of the same machine under comparable conditions"
EXAMPLE_CATALOG = (
    "generate_diagnostic_report with baseline_signal_id, or the measurement "
    "point's history through get_asset_history"
)
EXAMPLE_NO_CATALOG = "the measurement point's history through get_asset_history"

#: Health and baseline-validity words no confirmation or comparison step uses.
#: ``baseline_signal_id`` (a parameter name in an example) is no such word.
HEALTH_WORDS = re.compile(r"\b(?:healthy|normal|fault-free|baseline)\b", re.IGNORECASE)

SHAFT_HZ = 29.95
ELEMENTS = ("outer race", "inner race", "rolling elements", "cage")

BPFO = Hypothesis("BPFO", 107.4, "outer_race")
BPFI = Hypothesis("BPFI", 162.2, "inner_race")

SPECTRA = {
    "indicated_bearing": ((107.4, 214.8), [BPFO], 400.0),
    "indicated_label": ((359.4, 718.8), [Hypothesis("GMF", 359.4, None)], 400.0),
    "several_types_bearing": (
        (107.4, 214.8, 162.2, 162.2 + SHAFT_HZ),
        [BPFO, BPFI],
        400.0,
    ),
    "several_types_label": (
        (100.0, 200.0, 330.0, 660.0),
        [Hypothesis("A", 100.0, None), Hypothesis("B", 330.0, None)],
        400.0,
    ),
    "inconclusive_weak": ((162.2,), [BPFI], 40.0),
    "no_line": ((), [BPFO], 400.0),
}


def _evaluate(spectrum, *, catalog=False, shaft_hz=SHAFT_HZ):
    lines, hypotheses, power = SPECTRA[spectrum]
    freqs, mags = evidence_tests._noise_spectrum(
        evidence_tests.FAULT_FREE_SEED + 4404, bins=8000
    )
    for line_hz in lines:
        mags = evidence_tests._with_line(freqs, mags, line_hz, power=power)
    return evaluate_hypotheses(
        freqs, mags, hypotheses, shaft_hz=shaft_hz, cage_hz=None, catalog=catalog
    )


NEXT_STEP_CASES = {
    "indicated_bearing": (
        "indicated_bearing",
        False,
        [
            f"Confirm with {COMPARE} (for example {EXAMPLE_NO_CATALOG}), an "
            "independently established reference or other independent evidence. "
        ],
    ),
    "indicated_bearing_catalog": (
        "indicated_bearing",
        True,
        [
            f"Confirm with {COMPARE} (for example {EXAMPLE_CATALOG}), an "
            "independently established reference or other independent evidence. "
        ],
    ),
    "indicated_label": (
        "indicated_label",
        False,
        [
            f"Confirm with {COMPARE}, an independently established reference or other "
            "independent evidence before acting on the GMF line. "
        ],
    ),
    "several_types_bearing": (
        "several_types_bearing",
        False,
        [
            f"Compare with {COMPARE} or an independently established reference, "
            f"treating {races} as equal candidates. "
            for races in (
                "the outer race and the inner race",
                "the inner race and the outer race",
            )
        ],
    ),
    "several_types_label": (
        "several_types_label",
        False,
        [
            f"Compare with {COMPARE} or an independently established reference "
            f"before acting on the {labels} lines. "
            for labels in ("A and B", "B and A")
        ],
    ),
}


def _next_step(case: str) -> str:
    spectrum, catalog, _ = NEXT_STEP_CASES[case]
    return _evaluate(spectrum, catalog=catalog)["next_step"]


def _rendered_actions() -> list[str]:
    rendered = []
    for key, template in CLAIM_SENTENCES.items():
        if not key.startswith("action_") or key in (
            "action_prefix",
            "action_prefix_unnamed",
            "action_nothing_testable",
        ):
            continue
        for prefix, (one, other) in itertools.product(
            ("Bearing 6205: ", "Bearing check: "),
            itertools.permutations(ELEMENTS, 2),
        ):
            rendered.append(
                template.format(
                    prefix=prefix,
                    elements=f"the {one} and the {other}",
                    label="GMF",
                    labels="GMF and VPF",
                )
            )
    return rendered


def test_the_first_measurement_sentence_is_the_approved_one():
    assert bearing_evidence._FIRST_MEASUREMENT == FIRST_MEASUREMENT


@pytest.mark.parametrize("key", list(ACTION_TEMPLATES))
def test_each_claim_action_of_the_three_paths_is_the_approved_one(key):
    assert CLAIM_SENTENCES[key] == ACTION_TEMPLATES[key] + FIRST_MEASUREMENT


@pytest.mark.parametrize("case", list(NEXT_STEP_CASES))
def test_each_next_step_of_the_two_paths_is_the_approved_one(case):
    *_, expected = NEXT_STEP_CASES[case]

    assert _next_step(case) in [e + FIRST_MEASUREMENT for e in expected]


def test_the_sentence_has_one_source_in_the_code():
    """Written once, in the evidence layer; the claim actions take it from
    there, so no template can carry another wording of it."""
    evidence_source = Path(bearing_evidence.__file__).read_text(encoding="utf-8")
    claims_source = Path(bearing_claims.__file__).read_text(encoding="utf-8")

    assert evidence_source.count("corroborate itself") == 1
    assert "corroborate itself" not in claims_source
    assert bearing_claims._FIRST_MEASUREMENT is bearing_evidence._FIRST_MEASUREMENT


def test_the_actions_and_next_steps_receive_no_context():
    """The claim actions read the check summary alone, and the evidence layer's
    sentences take no baseline, ledger or history input, so whether an earlier
    measurement or a reference exists cannot select a text."""
    assert list(inspect.signature(claim_actions).parameters) == ["summary"]
    assert list(inspect.signature(bearing_evidence._outcome_text).parameters) == [
        "outcome",
        "hypotheses",
        "checks",
        "supported",
        "weak",
        "shaft_hz",
        "cage_hz",
        "catalog",
    ]
    for module in (bearing_claims, bearing_evidence):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imported = {
            node.module or ""
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        } | {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        assert not {
            name
            for name in imported
            if re.search(r"ledger|decision_support|mcp_tools|baseline", name)
        }, (module.__name__, sorted(imported))


@pytest.mark.parametrize("defect_kind, snr_db", [("outer", -15.0), ("combined", -10.0)])
def test_a_baseline_changes_no_bearing_action_of_the_report(defect_kind, snr_db):
    signal = defect(
        defect_kind,
        np.random.default_rng((DEFECT_SEED, 42, 0)),
        12000.0,
        10.0,
        FREQUENCIES_6205,
        RPM_6205 / 60.0,
        snr_db,
    )
    diagnosis = diagnose_vibration(
        signal,
        12000.0,
        RPM_6205,
        signal_id="steps",
        bearing_id="6205",
        signal_unit="g",
        anomaly_model_name=NO_MODEL,
    )
    others = {
        "same": diagnosis,
        "other_unit": dict(
            diagnosis,
            iso_severity={**diagnosis["iso_severity"], "original_unit": "mm/s"},
        ),
        "other_bearing": dict(diagnosis, bearing_id="6203"),
    }
    expected = [a for a in diagnosis["recommendations"] if a.startswith("Bearing")]

    def bearing_actions(advisory):
        return [
            r["action"]
            for r in advisory["recommendations"]
            if r["action"].startswith("Bearing")
        ]

    assert expected, diagnosis["recommendations"]
    assert all(a.endswith(" " + FIRST_MEASUREMENT) for a in expected), expected
    assert bearing_actions(build_advisory(diagnosis)) == expected
    for name, other in others.items():
        assert bearing_actions(build_advisory(diagnosis, other)) == expected, name


def test_no_step_of_the_three_paths_offers_a_repeat():
    texts = [CLAIM_SENTENCES[key] for key in ACTION_TEMPLATES]
    texts += [_next_step(case) for case in NEXT_STEP_CASES]

    assert [t for t in texts if "repeat" in t.lower()] == []


@pytest.mark.parametrize("key", REPEAT_KEYS)
def test_the_testability_speed_and_inconclusive_actions_keep_their_repeat(key):
    assert "repeat" in CLAIM_SENTENCES[key]


def test_an_inconclusive_next_step_keeps_its_repeat():
    result = _evaluate("inconclusive_weak")

    assert result["outcome"] == "inconclusive"
    assert (
        result["next_step"] == f"Repeat the measurement, or compare it with {COMPARE}."
    )


def test_no_action_or_next_step_names_an_inspection_or_maintenance():
    texts = _rendered_actions() + [_next_step(case) for case in NEXT_STEP_CASES]

    assert [t for t in texts if BEARING_MAINTENANCE.search(t)] == []
    assert [t for t in texts if "inspect" in t.lower()] == []


def test_no_action_or_next_step_uses_a_health_or_baseline_word():
    texts = _rendered_actions() + [_next_step(case) for case in NEXT_STEP_CASES]

    assert [t for t in texts if HEALTH_WORDS.search(t)] == []


ACTION_COUNTS = {
    ("evidence", "speed"): 1,
    ("evidence", "no_speed"): 1,
    ("several_types", "speed"): 1,
    ("several_types", "no_speed"): 2,
    ("cage_comb", "speed"): 1,
    ("cage_comb", "no_speed"): 2,
    ("inner_race_sideband", "speed"): 1,
    ("inner_race_sideband", "no_speed"): 1,
    ("held_back", "speed"): 1,
    ("held_back", "no_speed"): 2,
    ("inconclusive", "speed"): 1,
    ("inconclusive", "no_speed"): 1,
    ("no_indication", "speed"): 0,
    ("no_indication", "no_speed"): 0,
    ("nothing_testable", "speed"): 1,
    ("nothing_testable", "no_speed"): 1,
}

NEXT_STEP_PRESENCE = {
    ("indicated_bearing", "speed"): ("indicated", True),
    ("indicated_bearing", "no_speed"): ("indicated", True),
    ("indicated_label", "speed"): ("indicated", True),
    ("indicated_label", "no_speed"): ("indicated", True),
    ("several_types_bearing", "speed"): ("several_types", True),
    ("several_types_bearing", "no_speed"): ("indicated", True),
    ("several_types_label", "speed"): ("several_types", True),
    ("several_types_label", "no_speed"): ("several_types", True),
    ("inconclusive_weak", "speed"): ("inconclusive", True),
    ("inconclusive_weak", "no_speed"): ("inconclusive", True),
    ("no_line", "speed"): ("no_indication", False),
    ("no_line", "no_speed"): ("no_indication", True),
}


@pytest.mark.parametrize("case, shaft", list(NEXT_STEP_PRESENCE))
def test_the_outcomes_that_carry_a_next_step_are_unchanged(case, shaft):
    result = _evaluate(case, shaft_hz=SHAFT_HZ if shaft == "speed" else None)

    assert (result["outcome"], result["next_step"] is not None) == NEXT_STEP_PRESENCE[
        (case, shaft)
    ]


@pytest.mark.parametrize("shaft", ["speed", "no_speed"])
@pytest.mark.parametrize("case", list(claims_tests.TestEvidencePointsAndActions.CASES))
def test_the_number_of_actions_per_claim_is_unchanged(case, shaft):
    states, reasons, _ = claims_tests.TestEvidencePointsAndActions.CASES[case]
    hypotheses, evidence = claims_tests._constructed(
        FREQUENCIES_6205, states, reasons=reasons
    )
    claim = claims_tests._claim(
        hypotheses,
        evidence,
        shaft_hz=claims_tests.SHAFT_HZ if shaft == "speed" else None,
    )
    summary = claims_tests._summary(
        hypotheses, evidence, claim, next_step="Record a longer capture."
    )

    assert len(claim_actions(summary)) == ACTION_COUNTS[(case, shaft)]


PARENTHESIS = (
    "(a comparable earlier measurement, an independently established reference or "
    "other independent evidence; without such a measurement or reference, the "
    "current one is recorded as an initial reference that may already contain the "
    "observed line and cannot corroborate itself)"
)


def _flat(text: str) -> str:
    return " ".join(text.split())


#: The step 5 A relay rule for single_spectrum_evidence, which replaced the
#: bullet that held the parenthesis above.
SINGLE_SPECTRUM_RELAY = (
    "returned only by servers before claim policy 3: quote overall_assessment "
    "verbatim and single out none; from claim policy 3 a single-record indication "
    "is qualified with single_record"
)


def test_the_prompt_and_the_skill_share_the_approved_single_spectrum_relay():
    """The prompt and the skill carry one wording: the relay rule for
    single_spectrum_evidence, never the parenthesis of the bullet it replaced,
    and never an inspection of an element."""
    prompt = diagnose_bearing(signal_id="steps")
    skill = (
        REPO_ROOT / "plugin" / "skills" / "bearing-diagnosis" / "SKILL.md"
    ).read_text(encoding="utf-8")

    assert _flat(prompt).count(SINGLE_SPECTRUM_RELAY) == 1
    assert (
        _flat(skill.replace("`", "")).casefold().count(SINGLE_SPECTRUM_RELAY.casefold())
        == 1
    )
    assert PARENTHESIS not in _flat(prompt) and PARENTHESIS not in _flat(skill)
    assert "inspection of that element" not in prompt + skill


def test_the_prompt_recommendations_are_the_approved_ones():
    prompt = _flat(diagnose_bearing(signal_id="steps"))

    assert (
        "• Single-spectrum indication (any zone) → Confirm it by comparison with a "
        "comparable earlier measurement or an independently established reference, "
        "or with other independent evidence that can tell the possible sources apart, "
        "such as the machine's known periodic sources at that frequency, a comparable "
        "measurement on a similar machine or another measurement technique; without "
        "such a measurement or reference, record the current one, with its indicators, "
        "operating conditions and uncertainty, as an initial reference that may already "
        "contain the observed line and cannot corroborate itself; a repeated "
        "measurement can show repeatability, measurement quality or change over time, "
        "but it does not by itself establish a fault; never request bearing "
        "replacement or an inspection of a bearing element from envelope evidence"
    ) in prompt
    assert (
        "(the claim's actions: a comparison with a comparable earlier measurement or "
        "an independently established reference that treats every candidate alike, "
        "with an initial reference recorded when neither exists, or a repeated or "
        "longer measurement where a line could not be tested or the evidence is "
        "inconclusive; none when it renders none)"
    ) in prompt


def test_the_diagnosis_tool_names_reference_steps_not_inspections():
    description = _flat(inspect.getdoc(diagnostics_tools.diagnose_vibration) or "")

    assert (
        "those entries are confirmation, comparison, reference, repeat or acquisition "
        "steps, never a replacement"
    ) in description
    assert "inspection" not in description
