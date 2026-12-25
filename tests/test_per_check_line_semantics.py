"""What a per-check result says about a line that supports no fault type.

A line that stands above the local noise floor but supports no type is a peak
inside a fault frequency's search window, not that fault's characteristic line.
These tests pin three things:

- the sentence for such a line names the search window, the offset from the
  frequency it was tested at, and its level, in the outcome reason and in the
  line-test statement of the reports;
- every per-check result says, in ``supports_fault_type``, whether its line
  supports the fault type, while ``detected`` keeps its value;
- the evidence grades say that they do not rank the types against each other.

The expected sentences are composed here from the approved wording, never from
the code under test. Constructed checks use offsets well away from a rounding
boundary.
"""

import re

import numpy as np
import pytest

from _bearing_scenarios import (
    DEFECT_SEED,
    FAULT_FREE,
    FAULT_FREE_SEED,
    FREQUENCIES_6205,
    RPM_6205,
    defect,
)
from _t2_matrix import REPORTED_CASES, run_case
from _t2_matrix import t2_sandbox  # noqa: F401  (fixture)
from test_bearing_corroboration_rule import UNION, _evaluate, _spectrum
from test_bearing_evidence import _noise_spectrum, _with_line
from predictive_maintenance_mcp.diagnostics import bearing_evidence as be
from predictive_maintenance_mcp.diagnostics.bearing_analyzer import (
    check_all_bearing_faults,
    check_frequency_set,
)
from predictive_maintenance_mcp.diagnostics.bearing_claims import (
    line_test_statement,
)
from predictive_maintenance_mcp.diagnostics.bearing_evidence import (
    Hypothesis,
    evaluate_hypotheses,
)
from predictive_maintenance_mcp.models import BearingFaultCheckResult

# --- The approved wording -----------------------------------------------------

#: Opening of the outcome-reason sentence for a line that supports no type.
OPENING = (
    "A line at {peak_hz:.2f} Hz in the search window of the {line}, {offset:.1f} % "
    "{direction} its {kind} frequency ({line_hz:.2f} Hz), stands {level_db:.1f} dB "
    "above the local noise floor, but"
)
#: The same opening when the offset rounds to 0.0 %.
OPENING_AT = (
    "A line at {peak_hz:.2f} Hz in the search window of the {line}, at its {kind} "
    "frequency, stands {level_db:.1f} dB above the local noise floor, but"
)
#: The line-test statement's sentence for an unconfirmed or shared line.
NOT_COUNTED = (
    "A line at {peak_hz:.2f} Hz in the search window of the {line}, {offset:.1f} % "
    "{direction} its {kind} frequency ({line_hz:.2f} Hz), stands {level_db:.1f} dB "
    "above the local noise floor but is not counted as support for a fault type."
)
NOT_COUNTED_AT = (
    "A line at {peak_hz:.2f} Hz in the search window of the {line}, at its {kind} "
    "frequency, stands {level_db:.1f} dB above the local noise floor but is not "
    "counted as support for a fault type."
)
SUPPORTS_DESCRIPTION = (
    "True only when state is supported: this hypothesis's line has a counted "
    "corroborating line of its own (or, under the experimental controlled_union_v1 "
    "rule only, that rule's combined test accepts its further lines). It is line "
    "evidence on one envelope spectrum, not a named fault: claim.level decides what "
    "may be said about a fault type. A bearing in good condition can have supported "
    "lines too."
)
DETECTED_NOTE = (
    " It is not fault evidence: supports_fault_type says whether this line supports "
    "the fault type. detected is kept for compatibility and is deprecated as a "
    "reading of fault evidence."
)
GRADE_NOTE = (
    " Each grade describes this hypothesis's own line test only and does not rank "
    "one hypothesis against another: in several_types, a higher grade does not make "
    "one type more likely than another."
)
STATE_CLOSING = (
    "detected, supports_fault_type and evidence_strength are derived from it."
)
STATE_CLOSING_BEFORE = "detected and evidence_strength are derived from it."
SEVERAL_TYPES_SENTENCE = (
    "They are listed by level above the floor, which does not rank them, and the "
    "envelope evidence does not single out one of them. The evidence_strength of "
    "each check grades that line's own corroboration and does not rank the types "
    "against each other."
)

#: Window names, as every sentence of the evidence layer gives them.
LINE_NAMES = {
    "outer_race": "outer-race line (BPFO)",
    "inner_race": "inner-race line (BPFI)",
    "ball": "rolling-element line (2 x BSF)",
    "cage": "cage line (FTF)",
}

OUTER = Hypothesis("BPFO", 100.0, "outer_race")
BALL = Hypothesis("BSF", 70.58, "ball")  # tested at 2 x BSF = 141.16 Hz
CAGE = Hypothesis("FTF", 11.93, "cage")
LABEL = Hypothesis("X", 300.0, None)
FURTHER = "the further lines its kinematics predict"


def _check(peak_hz, line_hz, deviation_pct, level_db, reason, **extra):
    """A non-supported per-check result with the fields its sentence reads."""
    return {
        "state": "shared" if reason == "line_shared" else "unconfirmed",
        "state_reason": reason,
        "line_peak_hz": peak_hz,
        "line_frequency_hz": line_hz,
        "deviation_pct": deviation_pct,
        "level_db": level_db,
        "shared_with": extra.pop("shared_with", []),
        "corroboration": extra.pop("corroboration", []),
        **extra,
    }


def _member(significant=False, excluded_by=None, untestable_reason=None):
    return {
        "significant": significant,
        "excluded_by": excluded_by,
        "untestable_reason": untestable_reason,
    }


# --- The opening names the window, the offset and the level -------------------


class TestOpening:
    def test_a_line_off_its_frequency_names_the_window_offset_and_level(self):
        check = _check(103.7, 100.0, 3.7, 9.4, "line_shared", shared_with=["BPFI"])

        assert be._weak_sentence(OUTER, check) == (
            "A line at 103.70 Hz in the search window of the outer-race line (BPFO), "
            "3.7 % above its kinematic frequency (100.00 Hz), stands 9.4 dB above the "
            "local noise floor, but it lies where the BPFI check also predicts a "
            "line, so it supports neither."
        )

    def test_an_offset_that_rounds_to_zero_takes_the_at_form(self):
        check = _check(100.04, 100.0, 0.04, 11.2, "line_shared", shared_with=["BPFI"])

        sentence = be._weak_sentence(OUTER, check)

        assert sentence.startswith(
            OPENING_AT.format(
                peak_hz=100.04,
                line=LINE_NAMES["outer_race"],
                kind="kinematic",
                level_db=11.2,
            )
        )
        assert " % above" not in sentence and " % below" not in sentence

    def test_a_line_below_its_frequency_reads_below(self):
        check = _check(98.8, 100.0, -1.2, 8.1, "line_at_shaft_order")

        assert be._weak_sentence(OUTER, check).startswith(
            "A line at 98.80 Hz in the search window of the outer-race line (BPFO), "
            "1.2 % below its kinematic frequency (100.00 Hz), stands 8.1 dB above"
        )

    def test_a_label_outside_the_bearing_vocabulary_reads_declared(self):
        check = _check(309.0, 300.0, 3.0, 12.5, "no_corroboration")

        assert be._weak_sentence(LABEL, check) == (
            "A line at 309.00 Hz in the search window of the X line, 3.0 % above its "
            "declared frequency (300.00 Hz), stands 12.5 dB above the local noise "
            "floor, but no further line is tested for it at these settings."
        )

    def test_the_rolling_element_line_is_tested_at_twice_the_ball_spin_rate(self):
        check = _check(142.0, 141.16, 0.6, 8.1, "line_at_shaft_order")

        assert be._weak_sentence(BALL, check).startswith(
            "A line at 142.00 Hz in the search window of the rolling-element line "
            "(2 x BSF), 0.6 % above its kinematic frequency (141.16 Hz), stands "
            "8.1 dB above the local noise floor, but"
        )

    @pytest.mark.parametrize("at_shaft_order", [False, True])
    def test_a_held_back_cage_line_gets_the_new_opening(self, at_shaft_order):
        check = _check(11.87, 11.93, -0.5, 29.1, "rolling_element_line_present")

        sentence = be._weak_sentence(CAGE, check, at_shaft_order)

        assert sentence.startswith(
            "A line at 11.87 Hz in the search window of the cage line (FTF), 0.5 % "
            "below its kinematic frequency (11.93 Hz), stands 29.1 dB above the "
            "local noise floor, but another significant line falls within the "
            "search window of the rolling-element line (2 x BSF)"
        )
        assert ("and lies at a shaft order" in sentence) is at_shaft_order


#: Every continuation after the opening, as it stood before this wording
#: change: (state reason, extra check fields, continuation).
CONTINUATIONS = {
    "at a shaft order": (
        "line_at_shaft_order",
        {},
        "it lies at an integer multiple of the shaft rotation frequency, where shaft "
        "lines are common, so it is not counted as evidence.",
    ),
    "shared with one check": (
        "line_shared",
        {"shared_with": ["BPFI"]},
        "it lies where the BPFI check also predicts a line, so it supports neither.",
    ),
    "shared with several checks": (
        "line_shared",
        {"shared_with": ["BPFI", "BSF"]},
        "it lies where the BPFI and BSF checks also predict a line, so it supports "
        "none of them.",
    ),
    "no further line tested": (
        "no_corroboration",
        {},
        "no further line is tested for it at these settings.",
    ),
    "the experimental rule does not accept them": (
        "no_corroboration",
        {"corroboration": [_member(True, be.EXCLUDED_BY_AGGREGATE_RULE)]},
        "the experimental controlled_union_v1 corroboration rule does not accept "
        f"{FURTHER}, although at least one of them stands above the floor on its own.",
    ),
    "significant but excluded": (
        "no_corroboration",
        {"corroboration": [_member(True, "shared")]},
        f"those of {FURTHER} that also stand above the floor lie at a shaft order or "
        "where another tested line predicts one, so none is counted.",
    ),
    "none significant": (
        "no_corroboration",
        {"corroboration": [_member()]},
        f"none of {FURTHER} stands above the floor.",
    ),
    "none could be tested": (
        "no_corroboration",
        {"corroboration": [_member(untestable_reason="above_frequency_range")]},
        f"none of {FURTHER} could be tested: they lie above half the sampling rate.",
    ),
    "some could not be tested": (
        "no_corroboration",
        {
            "corroboration": [
                _member(),
                _member(untestable_reason="above_frequency_range"),
            ]
        },
        f"none of {FURTHER} that could be tested stands above the floor; the others "
        "could not be tested: they lie above half the sampling rate.",
    ),
}


@pytest.mark.parametrize("case", list(CONTINUATIONS))
def test_every_continuation_follows_the_new_opening_unchanged(case):
    reason, extra, continuation = CONTINUATIONS[case]
    check = _check(103.7, 100.0, 3.7, 9.4, reason, **extra)
    opening = OPENING.format(
        peak_hz=103.7,
        line=LINE_NAMES["outer_race"],
        offset=3.7,
        direction="above",
        kind="kinematic",
        line_hz=100.0,
        level_db=9.4,
    )

    assert be._weak_sentence(OUTER, check) == f"{opening} {continuation}"


#: A non-supported check whose line position is missing cannot be described:
#: (missing field, which entry point renders the sentence).
MISSING_LINE = [
    (field, surface)
    for field in ("line_peak_hz", "line_frequency_hz")
    for surface in ("outcome reason", "line-test statement")
]


@pytest.mark.parametrize(("field", "surface"), MISSING_LINE)
def test_a_line_whose_position_is_missing_is_refused_not_described(field, surface):
    check = {
        **_check(103.7, 100.0, 3.7, 9.4, "no_corroboration"),
        "fault_type": "BPFO",
        "fault_type_canonical": "outer_race",
        field: None,
    }

    with pytest.raises(Exception) as raised:
        if surface == "outcome reason":
            be._weak_sentence(OUTER, check)
        else:
            line_test_statement(_summary([check]))

    assert raised.type is ValueError, "the missing line position was not refused"
    assert "line_peak_hz and line_frequency_hz" in str(raised.value)


# --- The line-test statement --------------------------------------------------


def _summary(checks):
    return {
        "bearing_id": "6205",
        "shaft_frequency_hz": 29.95,
        "claim": {"conditions": []},
        "overall_assessment": "",
        "fault_checks": checks,
    }


def test_the_line_test_statement_names_the_window_of_a_line_not_counted():
    checks = [
        {
            **_check(103.7, 100.0, 3.7, 9.4, "no_corroboration"),
            "fault_type": "BPFO",
            "fault_type_canonical": "outer_race",
        },
        {
            **_check(162.2, 162.19, 0.01, 12.5, "line_shared", shared_with=["BPFO"]),
            "fault_type": "BPFI",
            "fault_type_canonical": "inner_race",
        },
        {
            "fault_type": "BSF",
            "fault_type_canonical": "ball",
            "state": "absent",
            "state_reason": "no_significant_line",
            "line_peak_hz": 140.9,
            "line_frequency_hz": 141.16,
            "deviation_pct": None,
            "level_db": 3.1,
        },
        {
            **_check(309.0, 300.0, 3.0, 12.5, "no_corroboration"),
            "fault_type": "GMF",
            "fault_type_canonical": None,
        },
    ]

    statement = line_test_statement(_summary(checks))

    assert (
        NOT_COUNTED.format(
            peak_hz=103.7,
            line="outer-race line (BPFO)",
            offset=3.7,
            direction="above",
            kind="kinematic",
            line_hz=100.0,
            level_db=9.4,
        )
        in statement
    )
    assert (
        NOT_COUNTED_AT.format(
            peak_hz=162.2,
            line="inner-race line (BPFI)",
            kind="kinematic",
            level_db=12.5,
        )
        in statement
    )
    assert (
        NOT_COUNTED.format(
            peak_hz=309.0,
            line="GMF line",
            offset=3.0,
            direction="above",
            kind="declared",
            line_hz=300.0,
            level_db=12.5,
        )
        in statement
    )
    assert (
        "The rolling-element line (2 x BSF) does not stand above the local noise "
        "floor in this record and band."
    ) in statement
    assert "The outer-race line (BPFO) at 103.70 Hz stands" not in statement
    assert "The inner-race line (BPFI) at 162.20 Hz stands" not in statement


def test_the_offset_comes_from_the_line_fields_not_from_deviation_pct():
    """A check whose deviation_pct disagrees with its peak and line tested: both
    surfaces state the offset of the peak from the line tested."""
    check = {
        **_check(103.7, 100.0, 9.9, 9.4, "no_corroboration"),
        "fault_type": "BPFO",
        "fault_type_canonical": "outer_race",
    }
    stated = "3.7 % above its kinematic frequency (100.00 Hz)"

    assert stated in be._weak_sentence(OUTER, check)
    assert stated in line_test_statement(_summary([check]))


# --- Engine outputs: synthetic sets ---------------------------------------------

FS = 12000.0
SHAFT_HZ = RPM_6205 / 60.0


def _synthetic_results():
    """Seeded synthetic results across fault-free families, defects, routes and
    both corroboration rules."""
    results = []
    for family, make in FAULT_FREE.items():
        for seconds in (1.0, 10.0):
            sig = make(
                np.random.default_rng((FAULT_FREE_SEED, 91, 0)), FS, seconds, SHAFT_HZ
            )
            results.append(check_all_bearing_faults(sig, FS, "6205", RPM_6205))
    for kind in ("outer", "inner", "rolling_element", "cage", "combined"):
        for seconds, snr in ((10.0, -15.0), (1.0, 0.0)):
            sig = defect(
                kind,
                np.random.default_rng((DEFECT_SEED, 91, 0)),
                FS,
                seconds,
                FREQUENCIES_6205,
                SHAFT_HZ,
                snr,
            )
            results.append(check_all_bearing_faults(sig, FS, "6205", RPM_6205))
            results.append(
                check_all_bearing_faults(
                    sig, FS, "6205", RPM_6205, corroboration_rule=UNION
                )
            )
            results.append(
                check_frequency_set(
                    sig, FS, {"GMF": FREQUENCIES_6205["BPFO"]}, RPM_6205
                )
            )
    return results


@pytest.fixture(scope="module")
def synthetic_results():
    return _synthetic_results()


def _line_name(check):
    canonical = check.get("fault_type_canonical")
    return LINE_NAMES.get(canonical) or f"{check['fault_type']} line"


#: The rest of a new opening: the offset clause or the at-frequency clause, and
#: the level.
_MIDDLE = re.compile(
    r"^, (?:(?P<offset>\d+\.\d) % (?P<direction>above|below) its "
    r"(?P<kind>kinematic|declared) frequency \((?P<line>\d+\.\d\d) Hz\)"
    r"|at its (?P<kind_at>kinematic|declared) frequency), stands "
    r"(?P<level>\d+\.\d) dB above the local noise floor"
)


def _middle(text, head):
    """The clauses that follow ``head`` in ``text``."""
    start = text.find(head)
    assert start >= 0, f"no opening {head!r}"
    match = _MIDDLE.match(text[start + len(head) :])
    assert match, text[start : start + 220]
    return match


def test_no_sentence_for_a_line_not_counted_names_the_element_line(
    synthetic_results,
):
    weak_seen = 0
    for result in synthetic_results:
        statement = line_test_statement(result)
        for check in result["fault_checks"]:
            if check["state"] not in ("unconfirmed", "shared"):
                continue
            weak_seen += 1
            line, peak = _line_name(check), check["line_peak_hz"]
            head = f"A line at {peak:.2f} Hz in the search window of the {line}"
            kind = "kinematic" if check.get("fault_type_canonical") else "declared"

            assert f"The {line} at {peak:.2f} Hz stands" not in result["outcome_reason"]
            assert f"The {line} at {peak:.2f} Hz stands" not in statement
            reason_middle = _middle(result["outcome_reason"], head)
            assert kind in (reason_middle["kind"], reason_middle["kind_at"])
            assert reason_middle["level"] == f"{check['level_db']:.1f}"
            if reason_middle["line"] is not None:
                assert reason_middle["line"] == f"{check['line_frequency_hz']:.2f}"
            # Both surfaces state the same offset, form and level for the line.
            assert _middle(statement, head).group(0) == reason_middle.group(0)
    assert weak_seen > 0


def test_supports_fault_type_follows_state_on_every_synthetic_check(
    synthetic_results,
):
    for result in synthetic_results:
        for check in result["fault_checks"]:
            keys = list(check)

            assert "supports_fault_type" in keys
            assert check["supports_fault_type"] == (check["state"] == "supported")
            assert keys.index("supports_fault_type") == keys.index("detected") + 1


def test_a_detected_line_that_is_not_counted_does_not_support_its_type():
    freqs, mags = _noise_spectrum(FAULT_FREE_SEED + 4402, bins=4000)
    mags = _with_line(freqs, mags, 300.0, power=400.0)

    (check,) = evaluate_hypotheses(freqs, mags, [LABEL], shaft_hz=29.95, cage_hz=None)[
        "checks"
    ]

    assert check["state"] == "unconfirmed"
    assert check["detected"] is True
    assert check.get("supports_fault_type") is False


def test_a_cage_held_back_by_the_rolling_element_rule_does_not_support_its_type():
    """The cage line and its 2x stand out, and so does the 2 x BSF line: the
    hold-back runs after the line test, and the field follows the final state."""
    freqs, mags = _noise_spectrum(FAULT_FREE_SEED + 4600)
    for line_hz in (11.93, 23.86, 141.16):
        mags = _with_line(freqs, mags, line_hz, power=400.0)

    cage = evaluate_hypotheses(
        freqs, mags, [CAGE, BALL], shaft_hz=29.95, cage_hz=11.93
    )["checks"][0]

    assert (cage["state"], cage["state_reason"]) == (
        "unconfirmed",
        "rolling_element_line_present",
    )
    assert cage["detected"] is True
    assert cage.get("supports_fault_type") is False


def test_a_check_the_experimental_rule_supports_by_its_combined_test_supports_its_type():
    expected = [("BPFI", 162.19), ("FTF", 11.93)]
    lines = {162.2: 9.0, 132.2: 2.6, 192.1: 2.6}
    combined = []
    for seed in range(60):
        freqs, mags = _spectrum(seed, lines)
        evidence = _evaluate(freqs, mags, rule=UNION, expected=expected)
        for check in evidence["checks"]:
            assert check.get("supports_fault_type") == (check["state"] == "supported")
            if check["state"] == "supported" and be._combined_only(check):
                combined.append(check)
    assert combined


#: Half a unit in the last place of a three-decimal frequency field (Hz).
FIELD_ROUNDING_HZ = 0.0005
#: Half a unit in the last place of ``deviation_pct`` (percentage points).
DEVIATION_ROUNDING_PCT = 0.005
FLOAT_TOLERANCE = 1e-9


def _offset_bound(check):
    """How far the sentences' offset may lie from ``deviation_pct`` by rounding
    alone, from the line fields only.

    The sentences compute the offset from the peak and line-tested fields,
    each rounded to three decimals; ``deviation_pct`` is the same quantity
    from the unrounded values, rounded to two decimals. The true offset lies
    within the rounding box of the two fields, and the offset is linear in the
    peak and monotonic in the line, so its extremes over the box are at the
    corners.

    The box is centred on the offset computed here from the two fields, never
    on the helper under test, so a wrong helper cannot widen its own bound.
    """
    peak, line = check["line_peak_hz"], check["line_frequency_hz"]
    offset = (peak - line) / line * 100
    corners = (
        100 * ((peak + dp) - (line + dl)) / (line + dl)
        for dp in (-FIELD_ROUNDING_HZ, FIELD_ROUNDING_HZ)
        for dl in (-FIELD_ROUNDING_HZ, FIELD_ROUNDING_HZ)
    )
    widest = max(abs(corner - offset) for corner in corners)
    return DEVIATION_ROUNDING_PCT + widest + FLOAT_TOLERANCE


def _assert_offsets_agree_with_deviation(checks):
    compared = 0
    for check in checks:
        if check["state"] not in ("unconfirmed", "shared"):
            continue
        compared += 1
        offset = be._line_deviation(check)
        assert abs(offset - check["deviation_pct"]) <= _offset_bound(check), (
            check["fault_type"],
            offset,
            check["deviation_pct"],
        )
    return compared


def test_the_printed_offset_agrees_with_deviation_on_synthetic_checks(
    synthetic_results,
):
    compared = sum(
        _assert_offsets_agree_with_deviation(result["fault_checks"])
        for result in synthetic_results
    )

    assert compared > 0


# --- Engine outputs: the T2 matrix ----------------------------------------------


@pytest.mark.parametrize("case_id", list(REPORTED_CASES))
def test_supports_fault_type_follows_state_in_the_t2_matrix(
    case_id, t2_sandbox, monkeypatch
):
    runs = run_case(case_id, t2_sandbox, monkeypatch)
    faults = runs["dv"].get("bearing_faults") or {}

    checks = faults.get("fault_checks") or []
    for check in checks:
        assert check.get("supports_fault_type") == (check["state"] == "supported")
    _assert_offsets_agree_with_deviation(checks)


# --- The descriptions and the several-types reason ------------------------------


class TestNonRankingTexts:
    @staticmethod
    def _properties():
        return BearingFaultCheckResult.model_json_schema()["properties"]

    def test_the_new_field_follows_detected_with_its_description(self):
        properties = self._properties()
        names = list(properties)

        assert "supports_fault_type" in names
        assert names.index("supports_fault_type") == names.index("detected") + 1
        assert properties["supports_fault_type"]["type"] == "boolean"
        assert properties["supports_fault_type"]["description"] == (
            SUPPORTS_DESCRIPTION
        )
        assert "supports_fault_type" in (
            BearingFaultCheckResult.model_json_schema()["required"]
        )

    def test_detected_carries_its_deprecation_note(self):
        description = self._properties()["detected"]["description"]

        assert description.endswith(
            "state says whether the line supports this fault type." + DETECTED_NOTE
        )

    def test_evidence_strength_says_a_grade_does_not_rank_hypotheses(self):
        description = self._properties()["evidence_strength"]["description"]

        assert (
            "It counts lines of one envelope spectrum: it does not grade the "
            "bearing's condition, it is not a probability, "
            "and it does not confirm a fault." + GRADE_NOTE
        ) in description
        assert description.endswith(GRADE_NOTE)

    def test_state_names_every_field_derived_from_it(self):
        description = self._properties()["state"]["description"]

        assert description.endswith(STATE_CLOSING)
        assert STATE_CLOSING_BEFORE not in description

    def test_a_several_types_reason_says_grades_do_not_rank_the_types(self):
        expected = [("BPFO", 107.36), ("GMF", 350.0)]
        freqs, mags = _spectrum(
            5, {107.4: 9.0, 214.8: 9.0, 322.2: 9.0, 350.0: 9.0, 700.0: 9.0}
        )

        evidence = _evaluate(freqs, mags, expected=expected)

        assert evidence["outcome"] == "several_types"
        assert SEVERAL_TYPES_SENTENCE in evidence["outcome_reason"]
