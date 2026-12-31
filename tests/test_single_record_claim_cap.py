"""One record never singles out a bearing fault type.

The claim rule qualifies an indicated type that nothing else qualifies with the
single condition ``single_record``. These tests pin what that changes and what
it leaves as it was:

- no claim reaches ``single_spectrum_evidence``, ``most_likely_fault`` and its
  canonical form are null for every check, and the claim policy is 3 (4 under
  the experimental controlled_union_v1 rule);
- the single-record claims are exactly the claims the earlier rule stated at
  ``single_spectrum_evidence``, and every other claim is the earlier one;
- the statement says what the envelope evidence is consistent with and, in the
  same sentence, the other periodic sources one spectrum cannot tell apart; it
  keeps the limitations and ends with the line test's assumption;
- the claim is still a bearing finding, which is reported and adds no evidence
  point, and an acceptable ISO zone still gets a disagreement entry, which
  names the line, not a defect;
- the sentences of the earlier single-type statements are gone, and nothing
  renders them;
- under the experimental controlled_union_v1 rule, a line its combined test
  alone supports is described as such on every surface (statement,
  disagreement entry, envelope label, badge): no further line is counted on
  its own.

Every expectation follows from how the evidence or the signal was built. Each
test fails when the rule it names is removed.
"""

import re

import numpy as np
import pytest

from _bearing_scenarios import FREQUENCIES_6205
from test_advisory import _bearing_faults, _diagnosis, _iso_assessed, _scenario
from test_bearing_claims import (
    ASSUMPTION,
    FS,
    SHAFT_HZ,
    _catalog,
    _claim,
    _constructed,
    _outer_race,
    _summary,
)
from test_bearing_corroboration_rule import UNION, _spectrum
from test_bearing_corroboration_rule import _summary as _union_summary
from predictive_maintenance_mcp import report_generator
from predictive_maintenance_mcp.decision_support.advisory import (
    EVIDENCE_GRADE_BOUNDS,
    EVIDENCE_POINTS,
    build_advisory,
    collect_statements,
    score_evidence_strength,
)
from predictive_maintenance_mcp.diagnostics import bearing_claims
from predictive_maintenance_mcp.diagnostics import bearing_evidence as be
from predictive_maintenance_mcp.diagnostics.bearing_analyzer import (
    _hypotheses,
    check_all_bearing_faults,
    check_frequency_set,
)
from predictive_maintenance_mcp.diagnostics.bearing_claims import (
    CLAIM_POLICY_VERSION,
    CLAIM_POLICY_VERSION_CONTROLLED_UNION,
    CLAIM_SENTENCES,
    claim_actions,
    claim_statement,
    counts_as_finding,
    named_candidate,
)

#: The 6205 frequencies without a cage line, so no cage rate is declared.
NO_CAGE = {k: v for k, v in FREQUENCIES_6205.items() if k != "FTF"}
#: A declared line outside the bearing vocabulary.
GMF = {"GMF": 300.0}

#: Claims of the earlier rule (policy 1) on constructed evidence: (level,
#: conditions, limitations). Read from that rule's tests and confirmed on the
#: tree before this change; never computed by the code under test.
EARLIER_RULE = {
    "outer_race": (
        FREQUENCIES_6205,
        {"BPFO": "supported"},
        {},
        SHAFT_HZ,
        "unknown",
        ("single_spectrum_evidence", [], []),
    ),
    "testable_cage": (
        FREQUENCIES_6205,
        {"BPFO": "supported", "FTF": "absent"},
        {},
        SHAFT_HZ,
        "unknown",
        ("single_spectrum_evidence", [], []),
    ),
    "cage_comb": (
        FREQUENCIES_6205,
        {"BPFO": "supported", "FTF": "not_testable"},
        {},
        SHAFT_HZ,
        "unknown",
        ("qualified", ["cage_comb_not_excluded"], []),
    ),
    "inner_race_sideband": (
        FREQUENCIES_6205,
        {"BPFO": "supported", "BPFI": "unconfirmed"},
        {},
        SHAFT_HZ,
        "unknown",
        ("qualified", ["inner_race_sideband_not_excluded"], []),
    ),
    "no_speed": (
        FREQUENCIES_6205,
        {"BPFO": "supported"},
        {},
        None,
        "unknown",
        ("qualified", ["shaft_tests_not_run"], []),
    ),
    "several_types": (
        FREQUENCIES_6205,
        {"BPFO": "supported", "BPFI": "supported"},
        {},
        SHAFT_HZ,
        "unknown",
        ("qualified", ["several_types"], []),
    ),
    "several_types_no_speed": (
        FREQUENCIES_6205,
        {"BPFO": "supported", "BPFI": "supported"},
        {},
        None,
        "unknown",
        ("qualified", ["several_types", "shaft_tests_not_run"], []),
    ),
    "sideband_only_inner_race": (
        FREQUENCIES_6205,
        {"BPFI": "supported"},
        {"counted": ("sideband",)},
        SHAFT_HZ,
        "unknown",
        ("single_spectrum_evidence", [], ["sideband_only_corroboration"]),
    ),
    "undeclared_cage": (
        NO_CAGE,
        {"BPFO": "supported"},
        {},
        SHAFT_HZ,
        "unknown",
        ("single_spectrum_evidence", [], ["cage_not_declared"]),
    ),
    "label": (
        GMF,
        {"GMF": "supported"},
        {},
        SHAFT_HZ,
        "unknown",
        ("single_spectrum_evidence", [], []),
    ),
    "label_no_speed": (
        GMF,
        {"GMF": "supported"},
        {},
        None,
        "unknown",
        ("single_spectrum_evidence", [], []),
    ),
    "rolling_element_held_back": (
        FREQUENCIES_6205,
        {"FTF": "unconfirmed", "BSF": "unconfirmed"},
        {"reasons": {"FTF": "rolling_element_line_present"}},
        SHAFT_HZ,
        "unknown",
        ("qualified", ["rolling_element_held_back"], []),
    ),
    "inconclusive": (
        FREQUENCIES_6205,
        {"BPFO": "unconfirmed"},
        {},
        SHAFT_HZ,
        "unknown",
        ("withheld", ["inconclusive"], []),
    ),
    "nothing_testable": (
        FREQUENCIES_6205,
        {k: "not_testable" for k in FREQUENCIES_6205},
        {},
        SHAFT_HZ,
        "unknown",
        ("withheld", ["nothing_testable"], []),
    ),
    "no_indication": (
        FREQUENCIES_6205,
        {},
        {},
        SHAFT_HZ,
        "unknown",
        ("withheld", ["no_indication"], []),
    ),
    "generated_without_noise": (
        FREQUENCIES_6205,
        {"BPFO": "supported"},
        {},
        SHAFT_HZ,
        "known_inapplicable",
        ("withheld", ["generated_without_noise"], []),
    ),
}

#: The competing sources the statement names beside the defect.
SOURCES = (
    "an electrical supply line",
    "another machine component",
    "a shaft harmonic if the declared speed is not the actual one",
    "residue of the band-pass filter on a record with little broadband noise",
    "the difference frequency of two strong tones inside the analysed band",
)

#: A defect phrase the statements use, and the words that name another source
#: in the same sentence.
DEFECT_PHRASE = re.compile(
    r"\b(?:an outer-race|an inner-race|a rolling-element|a cage) defect\b"
)
OTHER_SOURCE = ("another periodic source", "shaft-rate modulation of the background")

#: Fragments of the earlier single-type sentences, which no surface may render.
EARLIER_SENTENCES = re.compile(
    r"consistent with [^.,;]*: the |warrants confirmation despite the acceptable zone"
)


def _built(case: str):
    frequencies, states, kwargs, shaft_hz, eligibility, _ = EARLIER_RULE[case]
    hypotheses, evidence = _constructed(frequencies, states, **kwargs)
    claim = _claim(hypotheses, evidence, eligibility=eligibility, shaft_hz=shaft_hz)
    return hypotheses, evidence, claim


def _first_sentence(statement: str) -> str:
    return re.split(r"(?<=\.)\s+", statement)[0]


def _combined_only_inner_race() -> dict:
    """An inner race the experimental rule supports through a combined test of
    two shaft-rate sidebands, none counted on its own (a seeded search)."""
    expected = [("BPFI", 162.19), ("FTF", 11.93)]
    lines = {162.2: 9.0, 132.2: 2.6, 192.1: 2.6}
    for seed in range(200):
        freqs, mags = _spectrum(seed, lines)
        evidence = be.evaluate_hypotheses(
            freqs,
            mags,
            _hypotheses(expected),
            shaft_hz=29.95,
            cage_hz=11.93,
            envelope_band_hz=300.0,
            corroboration_rule=UNION,
        )
        if evidence["outcome"] == "indicated" and be._combined_only(
            evidence["checks"][0]
        ):
            return _union_summary(evidence, expected=expected)
    pytest.fail("no combined-only inner-race support in 200 seeds")


# ===========================================================================
# The field contract and the claim policy versions
# ===========================================================================


class TestFieldContract:
    @pytest.mark.parametrize("case", list(EARLIER_RULE))
    def test_no_constructed_claim_singles_out_a_type(self, case):
        _, evidence, claim = _built(case)

        assert claim["level"] != "single_spectrum_evidence"
        assert named_candidate(claim, evidence) is None
        assert claim["policy_version"] == 3

    def test_an_indicated_outer_race_names_no_most_likely_fault(self):
        """At 10 s the cage line is testable and the record holds no inner-race
        defect: nothing but the one record qualifies the indication."""
        result = _catalog(_outer_race(10.0, -15.0, 0))

        assert result["outcome"] == "indicated"
        assert [c["fault_type"] for c in result["candidates"]] == ["BPFO"]
        assert result["claim"]["conditions"] == ["single_record"]
        assert result["most_likely_fault"] is None
        assert result["most_likely_fault_canonical"] is None
        assert result["claim"]["policy_version"] == 3

    def test_a_declared_label_names_no_most_likely_fault(self):
        result = check_frequency_set(
            _outer_race(10.0, -15.0, 0), FS, {"GMF": FREQUENCIES_6205["BPFO"]}, 1797.0
        )

        assert result["outcome"] == "indicated"
        assert result["claim"]["conditions"] == ["single_record"]
        assert result["most_likely_fault"] is None
        assert result["most_likely_fault_canonical"] is None

    def test_the_experimental_rule_names_no_most_likely_fault_and_is_policy_four(self):
        result = check_all_bearing_faults(
            _outer_race(10.0, -15.0, 0),
            FS,
            "6205",
            1797.0,
            corroboration_rule="controlled_union_v1",
        )

        assert result["claim"]["conditions"] == ["single_record"]
        assert result["most_likely_fault"] is None
        assert result["claim"]["policy_version"] == 4

    def test_the_policy_versions_are_three_and_four(self):
        """Pinned as values, so a changed constant cannot pass unseen."""
        assert (CLAIM_POLICY_VERSION, CLAIM_POLICY_VERSION_CONTROLLED_UNION) == (3, 4)


# ===========================================================================
# The single-record claims are exactly the earlier single-type claims
# ===========================================================================


def _under_this_rule(earlier: tuple) -> tuple:
    level, conditions, limitations = earlier
    if level == "single_spectrum_evidence":
        assert conditions == []
        return "qualified", ["single_record"], limitations
    return earlier


@pytest.mark.parametrize("case", list(EARLIER_RULE))
def test_only_the_earlier_single_type_claims_become_single_record(case):
    *_, earlier = EARLIER_RULE[case]
    _, _, claim = _built(case)

    assert (claim["level"], claim["conditions"], claim["limitations"]) == (
        _under_this_rule(earlier)
    )
    assert ("single_record" in claim["conditions"]) is (
        earlier[0] == "single_spectrum_evidence"
    )


# ===========================================================================
# The statement
# ===========================================================================


class TestSingleRecordStatement:
    def test_the_bearing_statement_names_the_competing_sources_beside_the_defect(self):
        hypotheses, evidence, claim = _built("outer_race")
        statement = claim_statement(claim, evidence, hypotheses)

        assert statement == (
            "The envelope evidence of this single spectrum is consistent with an "
            "outer-race defect, but also with another periodic source at this "
            "frequency, such as a bearing in good condition, an electrical supply "
            "line, another machine component, a shaft harmonic if the declared speed "
            "is not the actual one, residue of the band-pass filter on a record with "
            "little broadband noise, or the difference frequency of two strong tones "
            "inside the analysed band. One spectrum cannot tell them apart, so no "
            "single fault type is named from it: the outer-race line (BPFO) at "
            f"{FREQUENCIES_6205['BPFO']:.2f} Hz stands 20.0 dB above the local noise "
            "floor, and the further lines the check counts lie in the same spectrum "
            f"and are not independent evidence. {ASSUMPTION}"
        )
        first = _first_sentence(statement)
        assert "consistent with an outer-race defect" in first
        for source in SOURCES:
            assert source in first, source

    def test_the_label_statement_names_no_defect_and_no_shaft_order(self):
        hypotheses, evidence, claim = _built("label")
        statement = claim_statement(claim, evidence, hypotheses)

        assert statement == (
            "The envelope evidence of this single spectrum is consistent with a "
            "periodic line at the declared GMF frequency, which one spectrum cannot "
            "attribute to a source, so no source is named from it: the GMF line at "
            "300.00 Hz stands 20.0 dB above the local noise floor, and the further "
            f"lines the check counts lie in the same spectrum and are not independent "
            f"evidence. {ASSUMPTION}"
        )
        assert "defect" not in statement and "shaft" not in statement

    def test_a_defect_is_never_named_without_another_source_in_the_same_sentence(self):
        """Every bearing surface of a single-record diagnosis in zone A, and the
        statement of an inner race corroborated by sidebands alone."""
        scenario = _scenario(_outer_race(10.0, -15.0, 0), FS, 1797.0)
        diagnosis = {**scenario["diagnosis"], "iso_severity": _iso_assessed(zone="A")}
        assert diagnosis["bearing_faults"]["claim"]["conditions"] == ["single_record"]
        advisory = build_advisory(diagnosis)
        faults = diagnosis["bearing_faults"]
        hypotheses, evidence, claim = _built("sideband_only_inner_race")
        texts = [
            *collect_statements(advisory),
            faults["overall_assessment"],
            faults["outcome_reason"],
            faults["next_step"],
            *claim_actions(faults),
            claim_statement(claim, evidence, hypotheses),
        ]
        sentences = [s for t in texts if t for s in re.split(r"(?<=\.)\s+", t)]
        named = [s for s in sentences if DEFECT_PHRASE.search(s)]

        assert named, "the statement should name the defect as one possible source"
        for sentence in named:
            assert any(o in sentence for o in OTHER_SOURCE), sentence

    def test_the_limitations_are_kept_and_the_assumption_closes_the_statement(self):
        hypotheses, evidence, claim = _built("sideband_only_inner_race")
        sideband = claim_statement(claim, evidence, hypotheses)
        hypotheses, evidence, claim = _built("undeclared_cage")
        cage = claim_statement(claim, evidence, hypotheses)

        assert sideband.endswith(
            "are not independent evidence. Its only corroborating lines are "
            "shaft-rate sidebands, which shaft-rate modulation of the background can "
            "also produce, so they do not independently confirm an inner-race defect. "
            f"{ASSUMPTION}"
        )
        assert cage.endswith(
            "are not independent evidence. No cage rate was declared, so whether "
            f"cage-rate lines could explain this line was not assessed. {ASSUMPTION}"
        )

    def test_the_experimental_rule_keeps_its_sideband_limitation(self):
        summary = _combined_only_inner_race()

        assert summary["claim"]["conditions"] == ["single_record"]
        assert summary["claim"]["limitations"] == ["sideband_only_corroboration"]
        assert summary["claim"]["policy_version"] == 4
        assert summary["overall_assessment"].startswith(
            "The envelope evidence of this single spectrum is consistent with an "
            "inner-race defect, but also with another periodic source"
        )
        assert "include shaft-rate sidebands" in summary["overall_assessment"]
        assert "controlled_union_v1" in summary["overall_assessment"]

    def test_the_action_is_the_confirmation_step_and_names_no_element(self):
        hypotheses, evidence, claim = _built("outer_race")
        (action,) = claim_actions(_summary(hypotheses, evidence, claim))

        assert action.startswith(
            "Bearing 6205: confirm the single-spectrum indication by comparison with a "
            "comparable earlier measurement or an independently established reference "
            "of the same point, or with other independent evidence."
        )
        assert "outer race" not in action and "inspect" not in action.lower()


# ===========================================================================
# Evidence points and the disagreement entry
# ===========================================================================


class TestEvidencePointsAndDisagreement:
    def test_a_single_record_claim_is_a_finding_that_adds_no_point(self):
        """While a bearing finding had a point, zone D graded "strong" here and
        zone A "weak"."""
        faults = _bearing_faults()
        assert faults["claim"]["conditions"] == ["single_record"]

        assert counts_as_finding(faults["claim"])
        assert (
            score_evidence_strength(_iso_assessed(zone="D"), faults, None) == "moderate"
        )
        assert score_evidence_strength(_iso_assessed(zone="A"), faults, None) == "none"
        assert EVIDENCE_POINTS == {"iso_zone_c": 1.0, "iso_zone_d": 2.0}
        assert EVIDENCE_GRADE_BOUNDS == (("weak", 2.0), ("moderate", 3.0))

    @pytest.mark.parametrize("zone", ["A", "B"])
    def test_an_acceptable_zone_keeps_the_entry_and_it_names_the_line(self, zone):
        advisory = build_advisory(
            _diagnosis(
                iso=_iso_assessed(zone=zone, rms=0.9), bearing_faults=_bearing_faults()
            )
        )
        (entry,) = advisory["disagreements"]

        assert entry["statement"] == (
            f"Indicators differ. Zone {zone} describes overall vibration energy as "
            "acceptable, while the envelope spectrum of this single record shows the "
            "outer-race line (BPFO) above the local noise floor, with further lines "
            "the check counts. Both can hold: a localised defect can stand out in "
            "the envelope spectrum while adding little broadband energy, and so can "
            "a bearing in good condition or another periodic source at this "
            "frequency, such as an electrical supply line, another machine "
            "component, a shaft harmonic if the declared speed is not the actual "
            "one, residue of the band-pass filter on a record with little broadband "
            "noise, or the difference frequency of two strong tones inside the "
            "analysed band. The line warrants a comparison with a comparable earlier "
            "measurement or an independently established reference, or other "
            "independent evidence, despite the acceptable zone; it is not a "
            "confirmed fault."
        )

    def test_a_declared_label_gets_the_label_entry(self):
        check = check_frequency_set(
            _outer_race(10.0, -15.0, 0), FS, {"GMF": FREQUENCIES_6205["BPFO"]}, 1797.0
        )
        advisory = build_advisory(
            _diagnosis(iso=_iso_assessed(zone="A", rms=0.9), bearing_faults=check)
        )
        (entry,) = advisory["disagreements"]

        assert entry["statement"] == (
            "Indicators differ. Zone A describes overall vibration energy as "
            "acceptable, while the envelope spectrum of this single record shows the "
            "GMF line above the local noise floor, with further lines the check "
            "counts. Both can hold: a periodic line can stand out in the envelope "
            "spectrum while adding little broadband energy, and one spectrum cannot "
            "attribute a periodic line at the declared GMF frequency to a source. The "
            "line warrants a comparison with a comparable earlier measurement or an "
            "independently established reference, or other independent evidence, "
            "despite the acceptable zone; it is not a confirmed fault."
        )

    @pytest.mark.parametrize("zone", ["C", "D"])
    def test_an_elevated_zone_has_no_bearing_entry(self, zone):
        advisory = build_advisory(
            _diagnosis(iso=_iso_assessed(zone=zone), bearing_faults=_bearing_faults())
        )

        assert advisory["disagreements"] == []


# ===========================================================================
# The experimental rule's combined test alone
# ===========================================================================

#: The clause the statements say when the experimental rule's combined test
#: alone supports the line, in place of the further lines the check counts.
NO_LINE_COUNTED = (
    "; no further line is counted on its own, the only further support is the "
    "combined test of the experimental controlled_union_v1 corroboration rule in the "
    "same spectrum, and lines of one spectrum are not independent evidence."
)
#: The same idea in the disagreement entries and the envelope labels.
WITH_NO_LINE_COUNTED = (
    "with no further line counted on its own and the combined test of the "
    "experimental controlled_union_v1 corroboration rule as its only further support"
)
#: The released rule's texts, which stay as approved wherever a line is counted.
WITH_COUNTED_LINES = "with further lines the check counts"
#: The envelope label's close when the check ran without a shaft speed.
NO_SPEED = (
    "; shaft speed was not available to this check, so the shaft-rate sideband test "
    "and the shaft-order test did not run"
)
#: Spectra in which the experimental rule supports the first line through its
#: combined test alone: an inner race with two weak shaft-rate sidebands, and a
#: declared label with two weak harmonics, both at 1797 rpm.
COMBINED_ONLY = {
    "inner_race": (
        {"BPFI": 162.19, "FTF": 11.93},
        {162.2: 9.0, 132.2: 2.6, 192.1: 2.6},
    ),
    "label": ({"GMF": 162.19}, {162.2: 9.0, 324.4: 2.6, 486.6: 2.6}),
}


def _combined_only(case: str) -> dict:
    """A check_frequency_set result whose one candidate the experimental rule
    supports by its combined test alone (a seeded search over the spectrum)."""
    frequencies, lines = COMBINED_ONLY[case]
    signal = np.random.default_rng(0).standard_normal(int(FS * 10))
    for seed in range(200):
        result = check_frequency_set(
            signal,
            FS,
            frequencies,
            1797.0,
            spectrum=_spectrum(seed, lines),
            corroboration_rule=UNION,
        )
        if result["outcome"] == "indicated" and be._combined_only(
            result["fault_checks"][0]
        ):
            assert result["claim"]["conditions"] == ["single_record"]
            return result
    pytest.fail(f"no combined-only support for {case} in 200 seeds")


#: Spectra under the experimental rule where a further line is counted on its
#: own: the inner race with two strong shaft-rate sidebands; and a mixed record,
#: an outer race counted through a strong harmonic beside an inner race the
#: combined test alone supports through two weak sidebands.
UNION_COUNTED = ({"BPFI": 162.19, "FTF": 11.93}, {162.2: 9.0, 132.2: 6.0, 192.1: 6.0})
UNION_MIXED = (
    {"BPFO": 107.36, "BPFI": 162.19, "FTF": 11.93},
    {107.4: 9.0, 214.7: 6.0, 162.2: 9.0, 132.2: 2.6, 192.1: 2.6},
)


def _union_result(case: tuple, accept) -> dict:
    """The first check_frequency_set result under the experimental rule that
    ``accept`` takes (a seeded search over the spectrum)."""
    frequencies, lines = case
    signal = np.random.default_rng(0).standard_normal(int(FS * 10))
    for seed in range(200):
        result = check_frequency_set(
            signal,
            FS,
            frequencies,
            1797.0,
            spectrum=_spectrum(seed, lines),
            corroboration_rule=UNION,
        )
        if accept(result):
            return result
    pytest.fail(f"no accepted result for {frequencies} in 200 seeds")


def _counted_on_its_own(result: dict) -> bool:
    return result["outcome"] == "indicated" and not be._combined_only(
        result["fault_checks"][0]
    )


def _mixed_support(result: dict) -> bool:
    states = {
        c["fault_type"]: (c["state"], be._combined_only(c))
        for c in result["fault_checks"]
    }
    return (
        result["outcome"] == "several_types"
        and states["BPFO"] == ("supported", False)
        and states["BPFI"] == ("supported", True)
    )


def _line(result: dict) -> tuple[float, float]:
    check = result["fault_checks"][0]
    return check["line_peak_hz"], check["level_db"]


class TestCombinedOnlyPath:
    """Under the experimental rule a line its combined test alone supports is
    described as such: no further line is counted on its own, on every surface
    the result reaches. Elsewhere the approved texts stay as they are."""

    def test_the_statement_says_no_further_line_is_counted_on_its_own(self):
        result = _combined_only("inner_race")
        peak, level = _line(result)
        statement = result["overall_assessment"]

        assert statement.startswith(
            "The envelope evidence of this single spectrum is consistent with an "
            "inner-race defect, but also with another periodic source at this frequency"
        )
        assert (
            f"the inner-race line (BPFI) at {peak:.2f} Hz stands {level:.1f} dB above "
            "the local noise floor" + NO_LINE_COUNTED + " The further lines tested "
            "together include shaft-rate sidebands"
        ) in statement
        assert "the check counts" not in statement
        (counted,) = bearing_claims.counted_lines_statements(result)[:1]
        assert "No further line is counted on its own" in counted

    def test_a_declared_label_statement_says_no_further_line_is_counted(self):
        result = _combined_only("label")
        peak, level = _line(result)

        assert result["overall_assessment"].startswith(
            "The envelope evidence of this single spectrum is consistent with a "
            "periodic line at the declared GMF frequency, which one spectrum cannot "
            "attribute to a source, so no source is named from it: the GMF line at "
            f"{peak:.2f} Hz stands {level:.1f} dB above the local noise floor"
            + NO_LINE_COUNTED
            + f" {ASSUMPTION}"
        )

    def test_the_disagreement_entry_says_no_further_line_is_counted(self):
        advisory = build_advisory(
            _diagnosis(
                iso=_iso_assessed(zone="A", rms=0.9),
                bearing_faults=_combined_only("inner_race"),
            )
        )
        (entry,) = advisory["disagreements"]

        assert entry["statement"] == (
            "Indicators differ. Zone A describes overall vibration energy as "
            "acceptable, while the envelope spectrum of this single record shows the "
            "inner-race line (BPFI) above the local noise floor, "
            + WITH_NO_LINE_COUNTED
            + ". Both can hold: a localised defect can stand out in the envelope "
            "spectrum while adding little broadband energy, and so can a bearing in "
            "good condition or another periodic source at this frequency, such as an "
            "electrical supply line, another machine component, a shaft harmonic if "
            "the declared speed is not the actual one, residue of the band-pass "
            "filter on a record with little broadband noise, or the difference "
            "frequency of two strong tones inside the analysed band. The line "
            "warrants a comparison with a comparable earlier measurement or an "
            "independently established reference, or other independent evidence, "
            "despite the acceptable zone; it is not a confirmed fault."
        )

    def test_a_declared_label_disagreement_says_no_further_line_is_counted(self):
        advisory = build_advisory(
            _diagnosis(
                iso=_iso_assessed(zone="B", rms=2.0),
                bearing_faults=_combined_only("label"),
            )
        )
        (entry,) = advisory["disagreements"]

        assert entry["statement"] == (
            "Indicators differ. Zone B describes overall vibration energy as "
            "acceptable, while the envelope spectrum of this single record shows the "
            "GMF line above the local noise floor, "
            + WITH_NO_LINE_COUNTED
            + ". Both can hold: a periodic line can stand out in the envelope spectrum "
            "while adding little broadband energy, and one spectrum cannot attribute a "
            "periodic line at the declared GMF frequency to a source. The line warrants "
            "a comparison with a comparable earlier measurement or an independently "
            "established reference, or other independent evidence, despite the "
            "acceptable zone; it is not a confirmed fault."
        )

    @pytest.mark.parametrize(
        "case, name, speed",
        [
            ("inner_race", "BPFI", 29.95),
            ("inner_race", "BPFI", None),
            ("label", "GMF", 29.95),
        ],
    )
    def test_the_envelope_label_says_no_further_line_is_counted(
        self, case, name, speed
    ):
        result = {**_combined_only(case), "shaft_frequency_hz": speed}
        peak, level = _line(result)
        (label,) = bearing_claims.envelope_labels(result)

        assert label == (
            f"{name} line at {peak:.2f} Hz, {level:.1f} dB above the local noise "
            "floor, "
            + WITH_NO_LINE_COUNTED
            + " in this spectrum"
            + (NO_SPEED if speed is None else "")
        )

    def test_the_advisory_badge_is_the_combined_test_badge(self):
        rows = {
            row["fault_type"]: row["badge"]
            for row in build_advisory(
                _diagnosis(bearing_faults=_combined_only("inner_race"))
            )["bearing_match"]["rows"]
        }

        assert rows == {
            "BPFI": "above the floor, combined test only",
            "FTF": "not above the floor",
        }

    def test_the_envelope_report_badge_is_the_combined_test_badge(
        self, monkeypatch, tmp_path
    ):
        seen = {}
        monkeypatch.setattr(report_generator, "REPORTS_DIR", tmp_path)
        monkeypatch.setattr(
            report_generator,
            "create_envelope_report",
            lambda **kwargs: seen.update(kwargs) or "<html></html>",
        )
        rng = np.random.default_rng(1)
        report_generator.save_envelope_report(
            signal_file="combined_only.csv",
            sampling_rate=FS,
            filter_band=(500.0, 5000.0),
            filtered_signal=rng.standard_normal(1200),
            envelope=rng.random(1200),
            env_frequencies=np.linspace(0.0, 1000.0, 2001),
            env_magnitudes=rng.random(2001) + 1.0,
            line_check=_combined_only("inner_race"),
        )
        rows = {row["name"]: row["badge"] for row in seen["line_test"]["rows"]}

        assert rows == {
            "BPFI": "above the floor, combined test only",
            "FTF": "not above the floor",
        }

    def test_a_line_counted_on_its_own_keeps_the_approved_texts(self):
        """The experimental rule alone does not select a variant: where a
        further line is counted on its own, every text stays as approved."""
        result = _union_result(UNION_COUNTED, _counted_on_its_own)
        advisory = build_advisory(
            _diagnosis(iso=_iso_assessed(zone="A", rms=0.9), bearing_faults=result)
        )
        (entry,) = advisory["disagreements"]
        rows = {r["fault_type"]: r["badge"] for r in advisory["bearing_match"]["rows"]}
        (label,) = bearing_claims.envelope_labels(result)

        assert result["claim"]["conditions"] == ["single_record"]
        assert result["claim"]["policy_version"] == 4
        assert (
            "and the further lines the check counts lie in the same spectrum and are "
            "not independent evidence."
        ) in result["overall_assessment"]
        assert "no further line" not in result["overall_assessment"]
        assert label.endswith(WITH_COUNTED_LINES + " in this spectrum")
        assert WITH_COUNTED_LINES + ". Both can hold" in entry["statement"]
        assert rows["BPFI"] == "above the floor, further lines counted"

    def test_each_line_of_a_mixed_result_is_described_by_its_own_support(self):
        result = _union_result(UNION_MIXED, _mixed_support)
        labels = {
            label.split(" line at ")[0]: label
            for label in bearing_claims.envelope_labels(result)
        }
        rows = {
            r["fault_type"]: r["badge"]
            for r in build_advisory(_diagnosis(bearing_faults=result))["bearing_match"][
                "rows"
            ]
        }

        assert result["claim"]["conditions"] == ["several_types"]
        assert labels["BPFI"].endswith(WITH_NO_LINE_COUNTED + " in this spectrum")
        assert labels["BPFO"].endswith(WITH_COUNTED_LINES + " in this spectrum")
        assert rows == {
            "BPFO": "above the floor, further lines counted",
            "BPFI": "above the floor, combined test only",
            "FTF": "not above the floor",
        }

    def test_where_a_line_is_counted_the_approved_texts_stay(self):
        faults = _bearing_faults()
        rows = {
            row["fault_type"]: row["badge"]
            for row in build_advisory(_diagnosis(bearing_faults=faults))[
                "bearing_match"
            ]["rows"]
        }

        assert faults["claim"]["conditions"] == ["single_record"]
        assert not be._combined_only(
            next(c for c in faults["fault_checks"] if c["fault_type"] == "BPFO")
        )
        assert rows["BPFO"] == "above the floor, further lines counted"
        assert (
            "and the further lines the check counts lie in the same spectrum and are "
            "not independent evidence."
        ) in faults["overall_assessment"]
        assert all(
            label.endswith(WITH_COUNTED_LINES + " in this spectrum")
            for label in bearing_claims.envelope_labels(
                {**faults, "shaft_frequency_hz": SHAFT_HZ}
            )
        )


# ===========================================================================
# The earlier single-type sentences
# ===========================================================================


def test_the_earlier_single_type_sentences_are_gone_and_never_rendered():
    for key in ("evidence", "evidence_label", "disagreement_evidence", "periodic_line"):
        assert key not in CLAIM_SENTENCES, key
    assert not hasattr(bearing_claims, "_defect_phrase")
    rendered = []
    for case in EARLIER_RULE:
        hypotheses, evidence, claim = _built(case)
        rendered.append(claim_statement(claim, evidence, hypotheses))
        rendered.extend(claim_actions(_summary(hypotheses, evidence, claim)))
    for zone in ("A", "B"):
        advisory = build_advisory(
            _diagnosis(
                iso=_iso_assessed(zone=zone, rms=0.9), bearing_faults=_bearing_faults()
            )
        )
        rendered.extend(collect_statements(advisory))
    label = check_frequency_set(
        _outer_race(10.0, -15.0, 0), FS, {"GMF": FREQUENCIES_6205["BPFO"]}, 1797.0
    )
    rendered.extend(
        collect_statements(
            build_advisory(
                _diagnosis(iso=_iso_assessed(zone="A", rms=0.9), bearing_faults=label)
            )
        )
    )

    assert not [t for t in rendered if t and EARLIER_SENTENCES.search(t)]
