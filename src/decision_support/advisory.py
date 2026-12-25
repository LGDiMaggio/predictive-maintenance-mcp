"""ISO 13374 Block 6 — server-authored advisory.

Every evaluative sentence a report shows a human is written *here*, by the
server that computed the numbers, from the closed lists of
:mod:`.statements` and :mod:`..diagnostics.bearing_claims`. Renderers place
these strings; they never compose their own. The evidence-strength grade of one
acquisition is scored here too (:func:`score_evidence_strength`), for the
diagnosis pipeline and for this payload alike.

This exists because the previous arrangement let the caller author report
content (see ``generate_diagnostic_report_docx``'s ``sections`` argument).
When the caller is a language model, the numbers survive the trip and the
labels do not: a superseded standard name, a machine-class vocabulary this
codebase does not use, and a "confidence" grade that
:mod:`..decision_support.recommendations` deliberately refuses to produce.

Three rules hold throughout:

1. Standard names, zone descriptions, and threshold provenance are read from
   :mod:`..diagnostics.iso20816` — the single source of that vocabulary — and
   never re-typed here.
2. No field, value, or sentence is a confidence or a probability. Evidential
   weight is conveyed by naming the facts that support a finding, and the
   categorical ``evidence_strength`` always travels with a sentence saying
   what it counts.
3. A missing input produces an authored statement about the absence and the
   conclusion it makes unavailable. It never produces a missing section — a
   silently absent block reads as "nothing to report".

Every bearing sentence, badge and action follows the bearing check's claim
(:mod:`..diagnostics.bearing_claims`) and the central matcher's per-line
states, from the same closed list of sentences. The per-check fields derived
from those states (``detected``, ``evidence_strength``,
``detected_frequency_hz``, ``magnitude``, ``deviation_pct``,
``harmonics_detected``) drive nothing here, and no inferred bearing fault type
is passed to the recommendation table.

The recommendations of one acquisition are written here once, by
:func:`advisory_entries`: ``diagnose_vibration`` shows their actions and the
report the whole entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from ..diagnostics.bearing_claims import (
    CLAIM_SENTENCES,
    QUALIFIED,
    SINGLE_RECORD,
    SINGLE_SPECTRUM_EVIDENCE,
    WITHHELD,
    claim_actions,
    counted_lines_statements,
    emphasised_candidates,
    evidence_disagreement_statement,
    line_test_statement,
    named_candidate,
    state_badge,
)
from .recommendations import Recommendation, recommendation_entries
from .statements import STATEMENTS

#: Block status vocabulary. ``ASSESSED`` means the block reached a verdict;
#: ``REFUSED`` means the engine declined to answer and said why; ``ABSENT``
#: means an input the block needs was never supplied.
ASSESSED = "assessed"
REFUSED = "refused"
ABSENT = "absent"

#: Status of the diagnosis's anomaly section when the named model gave no
#: verdict, with a ``reason`` and a ``remedy``. The report states such a
#: section as a refused block.
NOT_COMPUTED = "not_computed"

#: Always rendered next to ``evidence_strength``. The categorical value on its
#: own invites a reader, or a model, to hear a probability; this sentence is
#: what stops that reading.
EVIDENCE_STRENGTH_EXPLANATION = STATEMENTS["report_evidence_strength_explanation"]

#: The description of a bearing action, per claim level.
_ACTION_DESCRIPTION = {
    SINGLE_SPECTRUM_EVIDENCE: CLAIM_SENTENCES["action_description_evidence"],
    QUALIFIED: CLAIM_SENTENCES["action_description_qualified"],
    WITHHELD: CLAIM_SENTENCES["action_description_withheld"],
}

#: Urgency of a bearing action: a confirmation, comparison, reference, repeat
#: or acquisition step, never a maintenance action on the bearing.
_BEARING_ACTION_URGENCY = "medium"

#: Keys a ``diagnose_vibration`` result must carry. Guessing at a partial
#: result would produce authored sentences about numbers that were never
#: computed, which is the failure mode this module exists to prevent.
_REQUIRED_KEYS = ("signal_id", "iso_severity", "fft_summary", "stft_summary")

#: ISO zones that are no evidence of a problem: no evidence points, no
#: elevated-zone verdict, and the only zones an indicator disagreement is
#: named against.
ACCEPTABLE_ZONES = ("A", "B")

#: Which baseline delta leads the comparison sentence, most specific first.
#: Chosen by what the difference MEANS, not by magnitude: the two deltas are
#: measured in mm/s and percentage points, so "the biggest number" would
#: rank them by unit scale rather than by diagnostic weight — the anomaly
#: ratio, living on a 0-100 scale, would win almost every time.
_HEADLINE_ORDER = ("rms_velocity", "anomaly_ratio")

#: Anomaly-model verdicts that flag a departure from the learned pattern.
_ANOMALY_FLAGS = ("Faulty", "Suspicious")

#: The action after each of those verdicts.
_ANOMALY_LABEL_ACTIONS = {
    "Faulty": STATEMENTS["diagnosis_action_anomaly_faulty"],
    "Suspicious": STATEMENTS["diagnosis_action_anomaly_suspicious"],
}

#: The open intervals of peak over shaft frequency in which the strongest
#: line is stated as a shaft-order line, with the words of each order.
_ORDER_LINES = (
    (
        (0.9, 1.1),
        STATEMENTS["diagnosis_shaft_order_window_1x"],
        STATEMENTS["diagnosis_shaft_order_readings_1x"],
    ),
    (
        (1.9, 2.1),
        STATEMENTS["diagnosis_shaft_order_window_2x"],
        STATEMENTS["diagnosis_shaft_order_readings_2x"],
    ),
)

#: Points each finding of one acquisition adds to its evidence strength.
#: Elevated broadband vibration is direct physical evidence of a problem but is
#: not corroborated on its own. Only the ISO zone has entries. A bearing line
#: from one record and an anomaly-model label are reported, not counted: a
#: bearing in good condition can show the same line. Changing a weight changes
#: a statistical decision rule, not a wording.
EVIDENCE_POINTS = {
    "iso_zone_c": 1.0,
    "iso_zone_d": 2.0,
}

#: The grades above "none", each with the points it stays below; at or above
#: the last bound the grade is "strong". Severity alone (zone D, 2 points)
#: stays below "strong", so with these points no diagnosis reaches it.
EVIDENCE_GRADE_BOUNDS = (("weak", 2.0), ("moderate", 3.0))


# ---------------------------------------------------------------------------
# ISO severity
# ---------------------------------------------------------------------------


def _build_iso_block(iso: dict) -> dict:
    """Author the ISO severity block, or carry the engine's refusal forward."""
    if iso.get("status") == "refused":
        return {
            "status": REFUSED,
            "statement": STATEMENTS["report_iso_refused"].format(reason=iso["reason"]),
            "reason": iso["reason"],
            "remedy": iso["remedy"],
            "standard_note": None,
        }

    zone = iso["zone"]
    rms = iso["rms_velocity_mm_s"]
    severity = iso.get("severity_level", "")
    description = iso.get("zone_description", "")
    boundaries = iso.get("boundaries", {})

    statement = (
        STATEMENTS["report_iso_assessed"]
        .format(
            rms_velocity=rms,
            zone=zone,
            severity=severity,
            machine_group=iso.get("machine_group"),
            support_type=iso.get("support_type"),
            description=description,
        )
        .strip()
    )

    return {
        "status": ASSESSED,
        "statement": statement,
        "zone": zone,
        "severity_level": severity,
        "rms_velocity_mm_s": rms,
        "boundaries": boundaries,
        "evaluation_band": iso.get("frequency_range"),
        # Verbatim from iso20816 — the caveat that the 2022 edition merges
        # zones A and B travels with every verdict or it travels with none.
        "standard_note": iso.get("threshold_provenance"),
    }


# ---------------------------------------------------------------------------
# Bearing characteristic-frequency matching
# ---------------------------------------------------------------------------


def _build_bearing_block(
    bearing_faults: Optional[dict],
    bearing_check: Optional[dict],
    bearing_id: Optional[str],
) -> dict:
    """Author the bearing line-test block, or state why it was not attempted.

    A designation that was supplied but could not be checked (the pipeline's
    ``bearing_check`` is ``not_computed``) is a refusal with the engine's
    reason and remedy, never the "no designation supplied" absence. An
    assessed block states each tested line by its state and carries one row
    per line with its closed-list badge.
    """
    if bearing_check and bearing_check.get("status") == "not_computed":
        return {
            "status": REFUSED,
            "statement": STATEMENTS["report_bearing_not_computed"].format(
                reason=bearing_check["reason"]
            ),
            "reason": bearing_check["reason"],
            "remedy": bearing_check["remedy"],
            "bearing_id": bearing_id,
            "rows": [],
        }

    if not bearing_faults:
        return {
            "status": ABSENT,
            "statement": STATEMENTS["report_bearing_absent"],
            "remedy": STATEMENTS["report_bearing_absent_remedy"],
            "rows": [],
        }

    claim = bearing_faults["claim"]
    marked = {c["fault_type"] for c in emphasised_candidates(bearing_faults)}
    rows = []
    for check in bearing_faults["fault_checks"]:
        row = {
            "fault_type": check["fault_type"],
            "fault_canonical": check.get("fault_type_canonical"),
            "expected_hz": check["expected_frequency_hz"],
            "line_hz": check["line_frequency_hz"],
            "peak_hz": check.get("line_peak_hz"),
            "amplitude": check.get("line_amplitude"),
            "level_db": check.get("level_db"),
            "counted_lines": sum(
                1 for m in check.get("corroboration") or [] if m["counted"]
            ),
            "state": check["state"],
            "emphasised": check["fault_type"] in marked,
            "badge": state_badge(check["state"], claim, check),
        }
        # An aggregate rule can support a line with no line counted on its own.
        aggregate = check.get("aggregate_corroboration")
        if aggregate is not None:
            row["aggregate_basis"] = aggregate["basis"]
        rows.append(row)

    return {
        "status": ASSESSED,
        "statement": line_test_statement(bearing_faults),
        "bearing_id": bearing_faults.get("bearing_id"),
        "shaft_frequency_hz": bearing_faults.get("shaft_frequency_hz"),
        "bearing_frequencies": bearing_faults.get("bearing_frequencies", {}),
        "claim_level": claim["level"],
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------


def _build_anomaly_block(anomaly: Optional[dict]) -> dict:
    """Author the anomaly block, or state that no model verdict exists and why."""
    if not anomaly:
        return {
            "status": ABSENT,
            "statement": STATEMENTS["report_anomaly_absent"],
            "remedy": STATEMENTS["report_anomaly_absent_remedy"],
        }
    if anomaly.get("status") == NOT_COMPUTED:
        return {
            "status": REFUSED,
            "statement": STATEMENTS["report_anomaly_not_computed"].format(
                reason=anomaly["reason"]
            ),
            "reason": anomaly["reason"],
            "remedy": anomaly["remedy"],
        }

    health = anomaly["overall_health"]
    ratio = anomaly["anomaly_ratio"]
    segments = anomaly.get("num_segments")
    counted = (
        STATEMENTS["report_anomaly_segments_counted"].format(
            count=round(ratio * segments), segments=segments
        )
        if segments
        else STATEMENTS["report_anomaly_segments_share"].format(ratio_pct=ratio * 100)
    )
    return {
        "status": ASSESSED,
        "statement": STATEMENTS["report_anomaly"].format(
            health=health, counted=counted, ratio_pct=ratio * 100
        ),
        "overall_health": health,
        "anomaly_ratio": ratio,
        "num_segments": segments,
    }


# ---------------------------------------------------------------------------
# Spectral energy distribution
# ---------------------------------------------------------------------------


def _build_energy_block(stft_summary: dict) -> dict:
    """Author the spectral-energy block from the STFT band breakdown."""
    # compute_stft_spectrogram emits a list of {"band", "energy"} entries.
    entries = stft_summary.get("energy_per_band") or []
    bands = {entry["band"]: entry["energy"] for entry in entries}
    if not bands:
        return {
            "status": ABSENT,
            "statement": STATEMENTS["report_energy_absent"],
            "bands": {},
        }

    total = sum(bands.values())
    dominant = max(bands, key=lambda k: bands[k])
    share = (bands[dominant] / total * 100) if total else 0.0
    return {
        "status": ASSESSED,
        # Which band holds the most energy is a measurement: shaft orders,
        # resonances, impacts, gear or bearing tones and electrical sources
        # can each dominate a band, so the statement names no source. A unit
        # change (g to m/s2) scales every band alike; a different measured
        # quantity (acceleration versus velocity) can reorder them.
        "statement": STATEMENTS["report_energy"].format(band=dominant, share=share),
        "bands": dict(bands),
        "dominant_band": dominant,
        "dominant_share_pct": round(share, 1),
    }


# ---------------------------------------------------------------------------
# Evidence strength
# ---------------------------------------------------------------------------


def score_evidence_strength(
    iso_severity: dict,
    bearing_faults: Optional[dict],
    anomaly: Optional[dict],
) -> str:
    """Grade the evidence of one acquisition: "none", "weak", "moderate" or "strong".

    The grade counts the findings of the analyses that ran, with the points of
    ``EVIDENCE_POINTS``:

    - ISO severity: zone C and zone D add their points; zones A and B add
      none. A zone outside A to C counts as zone D. A refused ISO block
      (undeclared unit, insufficient sampling rate) adds nothing: no verdict,
      no points.
    - Bearing claim (:mod:`..diagnostics.bearing_claims`): adds nothing. It is
      still reported, with its statement and next step, but it is not counted:
      a bearing in good condition can show the same lines, so a line from one
      record does not establish a problem. A bearing check that was not
      computed adds nothing either.
    - Anomaly model: adds nothing. A "Faulty" or "Suspicious" label is still
      reported, but it is not counted: many of the model's features rise
      with vibration amplitude, so the label is not independent of the ISO
      zone, and the labels have no calibrated false-alarm rate. A section
      that is not computed (no verdict, with its reason) adds nothing
      either.
    - A strongest spectral line at 1x or 2x shaft speed adds nothing: a
      shaft-rate line is expected on a rotating machine and identifies no
      fault.

    Zero points grade "none"; otherwise the first grade of
    ``EVIDENCE_GRADE_BOUNDS`` whose bound the points stay below, else
    "strong". The grade therefore follows the ISO zone alone and never reaches
    "strong", and "none" does not mean good condition. It is not a confidence
    in a bearing fault, it is never a probability, and it never names or
    confirms a fault type.

    Args:
        iso_severity: The pipeline's ISO block, assessed (with ``zone``) or
            refused (``status: "refused"``).
        bearing_faults: The bearing check result with its ``claim``, or None
            when no check ran. Kept in the signature; it does not affect the
            grade.
        anomaly: The anomaly model's result with ``overall_health``, a
            not-computed section, or None when no model was named. Kept in
            the signature; it does not affect the grade.

    Returns:
        The categorical grade.
    """
    points = 0.0
    if iso_severity.get("status") != "refused":
        zone = iso_severity["zone"]
        if zone == "C":
            points += EVIDENCE_POINTS["iso_zone_c"]
        elif zone not in ACCEPTABLE_ZONES:
            points += EVIDENCE_POINTS["iso_zone_d"]

    if points == 0.0:
        return "none"
    for grade, bound in EVIDENCE_GRADE_BOUNDS:
        if points < bound:
            return grade
    return "strong"


# ---------------------------------------------------------------------------
# Verdict and evidence
# ---------------------------------------------------------------------------


def _anomaly_flagged(anomaly_block: dict) -> bool:
    return anomaly_block.get("overall_health") in _ANOMALY_FLAGS


def _build_verdict(
    bearing_faults: Optional[dict],
    bearing_block: dict,
    iso_block: dict,
    anomaly_block: dict,
) -> dict:
    """Author the headline verdict from the blocks that reached one.

    For an assessed bearing check: the claim's statement and its actions, one
    branch per claim level. A type is named (``fault_canonical``) only at
    single-spectrum evidence; at several types every candidate is named
    alike; a withheld claim keeps bearing and non-bearing sources open when
    the zone or the anomaly model points to a problem.
    """
    if bearing_block["status"] == ASSESSED and bearing_faults:
        claim = bearing_faults["claim"]
        statement = " ".join(
            [bearing_faults["overall_assessment"], *claim_actions(bearing_faults)]
        )
        named = named_candidate(claim, bearing_faults)
        if named:
            return {
                "statement": statement,
                "fault_canonical": named["fault_type_canonical"],
                "fault_acronym": named["fault_type"],
            }
        if claim["level"] == WITHHELD:
            if (
                iso_block["status"] == ASSESSED
                and iso_block["zone"] not in ACCEPTABLE_ZONES
            ):
                statement += " " + CLAIM_SENTENCES["verdict_zone_elevated"].format(
                    zone=iso_block["zone"]
                )
            elif _anomaly_flagged(anomaly_block):
                statement += " " + CLAIM_SENTENCES["verdict_anomaly_flag"]
        return {"statement": statement, "fault_canonical": None, "fault_acronym": ""}

    not_computed = bearing_block["status"] == REFUSED
    if not_computed:
        bearing_id = bearing_block.get("bearing_id")
        headline = (
            STATEMENTS["report_verdict_not_computed_for_bearing"].format(
                bearing_id=bearing_id
            )
            if bearing_id
            else STATEMENTS["report_verdict_not_computed"]
        )
    else:
        headline = STATEMENTS["report_verdict_not_attempted"]

    # A bearing named but never checked cannot be ruled out as the source.
    unchecked = STATEMENTS["report_verdict_tail_unchecked"]
    if iso_block["status"] == ASSESSED and iso_block["zone"] not in ACCEPTABLE_ZONES:
        tail = (
            unchecked if not_computed else STATEMENTS["report_verdict_tail_non_bearing"]
        )
        headline += STATEMENTS["report_verdict_zone_elevated"].format(
            zone=iso_block["zone"], tail=tail
        )
    elif _anomaly_flagged(anomaly_block):
        tail = (
            unchecked
            if not_computed
            else STATEMENTS["report_verdict_tail_outside_bearing"]
        )
        headline += STATEMENTS["report_verdict_anomaly_flag"].format(tail=tail)

    return {"statement": headline, "fault_canonical": None, "fault_acronym": ""}


def shaft_order_statement(
    peak_hz: Optional[float], rpm: Optional[float]
) -> Optional[str]:
    """The measured-line sentence for a strongest line near 1x or 2x shaft speed.

    It reports a measurement and names no fault: a shaft-rate line is expected
    on a rotating machine, and the order alone does not separate normal running
    from the faults and non-fault sources that share it. The readings list
    normal running first; every listed reading can put the strongest line at
    that order. It adds no evidence point and no recommendation.

    Args:
        peak_hz: Frequency of the strongest line of the raw spectrum.
        rpm: Declared shaft speed.

    Returns:
        The sentence, or None when the line lies outside both windows (their
        edges included) or either value is missing.
    """
    if peak_hz is None or not rpm:
        return None
    ratio = peak_hz / (rpm / 60.0)
    for (low, high), window, readings in _ORDER_LINES:
        if low < ratio < high:
            return STATEMENTS["diagnosis_shaft_order_line"].format(
                ratio=ratio,
                window=window,
                readings=readings,
                discrimination=STATEMENTS["diagnosis_shaft_order_discrimination"],
                repeat=STATEMENTS["diagnosis_shaft_order_repeat"],
            )
    return None


def _build_evidence(
    diagnosis: dict,
    bearing_block: dict,
    iso_block: dict,
    anomaly_block: dict,
    energy_block: dict,
) -> dict:
    """Collect the facts that support the verdict, as authored sentences.

    For the bearing: the counted lines of each candidate the claim lets a
    report mark, with their levels, claiming only that they stand above the
    local noise floor at the stated nominal false-alarm levels.
    """
    statements: list[str] = []

    faults = diagnosis.get("bearing_faults")
    if bearing_block["status"] == ASSESSED and faults:
        statements += counted_lines_statements(faults)

    if iso_block["status"] == ASSESSED:
        statements.append(iso_block["statement"])
    if anomaly_block["status"] == ASSESSED:
        statements.append(anomaly_block["statement"])
    if energy_block["status"] == ASSESSED:
        statements.append(energy_block["statement"])

    peak = diagnosis.get("fft_summary", {}).get("peak_frequency_hz")
    if peak is not None:
        statements.append(STATEMENTS["report_dominant_frequency"].format(peak_hz=peak))
    order_line = shaft_order_statement(peak, diagnosis.get("rpm"))
    if order_line:
        statements.append(order_line)

    return {
        "strength": diagnosis.get("evidence_strength", "none"),
        "strength_explanation": EVIDENCE_STRENGTH_EXPLANATION,
        "statements": statements,
    }


# ---------------------------------------------------------------------------
# Indicator disagreement (R6)
# ---------------------------------------------------------------------------


def _build_disagreements(
    iso_block: dict,
    bearing_faults: Optional[dict],
    bearing_block: dict,
    anomaly_block: dict,
) -> list[dict]:
    """Name the indicators that disagree with an acceptable ISO zone.

    A refused ISO block is not an indicator and cannot disagree with one — an
    absent verdict is silence, not a contradicting opinion. Only a
    single-record claim drives a bearing entry, which asks for a comparison;
    an anomaly-model flag has its own entry, which names no
    bearing type.
    """
    if iso_block["status"] != ASSESSED:
        return []
    zone = iso_block["zone"]
    if zone not in ACCEPTABLE_ZONES:
        return []

    entries: list[dict] = []
    if (
        bearing_block["status"] == ASSESSED
        and bearing_faults
        and SINGLE_RECORD in bearing_faults["claim"]["conditions"]
    ):
        entries.append(
            {
                "statement": evidence_disagreement_statement(bearing_faults, zone),
                "governing_indicator": STATEMENTS["report_indicator_single_spectrum"],
                "deferring_indicator": STATEMENTS["report_indicator_zone"].format(
                    zone=zone
                ),
            }
        )
    if _anomaly_flagged(anomaly_block):
        entries.append(
            {
                "statement": CLAIM_SENTENCES["disagreement_anomaly"].format(
                    zone=zone,
                    health=anomaly_block["overall_health"],
                    ratio_pct=anomaly_block["anomaly_ratio"] * 100,
                ),
                "governing_indicator": STATEMENTS["report_indicator_anomaly_model"],
                "deferring_indicator": STATEMENTS["report_indicator_zone"].format(
                    zone=zone
                ),
            }
        )
    return entries


# ---------------------------------------------------------------------------
# Recommendations (R7)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class AdvisoryEntry(Recommendation):
    """A recommendation for one acquisition, with what it rests on.

    Attributes:
        motivation: Why it is given, as an authored sentence.
        evidence: The authored statements behind it.
    """

    motivation: str
    evidence: tuple[str, ...]

    def shown(self) -> dict[str, Any]:
        """What a caller sees: the class and the urgency's basis stay internal."""
        return {
            "action": self.action,
            "urgency": self.urgency,
            "description": self.description,
            "motivation": self.motivation,
            "evidence": list(self.evidence),
        }


def _refusal_entry(block: dict, description: str) -> AdvisoryEntry:
    """The action that lifts a refused block: its remedy, motivated by its reason."""
    return AdvisoryEntry(
        action=block["remedy"],
        urgency="medium",
        description=description,
        action_class="evidence_acquisition",
        urgency_basis=block["reason"],
        motivation=block["reason"],
        evidence=(block["statement"],),
    )


def _anomaly_entry(block: dict) -> Optional[AdvisoryEntry]:
    """The entry after the anomaly check: its remedy, or what a flag calls for.

    A label adds no evidence, so its entry has a fixed low urgency with no
    basis. A signal inside the learned pattern gets no entry.
    """
    if block["status"] == ABSENT:
        action, basis = block["remedy"], None
        description = STATEMENTS["report_description_anomaly_absent"]
    elif block["status"] == REFUSED:
        action, basis = block["remedy"], block["reason"]
        description = STATEMENTS["report_description_anomaly_not_computed"]
    elif _anomaly_flagged(block):
        action, basis = _ANOMALY_LABEL_ACTIONS[block["overall_health"]], None
        description = STATEMENTS["report_description_anomaly_label"]
    else:
        return None
    return AdvisoryEntry(
        action=action,
        urgency="low",
        description=description,
        action_class="evidence_acquisition",
        urgency_basis=basis,
        motivation=block["statement"],
        evidence=(block["statement"],),
    )


def _build_entries(
    iso_block: dict,
    bearing_faults: Optional[dict],
    bearing_block: dict,
    anomaly_block: dict,
) -> list[AdvisoryEntry]:
    """Attach a motivation and its supporting evidence to each recommendation.

    The zone entry comes first, from the recommendation table, by the ISO zone
    alone. The bearing actions are the claim's (confirmation, a comparison that
    treats every candidate alike, a reference, a repeat or acquisition step); no
    inferred bearing fault type is ever passed to the table.
    """
    entries: list[AdvisoryEntry] = []

    if iso_block["status"] == REFUSED:
        entries.append(
            _refusal_entry(iso_block, STATEMENTS["report_description_iso_refused"])
        )
    else:
        zone = iso_block["zone"]
        severity = iso_block.get("severity_level")
        motivation = (
            STATEMENTS["report_motivation_zone_severity"].format(
                zone=zone, severity=severity.lower()
            )
            if severity
            else STATEMENTS["report_motivation_zone"].format(zone=zone)
        )
        for entry in recommendation_entries(severity_zone=zone):
            entries.append(
                AdvisoryEntry(
                    **vars(entry),
                    motivation=motivation,
                    evidence=(iso_block["statement"],),
                )
            )

    if bearing_block["status"] == ASSESSED and bearing_faults:
        description = _ACTION_DESCRIPTION[bearing_faults["claim"]["level"]]
        for action in claim_actions(bearing_faults):
            entries.append(
                AdvisoryEntry(
                    action=action,
                    urgency=_BEARING_ACTION_URGENCY,
                    description=description,
                    action_class="evidence_acquisition",
                    motivation=bearing_faults["overall_assessment"],
                    evidence=(bearing_block["statement"],),
                )
            )

    if bearing_block["status"] == REFUSED:
        entries.append(
            _refusal_entry(
                bearing_block, STATEMENTS["report_description_bearing_refused"]
            )
        )

    anomaly_entry = _anomaly_entry(anomaly_block)
    if anomaly_entry is not None:
        entries.append(anomaly_entry)

    return entries


def advisory_entries(
    iso_severity: dict,
    bearing_faults: Optional[dict],
    bearing_check: Optional[dict],
    anomaly: Optional[dict],
) -> list[AdvisoryEntry]:
    """The recommendations of one acquisition, the severity's entry first.

    The one author of the actions ``diagnose_vibration`` returns and of the
    entries of the report, so the two cannot differ for the same input.

    Args:
        iso_severity: The pipeline's ISO block, assessed or refused.
        bearing_faults: The bearing check result with its claim, or None.
        bearing_check: Whether that check ran, with the reason and the remedy
            when it could not.
        anomaly: The anomaly section, or None when no model was named.

    Returns:
        The entries, in the order every surface shows them.
    """
    return _build_entries(
        _build_iso_block(iso_severity),
        bearing_faults,
        _build_bearing_block(bearing_faults, bearing_check, bearing_id=None),
        _build_anomaly_block(anomaly),
    )


# ---------------------------------------------------------------------------
# Baseline comparison (R8)
# ---------------------------------------------------------------------------


def build_baseline_comparison(
    diagnosis: dict, baseline: Optional[dict]
) -> dict[str, Any]:
    """Author the comparison against one earlier recording.

    It compares RMS velocity and the share of anomalous segments, and says how
    the two recordings differ: one pair does not show whether the condition is
    stable or changing. Bearing lines are not compared. The envelope amplitude
    of a line grows with the record length and the sampling rate, and both
    recordings are read at one shaft speed, so an unchanged machine could show
    a large rise. When no baseline is supplied the block still renders — it
    states the absence and the conclusion that absence costs.
    """
    if not baseline:
        return {
            "status": ABSENT,
            "statement": STATEMENTS["report_baseline_absent"],
            "remedy": STATEMENTS["report_baseline_absent_remedy"],
            "deltas": [],
        }

    incompatible = _baseline_incompatibility(diagnosis, baseline)
    if incompatible:
        return {
            "status": REFUSED,
            "statement": STATEMENTS["report_baseline_refused"].format(
                reason=incompatible
            ),
            "remedy": STATEMENTS["report_baseline_refused_remedy"],
            "deltas": [],
        }

    deltas = [
        delta
        for delta in (
            _rms_delta(diagnosis, baseline),
            _anomaly_delta(diagnosis, baseline),
        )
        if delta is not None
    ]
    unscored = _baseline_anomaly_unscored(diagnosis, baseline)
    tail = (
        " " + STATEMENTS["report_baseline_anomaly_not_compared"].format(reason=unscored)
        if unscored
        else ""
    )

    if not deltas:
        return {
            "status": ABSENT,
            "statement": STATEMENTS["report_baseline_nothing_compared"].format(
                baseline_id=baseline.get("signal_id")
            )
            + tail,
            "remedy": STATEMENTS["report_baseline_nothing_compared_remedy"],
            "deltas": [],
        }

    moved = [d for d in deltas if d["direction"] != "unchanged"]
    if not moved:
        key = (
            "report_baseline_unchanged_partial"
            if unscored
            else "report_baseline_unchanged"
        )
        statement = STATEMENTS[key].format(baseline_id=baseline.get("signal_id"))
    else:
        lead = min(_HEADLINE_ORDER.index(d["indicator"]) for d in moved)
        headline = " ".join(
            d["statement"]
            for d in moved
            if _HEADLINE_ORDER.index(d["indicator"]) == lead
        )
        statement = STATEMENTS["report_baseline_moved"].format(
            baseline_id=baseline.get("signal_id"),
            moved=len(moved),
            total=len(deltas),
            headline=headline,
        )

    return {
        "status": ASSESSED,
        "statement": statement + tail,
        "baseline_signal_id": baseline.get("signal_id"),
        "remedy": "",
        "deltas": deltas,
    }


def _baseline_anomaly_unscored(diagnosis: dict, baseline: dict) -> str:
    """The baseline's reason when the anomaly model gave the signal a verdict
    and the baseline none, or an empty string."""
    signal_anomaly = diagnosis.get("anomaly_detection")
    baseline_anomaly = baseline.get("anomaly_detection")
    if (
        signal_anomaly
        and signal_anomaly.get("status") != NOT_COMPUTED
        and baseline_anomaly
        and baseline_anomaly.get("status") == NOT_COMPUTED
    ):
        return str(baseline_anomaly["reason"])
    return ""


def _baseline_incompatibility(diagnosis: dict, baseline: dict) -> str:
    """Return a reason the two signals cannot be compared, or an empty string."""
    signal_iso = diagnosis.get("iso_severity", {})
    baseline_iso = baseline.get("iso_severity", {})
    if (
        signal_iso.get("status") == "assessed"
        and baseline_iso.get("status") == "assessed"
    ):
        signal_unit = signal_iso.get("original_unit")
        baseline_unit = baseline_iso.get("original_unit")
        if signal_unit != baseline_unit:
            return STATEMENTS["report_baseline_unit_mismatch"].format(
                signal_unit=signal_unit, baseline_unit=baseline_unit
            )

    signal_bearing = diagnosis.get("bearing_id")
    baseline_bearing = baseline.get("bearing_id")
    if signal_bearing and baseline_bearing and signal_bearing != baseline_bearing:
        return STATEMENTS["report_baseline_bearing_mismatch"].format(
            signal_bearing=signal_bearing, baseline_bearing=baseline_bearing
        )

    return ""


def _direction(delta: float, tolerance: float) -> str:
    if abs(delta) < tolerance:
        return "unchanged"
    return "higher" if delta > 0 else "lower"


def _rms_delta(diagnosis: dict, baseline: dict) -> Optional[dict]:
    signal_iso = diagnosis.get("iso_severity", {})
    baseline_iso = baseline.get("iso_severity", {})
    if (
        signal_iso.get("status") != "assessed"
        or baseline_iso.get("status") != "assessed"
    ):
        return None

    now = signal_iso["rms_velocity_mm_s"]
    then = baseline_iso["rms_velocity_mm_s"]
    delta = now - then
    direction = _direction(delta, 0.005)
    if direction == "unchanged":
        statement = STATEMENTS["report_delta_rms_unchanged"].format(now=now, then=then)
    else:
        statement = STATEMENTS["report_delta_rms_moved"].format(
            delta=abs(delta), direction=direction, now=now, then=then
        )
    return {
        "indicator": "rms_velocity",
        "unit": "mm/s",
        "value": now,
        "baseline_value": then,
        "delta": round(delta, 4),
        "direction": direction,
        "statement": statement,
    }


def _anomaly_delta(diagnosis: dict, baseline: dict) -> Optional[dict]:
    signal_anomaly = diagnosis.get("anomaly_detection")
    baseline_anomaly = baseline.get("anomaly_detection")
    if not signal_anomaly or not baseline_anomaly:
        return None
    if NOT_COMPUTED in (signal_anomaly.get("status"), baseline_anomaly.get("status")):
        return None

    now = signal_anomaly["anomaly_ratio"] * 100
    then = baseline_anomaly["anomaly_ratio"] * 100
    delta = now - then
    direction = _direction(delta, 0.05)
    if direction == "unchanged":
        statement = STATEMENTS["report_delta_anomaly_unchanged"].format(
            now=now, then=then
        )
    else:
        statement = STATEMENTS["report_delta_anomaly_moved"].format(
            delta=abs(delta), direction=direction, now=now, then=then
        )
    return {
        "indicator": "anomaly_ratio",
        "unit": "percentage points",
        "value": round(now, 2),
        "baseline_value": round(then, 2),
        "delta": round(delta, 2),
        "direction": direction,
        "statement": statement,
    }


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def _build_provenance(diagnosis: dict) -> dict:
    """Record what was analysed and by which server version."""
    # Imported inside the function: the package __init__ pulls in the MCP
    # server, and this module is imported from within that import chain.
    from .. import __version__

    return {
        "signal_id": diagnosis.get("signal_id"),
        "rpm": diagnosis.get("rpm"),
        "bearing_id": diagnosis.get("bearing_id"),
        "machine_group": diagnosis.get("machine_group"),
        "support_type": diagnosis.get("support_type"),
        "server_version": __version__,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_advisory(
    diagnosis: dict,
    baseline_diagnosis: Optional[dict] = None,
) -> dict[str, Any]:
    """Turn a ``diagnose_vibration`` result into server-authored statements.

    Every string in the returned payload is written here or by a module this
    one reads from. Renderers place these strings; a renderer that composes
    its own evaluative sentence has broken the contract this function exists
    to hold.

    Args:
        diagnosis: A result from
            :func:`..decision_support.diagnosis_pipeline.diagnose_vibration`.
        baseline_diagnosis: Optional result for a healthy reference signal on
            the same machine. When omitted, the comparison block states the
            absence and the conclusion it makes unavailable.

    Returns:
        The advisory payload: verdict, evidence, per-indicator blocks,
        indicator disagreements, baseline comparison, recommendations, and
        provenance.

    Raises:
        ValueError: If ``diagnosis`` is not a recognisable diagnosis result.
            Authoring sentences about numbers that were never computed is the
            failure this module exists to prevent, so a partial input is
            refused rather than filled in.
    """
    missing = [k for k in _REQUIRED_KEYS if k not in diagnosis]
    if missing:
        raise ValueError(
            f"Not a diagnose_vibration result — missing {missing}. Pass the "
            f"dict returned by diagnose_vibration(); the advisory layer does "
            f"not re-run analysis and cannot author statements about values "
            f"it was not given."
        )

    bearing_faults = diagnosis.get("bearing_faults")
    iso_block = _build_iso_block(diagnosis["iso_severity"])
    bearing_block = _build_bearing_block(
        bearing_faults,
        diagnosis.get("bearing_check"),
        diagnosis.get("bearing_id"),
    )
    anomaly_block = _build_anomaly_block(diagnosis.get("anomaly_detection"))
    energy_block = _build_energy_block(diagnosis["stft_summary"])

    verdict = _build_verdict(bearing_faults, bearing_block, iso_block, anomaly_block)
    evidence = _build_evidence(
        diagnosis, bearing_block, iso_block, anomaly_block, energy_block
    )
    disagreements = _build_disagreements(
        iso_block, bearing_faults, bearing_block, anomaly_block
    )
    baseline_block = build_baseline_comparison(diagnosis, baseline_diagnosis)
    entries = _build_entries(iso_block, bearing_faults, bearing_block, anomaly_block)

    return {
        "signal_id": diagnosis["signal_id"],
        "verdict": verdict,
        "evidence": evidence,
        "iso": iso_block,
        "bearing_match": bearing_block,
        "anomaly": anomaly_block,
        "spectral_energy": energy_block,
        "disagreements": disagreements,
        "baseline_comparison": baseline_block,
        "recommendations": [entry.shown() for entry in entries],
        "provenance": _build_provenance(diagnosis),
    }


def collect_statements(
    advisory: dict, figure: Optional[dict[str, Any]] = None
) -> list[str]:
    """Return every authored statement in the payload, in document order.

    This is the surface the cross-rendering parity test asserts on: a
    statement present here and absent from a rendering means that rendering
    dropped something the server said. The badges of the bearing line-test
    table are included, and so is the caption of ``figure`` (the report's
    annotated envelope spectrum) when it is given.

    Args:
        advisory: Payload from :func:`build_advisory`.
        figure: Optional description from
            :func:`..figures.build_annotated_envelope_figure`.

    Returns:
        The statements, each once.
    """
    statements: list[str] = []

    def add(value: Optional[str]) -> None:
        if value and value not in statements:
            statements.append(value)

    add(advisory["verdict"]["statement"])
    for block_key in ("iso", "bearing_match", "anomaly", "spectral_energy"):
        add(advisory[block_key].get("statement"))
        add(advisory[block_key].get("standard_note"))
        add(advisory[block_key].get("remedy"))
    for row in advisory["bearing_match"].get("rows", []):
        add(row["badge"])
    for entry in advisory["disagreements"]:
        add(entry["statement"])
    add(advisory["baseline_comparison"].get("statement"))
    for sentence in advisory["baseline_comparison"].get("deltas", []):
        add(sentence.get("statement"))
    for sentence in advisory["evidence"]["statements"]:
        add(sentence)
    add(advisory["evidence"]["strength_explanation"])
    for rec in advisory["recommendations"]:
        add(rec["action"])
        add(rec["description"])
        add(rec["motivation"])
    if figure is not None:
        add(figure.get("caption"))

    return statements
