"""
ISO 13374 Block 3 - State Detection (the asset history as one diagnosis shows it).

``diagnose_vibration`` interprets one acquisition. When its signal declares an
asset and a measurement point, the asset history already holds an assessment of
how that point changed over its recorded acquisitions
(:func:`.assessment.assess_change`). This module turns that verdict into the
compact ``asset_history`` block of a diagnosis, and writes the block for the
cases in which no assessment is made.

It compares nothing itself. Every classification, count, criterion, band and
value in the block is the ledger's own, passed through; the module adds the
sentences below, the place of the diagnosed record in the history
(``this_record``), whether the classification is provisional because of the
snapshots it was scored from (``provisional``, read from the ledger's own
lineage facts) and one word per bearing label (``pattern``) that only
renames a combination of the facts passed through beside it
(:func:`bearing_line_pattern`). It introduces no threshold and no weight.

What the block is not. It reports a change against a reference, never a
condition: a reference that nobody declared healthy (the automatic window) says
only what the point looked like in its first comparable acquisitions, and a
result of no change is not evidence that the machine is free of defects. A
bearing line that was not tested, or not classified, is stated as such and is
never a negative result. A missing history (no declared point, too few acquisitions, mixed processing
lineages, an unreadable ledger) is stated as missing and says nothing about
the machine.

Pure module: it works on the verdict dict only. It never reads a file, never
opens a ledger, never touches a signal and never reads the clock.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from .assessment import (
    AMPLITUDE_INDICATORS,
    ASSESSMENT_STATUSES,
    CAPTURE_EXCLUSION_CODES,
    CHANGE_VALIDATION_NOTE,
    ENVELOPE_INDICATOR_PREFIX,
    MIN_REFERENCE_MEASUREMENTS,
    MIN_USABLE_SLOTS,
    SUPPORT_INDICATORS,
    AssessmentParams,
)

__all__ = [
    "STATUS_NO_MEASUREMENT_POINT",
    "STATUS_UNAVAILABLE",
    "HISTORY_STATUSES",
    "THIS_RECORD_VALUES",
    "PATTERNS",
    "NOT_ASSESSED",
    "SAYS_NOTHING_ABOUT_THE_MACHINE",
    "NO_MEASUREMENT_POINT_REASON",
    "UNAVAILABLE_REASON",
    "UNEXPECTED_ERROR_REASON",
    "NO_MEASUREMENT_POINT_REMEDY",
    "ASSESSED_CLASSIFICATION",
    "PROVISIONAL_STALE_SNAPSHOTS",
    "PROVISIONAL_OTHER_LINEAGE",
    "UNDECLARED_REFERENCE",
    "DECLARED_REFERENCE",
    "RECORD_PLACE",
    "LIMITATION",
    "bearing_line_pattern",
    "summarize_assessment",
    "not_assessed_block",
]

#: Status of a block whose signal declares no asset and measurement point.
STATUS_NO_MEASUREMENT_POINT = "no_measurement_point"

#: Status of a block whose ledger could not be read or refused the ids, or
#: whose assessment failed.
STATUS_UNAVAILABLE = "unavailable"

#: The ledger's four outcomes, passed through, then the two this module adds.
HISTORY_STATUSES: tuple[str, ...] = (
    *ASSESSMENT_STATUSES,
    STATUS_NO_MEASUREMENT_POINT,
    STATUS_UNAVAILABLE,
)

#: Where the diagnosed record stands among the acquisitions the assessment
#: lists (``observed.latest_measurement_id`` and
#: ``observed.measurement_ids_assessed``).
THIS_RECORD_VALUES: tuple[str, ...] = (
    "latest",
    "earlier",
    "not_among_assessed",
    "not_identified",
)

PATTERN_STABLE = "stable"
PATTERN_EMERGING = "emerging"
PATTERN_INCREASING = "increasing"
PATTERN_UNCONFIRMED = "unconfirmed"
PATTERN_ABSENT = "absent"
PATTERN_NOT_ASSESSED = "not_assessed"
PATTERN_NOT_CLASSIFIED = "not_classified"

#: The words of ``pattern``; see :func:`bearing_line_pattern`.
PATTERNS: tuple[str, ...] = (
    PATTERN_STABLE,
    PATTERN_EMERGING,
    PATTERN_INCREASING,
    PATTERN_UNCONFIRMED,
    PATTERN_ABSENT,
    PATTERN_NOT_ASSESSED,
    PATTERN_NOT_CLASSIFIED,
)

# ---------------------------------------------------------------------------
# Sentences of the block
# ---------------------------------------------------------------------------

#: Opens the statement of every block that holds no assessment: nothing of the
#: history was assessed for this diagnosis.
NOT_ASSESSED = "No historical evidence was assessed."

#: Closes the statement of every block that holds no assessment: a missing
#: history is not a finding about the machine, in either direction.
SAYS_NOTHING_ABOUT_THE_MACHINE = "This says nothing about the condition of the machine."

#: Why nothing was assessed for a signal without a measurement identity.
NO_MEASUREMENT_POINT_REASON = (
    "The signal declares no asset_id and measurement_point_id, so it belongs to no "
    "measurement point of the asset history."
)

#: Why nothing was assessed when the ledger could not be read or refused the
#: ids; ``{reason}`` is the ledger's own refusal.
UNAVAILABLE_REASON = "The asset history could not be read: {reason}"

#: The reason given when assessing the history failed in a way nobody
#: foresaw. It is the same for every such failure: the failure's own text goes
#: to the server log, never into the block.
UNEXPECTED_ERROR_REASON = (
    "an unexpected error occurred while assessing it; the server log holds the "
    "details"
)

#: How a signal without a measurement identity gets a history, with the
#: existing tools only, in the order of the steps: the point is declared
#: before a signal is loaded for it. The two counts are the ledger's own
#: minimums.
NO_MEASUREMENT_POINT_REMEDY = (
    "To get a history, first declare the point with declare_measurement_point; then "
    "load each signal with load_signal from a file whose companion declares a "
    '"measurement" object (asset_id, measurement_point_id, acquired_at), which '
    "records the acquisition in the asset history; record at least "
    f"{MIN_USABLE_SLOTS} comparable acquisitions of the point (a reference of "
    f"{MIN_REFERENCE_MEASUREMENTS} plus one to assess)."
)

#: First sentence of an assessed block: the ledger's classification, with its
#: direction when it has one, over the acquisitions assessed after the
#: reference and the size of that reference.
ASSESSED_CLASSIFICATION = (
    "The asset history classifies measurement point {point} of asset {asset} as "
    "{classification}{direction} over {assessed} acquisition(s) after a reference "
    "of {count}."
)

#: Follows the first sentence of an assessed block when the ledger scored
#: some evaluated acquisitions from snapshots computed under a previous
#: declaration (``lineage.stale_context`` above zero). The counts are the
#: ledger's; ``{verb}`` is "was" for one acquisition and "were" otherwise.
PROVISIONAL_STALE_SNAPSHOTS = (
    "Treat this classification as provisional: {stale} of the {covered} evaluated "
    "acquisitions {verb} scored from snapshots computed under a previous "
    "declaration of the point or the measurement, so it does not reflect the "
    "current declaration yet; assess_asset_change says what re-processing needs."
)

#: Follows the first sentence of an assessed block (after the sentence above,
#: when both hold) when the ledger assessed a processing lineage that is not
#: the current one (``lineage.is_current`` False), and says what that leaves
#: unclassified.
PROVISIONAL_OTHER_LINEAGE = (
    "This assessment was made on a processing lineage of the stored snapshots "
    "other than the current one: the amplitude indicators are classified as "
    "recorded and the bearing evidence is not classified; assess_asset_change "
    "says what re-processing needs."
)

#: The reference sentence of an assessed block on the automatic window: what
#: the reference is, that its health was declared by nobody, and what a
#: classification of no_change then means.
UNDECLARED_REFERENCE = (
    "The reference is the first {count} comparable acquisition(s) of the point: "
    "nobody declared them healthy, so no_change means unchanged against those "
    "recordings, not a good condition."
)

#: The reference sentence of an assessed block on a declared baseline;
#: ``{message}`` is the ledger's own reference text, which cites who declared
#: it, when, and the declarer's note.
DECLARED_REFERENCE = (
    "The reference is a declared baseline, which the asset history records as: "
    "{message}"
)

#: Last sentence of an assessed block whose diagnosed record is not the
#: latest assessed acquisition, by ``this_record``: the history describes the
#: point up to its latest assessed acquisition, not the diagnosed record. An
#: acquisition the ledger left out as not comparable can be more recent.
RECORD_PLACE: dict[str, str] = {
    "earlier": (
        "The diagnosed record is an earlier acquisition of this history, which "
        "describes the point up to its latest assessed acquisition, acquired at "
        "{latest}."
    ),
    "not_among_assessed": (
        "The diagnosed record is not among the acquisitions this assessment lists; "
        "the history describes the point up to its latest assessed acquisition, "
        "acquired at {latest}."
    ),
    "not_identified": (
        "The diagnosed record carries no measurement id, so it is not placed in the "
        "history, which describes the point up to its latest assessed acquisition, "
        "acquired at {latest}."
    ),
}

#: Stands for an acquisition time the ledger does not record.
_TIME_NOT_RECORDED = "a time the history does not record"

#: The same sentence in every block: what the block is, what it leaves
#: untouched in the diagnosis, what a result of no change does not show, and
#: what the change assessment was tested on.
LIMITATION = (
    "This block reports the change assessment of the asset history; it does not "
    "change the bearing check, the evidence strength or the recommendations of this "
    "diagnosis, and a result of no change is not evidence that the machine is free "
    f"of defects. {CHANGE_VALIDATION_NOTE}"
)

#: Keys of the ledger's reference block the summary passes through.
_REFERENCE_KEYS: tuple[str, ...] = (
    "kind",
    "health_declared",
    "count",
    "acquired_from",
    "acquired_to",
    "provisional",
    "statistics_quality",
)


# ---------------------------------------------------------------------------
# The derived word
# ---------------------------------------------------------------------------


def _count(value: object) -> Optional[int]:
    """*value* when it is a count (an integer that is not a boolean)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def bearing_line_pattern(
    basis: object,
    classification: object,
    reference_present: object,
    present_in_last_k: object,
    *,
    reference_count: object,
    k: object,
    tested_in_last_k: object,
    reference_tested: object,
    envelope_classification: object,
) -> str:
    """Name the combination of the ledger's facts about one bearing label.

    The word is read from nine facts the block passes through for the same
    label and from nothing else, so it adds no threshold: ``basis`` and
    ``classification`` of the ledger's evidence; ``reference_present`` and
    ``present_in_last_k`` (out of the ``reference_count`` reference
    acquisitions, and out of the last ``k`` acquisitions, those in which the
    snapshots record the line as supported); ``reference_tested`` and
    ``tested_in_last_k`` (those in which the snapshot tested the line at all);
    and ``envelope_classification`` (the ledger's classification of the
    indicator ``envelope_<label>``). "Present" means a count above zero;
    "tested in every one" means ``reference_tested`` equal to
    ``reference_count`` for the reference, and ``tested_in_last_k`` equal to
    ``k`` for the last acquisitions.

    * ``not_classified``: the basis is ``legacy`` or ``unavailable``, or the
      basis, the classification or one of the two presence counts is missing.
      The ledger classified nothing.
    * ``increasing``: classified ``persistent_change``, present in the
      reference.
    * ``emerging``: classified ``persistent_change``, present in no reference
      acquisition, every one of which tested the line: the whole reference
      looked for the line and never supported it.
    * ``unconfirmed``: classified ``unconfirmed_single_acquisition`` or
      ``isolated_episode``; classified ``persistent_change``, present in no
      reference acquisition, with a reference in which at least one
      acquisition did not test the line, which cannot show that the line is
      new; or classified ``no_change`` while present in the last acquisitions
      without being both present in the reference and inside the band of its
      envelope indicator.
    * ``stable``: classified ``no_change``, present in the reference and in the
      last acquisitions, with ``envelope_<label>`` classified ``no_change``: a
      component this measurement point already showed in its reference, at an
      amplitude the ledger classifies as unchanged.
    * ``absent``: classified ``no_change``, present in none of the last
      acquisitions, every one of which tested the line. Not evidence that the
      bearing is free of defects.
    * ``not_assessed``: classified ``no_change``, present in none of the last
      acquisitions, at least one of which did not test the line (its snapshot
      holds no bearing block for the label, or records the line as not
      testable). The line was not looked for in every acquisition, so its
      absence is not stated.

    ``emerging`` and ``increasing`` do not say that the latest acquisition is
    above the reference band: a persistent change is a run of consecutive
    acquisitions among the last ``k``, and the row's ``latest_relative_present``
    says what the latest one holds. ``not_assessed`` and ``not_classified`` are
    never a negative result and say nothing about the machine. A missing
    ``reference_count``, ``k``, ``tested_in_last_k``, ``reference_tested`` or
    ``envelope_classification`` never gives ``absent``, ``emerging`` or
    ``stable``: it gives ``not_assessed``, ``unconfirmed`` and ``unconfirmed``.

    Args:
        basis: ``assessed.evidence[label].basis``.
        classification: ``assessed.evidence[label].classification``.
        reference_present: ``observed.evidence_presence[label].reference_present``.
        present_in_last_k: ``assessed.evidence[label].present_in_last_k``.
        reference_count: ``reference.count``.
        k: ``assessed.evidence[label].k``.
        tested_in_last_k: ``observed.evidence_presence[label].tested_in_last_k``.
        reference_tested: ``observed.evidence_presence[label].reference_tested``.
        envelope_classification: ``derived.per_indicator["envelope_<label>"]
            .classification``; None when the ledger has none.

    Returns:
        One of :data:`PATTERNS`.
    """
    if basis != "reference_relative":
        return PATTERN_NOT_CLASSIFIED
    in_reference_count = _count(reference_present)
    in_last_count = _count(present_in_last_k)
    if in_reference_count is None or in_last_count is None:
        return PATTERN_NOT_CLASSIFIED
    in_reference = in_reference_count > 0
    in_last = in_last_count > 0
    if classification == "persistent_change":
        if in_reference:
            return PATTERN_INCREASING
        in_reference_total = _count(reference_count)
        tested_before = _count(reference_tested)
        if (
            in_reference_total
            and tested_before is not None
            and tested_before == in_reference_total
        ):
            return PATTERN_EMERGING
        return PATTERN_UNCONFIRMED
    if classification in ("unconfirmed_single_acquisition", "isolated_episode"):
        return PATTERN_UNCONFIRMED
    if classification == "no_change":
        if not in_last:
            scanned = _count(k)
            tested = _count(tested_in_last_k)
            if scanned and tested is not None and tested == scanned:
                return PATTERN_ABSENT
            return PATTERN_NOT_ASSESSED
        if in_reference and envelope_classification == "no_change":
            return PATTERN_STABLE
        return PATTERN_UNCONFIRMED
    return PATTERN_NOT_CLASSIFIED


# ---------------------------------------------------------------------------
# Parts of the block
# ---------------------------------------------------------------------------


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sentence(text: str) -> str:
    """*text* closed by a full stop when it has no closing punctuation."""
    stripped = text.strip()
    return stripped if stripped.endswith((".", "!", "?")) else stripped + "."


def _reference(verdict: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    reference = verdict.get("reference")
    if not isinstance(reference, Mapping):
        return None
    return {key: reference.get(key) for key in _REFERENCE_KEYS}


def _lineage(verdict: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """The four lineage facts of an assessed verdict the block passes through.

    ``algorithm_version`` is the version the snapshots of the lineage record,
    None when they record no integer (the ledger reads it the same way)."""
    lineage = verdict.get("lineage")
    if not isinstance(lineage, Mapping):
        return None
    return {
        "is_current": lineage.get("is_current"),
        "stale_context": lineage.get("stale_context"),
        "covered": lineage.get("covered"),
        "algorithm_version": _count(lineage.get("algorithm_version")),
    }


def _provisional(lineage: Mapping[str, Any]) -> bool:
    """Whether the ledger's own lineage facts make the classification
    provisional: some evaluated acquisition was scored from a snapshot computed
    under a previous declaration, or the lineage assessed is not the current
    one. The ledger opens its message with a sentence in both cases."""
    stale = _count(lineage.get("stale_context"))
    return bool(stale) or lineage.get("is_current") is False


def _indicators(verdict: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One entry per amplitude indicator the ledger reports, available or not,
    in the ledger's order: the four amplitudes, then one ``envelope_<label>``
    per bearing label."""
    observed = _mapping(verdict.get("observed"))
    statistics = _mapping(observed.get("reference_statistics"))
    unavailable = _mapping(observed.get("indicators_unavailable"))
    latest = _mapping(observed.get("latest"))
    per_indicator = _mapping(_mapping(verdict.get("derived")).get("per_indicator"))
    labels = _mapping(_mapping(verdict.get("assessed")).get("evidence"))

    names = [
        name for name in (*statistics, *unavailable) if name not in SUPPORT_INDICATORS
    ]
    ranked = [
        *AMPLITUDE_INDICATORS,
        *(f"{ENVELOPE_INDICATOR_PREFIX}{label}" for label in labels),
    ]
    ordered = [name for name in ranked if name in names]
    ordered += [name for name in names if name not in ordered]

    entries: list[dict[str, Any]] = []
    for name in ordered:
        entry: dict[str, Any] = {
            "name": name,
            "available": name in statistics,
            "unit": None,
            "reference_mean": None,
            "reference_std": None,
            "reference_n": None,
            "band_low": None,
            "band_high": None,
            "latest": None,
            "classification": None,
            "unavailable_reason": None,
            "missing_in": None,
            "evaluated": None,
        }
        if name in statistics:
            stats = _mapping(statistics[name])
            band = _mapping(stats.get("band"))
            entry.update(
                unit=stats.get("unit"),
                reference_mean=stats.get("mean"),
                reference_std=stats.get("std"),
                reference_n=stats.get("n"),
                band_low=band.get("low"),
                band_high=band.get("high"),
                latest=latest.get(name),
                classification=_mapping(per_indicator.get(name)).get("classification"),
            )
        else:
            missing = _mapping(unavailable[name])
            entry.update(
                unavailable_reason=missing.get("reason"),
                missing_in=missing.get("missing_in"),
                evaluated=missing.get("of"),
            )
        entries.append(entry)
    return entries


def _bearing_lines(verdict: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The ledger's evidence facts per bearing label, with the derived word.

    ``latest_relative_present`` is the last entry of the ledger's
    ``relative_presence`` (None when the ledger gives no such list, or did not
    compare the latest acquisition); ``envelope_classification`` is the
    ledger's classification of the indicator ``envelope_<label>`` (None when
    it classified none)."""
    observed = _mapping(verdict.get("observed"))
    presence = _mapping(observed.get("evidence_presence"))
    evidence = _mapping(_mapping(verdict.get("assessed")).get("evidence"))
    per_indicator = _mapping(_mapping(verdict.get("derived")).get("per_indicator"))
    reference_count = _mapping(verdict.get("reference")).get("count")
    lines: list[dict[str, Any]] = []
    for label, entry in evidence.items():
        facts = _mapping(entry)
        seen = _mapping(presence.get(label))
        relative = seen.get("relative_presence")
        envelope = _mapping(per_indicator.get(f"{ENVELOPE_INDICATOR_PREFIX}{label}"))
        row: dict[str, Any] = {
            "label": str(label),
            "basis": facts.get("basis"),
            "classification": facts.get("classification"),
            "reference_present": seen.get("reference_present"),
            "reference_tested": seen.get("reference_tested"),
            "reference_count": reference_count,
            "present_in_last_k": facts.get("present_in_last_k"),
            "tested_in_last_k": seen.get("tested_in_last_k"),
            "k": facts.get("k"),
            "relative_present_in_last_k": facts.get("relative_present_in_last_k"),
            "relative_k": facts.get("relative_k"),
            "latest_relative_present": (
                relative[-1]
                if isinstance(relative, (list, tuple)) and relative
                else None
            ),
            "envelope_classification": envelope.get("classification"),
            "criterion": facts.get("criterion"),
        }
        row["pattern"] = bearing_line_pattern(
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
        lines.append(row)
    return lines


def _comparability(verdict: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """Counts per comparability grade, the qualification codes with their
    counts, and how many acquisitions the capture comparison left out, by
    reason. The capture counts are those of the entries the ledger lists; it
    lists at most a fixed number and says when it listed fewer than it found."""
    block = verdict.get("comparability")
    if not isinstance(block, Mapping):
        return None
    summary: dict[str, Any] = {
        "comparable": block.get("comparable"),
        "qualified": block.get("qualified"),
        "non_comparable": block.get("non_comparable"),
        "qualifications": [
            {"code": entry.get("code"), "count": entry.get("count")}
            for entry in block.get("qualifications") or []
            if isinstance(entry, Mapping)
        ],
        "capture_left_out": None,
        "capture_reasons": None,
        "capture_list_truncated": None,
    }
    capture = _mapping(verdict.get("observed")).get("capture_comparison")
    if isinstance(capture, Mapping):
        left_out = [
            entry
            for entry in capture.get("excluded") or []
            if isinstance(entry, Mapping)
        ]
        found = [reason for entry in left_out for reason in entry.get("reasons") or []]
        codes = [code for code in CAPTURE_EXCLUSION_CODES if code in found]
        codes += sorted({str(reason) for reason in found} - set(codes))
        summary.update(
            capture_left_out=len(left_out),
            capture_reasons={code: found.count(code) for code in codes},
            capture_list_truncated=bool(capture.get("excluded_truncated")),
        )
    return summary


def _this_record(measurement_id: Optional[str], observed: Mapping[str, Any]) -> str:
    if measurement_id is None:
        return "not_identified"
    if measurement_id == observed.get("latest_measurement_id"):
        return "latest"
    listed = {
        entry.get("measurement_id")
        for entry in observed.get("measurement_ids_assessed") or []
        if isinstance(entry, Mapping)
    }
    return "earlier" if measurement_id in listed else "not_among_assessed"


def _block(
    status: str, asset_id: Optional[str], measurement_point_id: Optional[str]
) -> dict[str, Any]:
    """A block with every key and nothing assessed."""
    return {
        "status": status,
        "asset_id": asset_id,
        "measurement_point_id": measurement_point_id,
        "statement": "",
        "provisional": None,
        "reference": None,
        "lineage": None,
        "this_record": None,
        "classification": None,
        "direction": None,
        "sudden": None,
        "criterion": None,
        "indicators_driving": [],
        "indicators": [],
        "envelope_quantity": None,
        "bearing_lines": [],
        "comparability": None,
        "assessment_parameters": None,
        "suggested_verification": None,
        "remedy": None,
        "available": None,
        "required": None,
        "limitation": LIMITATION,
    }


def _not_assessed_statement(reason: str) -> str:
    return f"{NOT_ASSESSED} {_sentence(reason)} {SAYS_NOTHING_ABOUT_THE_MACHINE}"


def _provisional_sentences(lineage: Mapping[str, Any]) -> list[str]:
    """The sentences that qualify an assessed classification, in the order the
    ledger's own message opens with them: the stale snapshots, then the
    lineage."""
    sentences: list[str] = []
    stale = _count(lineage.get("stale_context"))
    if stale:
        sentences.append(
            PROVISIONAL_STALE_SNAPSHOTS.format(
                stale=stale,
                covered=lineage.get("covered"),
                verb="was" if stale == 1 else "were",
            )
        )
    if lineage.get("is_current") is False:
        sentences.append(PROVISIONAL_OTHER_LINEAGE)
    return sentences


def _assessed_statement(
    verdict: Mapping[str, Any],
    reference: Mapping[str, Any],
    lineage: Mapping[str, Any],
    this_record: str,
) -> str:
    observed = _mapping(verdict.get("observed"))
    assessed = _mapping(verdict.get("assessed"))
    direction = assessed.get("direction")
    sentences = [
        ASSESSED_CLASSIFICATION.format(
            point=verdict.get("measurement_point_id"),
            asset=verdict.get("asset_id"),
            classification=assessed.get("classification"),
            direction=f" ({direction})" if direction else "",
            assessed=observed.get("acquisitions_assessed"),
            count=reference.get("count"),
        )
    ]
    sentences.extend(_provisional_sentences(lineage))
    if reference.get("health_declared") is True:
        message = str(_mapping(verdict.get("reference")).get("message") or "")
        sentences.append(_sentence(DECLARED_REFERENCE.format(message=message)))
    else:
        sentences.append(UNDECLARED_REFERENCE.format(count=reference.get("count")))
    if this_record in RECORD_PLACE:
        latest = observed.get("latest_acquired_at")
        sentences.append(
            RECORD_PLACE[this_record].format(
                latest=latest if isinstance(latest, str) else _TIME_NOT_RECORDED
            )
        )
    return " ".join(sentences)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def summarize_assessment(
    verdict: Mapping[str, Any],
    *,
    measurement_id: Optional[str] = None,
    params: AssessmentParams = AssessmentParams(),
) -> dict[str, Any]:
    """Turn the ledger's verdict on one measurement point into the compact
    ``asset_history`` block of a diagnosis.

    Args:
        verdict: The dict :func:`.assessment.assess_change` returned.
        measurement_id: The measurement id of the diagnosed signal, when its
            identity carries one; it places the diagnosed record in the
            history (``this_record``) and is compared with nothing else.
        params: The policy the verdict was computed with; its
            ``reference_measurements`` and ``last_k`` are reported in
            ``assessment_parameters``.

    Returns:
        A plain dict with the same keys for every status:

        * ``status``: the verdict's own (``assessed``, ``insufficient_history``,
          ``processing_not_homogeneous`` or ``not_found``).
        * ``statement``: for ``assessed``, the classification with its counts,
          one sentence for each reason that makes it provisional, the kind of
          reference and, when the diagnosed record is not the latest assessed
          acquisition, that the history describes the point up to its latest
          assessed acquisition; for every other status, that no historical
          evidence was assessed, the ledger's own message as the reason, and
          that this says nothing about the machine.
        * ``lineage``: for ``assessed``, the verdict's ``is_current``,
          ``stale_context``, ``covered`` and ``algorithm_version``; None
          otherwise.
        * ``provisional``: for ``assessed``, True when ``stale_context`` is
          above zero or ``is_current`` is False, False otherwise; None for
          every other status.
        * ``reference``, ``classification``, ``direction``, ``sudden``,
          ``criterion``, ``indicators_driving``, ``suggested_verification``,
          ``available``, ``required``: the verdict's, unchanged (None, or an
          empty list, where the verdict has none).
        * ``remedy``: the verdict's ``remedy``, or its ``suggestion`` (the
          name a verdict of ``not_found`` gives its next step); None for
          ``assessed``.
        * ``indicators``, ``bearing_lines``, ``comparability``: the verdict's
          numbers and facts, compacted; each bearing label also carries
          ``pattern`` (:func:`bearing_line_pattern`).
        * ``envelope_quantity``: for ``assessed``, the verdict's
          ``observed.envelope_quantity``, unchanged: which stored reading of
          the envelope the ``envelope_<label>`` indicators and the bearing
          evidence hold. None when the verdict does not carry it and for
          every other status.
        * ``this_record``: one of :data:`THIS_RECORD_VALUES` for ``assessed``,
          None otherwise.
        * ``assessment_parameters`` and ``limitation``.

    Raises:
        ValueError: If the verdict's status is not one of the ledger's four
            (a caller bug).
    """
    status = verdict.get("status")
    if status not in ASSESSMENT_STATUSES:
        raise ValueError(
            f"The verdict has status {status!r}, which is not one of "
            f"{', '.join(ASSESSMENT_STATUSES)}; pass the dict assess_change returned."
        )
    block = _block(
        str(status), verdict.get("asset_id"), verdict.get("measurement_point_id")
    )
    block["assessment_parameters"] = {
        "reference_measurements": params.reference_measurements,
        "last_k": params.last_k,
    }
    block["reference"] = _reference(verdict)
    block["comparability"] = _comparability(verdict)
    if status != "assessed":
        block["statement"] = _not_assessed_statement(str(verdict.get("message") or ""))
        # The ledger names its next step ``remedy``, and ``suggestion`` on a
        # verdict of not_found.
        block["remedy"] = verdict.get("remedy") or verdict.get("suggestion")
        block["available"] = verdict.get("available")
        block["required"] = verdict.get("required")
        return block

    assessed = _mapping(verdict.get("assessed"))
    observed = _mapping(verdict.get("observed"))
    this_record = _this_record(measurement_id, observed)
    lineage = _lineage(verdict)
    block.update(
        lineage=lineage,
        provisional=None if lineage is None else _provisional(lineage),
        this_record=this_record,
        classification=assessed.get("classification"),
        direction=assessed.get("direction"),
        sudden=assessed.get("sudden"),
        criterion=assessed.get("criterion"),
        indicators_driving=list(assessed.get("indicators_driving") or []),
        indicators=_indicators(verdict),
        envelope_quantity=observed.get("envelope_quantity"),
        bearing_lines=_bearing_lines(verdict),
        suggested_verification=verdict.get("suggested_verification"),
        statement=_assessed_statement(
            verdict, _mapping(block["reference"]), _mapping(lineage), this_record
        ),
    )
    return block


def not_assessed_block(
    status: str,
    *,
    asset_id: Optional[str] = None,
    measurement_point_id: Optional[str] = None,
    reason: Optional[str] = None,
) -> dict[str, Any]:
    """The ``asset_history`` block of a diagnosis the ledger was not asked, or
    could not answer.

    Args:
        status: ``no_measurement_point`` (the signal declares no asset and
            measurement point) or ``unavailable`` (the ledger could not be
            read, refused the ids, or assessing it failed).
        asset_id: The asset the signal declares, for ``unavailable``.
        measurement_point_id: The point the signal declares, for
            ``unavailable``.
        reason: The ledger's refusal, for ``unavailable``;
            :data:`UNEXPECTED_ERROR_REASON` for a failure nobody foresaw,
            never that failure's own text.

    Returns:
        A dict with the keys of :func:`summarize_assessment` and nothing
        assessed. Its statement says that no historical evidence was assessed,
        why, and that this says nothing about the machine;
        ``no_measurement_point`` also carries the remedy.

    Raises:
        ValueError: If *status* is neither of the two, or ``unavailable`` comes
            without a reason (caller bugs).
    """
    if status == STATUS_NO_MEASUREMENT_POINT:
        block = _block(status, None, None)
        block["statement"] = _not_assessed_statement(NO_MEASUREMENT_POINT_REASON)
        block["remedy"] = NO_MEASUREMENT_POINT_REMEDY
        return block
    if status == STATUS_UNAVAILABLE:
        if not reason or not reason.strip():
            raise ValueError(
                "An unavailable asset history needs its reason; pass the ledger's "
                "refusal as reason."
            )
        block = _block(status, asset_id, measurement_point_id)
        block["statement"] = _not_assessed_statement(
            UNAVAILABLE_REASON.format(reason=reason.strip())
        )
        return block
    raise ValueError(
        f"status must be {STATUS_NO_MEASUREMENT_POINT!r} or {STATUS_UNAVAILABLE!r}, "
        f"got {status!r}; the ledger's own outcomes go through summarize_assessment."
    )
