"""
ISO 13374 Block 3 — State Detection (asset ledger assessment of change).

Turns the projected view of one asset (``store.build_asset_view``) and the
health snapshots it holds into a structured assessment of change for one
measurement point: acquisition slots, the reference used, the homogeneous
processing lineage, the variation of every amplitude indicator against the
reference band, the bearing evidence against the reference, and a
classification with
an explicit criterion. ISO 20816-3:2022, 6.3 (criterion II) judges a change
against a reference established in the same position and approximately the
same operating conditions, and calls a change beyond 25% of the B/C
boundary significant whatever the zone; ISO 13373-1:2002, 7.3.2 asks that a
25% jump "be confirmed by continued monitoring"; ISO 17359:2018, 8.4
requires a fault to be told from a change of load or speed. This module is
where those requirements become a reportable verdict.

Vocabulary of the assessment
    * **Acquisition slot**: (``acquired_at``, ``direction``, ``sensor_id``)
      of a measurement of the point. Several measurements in one slot (the
      same capture exported twice) collapse to one: the latest recorded wins
      (a member of the active baseline wins over a non-member), the others
      are listed under ``collapsed_duplicates``. Slots that share an instant
      but differ in direction or sensor carry ``timestamp_collision``.
    * **Usable slot**: graded ``comparable`` or ``qualified`` by the
      comparability rules; a ``non_comparable`` slot stays recorded, is
      excluded and listed with its reasons.
    * **Reference**: the active declared baseline (members revalidated) or
      the automatic window of the first N usable slots by ``acquired_at``
      (the earliest history: ISO 13373-1, 7.2.1 takes the baseline "when the
      operation is known to be acceptable and stable"; a window that skipped
      early qualified slots for later comparable ones would let a later
      episode into the reference). Qualified slots inside the window are
      reported with their codes, because a sensor change or a speed
      deviation inside the reference inflates sigma and must be said. With
      fewer than N + 1 usable slots and at least four, the reference is
      provisional (the first n - 1); with fewer than four, the history is
      insufficient. The automatic window is never called healthy
      (``health_declared`` False); only a declared baseline is.
    * **Lineage**: the ``processing_id`` used for every slot of the
      evaluated set (reference plus the post-reference slots inside the
      requested window). The most recent lineage that covers EVERY slot is
      used; none covering all is ``processing_not_homogeneous`` with the
      counts and the re-processing remedy, never a trend with holes. The
      lineage says how the numbers were computed; under which declaration
      they were computed is the interpretation, chosen separately.
    * **Interpretation**: inside the chosen lineage, the snapshot the
      current declarations of the measurement and of its point produce
      (``current_snapshot_id_of``), wherever the ledger recorded it.
      Restoring an earlier declaration appends nothing, because that
      snapshot already exists, so the lineage's latest snapshot is not
      necessarily this one. Without it, the latest one stands in and the
      slot counts in ``stale_context``: the message then opens with that
      count and names re-processing only when it can write something for
      the evaluated slots (it writes the current lineage only).
    * **Band**: per amplitude indicator, mean +/- max(3 sigma, 25% of the
      mean) of the reference in the unit expected by the point (the floor
      implements note 3 of ISO 20816-3, 6.3 and protects a sigma near
      zero). For the ISO velocity, with machine group and support type
      known, a change beyond 25% of the B/C boundary is reported too.
    * **Envelope quantity**: a snapshot stores two readings of the envelope
      at each tested line: ``envelope_amplitude``, the largest bin of the
      tested window on the scale of the envelope spectrum
      (``spectrum_bin``), and, when it was recorded with it,
      ``envelope_line_amplitude``, that bin read as the amplitude of the
      envelope oscillation in the unit of the signal (``line_amplitude``).
      One assessment reads ONE of them for the ``envelope_<label>`` values
      of every evaluated slot: the line amplitude when every evaluated slot
      that carries bearing labels holds a usable one for each of them, the
      spectrum bin for all slots otherwise, so that no series, band or
      evidence comparison ever holds both. ``observed.envelope_quantity``
      names the one read and counts the slots; for the line amplitude it
      also counts, per label, the slots whose ``envelope_line_reading`` is
      not the interpolated one: the amplitude of the largest bin, which for
      a single line can read up to 15 % low beside interpolated values, or
      a tested window that holds no bin, stored as amplitude 0 with no
      reading (such a slot holds a line amplitude and counts among the
      slots that do). That count changes no rule. The slot is read from
      its interpretation snapshot (above), so a history recorded before
      the line amplitude was stored stays on the spectrum bin until every
      evaluated slot is read from a snapshot that holds it: re-processing
      writes such a snapshot for a slot that has none for the current
      lineage and context, the earlier one staying recorded.
    * **Capture comparison**: the spectrum bin of the envelope grows with
      the record length, and the line amplitude of a line whose frequency
      wanders over the record reads lower on a longer one, so a slot whose
      sampling rate or capture duration
      (``num_samples / sampling_rate`` in the snapshot's ``effective``
      block) lies outside the sampling-rate tolerance of the reference
      medians, or is not recorded, is listed under ``capture_comparison``
      with its reasons. For
      an ``envelope_<label>`` indicator such a slot is an unusable
      observation under the whole-history availability rule, like a missing
      value: one anywhere in the evaluated history makes the indicator
      unavailable, with no series joined across it and no older slot taking
      its place. The bearing evidence does not compare it (per slot, see
      below); fewer than three comparable reference slots, or a latest slot
      left out, make the bearing evidence unavailable.
    * **Bearing evidence**: per bearing label over the last K slots, the
      raw presence the snapshots record (from algorithm version 2 the
      ``supported`` state, earlier the rule it was recorded under) is
      always reported. On the current lineage the label is classified
      (``basis`` ``reference_relative``) on its reference-relative
      presence: supported AND ``envelope_<label>`` above the reference
      band. A slot not compared (capture left out, or no envelope value)
      is unknown, never negative, and interrupts a run of consecutive
      presence; the last K slots are never backfilled. On another lineage it is reported as
      recorded (``legacy``, with the algorithm version), never classified
      and never a driver; on the current lineage without a reference band
      for ``envelope_<label>`` it is ``unavailable``. Neither is a negative
      result. Beside the presence, ``evidence_presence`` counts the slots
      whose snapshot tested the label's line: ``tested_in_last_k`` over the
      last K slots and ``reference_tested`` over the reference slots (None
      on a ``legacy`` basis, like ``reference_present``). A snapshot tested
      the line when it holds the label's bearing block and, from algorithm
      version 2, its state is not ``not_testable``. The two counts tell a
      line that was tested and not supported from one that was not tested;
      no classification or criterion reads them.
    * **Classification** per indicator over the post-reference slots:
      ``persistent_change`` when the last >= 3 slots are outside the band on
      the same side, or at least 4 of the last max(K, 5) slots are outside
      on the same side (intermittent faults); ``isolated_episode`` when an
      earlier exceedance returned inside and the latest is inside;
      ``unconfirmed_single_acquisition`` when the latest is outside without
      persistence; ``no_change`` otherwise; ``sudden`` when a step between
      consecutive slots exceeds twice the band half-width. A significant
      drift (``analyze_trend``, p < 0.05 over the last max(K, 5) values)
      ending with the latest value outside the band is reported, with its
      p-value in the criterion, but makes no change persistent on its own.
      The overall classification is the most severe across rms, peak, 1x,
      ISO velocity and the classified bearing evidence. The
      ``envelope_<label>`` indicators are classified and reported as
      context, never counted in it: an envelope amplitude at a fault
      frequency is not bearing evidence on its own and reaches the verdict
      only through its label's evidence; one whose change the overall
      classification does not count is named in the criterion. Crest
      factor and kurtosis are reported as support only. Direction is
      ``increase`` or ``decrease``, never "improvement".

Pure module: it works on the view and on snapshot payloads only. It never
reads a file, never touches a signal, never takes a lock, never reads the
clock. Two identical views give byte-identical canonical payloads.
"""

import logging
import math
from datetime import datetime, timezone
from typing import (
    Any,
    Callable,
    Collection,
    Iterable,
    NamedTuple,
    Optional,
    Sequence,
    Mapping,
)

import numpy as np

from ..diagnostics.iso20816 import get_zone_boundaries
from ..prognostics.trend_analyzer import analyze_trend
from .comparability import (
    INFORMATIONAL_CODES,
    QUALIFICATION_CODES,
    ComparabilityThresholds,
    _differs,
    _median,
    assess_measurement_comparability,
    build_reference_context,
    reading_not_confirmed,
    summarize_comparability,
)
from .snapshot import (
    CORROBORATION_RULE_ANY_LINE,
    ENVELOPE_LINE_INTERPOLATED,
    SnapshotPolicy,
    BEARING_LABELS,
    context_digest,
    processing_id,
    resolve_context,
    snapshot_blocker,
    snapshot_id,
    unread_one_x_reason,
)

__all__ = [
    "ASSESSMENT_STATUSES",
    "CLASSIFICATIONS",
    "REFERENCE_KINDS",
    "STATISTICS_QUALITIES",
    "AMPLITUDE_INDICATORS",
    "SUPPORT_INDICATORS",
    "ENVELOPE_INDICATOR_PREFIX",
    "EVIDENCE_INDICATOR_PREFIX",
    "EVIDENCE_BASES",
    "ENVELOPE_QUANTITIES",
    "CAPTURE_EXCLUSION_CODES",
    "BASELINE_QUALIFICATION_CODES",
    "CHANGE_VALIDATION_NOTE",
    "MIN_REFERENCE_MEASUREMENTS",
    "MIN_USABLE_SLOTS",
    "MAX_LISTED_ITEMS",
    "AssessmentParams",
    "ReprocessCoupling",
    "validate_params",
    "collect_point_slots",
    "current_snapshot_id_of",
    "reprocess_action",
    "reprocess_call",
    "assess_change",
]

logger = logging.getLogger(__name__)

#: The four outcomes of :func:`assess_change`, discriminated by ``status``.
ASSESSMENT_STATUSES: tuple[str, ...] = (
    "assessed",
    "not_found",
    "insufficient_history",
    "processing_not_homogeneous",
)

#: Classifications from the least to the most severe.
CLASSIFICATIONS: tuple[str, ...] = (
    "no_change",
    "isolated_episode",
    "unconfirmed_single_acquisition",
    "persistent_change",
)

REFERENCE_KINDS: tuple[str, ...] = ("automatic_window", "declared_baseline")

#: Statistical quality of a reference by its size: 3-5, 6-9, >= 10 slots.
STATISTICS_QUALITIES: tuple[str, ...] = ("relative_only", "provisional", "full")

#: Amplitude indicators read from every snapshot (plus one
#: ``envelope_<label>`` per bearing label present in the evaluated set).
AMPLITUDE_INDICATORS: tuple[str, ...] = ("rms", "peak", "one_x", "iso_velocity")

#: Reported as support, never classified.
SUPPORT_INDICATORS: tuple[str, ...] = ("crest_factor", "kurtosis")

ENVELOPE_INDICATOR_PREFIX = "envelope_"
EVIDENCE_INDICATOR_PREFIX = "evidence_"

#: How the bearing evidence of a label was treated (``basis``): classified
#: against the reference band on the current lineage, reported as recorded
#: on an earlier lineage, or not classifiable on the current lineage.
EVIDENCE_BASES: tuple[str, ...] = ("reference_relative", "legacy", "unavailable")

#: Quantity -> the key of a bearing label block that stores it.
_ENVELOPE_KEYS: dict[str, str] = {
    "line_amplitude": "envelope_line_amplitude",
    "spectrum_bin": "envelope_amplitude",
}

#: The two envelope readings a snapshot can hold per bearing label, as
#: ``observed.envelope_quantity`` names the one an assessment read: the
#: amplitude of the envelope oscillation in the unit of the signal, or the
#: largest bin of the tested window on the scale of the envelope spectrum.
ENVELOPE_QUANTITIES: tuple[str, ...] = tuple(_ENVELOPE_KEYS)

#: Why a slot's capture is not compared with the reference's capture for
#: the envelope indicators and the bearing evidence.
CAPTURE_EXCLUSION_CODES: tuple[str, ...] = (
    "sampling_rate_differs",
    "capture_duration_differs",
    "capture_not_recorded",
)

#: Qualification codes produced here for the members of a declared
#: baseline (outside the comparability vocabulary, counted after it).
BASELINE_QUALIFICATION_CODES: tuple[str, ...] = (
    "baseline_member_superseded",
    "baseline_member_non_comparable",
)

#: Smallest reference (declared or automatic) the statistics accept.
MIN_REFERENCE_MEASUREMENTS = 3

#: Smallest usable history: a reference of three plus one slot to assess.
MIN_USABLE_SLOTS = MIN_REFERENCE_MEASUREMENTS + 1

#: Cap of the per-measurement listings (excluded, collapsed) in a payload.
MAX_LISTED_ITEMS = 50

#: Measurement ids a remedy names per action.
_REMEDY_IDS = 5

_SEVERITY: dict[str, int] = {name: rank for rank, name in enumerate(CLASSIFICATIONS)}
_DIRECTION_OF_SIDE: dict[str, str] = {"above": "increase", "below": "decrease"}


class AssessmentParams(NamedTuple):
    """Policy of the assessment (all defaults are the plan's numbers).

    Attributes:
        reference_measurements: Size N of the automatic reference window
            (minimum ``MIN_REFERENCE_MEASUREMENTS``).
        last_k: Slots K listed for drill-down and scanned for the bearing
            evidence presence.
        persistence_consecutive: Consecutive out-of-band slots (same side)
            that make a change persistent.
        persistence_min_out_of_last: Out-of-band slots (same side) among the
            last max(K, 5) that make an intermittent change persistent.
        drift_alpha: Significance level of the drift regression.
        band_sigma: Sigma multiplier of the band half-width.
        band_relative_floor: Floor of the half-width as a fraction of the
            reference mean.
        iso_change_fraction: Fraction of the ISO B/C boundary beyond which a
            velocity change is reported as significant.
        acquired_since: ISO 8601 lower bound of the assessed post-reference
            slots (the reference is always used), or None.
        acquired_until: ISO 8601 upper bound, or None.
        thresholds: Comparability tolerances.
    """

    reference_measurements: int = 10
    last_k: int = 5
    persistence_consecutive: int = 3
    persistence_min_out_of_last: int = 4
    drift_alpha: float = 0.05
    band_sigma: float = 3.0
    band_relative_floor: float = 0.25
    iso_change_fraction: float = 0.25
    acquired_since: Optional[str] = None
    acquired_until: Optional[str] = None
    thresholds: ComparabilityThresholds = ComparabilityThresholds()


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _instant(value: object) -> Optional[datetime]:
    """ISO 8601 string to an aware UTC datetime (naive read as UTC), or None."""
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _number(value: object) -> Optional[float]:
    """*value* as a finite float, or None (bools are not numbers here)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _positive_int(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(
            f"{name} must be an integer >= {minimum}, got {value!r}; pass a "
            f"value in range."
        )


def _fraction(name: str, value: object, *, low: float, high: float) -> None:
    number = _number(value)
    if number is None or not low < number <= high:
        raise ValueError(
            f"{name} must be a number in ({low:g}, {high:g}], got {value!r}."
        )


def validate_params(params: AssessmentParams) -> None:
    """Refuse an out-of-range policy with the limit in the message.

    Raises:
        ValueError: If *params* is not an :class:`AssessmentParams` or one
            of its fields is out of range (a caller bug: the tool boundary
            validates the user's values first).
    """
    if not isinstance(params, AssessmentParams):
        raise ValueError(
            f"params must be an AssessmentParams, got {type(params).__name__}."
        )
    _positive_int(
        "reference_measurements",
        params.reference_measurements,
        MIN_REFERENCE_MEASUREMENTS,
    )
    _positive_int("last_k", params.last_k, 1)
    _positive_int("persistence_consecutive", params.persistence_consecutive, 1)
    _positive_int("persistence_min_out_of_last", params.persistence_min_out_of_last, 1)
    _fraction("drift_alpha", params.drift_alpha, low=0.0, high=1.0)
    band_sigma = _number(params.band_sigma)
    if band_sigma is None or band_sigma <= 0:
        raise ValueError(f"band_sigma must be > 0, got {params.band_sigma!r}.")
    floor = _number(params.band_relative_floor)
    if floor is None or floor < 0:
        raise ValueError(
            f"band_relative_floor must be >= 0, got {params.band_relative_floor!r}."
        )
    _fraction("iso_change_fraction", params.iso_change_fraction, low=0.0, high=1.0)
    for name in ("acquired_since", "acquired_until"):
        bound = getattr(params, name)
        if bound is not None and _instant(bound) is None:
            raise ValueError(
                f"{name} must be an ISO 8601 instant such as "
                f"2026-01-05T09:00:00+01:00, got {bound!r}."
            )
    if not isinstance(params.thresholds, ComparabilityThresholds):
        raise ValueError("thresholds must be a ComparabilityThresholds.")


def _known_points(view: dict[str, Any]) -> list[str]:
    """Declared points plus the points the measurements name, sorted."""
    known: set[str] = {str(key) for key in (view.get("points") or {})}
    for slot in (view.get("measurements") or {}).values():
        current = slot.get("current") if isinstance(slot, dict) else None
        if isinstance(current, dict) and isinstance(
            current.get("measurement_point_id"), str
        ):
            known.add(current["measurement_point_id"])
    return sorted(known)


def _current_point(view: dict[str, Any], point_id: str) -> Optional[dict[str, Any]]:
    slot = (view.get("points") or {}).get(point_id)
    if not isinstance(slot, dict):
        return None
    current = slot.get("current")
    return current if isinstance(current, dict) else None


def _point_changed_at(view: dict[str, Any], point_id: str) -> Optional[str]:
    """``recorded_at`` of the latest declaration when the point was
    re-declared (version > 1), else None."""
    slot = (view.get("points") or {}).get(point_id)
    if not isinstance(slot, dict):
        return None
    history = slot.get("history") or []
    current = slot.get("current") or {}
    version = current.get("declaration_version")
    redeclared = len(history) > 1 or (
        isinstance(version, int) and not isinstance(version, bool) and version > 1
    )
    if not redeclared or not history:
        return None
    recorded = history[-1].get("recorded_at") if isinstance(history[-1], dict) else None
    return recorded if isinstance(recorded, str) else None


def current_snapshot_id_of(
    declaration: dict[str, Any],
    point: Optional[dict[str, Any]],
    *,
    processing: str,
    measurement_id: str,
) -> str:
    """The ``snapshot_id`` the current context and lineage would produce.

    The staleness test shared with the re-processing service: a measurement
    is up to date when its view holds a snapshot with this id, i.e. the
    current ``processing_id`` AND the ``context_digest`` of the current
    point declaration.

    Raises:
        ValueError: If the declaration is malformed (see
            ``snapshot.resolve_context``).
    """
    context = resolve_context(declaration, point)
    return snapshot_id(measurement_id, processing, context_digest(context, declaration))


# ---------------------------------------------------------------------------
# Slots
# ---------------------------------------------------------------------------


def _records_of_point(view: dict[str, Any], point_id: str) -> list[dict[str, Any]]:
    """Measurements of the point in the view's order (``acquired_at``, then
    file order), each with its snapshots."""
    measurements = view.get("measurements") or {}
    records: list[dict[str, Any]] = []
    for order, measurement_id in enumerate(view.get("ordered_measurement_ids") or []):
        slot = measurements.get(measurement_id)
        current = slot.get("current") if isinstance(slot, dict) else None
        if not isinstance(current, dict):
            continue
        if current.get("measurement_point_id") != point_id:
            continue
        declaration = current.get("declaration")
        if not isinstance(declaration, dict):
            declaration = {}
        records.append(
            {
                "measurement_id": str(measurement_id),
                "order": order,
                "payload": current,
                "declaration": declaration,
                "history": list(slot.get("history") or []),
                "snapshots": list(slot.get("snapshots") or []),
                "snapshots_by_lineage": dict(slot.get("snapshots_by_lineage") or {}),
                "lineage_positions": dict(slot.get("lineage_positions") or {}),
            }
        )
    return records


def _time_key(declaration: dict[str, Any]) -> tuple[Any, ...]:
    """Sort/identity key of an acquisition instant (instants first, then
    unparsable strings, then missing)."""
    acquired = declaration.get("acquired_at")
    instant = _instant(acquired)
    if instant is not None:
        return (0, instant.timestamp(), "")
    if isinstance(acquired, str):
        return (1, 0.0, acquired)
    return (2, 0.0, "")


def _collapse_slots(
    records: Sequence[dict[str, Any]], preferred_ids: frozenset[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group the records by acquisition slot; one representative per slot.

    The latest recorded (view order) wins, except that a member of the
    active baseline (*preferred_ids*) wins over a non-member so a declared
    baseline is never silently replaced by a later duplicate export. An entry
    marked as not confirmed (``reading_not_confirmed``) never represents a
    slot another record holds, whatever the baseline and the order, and gives
    the slot neither its place nor a timestamp collision.
    """
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for record in records:
        declaration = record["declaration"]
        key = (
            _time_key(declaration),
            declaration.get("direction"),
            declaration.get("sensor_id"),
        )
        groups.setdefault(key, []).append(record)

    slots: list[dict[str, Any]] = []
    collapsed: list[dict[str, Any]] = []
    for key, members in groups.items():
        chosen = max(
            members,
            key=lambda item: (
                not reading_not_confirmed(item["declaration"]),
                item["measurement_id"] in preferred_ids,
                item["order"],
            ),
        )
        confirmed = [m for m in members if not reading_not_confirmed(m["declaration"])]
        duplicates = [m["measurement_id"] for m in members if m is not chosen]
        for member in members:
            if member is chosen:
                continue
            collapsed.append(
                {
                    "measurement_id": member["measurement_id"],
                    "kept_measurement_id": chosen["measurement_id"],
                    "acquired_at": chosen["declaration"].get("acquired_at"),
                    "detail": "same acquisition slot (acquired_at, direction, "
                    "sensor_id): "
                    + (
                        "the reading of this entry is not confirmed, so another "
                        "measurement represents the slot"
                        if reading_not_confirmed(member["declaration"])
                        else "the latest recorded measurement represents the slot"
                    ),
                }
            )
        declaration = chosen["declaration"]
        slots.append(
            {
                "measurement_id": chosen["measurement_id"],
                "record": chosen,
                "payload": chosen["payload"],
                "declaration": declaration,
                "acquired_at": declaration.get("acquired_at"),
                "instant": _instant(declaration.get("acquired_at")),
                "time_key": key[0],
                "direction": declaration.get("direction"),
                "sensor_id": declaration.get("sensor_id"),
                "order": min(m["order"] for m in confirmed or members),
                "duplicates": duplicates,
                "collision": False,
                "assessment": None,
            }
        )
    slots.sort(key=lambda slot: (slot["time_key"], slot["order"]))
    by_time: dict[tuple[Any, ...], int] = {}
    for slot in slots:
        if not reading_not_confirmed(slot["declaration"]):
            by_time[slot["time_key"]] = by_time.get(slot["time_key"], 0) + 1
    for slot in slots:
        slot["collision"] = by_time.get(slot["time_key"], 0) > 1
    return slots, collapsed


def _grade(
    slot: dict[str, Any],
    point: Optional[dict[str, Any]],
    context: Optional[dict[str, Any]],
    params: AssessmentParams,
    changed_at: Optional[str],
) -> dict[str, Any]:
    assessment = assess_measurement_comparability(
        slot["payload"],
        point,
        context,
        thresholds=params.thresholds,
        timestamp_collision=bool(slot["collision"]),
        point_declaration_changed_at=changed_at,
    )
    slot["assessment"] = assessment
    return assessment


def _grade_all(
    slots: Sequence[dict[str, Any]],
    point: Optional[dict[str, Any]],
    context: Optional[dict[str, Any]],
    params: AssessmentParams,
    changed_at: Optional[str],
) -> None:
    for slot in slots:
        _grade(slot, point, context, params, changed_at)


def _usable(slots: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [s for s in slots if s["assessment"]["grade"] != "non_comparable"]


def _ids(slots: Sequence[dict[str, Any]]) -> list[str]:
    return [str(s["measurement_id"]) for s in slots]


def _codes_of(slot: dict[str, Any]) -> list[str]:
    return [str(q["code"]) for q in slot["assessment"]["qualifications"]]


def _quality(size: int) -> str:
    if size >= 10:
        return "full"
    if size >= 6:
        return "provisional"
    return "relative_only"


def _active_baseline(view: dict[str, Any], point_id: str) -> dict[str, Any]:
    """``{"current": payload|None, "withdrawn": entry|None}`` of the point."""
    slot = (view.get("baselines") or {}).get(point_id)
    if not isinstance(slot, dict):
        return {"current": None, "withdrawn": None}
    current = slot.get("current")
    history = slot.get("history") or []
    withdrawn = None
    if current is None and history and isinstance(history[-1], dict):
        if history[-1].get("withdrawn"):
            withdrawn = history[-1]
    return {
        "current": current if isinstance(current, dict) else None,
        "withdrawn": withdrawn,
    }


def _baseline_ids(view: dict[str, Any], point_id: str) -> frozenset[str]:
    """The members the active declared baseline of the point names."""
    baseline = _active_baseline(view, point_id)["current"]
    if baseline is None:
        return frozenset()
    return frozenset(str(m) for m in (baseline.get("measurement_ids") or []))


def _baseline_members(
    baseline: dict[str, Any],
    slots: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Revalidate the members of a declared baseline against the slots.

    A member must still be a measurement of the point with the declaration
    version the baseline recorded (else ``baseline_member_superseded``) and
    usable (else ``baseline_member_non_comparable``). The check compares
    declaration versions, not their content: a member re-loaded with another
    declaration and then with the validated one again is superseded.
    """
    by_id = {slot["measurement_id"]: slot for slot in slots}
    recorded_versions: dict[str, Any] = {}
    for member in baseline.get("members") or []:
        if isinstance(member, dict) and isinstance(member.get("measurement_id"), str):
            recorded_versions[member["measurement_id"]] = member.get(
                "declaration_version"
            )
    valid: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for member_id in baseline.get("measurement_ids") or []:
        member_id = str(member_id)
        slot = by_id.get(member_id)
        if slot is None:
            issues.append(
                {
                    "measurement_id": member_id,
                    "code": "baseline_member_superseded",
                    "detail": (
                        f"{member_id} is no longer a measurement of this point "
                        f"(re-declared on another point or asset, or collapsed "
                        f"into another slot)"
                    ),
                }
            )
            continue
        expected_version = recorded_versions.get(member_id)
        version = slot["payload"].get("declaration_version")
        if expected_version is not None and version != expected_version:
            issues.append(
                {
                    "measurement_id": member_id,
                    "code": "baseline_member_superseded",
                    "detail": (
                        f"{member_id} was validated at declaration version "
                        f"{expected_version} and is now at version {version}"
                    ),
                }
            )
            continue
        if slot["assessment"]["grade"] == "non_comparable":
            issues.append(
                {
                    "measurement_id": member_id,
                    "code": "baseline_member_non_comparable",
                    "detail": (
                        f"{member_id} is non_comparable against the current "
                        f"declarations: {', '.join(_codes_of(slot))}"
                    ),
                }
            )
            continue
        valid.append(slot)
    valid.sort(key=lambda slot: (slot["time_key"], slot["order"]))
    return valid, issues


def collect_point_slots(
    view: dict[str, Any],
    measurement_point_id: str,
    *,
    params: AssessmentParams = AssessmentParams(),
) -> dict[str, Any]:
    """Slots of the point, graded, with the reference selected (no lineage,
    no statistics): the stage shared with the re-processing service.

    Comparability is graded in two passes: first against the point alone
    (unit, direction and amplitude contradictions exclude), then against
    the reference context built from the reference candidates
    (``build_reference_context``); the candidates are refilled when one of
    them drops to ``non_comparable`` and the loop stops at a fixed point.

    Args:
        view: Output of ``store.build_asset_view``.
        measurement_point_id: The point.
        params: Policy (validated by the caller or here).

    Returns:
        A dict with ``found`` (the point is declared or has measurements),
        ``point`` (current declaration or None), ``point_declaration_changed_at``,
        ``slots`` (all slots in ``acquired_at`` order, each with
        ``measurement_id``, ``acquired_at``, ``assessment``, ``duplicates``,
        ``collision``), ``collapsed``, ``usable`` (slots not
        ``non_comparable``), ``reference`` (``kind``, ``slots``,
        ``provisional``, ``statistics_quality``, ``baseline``,
        ``withdrawn``, ``issues``, ``insufficient``), ``sequence`` (usable
        slots after the reference, unwindowed) and ``excluded_inside_span``
        (usable non-members inside a declared baseline's time span).
    """
    validate_params(params)
    point = _current_point(view, measurement_point_id)
    records = _records_of_point(view, measurement_point_id)
    found = point is not None or bool(records)
    changed_at = _point_changed_at(view, measurement_point_id)
    baseline_state = _active_baseline(view, measurement_point_id)
    baseline = baseline_state["current"]
    preferred = (
        frozenset(str(mid) for mid in (baseline.get("measurement_ids") or []))
        if baseline is not None
        else frozenset()
    )

    slots, collapsed = _collapse_slots(records, preferred)
    _grade_all(slots, point, None, params, changed_at)

    reference: dict[str, Any] = {
        "kind": "automatic_window",
        "slots": [],
        "provisional": False,
        "statistics_quality": None,
        "baseline": None,
        "withdrawn": baseline_state["withdrawn"],
        "issues": [],
        "insufficient": None,
    }
    sequence: list[dict[str, Any]] = []
    excluded_inside_span: list[dict[str, Any]] = []
    usable = _usable(slots)
    remedy_baseline = (
        "re-declare the baseline via declare_healthy_baseline with at least "
        f"{MIN_REFERENCE_MEASUREMENTS} measurements of the point that are "
        "comparable against the current declarations"
    )

    if baseline is not None:
        reference["kind"] = "declared_baseline"
        members, issues = _baseline_members(baseline, slots)
        for _ in range(len(slots) + 1):
            context = build_reference_context(
                [m["payload"] for m in members], point, params.thresholds
            )
            _grade_all(slots, point, context, params, changed_at)
            still, new_issues = _baseline_members(baseline, slots)
            if _ids(still) == _ids(members):
                issues = new_issues
                break
            members, issues = still, new_issues
        usable = _usable(slots)
        reference["issues"] = issues
        reference["baseline"] = {
            "baseline_id": baseline.get("baseline_id"),
            "declared_by": baseline.get("declared_by"),
            "declared_at": baseline.get("declared_at"),
            "note": baseline.get("note"),
            "members_declared": len(baseline.get("measurement_ids") or []),
            "members_used": len(members),
        }
        if len(members) < MIN_REFERENCE_MEASUREMENTS:
            reference["insufficient"] = {
                "available": len(members),
                "required": MIN_REFERENCE_MEASUREMENTS,
                "remedy": remedy_baseline,
                "message": (
                    f"declared baseline {baseline.get('baseline_id')} keeps "
                    f"{len(members)} valid member(s) of "
                    f"{len(baseline.get('measurement_ids') or [])} after "
                    f"revalidation ({', '.join(i['code'] for i in issues)}); "
                    f"at least {MIN_REFERENCE_MEASUREMENTS} are needed and the "
                    f"automatic window is not used in place of a declared "
                    f"baseline"
                ),
            }
        reference["slots"] = members
        if members:
            member_ids = set(_ids(members))
            last_key = members[-1]["time_key"]
            for slot in usable:
                if slot["measurement_id"] in member_ids:
                    continue
                if slot["time_key"] > last_key:
                    sequence.append(slot)
                else:
                    excluded_inside_span.append(slot)
    else:
        size = params.reference_measurements
        for _ in range(len(slots) + 1):
            candidates = usable[:size] if len(usable) > size else usable[:-1]
            context = build_reference_context(
                [c["payload"] for c in candidates], point, params.thresholds
            )
            _grade_all(slots, point, context, params, changed_at)
            still = _usable(slots)
            if _ids(still) == _ids(usable):
                break
            usable = still
        if len(usable) < MIN_USABLE_SLOTS:
            reference["insufficient"] = {
                "available": len(usable),
                "required": MIN_USABLE_SLOTS,
                "remedy": (
                    f"load at least {MIN_USABLE_SLOTS - len(usable)} more "
                    f"comparable measurement(s) of the point (a reference of "
                    f"{MIN_REFERENCE_MEASUREMENTS} plus one to assess), or "
                    f"declare a baseline via declare_healthy_baseline"
                ),
                "message": (
                    f"{len(usable)} usable acquisition slot(s) of "
                    f"{len(slots)}; at least {MIN_USABLE_SLOTS} are needed "
                    f"(reference of {MIN_REFERENCE_MEASUREMENTS} plus one to "
                    f"assess) and the reference window asks for "
                    f"{size}"
                ),
            }
            reference["slots"] = list(usable)
        elif len(usable) <= size:
            reference["provisional"] = True
            reference["slots"] = usable[:-1]
            sequence = usable[-1:]
        else:
            reference["slots"] = usable[:size]
            sequence = usable[size:]

    reference["statistics_quality"] = (
        _quality(len(reference["slots"])) if reference["slots"] else None
    )
    return {
        "found": found,
        "point": point,
        "point_declaration_changed_at": changed_at,
        "slots": slots,
        "collapsed": collapsed,
        "usable": usable,
        "reference": reference,
        "sequence": sequence,
        "excluded_inside_span": excluded_inside_span,
    }


# ---------------------------------------------------------------------------
# Lineage
# ---------------------------------------------------------------------------


#: What the change assessment was tested on. It closes the message of every
#: assessment, and the ``asset_history`` block of a diagnosis carries it.
CHANGE_VALIDATION_NOTE = (
    "The change assessment was tested only on synthetic, steady-speed sequences "
    "and has not been validated on real machines."
)

#: Closes the message of an assessment of an experimental lineage.
_EXPERIMENTAL_ASSESSMENT_NOTE = (
    "This assessment reads the lineage of the experimental {rule} corroboration "
    "rule, selected for this call; that rule was evaluated on synthetic signals only."
)


def _snapshot_rule(snapshot: Mapping[str, Any]) -> str:
    """The corroboration rule a snapshot was computed with.

    A snapshot that names none was computed with the released rule.
    """
    params = (snapshot.get("processing") or {}).get("params")
    rule = params.get("corroboration_rule") if isinstance(params, Mapping) else None
    return rule if isinstance(rule, str) else CORROBORATION_RULE_ANY_LINE


def _select_lineage(
    evaluated: Sequence[dict[str, Any]],
    corroboration_rule: str = CORROBORATION_RULE_ANY_LINE,
) -> dict[str, Any]:
    """The most recent lineage covering every evaluated slot, or None.

    Only a lineage of *corroboration_rule* can be chosen, however recent
    another one is: an assessment never compares across rules, and the
    assessment of the released rule never reads an experimental lineage.

    Returns:
        ``{"processing_id", "counts", "recency", "other_rule_lineages"}``: the
        chosen id (None when no lineage of the rule covers all), the number of
        covered slots per lineage of the rule, the recency key used (position
        of the latest snapshot) and the sorted lineages of any other rule,
        which are never read.
    """
    counts: dict[str, int] = {}
    recency: dict[str, int] = {}
    rules: dict[str, str] = {}
    for slot in evaluated:
        record = slot["record"]
        positions = record["lineage_positions"]
        for index, snapshot in enumerate(record["snapshots"]):
            processing = (snapshot.get("processing") or {}).get("processing_id")
            if not isinstance(processing, str):
                continue
            position = positions.get(processing)
            recency[processing] = max(
                recency.get(processing, -1),
                int(position) if isinstance(position, int) else index,
            )
        for processing, snapshot in record["snapshots_by_lineage"].items():
            counts[processing] = counts.get(processing, 0) + 1
            rules[processing] = _snapshot_rule(snapshot)
    total = len(evaluated)
    same_rule = {
        pid: count for pid, count in counts.items() if rules[pid] == corroboration_rule
    }
    covering = [pid for pid, count in same_rule.items() if count == total]
    chosen = (
        max(covering, key=lambda pid: (recency.get(pid, -1), pid)) if covering else None
    )
    return {
        "processing_id": chosen,
        "counts": {pid: same_rule[pid] for pid in sorted(same_rule)},
        "recency": recency,
        "other_rule_lineages": sorted(set(counts) - set(same_rule)),
    }


def _expected_snapshot_id(
    slot: dict[str, Any], point: Optional[dict[str, Any]], processing: str
) -> Optional[str]:
    """The id the current declarations of *slot* produce on *processing*,
    or None when the declaration cannot be resolved."""
    try:
        return current_snapshot_id_of(
            slot["declaration"],
            point,
            processing=processing,
            measurement_id=slot["measurement_id"],
        )
    except ValueError:
        return None


def _interpretation_snapshot(
    slot: dict[str, Any], point: Optional[dict[str, Any]], processing: str
) -> tuple[dict[str, Any], bool]:
    """The snapshot that scores *slot* on lineage *processing*.

    The one the current declarations of the measurement and its point
    produce on that lineage, wherever the ledger recorded it (the last one
    when several share its id). Restoring an earlier declaration appends
    nothing, because that snapshot id already exists, so the lineage's
    latest snapshot may be the one of the declaration in between. Without
    such a snapshot, the lineage's latest one stands in.

    Returns:
        ``(snapshot, stale)``: ``stale`` is True when the latest snapshot
        stands in. A declaration that cannot be resolved gives the latest
        snapshot and False, since nothing can be said about its staleness.
    """
    record = slot["record"]
    latest = record["snapshots_by_lineage"][processing]
    expected = _expected_snapshot_id(slot, point, processing)
    if expected is None:
        return latest, False
    for snapshot in reversed(record["snapshots"]):
        lineage = (snapshot.get("processing") or {}).get("processing_id")
        if snapshot.get("snapshot_id") == expected and lineage == processing:
            return snapshot, False
    return latest, True


# ---------------------------------------------------------------------------
# Indicators, bands, classification
# ---------------------------------------------------------------------------


def _scale(value: object, factor: float) -> Optional[float]:
    number = _number(value)
    return None if number is None else number * factor


def _label_blocks(snapshot: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The bearing label blocks of a snapshot, by label; empty without a
    bearing block."""
    bearing = snapshot.get("bearing")
    labels = bearing.get("labels") if isinstance(bearing, dict) else None
    if not isinstance(labels, dict):
        return {}
    return {
        str(label): block for label, block in labels.items() if isinstance(block, dict)
    }


def _ordered_labels(labels: Collection[str]) -> list[str]:
    """The catalog labels first, in catalog order, then the others sorted."""
    return [label for label in BEARING_LABELS if label in labels] + sorted(
        label for label in labels if label not in BEARING_LABELS
    )


def _envelope_quantity(
    evaluated: Sequence[dict[str, Any]], snapshots: Mapping[str, dict[str, Any]]
) -> tuple[str, dict[str, Any]]:
    """Which envelope reading this assessment uses, for every label and slot.

    Decided once: the line amplitude when every evaluated slot that carries
    bearing labels holds a usable ``envelope_line_amplitude`` for each of
    them, the spectrum bin (``envelope_amplitude``) for all slots otherwise.
    A slot whose snapshot was recorded before the line amplitude was stored
    therefore keeps the whole history on the spectrum bin, and no series,
    band or evidence comparison ever holds both readings. A slot without a
    bearing block holds neither and decides nothing.

    Args:
        evaluated: The evaluated slots (reference plus later ones).
        snapshots: Per measurement id, the snapshot that scores its slot
            (:func:`_interpretation_snapshot`). After a re-processing wrote
            a further snapshot for a slot under a new context, that one is
            read and it holds the line amplitude; a slot not yet
            re-processed is still read from its earlier snapshot, which
            keeps every slot on the spectrum bin. While the assessment
            uses an earlier lineage, every slot is read from that
            lineage's snapshot, re-processed or not.

    Returns:
        The key of a label block to read, and the
        ``observed.envelope_quantity`` block: ``used`` (one of
        :data:`ENVELOPE_QUANTITIES`, None when no evaluated slot carries a
        bearing label), ``slots_with_line_amplitude``,
        ``slots_with_bearing_labels``, ``slots_evaluated`` and
        ``slots_not_interpolated`` (for the line amplitude, per label the
        evaluated slots whose ``envelope_line_reading`` is not the
        interpolated one: the amplitude of the largest bin, for a single
        line up to 15 % below the line, or a tested window that holds no
        bin, stored as amplitude 0.0 with no reading, which is a usable
        line amplitude and so also counts in ``slots_with_line_amplitude``;
        None for the spectrum bin). The last count is reported only: it
        changes no value and no classification.
    """
    with_labels = 0
    with_line = 0
    not_interpolated: dict[str, int] = {}
    line_key = _ENVELOPE_KEYS["line_amplitude"]
    for slot in evaluated:
        blocks = _label_blocks(snapshots[slot["measurement_id"]])
        if not blocks:
            continue
        with_labels += 1
        if all(_number(block.get(line_key)) is not None for block in blocks.values()):
            with_line += 1
        for label, block in blocks.items():
            lower = block.get("envelope_line_reading") != ENVELOPE_LINE_INTERPOLATED
            not_interpolated[label] = not_interpolated.get(label, 0) + int(lower)
    used: Optional[str] = None
    if with_labels:
        used = "line_amplitude" if with_line == with_labels else "spectrum_bin"
    quantity = {
        "used": used,
        "slots_with_line_amplitude": with_line,
        "slots_with_bearing_labels": with_labels,
        "slots_evaluated": len(evaluated),
        "slots_not_interpolated": (
            {
                label: not_interpolated[label]
                for label in _ordered_labels(not_interpolated)
            }
            if used == "line_amplitude"
            else None
        ),
    }
    return _ENVELOPE_KEYS[used or "spectrum_bin"], quantity


def _slot_values(
    slot: dict[str, Any],
    snapshot: dict[str, Any],
    envelope_key: str,
) -> dict[str, Any]:
    """Indicator values of one snapshot, amplitudes converted to the
    expected unit with the slot's comparability conversion factor.

    The ``envelope_<label>`` values are read from *envelope_key* of each
    label block, the one key :func:`_envelope_quantity` chose for the whole
    assessment. Both readings are linear in the signal, so the same factor
    converts either. A 1x that was not read has no value
    (:func:`~.snapshot.unread_one_x_reason`)."""
    conversion = slot["assessment"].get("conversion")
    factor = float(conversion["factor"]) if isinstance(conversion, dict) else 1.0
    indicators = snapshot.get("indicators") or {}
    values: dict[str, Optional[float]] = {
        "rms": _scale(indicators.get("rms"), factor),
        "peak": _scale(indicators.get("peak"), factor),
    }
    one_x = snapshot.get("one_x")
    values["one_x"] = (
        _scale(one_x.get("amplitude"), factor)
        if isinstance(one_x, dict) and unread_one_x_reason(one_x) is None
        else None
    )
    iso = snapshot.get("iso")
    values["iso_velocity"] = (
        _number(iso.get("velocity_rms_mm_s")) if isinstance(iso, dict) else None
    )
    for label, block in _label_blocks(snapshot).items():
        values[f"{ENVELOPE_INDICATOR_PREFIX}{label}"] = _scale(
            block.get(envelope_key), factor
        )
    values["crest_factor"] = _number(indicators.get("crest_factor"))
    values["kurtosis"] = _number(indicators.get("kurtosis"))
    return values


def _indicator_order(names: set[str]) -> list[str]:
    """Canonical order: the four amplitudes, envelope labels (catalog order,
    then sorted), then the support indicators."""
    ordered = [name for name in AMPLITUDE_INDICATORS if name in names]
    envelope = [n for n in names if n.startswith(ENVELOPE_INDICATOR_PREFIX)]
    by_label = {n[len(ENVELOPE_INDICATOR_PREFIX) :]: n for n in envelope}
    for label in BEARING_LABELS:
        if label in by_label:
            ordered.append(by_label.pop(label))
    ordered.extend(by_label[label] for label in sorted(by_label))
    ordered.extend(name for name in SUPPORT_INDICATORS if name in names)
    return ordered


#: First snapshot algorithm version whose bearing labels record the
#: significance-tested ``state`` (``snapshot.ALGORITHM_VERSION`` history).
_STATE_EVIDENCE_VERSION = 2


def _evidence_present(snapshot: dict[str, Any], label: str) -> bool:
    """Whether the snapshot records bearing evidence for *label*.

    A snapshot of algorithm version 2 or later records the evidence state:
    present only when it is ``supported`` (a significant line of its own,
    corroborated by a counted line its kinematics predict). An earlier
    snapshot is read with the rule it was recorded under, never with the
    newer one: ``detected`` True AND a numeric ``magnitude`` (that analyzer
    could report a detection with no magnitude on an empty envelope).
    """
    block = _label_blocks(snapshot).get(label)
    if block is None:
        return False
    version = (snapshot.get("processing") or {}).get("algorithm_version")
    if isinstance(version, int) and version >= _STATE_EVIDENCE_VERSION:
        return bool(block.get("state") == "supported")
    return bool(block.get("detected")) and _number(block.get("magnitude")) is not None


def _evidence_tested(snapshot: dict[str, Any], label: str) -> bool:
    """Whether the snapshot tested the line of *label*.

    It did not when it holds no bearing block for the label. A snapshot of
    algorithm version 2 or later records the evidence state: the line was
    tested unless that state is ``not_testable`` (the record could not test
    it). An earlier snapshot that holds the label's block counts as tested:
    its analyzer recorded no such state. A line that was not tested is
    unknown, never absent.
    """
    bearing = snapshot.get("bearing")
    labels = bearing.get("labels") if isinstance(bearing, dict) else None
    block = labels.get(label) if isinstance(labels, dict) else None
    if not isinstance(block, dict):
        return False
    version = (snapshot.get("processing") or {}).get("algorithm_version")
    if isinstance(version, int) and version >= _STATE_EVIDENCE_VERSION:
        return bool(block.get("state") != "not_testable")
    return True


def _evidence_strength(snapshot: dict[str, Any], label: str) -> Optional[str]:
    block = _label_blocks(snapshot).get(label)
    if block is None:
        return None
    strength = block.get("evidence_strength")
    return str(strength) if strength is not None else None


class _Capture(NamedTuple):
    """A snapshot's capture; None for a value it does not record."""

    sampling_rate_hz: Optional[float]
    duration_s: Optional[float]


def _capture_of(snapshot: dict[str, Any]) -> _Capture:
    """The capture recorded in the snapshot's ``effective`` block, the
    duration as ``num_samples / sampling_rate``."""
    effective = (snapshot.get("processing") or {}).get("effective") or {}
    rate = _number(effective.get("sampling_rate"))
    if rate is None or rate <= 0.0:
        return _Capture(None, None)
    samples = _number(effective.get("num_samples"))
    return _Capture(rate, None if samples is None else samples / rate)


def _capture_comparison(
    reference_slots: Sequence[dict[str, Any]],
    evaluated: Sequence[dict[str, Any]],
    snapshots: dict[str, dict[str, Any]],
    params: AssessmentParams,
) -> tuple[dict[str, Any], frozenset[str]]:
    """Compare the capture of every evaluated slot with the reference's.

    The reference capture is the median sampling rate and the median
    capture duration of the reference slots; a slot whose sampling rate or
    duration differs from it by more than the sampling-rate tolerance of
    the comparability thresholds, or that does not record both, is listed
    with its reasons (the spectrum bin of the envelope grows with the record
    length, and the line amplitude of a wandering line falls with it).
    Returns the payload block and the ids of those slots: the bearing
    evidence does not compare them, and each one makes the envelope
    indicators unavailable while it is in the evaluated history.
    """
    tolerance = params.thresholds.sampling_rate_tolerance_pct
    captures = {
        s["measurement_id"]: _capture_of(snapshots[s["measurement_id"]])
        for s in evaluated
    }
    reference_ids = {s["measurement_id"] for s in reference_slots}
    reference_rate = _median([captures[m].sampling_rate_hz for m in reference_ids])
    reference_duration = _median([captures[m].duration_s for m in reference_ids])
    excluded: list[dict[str, Any]] = []
    for slot in evaluated:
        rate, duration = captures[slot["measurement_id"]]
        reasons: list[str] = []
        if rate is None or duration is None:
            reasons.append("capture_not_recorded")
        else:
            if reference_rate is not None and _differs(rate, reference_rate, tolerance):
                reasons.append("sampling_rate_differs")
            if reference_duration is not None and _differs(
                duration, reference_duration, tolerance
            ):
                reasons.append("capture_duration_differs")
        if reasons:
            excluded.append(
                {
                    "measurement_id": slot["measurement_id"],
                    "acquired_at": slot["acquired_at"],
                    "in_reference": slot["measurement_id"] in reference_ids,
                    "sampling_rate_hz": rate,
                    "duration_s": duration,
                    "reasons": reasons,
                }
            )
    block = {
        "reference_sampling_rate_hz": reference_rate,
        "reference_duration_s": reference_duration,
        "tolerance_pct": tolerance,
        "excluded": excluded[:MAX_LISTED_ITEMS],
        "excluded_truncated": len(excluded) > MAX_LISTED_ITEMS,
    }
    return block, frozenset(entry["measurement_id"] for entry in excluded)


def _band(values: Sequence[float], params: AssessmentParams) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    mean = float(np.mean(array))
    std = float(np.std(array, ddof=1)) if array.size > 1 else 0.0
    sigma_half = params.band_sigma * std
    floor_half = params.band_relative_floor * abs(mean)
    half = max(sigma_half, floor_half)
    basis = (
        f"{params.band_sigma:g} sigma"
        if sigma_half >= floor_half and sigma_half > 0
        else f"{params.band_relative_floor * 100:g}% of the mean"
    )
    return {
        "mean": mean,
        "std": std,
        "n": int(array.size),
        "band": {
            "low": mean - half,
            "high": mean + half,
            "half_width": half,
            "basis": basis,
            "degenerate": half == 0.0,
        },
    }


def _band_text(params: AssessmentParams) -> str:
    return (
        f"mean +/- max({params.band_sigma:g} sigma, "
        f"{params.band_relative_floor * 100:g}%)"
    )


def _side(value: float, mean: float, half: float) -> Optional[str]:
    if value > mean + half:
        return "above"
    if value < mean - half:
        return "below"
    return None


def _classify_series(
    values: Sequence[float],
    stats: dict[str, Any],
    params: AssessmentParams,
    previous: Optional[float],
) -> dict[str, Any]:
    """Classify one indicator's post-reference series (see module doc)."""
    mean = float(stats["mean"])
    half = float(stats["band"]["half_width"])
    sides = [_side(v, mean, half) for v in values]
    last_side = sides[-1] if sides else None
    window = max(params.last_k, 5)
    band_text = _band_text(params)

    run = 0
    if last_side is not None:
        for side in reversed(sides):
            if side != last_side:
                break
            run += 1

    recent = sides[-window:]
    above = recent.count("above")
    below = recent.count("below")
    k_side = "above" if above >= below else "below"
    k_count = max(above, below)

    recent_values = [float(v) for v in values[-window:]]
    if len(recent_values) >= 3:
        trend = analyze_trend(recent_values, significance_level=params.drift_alpha)
    else:
        trend = {
            "slope": 0.0,
            "intercept": 0.0,
            "r_squared": 0.0,
            "trend_direction": "stable",
            "p_value": None,
        }
    p_value = _number(trend.get("p_value"))
    slope = float(trend.get("slope") or 0.0)
    drift_significant = p_value is not None and p_value < params.drift_alpha
    drift_agrees = last_side is not None and (
        (slope > 0 and last_side == "above") or (slope < 0 and last_side == "below")
    )

    consecutive = last_side is not None and run >= params.persistence_consecutive
    intermittent = k_count >= params.persistence_min_out_of_last
    # A significant drift agreeing with the latest exceedance is reported as
    # supporting evidence, never as a persistence rule of its own: fitted on
    # max(K, 5) values it fires on a single exceedance.
    drift = drift_significant and drift_agrees

    classification: str
    direction: Optional[str]
    criterion: str
    if consecutive or intermittent:
        classification = "persistent_change"
        if consecutive:
            direction = _DIRECTION_OF_SIDE[str(last_side)]
            criterion = f"{run} consecutive acquisitions outside the band ({band_text})"
        else:
            direction = _DIRECTION_OF_SIDE[k_side]
            criterion = (
                f"{k_count} of last {len(recent)} acquisitions outside the band "
                f"on the same side ({band_text})"
            )
    elif last_side is not None:
        classification = "unconfirmed_single_acquisition"
        direction = _DIRECTION_OF_SIDE[str(last_side)]
        drift_text = "not computable" if p_value is None else f"p={p_value:.2g}"
        criterion = (
            f"latest acquisition outside the band ({band_text}) without "
            f"persistence: {run} consecutive, {k_count} of last {len(recent)} on "
            f"the same side, drift {drift_text}"
        )
    elif any(side is not None for side in sides):
        classification = "isolated_episode"
        last_out = [side for side in sides if side is not None][-1]
        direction = _DIRECTION_OF_SIDE[str(last_out)]
        criterion = (
            f"an earlier acquisition exceeded the band ({band_text}) and the "
            f"later ones returned inside it; the latest is inside"
        )
    else:
        classification = "no_change"
        direction = None
        criterion = f"every acquisition inside the band ({band_text})"

    chain = ([previous] if previous is not None else []) + [float(v) for v in values]
    sudden_at: Optional[int] = None
    for index in range(1, len(chain)):
        if abs(chain[index] - chain[index - 1]) > 2.0 * half:
            sudden_at = index - (1 if previous is not None else 0)
            break

    # Onset: the first slot of the episode that fired the verdict (the run
    # ending at the latest slot; the k-of-n window; the last episode that
    # returned inside), never an earlier episode that is over.
    def run_start(end: int) -> int:
        start = end
        while start > 0 and sides[start - 1] == sides[end]:
            start -= 1
        return start

    onset_index: Optional[int] = None
    last_index = len(sides) - 1
    if classification == "persistent_change" and intermittent and not consecutive:
        window_start = len(sides) - len(recent)
        for index in range(window_start, len(sides)):
            if sides[index] == k_side:
                onset_index = index
                break
    elif last_side is not None:
        onset_index = run_start(last_index)
    elif classification == "isolated_episode":
        last_out_index = max(i for i, side in enumerate(sides) if side is not None)
        onset_index = run_start(last_out_index)

    return {
        "classification": classification,
        "direction": direction,
        "criterion": criterion,
        "sudden": sudden_at is not None,
        "sudden_at_index": sudden_at,
        "onset_index": onset_index,
        "sides": sides,
        "exceedance_runs": [side is not None for side in sides[-params.last_k :]],
        "drift": {
            "slope": slope,
            "r_squared": float(trend.get("r_squared") or 0.0),
            "p_value": p_value,
            "trend_direction": str(trend.get("trend_direction") or "stable"),
            "n": len(recent_values),
            "significant": drift_significant,
        },
        "rules": {
            "consecutive": consecutive,
            "consecutive_run": run,
            "intermittent": intermittent,
            "intermittent_count": k_count,
            "intermittent_window": len(recent),
            "drift": drift,
        },
    }


#: What the reference-relative rule counts in a slot, as the criteria name
#: it: the label's state is ``supported`` and the envelope amplitude at its
#: tested line is above the reference band of ``envelope_<label>``.
_RELATIVE_EVIDENCE = "supported bearing evidence above the reference band"

#: What the qualification of an earlier lineage's evidence says of the
#: current algorithm's (R23).
_UNTIL_REPROCESSED = (
    "current-algorithm bearing evidence unavailable until re-processing"
)


def _legacy_text(version: Optional[int]) -> str:
    recorded = "not recorded" if version is None else str(version)
    return f"legacy, algorithm version {recorded}"


def _evidence_summary(
    evidence: dict[str, dict[str, Any]],
    version: Optional[int],
    *,
    driving: bool,
) -> str:
    """The criterion's clause on the bearing *evidence* per label. Evidence
    that was not classified (legacy or unavailable) is named as such, never
    stated as absent, whether or not an indicator is *driving* the verdict;
    without a driver the clause also covers the classified labels, limited
    to the acquisitions compared when one of their slots was not."""
    if not evidence:
        return "" if driving else "; bearing evidence not computed"
    classified, legacy, unavailable = (
        [label for label, entry in evidence.items() if entry["basis"] == basis]
        for basis in EVIDENCE_BASES
    )
    where = (
        " in the acquisitions compared"
        if any(
            evidence[label]["relative_k"] < evidence[label]["k"] for label in classified
        )
        else ""
    )
    parts: list[str] = []
    if not driving:
        if not legacy and not unavailable:
            return f" and no {_RELATIVE_EVIDENCE}{where}"
        if classified:
            parts.append(f"no {_RELATIVE_EVIDENCE} for {', '.join(classified)}{where}")
    if legacy:
        parts.append(
            f"bearing evidence of {', '.join(legacy)} not classified "
            f"({_legacy_text(version)}); {_UNTIL_REPROCESSED}"
        )
    if unavailable:
        parts.append(
            f"reference-relative bearing evidence of {', '.join(unavailable)} "
            f"unavailable"
        )
    return "; " + "; ".join(parts) if parts else ""


def _label_evidence(
    label: str,
    *,
    current: bool,
    version: Optional[int],
    reason: Callable[[str], str],
    window: Sequence[dict[str, Any]],
    reference_slots: Sequence[dict[str, Any]],
    snapshots: dict[str, dict[str, Any]],
    values: dict[str, dict[str, Any]],
    stats: Optional[dict[str, Any]],
    left_out: frozenset[str],
    params: AssessmentParams,
) -> tuple[dict[str, Any], dict[str, Any], Optional[dict[str, Any]]]:
    """The ``evidence_presence`` and ``assessed.evidence`` entries of one
    label over the *window* (the last K slots), and the slot where the
    classified evidence started (None when it is not classified).

    Every basis keeps the raw presence the snapshots record
    (:func:`_evidence_present`) and ``tested_in_last_k``, how many of the
    last K slots hold a snapshot that tested the label's line
    (:func:`_evidence_tested`); ``reference_tested`` is the same count over
    the reference slots, set where ``reference_present`` is (None on the
    ``legacy`` basis). Both are facts reported beside the presence: no
    classification, criterion or count of the assessment reads them. Not on
    the *current* lineage the basis is
    ``legacy``: the recorded evidence of an earlier lineage, not
    classified. On it without a reference band for ``envelope_<label>``
    (*stats* None) the basis is ``unavailable``, with the *reason* the
    caller gives for that indicator's name; neither is a negative result.
    Otherwise
    the basis is ``reference_relative``: a slot carries evidence when its
    raw presence holds and its ``envelope_<label>`` value is above the
    reference band; a slot in *left_out* (capture not comparable) or
    without an ``envelope_<label>`` value is not compared (None), which
    :func:`_classify_evidence` treats as unknown and as the end of a run.
    """
    if not current:
        basis = "legacy"
    elif stats is None:
        basis = "unavailable"
    else:
        basis = "reference_relative"
    raw = [_evidence_present(snapshots[s["measurement_id"]], label) for s in window]
    raw_count = sum(1 for present in raw if present)
    tested_count = sum(
        1 for s in window if _evidence_tested(snapshots[s["measurement_id"]], label)
    )
    presence: dict[str, Any] = {
        "present_in_last_k": raw_count,
        "k": len(raw),
        "presence": raw,
        "latest_evidence_strength": _evidence_strength(
            snapshots[window[-1]["measurement_id"]], label
        ),
        "relative_presence": None,
        "relative_present_in_last_k": None,
        "relative_k": None,
        "reference_present": None,
        "tested_in_last_k": tested_count,
        "reference_tested": None,
    }
    assessed: dict[str, Any] = {
        "classification": None,
        "persistent": None,
        "consecutive": None,
        "present_in_last_k": raw_count,
        "k": len(raw),
        "relative_present_in_last_k": None,
        "relative_k": None,
        "basis": basis,
        "algorithm_version": version,
        "criterion": "",
    }
    if not current:
        assessed["criterion"] = (
            f"{_legacy_text(version)}: bearing evidence as recorded in "
            f"{raw_count} of the last {len(raw)} acquisitions, not classified "
            f"against the reference; {_UNTIL_REPROCESSED}"
        )
        return presence, assessed, None
    presence["reference_present"] = sum(
        1
        for s in reference_slots
        if _evidence_present(snapshots[s["measurement_id"]], label)
    )
    presence["reference_tested"] = sum(
        1
        for s in reference_slots
        if _evidence_tested(snapshots[s["measurement_id"]], label)
    )
    name = f"{ENVELOPE_INDICATOR_PREFIX}{label}"
    if stats is None:
        assessed["criterion"] = (
            f"reference-relative bearing evidence unavailable: {reason(name)}"
        )
        return presence, assessed, None

    mean = float(stats["mean"])
    half = float(stats["band"]["half_width"])
    left = 0
    unrecorded = 0
    relative: list[Optional[bool]] = []
    for slot, present in zip(window, raw):
        value = _number(values[slot["measurement_id"]].get(name))
        if slot["measurement_id"] in left_out:
            left += 1
            relative.append(None)
        elif value is None:
            unrecorded += 1
            relative.append(None)
        else:
            relative.append(present and _side(value, mean, half) == "above")
    verdict = _classify_evidence(relative, params)
    notes: list[str] = []
    if raw_count > verdict["present_in_last_k"]:
        notes.append(
            f"the line is supported in {raw_count} of the last {len(raw)} "
            f"acquisitions"
        )
    if left:
        notes.append(
            f"{left} of the last {len(window)} not compared: capture differs "
            f"from the reference or is not recorded"
        )
    if unrecorded:
        notes.append(
            f"{unrecorded} of the last {len(window)} not compared: no envelope "
            f"amplitude recorded"
        )
    criterion = verdict["criterion"]
    if notes:
        criterion += f" ({'; '.join(notes)})"
    presence.update(
        relative_presence=relative,
        relative_present_in_last_k=verdict["present_in_last_k"],
        relative_k=verdict["compared"],
    )
    assessed.update(
        classification=verdict["classification"],
        persistent=verdict["persistent"],
        consecutive=verdict["consecutive"],
        relative_present_in_last_k=verdict["present_in_last_k"],
        relative_k=verdict["compared"],
        criterion=criterion,
    )
    offset = verdict["onset_offset"]
    return presence, assessed, None if offset is None else window[offset]


def _classify_evidence(
    presence: Sequence[Optional[bool]], params: AssessmentParams
) -> dict[str, Any]:
    """Classify one bearing label from its reference-relative presence over
    the last K slots (see :func:`_label_evidence`).

    A slot that was not compared (None) is unknown, not negative: it counts
    neither as presence nor as absence, and it interrupts a run, so
    consecutive presence never bridges it. The criterion names the compared
    slots apart from the last K whenever one was not compared.

    ``onset_offset`` is the index (within *presence*) of the first slot of
    the last run of presence: where the current evidence started."""
    longest = 0
    run = 0
    onset_offset: Optional[int] = None
    for offset, present in enumerate(presence):
        if present:
            if run == 0:
                onset_offset = offset
            run += 1
        else:
            run = 0
        longest = max(longest, run)
    count = sum(1 for present in presence if present)
    compared = sum(1 for present in presence if present is not None)
    persistent = longest >= params.persistence_consecutive
    latest = bool(presence[-1]) if presence else False
    scope = (
        f"the last {len(presence)} acquisitions"
        if compared == len(presence)
        else f"the {compared} acquisitions compared among the last {len(presence)}"
    )
    if persistent:
        classification = "persistent_change"
        criterion = f"{_RELATIVE_EVIDENCE} in {count} of {scope}, {longest} consecutive"
    elif latest:
        classification = "unconfirmed_single_acquisition"
        criterion = (
            f"{_RELATIVE_EVIDENCE} in the latest acquisition without persistence: "
            f"{run} consecutive, {count} of {scope}"
        )
    elif count:
        classification = "isolated_episode"
        criterion = f"{_RELATIVE_EVIDENCE} in {count} of {scope} but not in the latest"
    else:
        classification = "no_change"
        criterion = f"no {_RELATIVE_EVIDENCE} in {scope}"
    return {
        "classification": classification,
        "criterion": criterion,
        "persistent": persistent,
        "present_in_last_k": count,
        "compared": compared,
        "consecutive": longest,
        "latest_present": latest,
        "onset_offset": onset_offset,
    }


# ---------------------------------------------------------------------------
# Payload blocks
# ---------------------------------------------------------------------------


def shown_location(
    payload: Mapping[str, Any], location: Optional[str]
) -> Optional[str]:
    """A recorded location as a result shows it: an imported measurement's
    file path is file text, so it reads ``import <id> column <index>``."""
    declaration = payload.get("declaration")
    if (
        location is None
        or not isinstance(declaration, Mapping)
        or not isinstance(declaration.get("import_format"), Mapping)
    ):
        return location
    ref = payload.get("import_ref")
    import_id = str(ref.get("import_id", "")) if isinstance(ref, Mapping) else ""
    return f"import {import_id[:12]} column {declaration.get('channel_index')}"


def _slot_ref(slot: dict[str, Any]) -> dict[str, Any]:
    file_block = slot["payload"].get("file")
    location = shown_location(
        slot["payload"],
        file_block.get("location") if isinstance(file_block, dict) else None,
    )
    return {
        "measurement_id": slot["measurement_id"],
        "acquired_at": slot["acquired_at"],
        "grade": slot["assessment"]["grade"],
        "location": location,
        "signal_id": slot["payload"].get("signal_id"),
    }


def _comparability_block(
    staged: dict[str, Any], baseline_issues: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    slots = staged["slots"]
    summary = summarize_comparability([s["assessment"] for s in slots])
    details: dict[str, str] = {}
    for slot in slots:
        for entry in slot["assessment"]["qualifications"]:
            details.setdefault(str(entry["code"]), str(entry["detail"]))
    qualifications = [
        {"code": code, "count": count, "detail": details.get(code, "")}
        for code, count in summary["codes"].items()
    ]
    for code in BASELINE_QUALIFICATION_CODES:
        matching = [i for i in baseline_issues if i["code"] == code]
        if matching:
            qualifications.append(
                {"code": code, "count": len(matching), "detail": matching[0]["detail"]}
            )
    excluded = [
        {
            "measurement_id": s["measurement_id"],
            "acquired_at": s["acquired_at"],
            "reasons": _codes_of(s),
        }
        for s in slots
        if s["assessment"]["grade"] == "non_comparable"
    ]
    collapsed = list(staged["collapsed"])
    return {
        "comparable": int(summary["grades"]["comparable"]),
        "qualified": int(summary["grades"]["qualified"]),
        "non_comparable": int(summary["grades"]["non_comparable"]),
        "qualifications": qualifications,
        "excluded": excluded[:MAX_LISTED_ITEMS],
        "excluded_truncated": len(excluded) > MAX_LISTED_ITEMS,
        "collapsed_duplicates": collapsed[:MAX_LISTED_ITEMS],
        "collapsed_truncated": len(collapsed) > MAX_LISTED_ITEMS,
    }


def _reference_block(
    staged: dict[str, Any],
    params: AssessmentParams,
    since: Optional[datetime],
    until: Optional[datetime],
) -> dict[str, Any]:
    reference = staged["reference"]
    slots = reference["slots"]
    codes: dict[str, int] = {}
    for slot in slots:
        for code in _codes_of(slot):
            if code not in INFORMATIONAL_CODES:
                codes[code] = codes.get(code, 0) + 1
    ordered_codes = {c: codes[c] for c in QUALIFICATION_CODES if c in codes}
    for code in sorted(codes):
        ordered_codes.setdefault(code, codes[code])

    outside = False
    for slot in slots:
        instant = slot["instant"]
        if since is not None and (instant is None or instant < since):
            outside = True
        if until is not None and (instant is None or instant > until):
            outside = True

    baseline = reference["baseline"]
    withdrawn = reference["withdrawn"]
    if reference["kind"] == "declared_baseline" and baseline is not None:
        health_declared = True
        message = (
            f"declared healthy baseline (declared by {baseline['declared_by']} on "
            f"{baseline['declared_at']})"
        )
        if baseline.get("note"):
            message += f"; note: {baseline['note']}"
        if reference["issues"]:
            message += (
                f"; {baseline['members_used']} of {baseline['members_declared']} "
                f"members used after revalidation"
            )
    else:
        health_declared = False
        message = (
            "health of the reference measurements not declared; relative "
            f"comparison against the first {len(slots)} acquisition slot(s) of "
            "the point"
        )
        if reference["provisional"]:
            message += (
                f" (provisional reference: fewer than "
                f"{params.reference_measurements + 1} usable slots)"
            )
        if withdrawn is not None:
            message += (
                f"; the previous baseline was withdrawn on "
                f"{withdrawn.get('declared_at')} by {withdrawn.get('declared_by')}"
            )
    if ordered_codes:
        message += "; qualified slots inside the reference: " + ", ".join(
            f"{code} ({count})" for code, count in ordered_codes.items()
        )
    if outside:
        message += (
            "; the reference lies outside the requested window and is used anyway"
        )

    return {
        "kind": reference["kind"],
        "health_declared": health_declared,
        "message": message,
        "measurement_ids": _ids(slots),
        "count": len(slots),
        "acquired_from": slots[0]["acquired_at"] if slots else None,
        "acquired_to": slots[-1]["acquired_at"] if slots else None,
        "provisional": bool(reference["provisional"]),
        "statistics_quality": reference["statistics_quality"],
        "qualification_codes": ordered_codes,
        "outside_window": outside,
        "baseline": (
            None
            if baseline is None
            else {**baseline, "excluded": list(reference["issues"])}
        ),
        "withdrawn_baseline": (
            None
            if withdrawn is None
            else {
                "baseline_id": withdrawn.get("baseline_id"),
                "declared_by": withdrawn.get("declared_by"),
                "declared_at": withdrawn.get("declared_at"),
            }
        ),
        "excluded_inside_span": _ids(staged["excluded_inside_span"])[:MAX_LISTED_ITEMS],
    }


def _not_found(
    asset_id: str,
    point_id: str,
    *,
    known_points: list[str],
    known_assets: list[str],
    asset_known: bool,
) -> dict[str, Any]:
    if asset_known:
        message = (
            f"Measurement point {point_id!r} is not declared for asset "
            f"{asset_id!r} and no measurement names it; known points: "
            f"{known_points or 'none'}."
        )
        suggestion = (
            "Use one of the known points, declare the point via "
            "declare_measurement_point, or load a measurement whose companion "
            f'declares "measurement_point_id": "{point_id}".'
        )
    else:
        message = (
            f"Asset {asset_id!r} has no ledger; known assets: "
            f"{known_assets or 'none'}."
        )
        suggestion = (
            "Use one of the known assets, or load a measurement whose companion "
            f'declares "asset_id": "{asset_id}".'
        )
    return {
        "status": "not_found",
        "asset_id": asset_id,
        "measurement_point_id": point_id,
        "suggestion": suggestion,
        "known_points": known_points,
        "known_assets": known_assets,
        "message": message,
    }


#: The parameters of ``assess_asset_change`` a re-processing call repeats
#: when the caller gave a value other than the default, in signature order.
_REPEATED_PARAMS: tuple[str, ...] = (
    "acquired_since",
    "acquired_until",
    "last_k",
    "reference_measurements",
)


def reprocess_call(
    asset_id: str,
    measurement_point_id: str,
    *,
    params: Optional[AssessmentParams] = None,
    cursor: Optional[str] = None,
) -> str:
    """The exact ``assess_asset_change(..., reprocess=True)`` call to name.

    The one builder of every re-processing call the ledger tools name (the
    reprocess block's ``next_call``, the stale-evidence clause, the
    ``processing_not_homogeneous`` remedy and the point declaration's
    remedy). It repeats the caller's non-default ``acquired_since``,
    ``acquired_until``, ``last_k`` and ``reference_measurements``, which
    decide the priority order and the assessment, and the continuation
    token when one is given.
    """
    defaults = AssessmentParams()
    chosen = defaults if params is None else params
    arguments = [
        f"asset_id={asset_id!r}",
        f"measurement_point_id={measurement_point_id!r}",
    ]
    for name in _REPEATED_PARAMS:
        value = getattr(chosen, name)
        if value != getattr(defaults, name):
            arguments.append(f"{name}={value!r}")
    arguments.append("reprocess=True")
    if cursor is not None:
        arguments.append(f"reprocess_cursor={cursor!r}")
    return f"assess_asset_change({', '.join(arguments)})"


class ReprocessCoupling(NamedTuple):
    """What a re-processing run in the same call tells the assessment.

    Attributes:
        blocked: Every measurement the sequence found not reprocessable so
            far (in this call or an earlier one), with its reason code, or
            None for an earlier failure whose code the response does not
            detail.
        next_call: The reprocess block's ``next_call`` (None when the
            sequence is complete or exhausted).
    """

    blocked: dict[str, Optional[str]]
    next_call: Optional[str]


#: How a new sequence is started, in the actions that call for one.
_NEW_SEQUENCE = (
    "start one new re-processing sequence (the re-processing call without "
    "reprocess_cursor)"
)

#: Appended to the actions that re-load a member of the declared baseline.
_RELOAD_MEMBER_NOTE = (
    "; for a member of the declared baseline, a re-load records a new "
    "declaration version, which removes it from the baseline until the "
    "baseline is declared again"
)


#: The re-import a measurement recorded by the signal import needs instead
#: of a re-load: a load without its interpretation never replaces it.
_REIMPORT = (
    "import the file again with validate_signal_import and import_signal_file "
    "(the same bytes keep the same measurement_id)"
)


def _imported_action(code: str, member: bool) -> Optional[str]:
    """The action of *code* for a measurement the signal import recorded, or
    None when it is the plain action."""
    reload_note = _RELOAD_MEMBER_NOTE if member else ""
    if code == "declaration_unresolvable":
        return (
            f"ask the user to correct the import configuration and {_REIMPORT}, "
            f"or to re-declare the point with declare_measurement_point" + reload_note
        )
    if code == "location_outside_data_dir":
        return (
            "ask the operator to list the file's folder in PMM_IMPORT_ROOTS (a "
            "network share through a mapped drive letter), or copy the file into "
            f"the data directory and {_REIMPORT}" + reload_note
        )
    if code == "file_missing":
        return (
            "restore the file at one of its recorded locations, or ask the user "
            f"where it is now and {_REIMPORT}" + reload_note
        )
    if code == "content_differs":
        return (
            "a decision for the user, which the agent asks for and does not "
            "make: restore the original file at its recorded location, or import "
            "the current file as a new recording with validate_signal_import and "
            "import_signal_file" + reload_note
        )
    if code == "undecodable":
        return (
            f"{_REIMPORT[0].upper()}{_REIMPORT[1:]}: this build does not reproduce "
            f"the recorded decode" + reload_note
        )
    return None


def reprocess_action(
    code: str,
    *,
    member: bool = False,
    relative: bool = False,
    data_dir: Optional[str] = None,
    imported: bool = False,
) -> Optional[str]:
    """The action that clears a not-reprocessable reason *code* (None for a
    recording superseded in its acquisition slot, which never scores).

    Args:
        code: A reason code of the service's `REPROCESS_REASON_CODES`.
        member: The measurement is a member of the declared baseline.
        relative: Its most recent recorded location is relative to the
            data directory.
        data_dir: The data directory relative locations resolved under.
        imported: The signal import recorded the measurement, so the
            actions name the import instead of ``load_signal``.
    """
    if imported:
        action = _imported_action(code, member)
        if action is not None:
            return action
    reload_note = _RELOAD_MEMBER_NOTE if member else ""
    if code == "no_valid_sampling_rate":
        return (
            "ask the user for the sampling rate, then re-load the file with "
            "load_signal and a companion that declares it (the same bytes keep "
            "the same measurement_id)" + reload_note
        )
    if code == "declaration_unresolvable":
        return (
            "ask the user to correct the measurement object of the companion "
            "and re-load the file with load_signal, or to re-declare the point "
            "with declare_measurement_point" + reload_note
        )
    if code == "raw_format_incomplete":
        return (
            "re-load the file with load_signal and its raw declaration, "
            "sample_format included (the same bytes keep the same "
            "measurement_id)" + reload_note
        )
    if code == "no_file_recorded":
        return (
            "re-load the file with load_signal and its companion, so the ledger "
            "records its location and content hash" + reload_note
        )
    if code == "location_outside_data_dir":
        return (
            "load the file with load_signal by its real path, or replace the "
            "link inside the data directory with the file itself" + reload_note
        )
    if code == "file_missing":
        resolved = (
            ""
            if data_dir is None
            else f"; relative locations resolved under {data_dir}"
        )
        check = (
            "check first that the server runs with the data directory the file "
            f"was loaded under (data/signals under PDM_PROJECT_DIR{resolved}), then "
            if relative
            else ""
        )
        if member:
            return check + (
                "restore the file at one of its recorded locations, the only "
                "action that keeps it in the declared baseline; loading it from "
                "anywhere else records a new declaration version and removes it "
                "from the baseline until the baseline is declared again"
            )
        return check + (
            "restore the file at one of its recorded locations, or load it with "
            "load_signal from where the user says it is now, with its companion "
            "beside it; the load succeeds when it reports the same "
            "measurement_id"
        )
    if code == "content_differs":
        return (
            "a decision for the user, which the agent asks for and does not "
            "make: restore the original file at its recorded location, or load "
            "the current file with load_signal as a new recording if it is meant "
            "to replace the old one"
            + (
                "; for a member of the declared baseline, a new recording then "
                "needs the baseline declared again"
                if member
                else ""
            )
        )
    if code == "file_inaccessible":
        return (
            "fix access to the file (its permissions, an offline cloud "
            f"placeholder, a network drive), then {_NEW_SEQUENCE}"
        )
    if code == "undecodable":
        return (
            "use the signal import when the reason names the commas of the file; "
            "otherwise re-export or re-acquire the capture at the source (filling, "
            "interpolating or deleting samples is not a fix), then load it with "
            "load_signal; the new file loads as a new recording"
            + (
                "; for a member of the declared baseline, then declare the "
                "baseline again"
                if member
                else ""
            )
        )
    if code == "append_failed":
        return (
            "fix the ledger directory (free space, permissions, a lock held by "
            f"another process), then {_NEW_SEQUENCE}"
        )
    return None


#: The caveat of every stale-evidence clause that names the re-processing
#: call: a call re-processes a bounded batch, and a measurement whose file is
#: missing or changed, or whose declaration it refuses, is not recomputed.
_REPROCESS_CAVEAT = (
    "in bounded batches across the point's stale measurements, and a "
    "measurement it cannot re-process keeps its previous snapshot (the "
    "reprocess block gives the reason)"
)


def _library_clause(action: str) -> str:
    """The clause naming the re-processing route of the current lineage of a
    released-rule policy other than the default one: the re-processing tool
    writes the default policy's lineage only."""
    return (
        f"reprocess_stale_snapshots, called from Python with this same policy, "
        f"attempts to {action}; no tool writes this lineage"
    )


#: The one verification an assessment scored partly from stale snapshots
#: calls for, whatever its classification. It names what to check, not a
#: remedy: re-processing may not be able to write the missing snapshots.
_STALE_EVIDENCE_VERIFICATION = (
    "Treat this classification as provisional: before relying on it, check "
    "the lineage assessed and whether the snapshots of the evaluated "
    "acquisitions were computed under their current declarations."
)


def _lacks_current_snapshot(
    slot: dict[str, Any], point: Optional[dict[str, Any]], processing: str
) -> bool:
    """Re-processing's own staleness test, read from the view.

    True when the measurement holds no snapshot with the id the current
    declarations produce on *processing*, the current lineage; a
    declaration that cannot be resolved counts, as it does in the service.
    """
    record = slot["record"]
    if processing not in record["snapshots_by_lineage"]:
        # No snapshot on this lineage, and the id hashes the lineage: no
        # recorded id can match, so the context need not be hashed.
        return True
    expected = _expected_snapshot_id(slot, point, processing)
    if expected is None:
        return True
    return all(
        snapshot.get("snapshot_id") != expected for snapshot in record["snapshots"]
    )


#: What a stale evaluated slot that re-processing cannot act on needs, by
#: reason code, in the order the codes are found.
_BLOCKED_NEEDS: dict[str, str] = {
    "no_valid_sampling_rate": "a declared sampling rate",
    "declaration_unresolvable": "a corrected declaration",
    "raw_format_incomplete": "the raw declaration re-loaded",
    "no_file_recorded": "the file re-loaded with its companion",
    "location_outside_data_dir": "the file loaded by its real path",
    "file_missing": "the file restored or located",
    "content_differs": "the user's decision on a changed file",
    "file_inaccessible": "access to the file fixed",
    "undecodable": "a corrected file",
    "append_failed": "the ledger directory fixed",
}

#: The blocked slots of a stale clause or a remedy, by reason code (None:
#: found by an earlier call of the sequence whose code is not detailed).
_BlockedByCode = dict[Optional[str], list[str]]


def _reprocess_blocker(
    slot: dict[str, Any],
    point: Optional[dict[str, Any]],
    reprocess: Optional[ReprocessCoupling],
) -> tuple[bool, Optional[str]]:
    """Whether re-processing cannot act on *slot*, and the reason code.

    The view checks re-processing applies (``snapshot_blocker``), then,
    when a re-processing run in the same call found it not reprocessable,
    that finding.
    """
    found = snapshot_blocker(
        slot["payload"], point, history=slot.get("record", slot).get("history") or ()
    )
    if found is not None:
        return True, found[0]
    measurement_id = slot["measurement_id"]
    if reprocess is not None and measurement_id in reprocess.blocked:
        return True, reprocess.blocked[measurement_id]
    return False, None


def _split_blocked(
    slots: Iterable[dict[str, Any]],
    point: Optional[dict[str, Any]],
    reprocess: Optional[ReprocessCoupling],
) -> tuple[int, _BlockedByCode]:
    """How many of *slots* re-processing can act on, and the others by
    reason code (see :func:`_reprocess_blocker`)."""
    attemptable = 0
    blocked: _BlockedByCode = {}
    for slot in slots:
        is_blocked, code = _reprocess_blocker(slot, point, reprocess)
        if is_blocked:
            blocked.setdefault(code, []).append(slot["measurement_id"])
        else:
            attemptable += 1
    return attemptable, blocked


def _ordered_codes(blocked: _BlockedByCode) -> list[Optional[str]]:
    order: list[Optional[str]] = [*_BLOCKED_NEEDS, None]
    return [code for code in order if code in blocked]


def _blocked_counts(blocked: _BlockedByCode) -> str:
    """'2 need a corrected declaration, 1 needs ...' in code order."""
    parts: list[str] = []
    for code in _ordered_codes(blocked):
        count = len(blocked[code])
        if code is None:
            verb = "was" if count == 1 else "were"
            parts.append(
                f"{count} {verb} found not reprocessable by an earlier call of "
                f"this sequence"
            )
        else:
            verb = "needs" if count == 1 else "need"
            parts.append(f"{count} {verb} {_BLOCKED_NEEDS[code]}")
    return ", ".join(parts)


#: What the stale clause says of earlier failures it does not detail.
_EARLIER_NOT_DETAILED = (
    "the responses of the calls that found them give the reason and the "
    "action, or one new sequence lists them again"
)


def _blocked_clause(
    blocked: _BlockedByCode,
    current: str,
    *,
    listed: bool,
    members: frozenset[str] = frozenset(),
) -> str:
    """The clause of the stale-evidence sentence that counts the evaluated
    slots re-processing cannot act on until an action is taken. It carries
    no path: locations stay in the reprocess block, and so does the data
    directory check of a missing file at a relative location."""
    if not blocked:
        return ""
    total = sum(len(ids) for ids in blocked.values())
    text = (
        f"; {total} evaluated slot(s) lacking the {current} snapshot of their "
        f"current declarations stay stale until an action is taken: "
        f"{_blocked_counts(blocked)}"
    )
    if listed:
        return text + " (the reprocess block reports them)"
    actions: list[str] = []
    for code in _ordered_codes(blocked):
        if code is None:
            actions.append(
                f"for those found by an earlier call, {_EARLIER_NOT_DETAILED}"
            )
            continue
        member = any(m in members for m in blocked[code])
        actions.append(
            f"for {_BLOCKED_NEEDS[code]}, {reprocess_action(code, member=member)}"
        )
    return f"{text} ({'; '.join(actions)})"


def _remedy_actions(blocked: _BlockedByCode, members: frozenset[str]) -> str:
    """The actions that close the gap, with counts and up to five ids each."""
    parts: list[str] = []
    for code in _ordered_codes(blocked):
        ids = blocked[code]
        shown = ", ".join(ids[:_REMEDY_IDS]) + (
            f" and {len(ids) - _REMEDY_IDS} more" if len(ids) > _REMEDY_IDS else ""
        )
        if code is None:
            parts.append(
                f"{len(ids)} found not reprocessable by an earlier call of this "
                f"sequence ({shown}): {_EARLIER_NOT_DETAILED}"
            )
            continue
        verb = "needs" if len(ids) == 1 else "need"
        action = reprocess_action(code, member=any(m in members for m in ids))
        parts.append(f"{len(ids)} {verb} {_BLOCKED_NEEDS[code]} ({shown}): {action}")
    return "; ".join(parts)


def _stale_evidence(
    *,
    stale: int,
    covered: int,
    chosen: str,
    current: str,
    missing: int,
    actionable: int,
    call: Optional[str],
    blocked: _BlockedByCode,
    listed: bool,
    members: frozenset[str],
    library: bool = False,
) -> str:
    """The sentence (without its period) that opens the message when
    *stale* of the *covered* evaluated slots were scored from snapshots
    computed under a previous declaration.

    It names the re-processing *call* only when *actionable* evaluated
    slots lack the current interpretation's snapshot on the *current*
    lineage, the one re-processing writes, and re-processing can act on
    them; the *blocked* ones are counted by what they need, and *listed*
    says the reprocess block of the same response lists them (otherwise
    the clause gives their actions, for the declared-baseline *members*
    included). With no *call* and *library* set (a released-rule policy
    other than the default one, whose lineage no tool writes), it names
    reprocess_stale_snapshots with the same policy instead. When the
    *chosen* lineage is another one, it says that re-processing does not
    touch the chosen lineage's snapshots, and when the assessment moves to
    the current lineage.
    """
    verb = "was" if stale == 1 else "were"
    text = (
        f"{stale} of the {covered} evaluated acquisition slots {verb} scored "
        f"from snapshots computed under a previous declaration of the point "
        f"or the measurement, so this verdict does not reflect the current "
        f"declaration yet"
    )
    if chosen != current:
        return (
            text
            + "; "
            + _earlier_lineage(
                covered=covered,
                chosen=chosen,
                current=current,
                missing=missing,
                actionable=actionable,
                call=call,
                blocked=blocked,
                listed=listed,
                members=members,
                library=library,
            )
        )
    if actionable and call is not None:
        text += f"; {call} attempts to recompute them {_REPROCESS_CAVEAT}"
    elif actionable and library:
        text += "; " + _library_clause("recompute them")
    return text + _blocked_clause(blocked, current, listed=listed, members=members)


def _earlier_lineage(
    *,
    covered: int,
    chosen: str,
    current: str,
    missing: int,
    actionable: int,
    call: Optional[str],
    blocked: _BlockedByCode,
    listed: bool,
    members: frozenset[str],
    library: bool = False,
) -> str:
    """The clause (without its period) that says the assessment uses the
    lineage *chosen*, not the *current* one, and names the re-processing
    *call* when it can compute the current snapshots of *actionable*
    evaluated slots, or, with no *call* and *library* set, names
    reprocess_stale_snapshots with the same policy (see
    :func:`_stale_evidence`); the *blocked* ones are counted as in the
    stale-evidence sentence (*listed*, *members*). It continues that
    sentence, or opens the message on its own."""
    named = actionable if call is not None else 0
    library_named = actionable if library and not named else 0
    tail = _blocked_clause(blocked, current, listed=listed, members=members)
    if missing:
        text = (
            f"this assessment uses lineage {chosen} because {missing} of the "
            f"{covered} evaluated slots still lack a snapshot of the current "
            f"lineage {current}, re-processing writes lineage {current} only "
            f"and leaves the {chosen} snapshots unchanged, and the assessment "
            f"moves to {current} once every evaluated slot has one"
        )
        if named:
            text += (
                f"; {call} attempts to compute the {named} missing or "
                f"outdated {current} snapshot(s) of the evaluated slots "
                f"{_REPROCESS_CAVEAT}"
            )
        elif library_named:
            text += "; " + _library_clause(
                f"compute the {library_named} missing or outdated {current} "
                f"snapshot(s) of the evaluated slots"
            )
        return text + tail
    text = (
        f"every evaluated slot already has a snapshot of the current lineage "
        f"{current}, but lineage {chosen} was recorded later and is the one "
        f"assessed"
    )
    if named:
        return (
            text
            + (
                f"; {call} attempts to recompute the {named} {current} "
                f"snapshot(s) computed under a previous declaration "
                f"{_REPROCESS_CAVEAT}, and the assessment moves to {current} as "
                f"soon as re-processing appends a {current} snapshot to one of "
                f"the evaluated slots"
            )
            + tail
        )
    if library_named:
        return (
            text
            + "; "
            + _library_clause(
                f"recompute the {library_named} {current} snapshot(s) computed "
                f"under a previous declaration"
            )
            + (
                f", and the assessment moves to {current} as soon as "
                f"re-processing appends a {current} snapshot to one of the "
                f"evaluated slots"
            )
            + tail
        )
    if not blocked:
        return text + (
            f", so re-processing has nothing to write on lineage {current} for "
            f"the evaluated slots"
        )
    return text + tail


#: The verification of an assessment whose latest acquisition was left out
#: of the bearing evidence for its capture (the envelope indicators stay
#: unavailable while that acquisition is in the evaluated history).
_CAPTURE_VERIFICATION = (
    "Repeat the measurement with the sampling rate and capture duration of the "
    "reference (observed.capture_comparison gives both), so that the bearing "
    "evidence can be compared with the reference."
)

#: The same verification when the reference does not record its sampling
#: rate or its capture duration (capture_comparison has null for it).
_UNRECORDED_REFERENCE_CAPTURE_VERIFICATION = (
    "The reference capture is not fully recorded (observed.capture_comparison "
    "lacks the reference sampling rate, the reference capture duration or "
    "both): a reference whose acquisitions record their sampling rate and "
    "capture duration is needed before the bearing evidence can be compared "
    "with the reference."
)

#: The verification of an assessment whose envelope indicators are
#: unavailable because a post-reference acquisition other than the latest was
#: left out for its capture (owner decision of 2026-10-26: no segment-aware
#: rule, the acquisition must leave the evaluated history).
_ENVELOPE_HISTORY_VERIFICATION = (
    "The envelope indicators stay unavailable while an acquisition listed in "
    "observed.capture_comparison is in the evaluated history: assess with "
    "acquired_since after the listed post-reference acquisitions to compare "
    "them with the reference (a listed reference acquisition keeps them "
    "unavailable)."
)


#: Envelope-indicator classes that show a change the overall classification
#: does not count; an envelope episode that returned inside is not named.
_UNCOUNTED_ENVELOPE_CLASSES = ("unconfirmed_single_acquisition", "persistent_change")

#: Closes the criterion of every envelope indicator's own classification.
_ENVELOPE_CONTEXT = "; reported as context, not counted in the overall classification"


def _uncounted_envelope_summary(uncounted: Sequence[tuple[str, str]]) -> str:
    """The criterion's clause naming the envelope indicators whose change the
    overall classification does not count, so that a verdict never reads as
    covering them or as finding a bearing fault through them."""
    if not uncounted:
        return ""
    listed = ", ".join(
        f"{name} ({classification})" for name, classification in uncounted
    )
    verb = "is" if len(uncounted) == 1 else "are"
    return (
        f"; {listed} {verb} reported in derived.per_indicator and not counted in "
        "the overall classification: an envelope amplitude at a bearing fault "
        "frequency is not bearing evidence on its own"
    )


def _unavailable_summary(names: Sequence[str]) -> str:
    """The criterion's clause naming the amplitude indicators that were not
    assessed, so that a verdict never reads as covering them."""
    if not names:
        return ""
    noun = "amplitude indicator" if len(names) == 1 else "amplitude indicators"
    return (
        f"; {noun} {', '.join(names)} unavailable (see "
        f"observed.indicators_unavailable)"
    )


def _verification(
    classification: str,
    coincides: Sequence[str],
    evidence_driven: bool,
    *,
    stale: bool = False,
    latest_capture_differs: bool = False,
    reference_capture_recorded: bool = True,
    envelope_history_excluded: bool = False,
) -> Optional[str]:
    if stale:
        return _STALE_EVIDENCE_VERIFICATION
    if classification == "no_change" or classification == "isolated_episode":
        if latest_capture_differs:
            return (
                _CAPTURE_VERIFICATION
                if reference_capture_recorded
                else _UNRECORDED_REFERENCE_CAPTURE_VERIFICATION
            )
        return _ENVELOPE_HISTORY_VERIFICATION if envelope_history_excluded else None
    if coincides:
        return (
            "Check whether the onset coincides with the "
            f"{', '.join(coincides)} qualification of that acquisition before "
            "attributing the change to the machine."
        )
    if classification == "unconfirmed_single_acquisition":
        return "Repeat the measurement in the same operating conditions."
    if evidence_driven:
        return (
            "Compare the bearing lines of the latest measurement with those of a "
            "reference measurement of the same length and sampling rate "
            "(diagnose_vibration on each, at its own speed)."
        )
    return (
        "Compare the spectrum of the latest measurement with a reference "
        "measurement (diagnose_vibration) to characterize the change."
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def assess_change(
    view: dict[str, Any],
    asset_id: str,
    measurement_point_id: str,
    *,
    params: AssessmentParams = AssessmentParams(),
    known_assets: Optional[list[str]] = None,
    reprocess: Optional[ReprocessCoupling] = None,
    policy: Optional[SnapshotPolicy] = None,
) -> dict[str, Any]:
    """Assess the change of one measurement point from the asset view.

    See the module docstring for the vocabulary. The function is pure and
    deterministic: the same view, parameters and *reprocess* give the same
    payload.

    Args:
        view: Output of ``store.build_asset_view`` (or ``read_view``) for
            *asset_id*; an empty view means an unknown asset.
        asset_id: The asset (for the messages and the remedies).
        measurement_point_id: The point to assess.
        params: Policy; see :class:`AssessmentParams`.
        known_assets: The ids the ledger directory lists (reported on
            ``not_found``); None means unknown.
        reprocess: What a re-processing run in the same call found (the
            measurements it could not re-process and its ``next_call``), or
            None without one. Without it only the view checks re-processing
            applies decide which stale slots a re-processing call can act on
            (the assessment reads no file); with it the stale clause and the
            ``processing_not_homogeneous`` remedy name exactly its
            ``next_call``, or the actions when it gives none.
        policy: The snapshot policy whose lineage is current; None means the
            defaults. Only lineages of its corroboration rule are read. The
            re-processing tool writes the default policy's lineage only, so
            it is offered as a remedy only when that lineage is the current
            one. For a released-rule policy with another setting the
            ``processing_not_homogeneous`` remedy and the stale-evidence
            clauses of the message name reprocess_stale_snapshots with this
            same policy, from Python, instead. A policy of the experimental
            rule is a library path: the payload and message name the rule,
            and the remedy names the same function. A server
            older than this option does not know the rule and can
            select a lineage of it as the most recent one, so keep snapshots
            of this rule out of any ledger such a server reads.

    Returns:
        A dict with ``status`` in :data:`ASSESSMENT_STATUSES` and:

        * ``not_found``: ``suggestion``, ``known_points``, ``known_assets``,
          ``message``.
        * ``insufficient_history``: ``available``, ``required``, ``remedy``,
          ``reference`` (the partial selection), ``comparability``,
          ``message``.
        * ``processing_not_homogeneous``: ``lineages`` ({processing_id:
          covered slots}), ``evaluated_slots``, ``missing_for_current``,
          ``current_processing_id``, ``remedy``, ``reference``,
          ``comparability``, ``message``.
        * ``assessed``: ``reference``, ``lineage``, ``observed``,
          ``derived``, ``assessed``, ``comparability``,
          ``suggested_verification`` (one sentence or None) and ``message``.

        No key is ever named ``error``.

    Raises:
        ValueError: If *params* is out of range or *view* belongs to another
            asset (caller bugs).
    """
    validate_params(params)
    view_asset = view.get("asset_id")
    if view_asset is not None and view_asset != asset_id:
        raise ValueError(
            f"The view belongs to asset {view_asset!r}, not {asset_id!r}; pass "
            f"the view read for the asset being assessed."
        )
    assets = sorted(str(a) for a in (known_assets or []))
    known_points = _known_points(view)
    asset_known = bool(
        view.get("event_count") or view.get("points") or view.get("measurements")
    )
    if not asset_known:
        return _not_found(
            asset_id,
            measurement_point_id,
            known_points=known_points,
            known_assets=assets,
            asset_known=False,
        )

    staged = collect_point_slots(view, measurement_point_id, params=params)
    if not staged["found"]:
        return _not_found(
            asset_id,
            measurement_point_id,
            known_points=known_points,
            known_assets=assets,
            asset_known=True,
        )

    since = _instant(params.acquired_since)
    until = _instant(params.acquired_until)
    reference = staged["reference"]
    comparability = _comparability_block(staged, reference["issues"])
    reference_block = _reference_block(staged, params, since, until)
    base: dict[str, Any] = {
        "asset_id": asset_id,
        "measurement_point_id": measurement_point_id,
    }

    insufficient = reference["insufficient"]
    if insufficient is not None:
        return {
            "status": "insufficient_history",
            **base,
            "available": int(insufficient["available"]),
            "required": int(insufficient["required"]),
            "remedy": insufficient["remedy"],
            "reference": reference_block,
            "comparability": comparability,
            "message": f"Insufficient history: {insufficient['message']}.",
        }

    sequence: list[dict[str, Any]] = []
    for slot in staged["sequence"]:
        instant = slot["instant"]
        if since is not None and (instant is None or instant < since):
            continue
        if until is not None and (instant is None or instant > until):
            continue
        sequence.append(slot)
    if not sequence:
        window = " and ".join(
            f"{name}={value}"
            for name, value in (
                ("acquired_since", params.acquired_since),
                ("acquired_until", params.acquired_until),
            )
            if value is not None
        )
        return {
            "status": "insufficient_history",
            **base,
            "available": 0,
            "required": 1,
            "remedy": (
                "widen the window (acquired_since / acquired_until) or load a "
                "measurement acquired after the reference"
            ),
            "reference": reference_block,
            "comparability": comparability,
            "message": (
                "Insufficient history: no usable acquisition after the reference"
                + (f" inside the requested window ({window})" if window else "")
                + "."
            ),
        }

    reference_slots: list[dict[str, Any]] = reference["slots"]
    evaluated = reference_slots + sequence
    resolved_policy = SnapshotPolicy() if policy is None else policy
    lineage = _select_lineage(evaluated, resolved_policy.corroboration_rule)
    current_processing = processing_id(resolved_policy)
    point = staged["point"]
    rule = resolved_policy.corroboration_rule
    experimental = rule != CORROBORATION_RULE_ANY_LINE
    # The re-processing tool writes the default policy's lineage only. Any
    # other lineage is written from Python with the same policy, which the
    # messages name under the released rule; the experimental rule keeps its
    # own wording.
    tool_writes_current = current_processing == processing_id()
    library = not tool_writes_current and not experimental
    other_rule_lineages: list[str] = lineage["other_rule_lineages"]
    call: Optional[str]
    if not tool_writes_current:
        call = None
    elif reprocess is None:
        call = reprocess_call(asset_id, measurement_point_id, params=params)
    else:
        call = reprocess.next_call
    missing_for_current = sum(
        1
        for slot in evaluated
        if current_processing not in slot["record"]["snapshots_by_lineage"]
    )
    chosen = lineage["processing_id"]
    if chosen is None:
        reference_missing = [
            s["measurement_id"]
            for s in reference_slots
            if current_processing not in s["record"]["snapshots_by_lineage"]
        ]
        rule_scope = f" of the {rule} corroboration rule" if other_rule_lineages else ""
        text = (
            f"No processing lineage{rule_scope} covers every one of the "
            f"{len(evaluated)} "
            f"evaluated acquisition slots (reference plus post-reference): "
            f"{lineage['counts'] or 'no snapshot at all'}."
        )
        if other_rule_lineages:
            text += (
                f" {len(other_rule_lineages)} lineage(s) of another corroboration "
                f"rule are not read."
            )
        if reference["kind"] == "declared_baseline" and reference_missing:
            text += (
                f" {len(reference_missing)} member(s) of the declared baseline "
                f"lack a snapshot of the current lineage."
            )
        attemptable, blocked = _split_blocked(
            (
                slot
                for slot in evaluated
                if current_processing not in slot["record"]["snapshots_by_lineage"]
            ),
            point,
            reprocess,
        )
        members = _baseline_ids(view, measurement_point_id)
        stay_without = (
            f"; {sum(len(ids) for ids in blocked.values())} of the "
            f"{missing_for_current} slots missing one stay without it "
            f"until an action is taken: {_remedy_actions(blocked, members)}"
            if blocked
            else ""
        )
        if experimental:
            remedy = (
                f"the {missing_for_current} missing {current_processing} "
                f"snapshot(s) can be written only by reprocess_stale_snapshots "
                f"with this same experimental policy, from Python; no tool "
                f"writes this lineage"
            )
        elif attemptable and library:
            remedy = (
                f"call reprocess_stale_snapshots from Python with this same "
                f"policy to attempt the missing {current_processing} snapshots "
                f"of the evaluated slots (idempotent, bounded per call), and "
                f"repeat it with its next_cursor while measurements remain; no "
                f"tool writes this lineage"
            ) + stay_without
        elif attemptable and call is not None:
            remedy = (
                f"call {call} to attempt the missing {current_processing} "
                f"snapshots of the evaluated slots (idempotent, bounded per "
                f"call); while its reprocess block gives a next_call, make "
                f"exactly that call"
            ) + stay_without
        else:
            remedy = (
                f"re-processing cannot compute the {missing_for_current} missing "
                f"{current_processing} snapshot(s) of the evaluated slots until an "
                f"action is taken: {_remedy_actions(blocked, members)}"
                f"; or, as a decision for the user, declare a baseline with "
                f"declare_healthy_baseline over measurements that carry the "
                f"current lineage {current_processing}, which also excludes the "
                f"usable non-members inside the baseline's time span"
            )
        return {
            "status": "processing_not_homogeneous",
            **base,
            "lineages": lineage["counts"],
            **(
                {"other_rule_lineages": other_rule_lineages}
                if other_rule_lineages
                else {}
            ),
            "evaluated_slots": len(evaluated),
            "missing_for_current": missing_for_current,
            "current_processing_id": current_processing,
            "remedy": remedy,
            "reference": reference_block,
            "comparability": comparability,
            "message": text,
        }

    snapshots: dict[str, dict[str, Any]] = {}
    stale_context = 0
    for slot in evaluated:
        snapshot, stale = _interpretation_snapshot(slot, point, chosen)
        snapshots[slot["measurement_id"]] = snapshot
        if stale:
            stale_context += 1

    envelope_key, envelope_quantity = _envelope_quantity(evaluated, snapshots)
    values = {
        s["measurement_id"]: _slot_values(
            s, snapshots[s["measurement_id"]], envelope_key
        )
        for s in evaluated
    }
    names: set[str] = set()
    for per_slot in values.values():
        names.update(per_slot)
    ordered_names = _indicator_order(names)
    latest_slot = sequence[-1]

    # A slot whose capture differs from the reference's is an unusable
    # observation for the envelope indicators (whole history, like a missing
    # value) and is not compared by the bearing evidence (per slot).
    capture, capture_left_out = _capture_comparison(
        reference_slots, evaluated, snapshots, params
    )

    def comparable(slots: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return [s for s in slots if s["measurement_id"] not in capture_left_out]

    # Why the reference-relative bearing evidence cannot be classified at all.
    capture_gap: Optional[str] = None
    if len(comparable(reference_slots)) < MIN_REFERENCE_MEASUREMENTS:
        capture_gap = (
            f"fewer than {MIN_REFERENCE_MEASUREMENTS} reference acquisitions have "
            f"a capture comparable with the reference (see capture_comparison)"
        )
    elif latest_slot["measurement_id"] in capture_left_out:
        capture_gap = (
            "the capture of the latest acquisition differs from the reference "
            "or is not recorded (see capture_comparison)"
        )

    def missing_of(name: str) -> list[str]:
        """The evaluated slots without a value of *name*."""
        return [
            s["measurement_id"]
            for s in evaluated
            if values[s["measurement_id"]].get(name) is None
        ]

    def recorded_reason(missing: Sequence[str], block: Optional[str]) -> Optional[str]:
        """The reason the snapshot of the first slot in *missing* records for
        its missing *block*, if any; for a 1x recorded as an amplitude although
        it was not read, the reason a snapshot records for it now."""
        if block is None or not missing:
            return None
        snapshot = snapshots[missing[0]]
        entry = (snapshot.get("missing") or {}).get(block)
        reason: Optional[str] = entry.get("reason") if isinstance(entry, dict) else None
        if reason is None and block == "one_x":
            reason = unread_one_x_reason(snapshot.get("one_x"))
        return reason

    def missing_count(name: str, missing: Sequence[str]) -> str:
        return (
            f"{name} is missing in {len(missing)} of the {len(evaluated)} "
            f"evaluated acquisitions"
        )

    # An indicator is available only when every evaluated slot has a usable
    # value; for an envelope indicator a slot left out for its capture is not
    # a usable value.
    available: list[str] = []
    unavailable: dict[str, Any] = {}
    for name in ordered_names:
        envelope = name.startswith(ENVELOPE_INDICATOR_PREFIX)
        excluded_in = (
            [
                s["measurement_id"]
                for s in evaluated
                if s["measurement_id"] in capture_left_out
            ]
            if envelope
            else []
        )
        missing_in = missing_of(name)
        if excluded_in or missing_in:
            block = (
                "one_x"
                if name == "one_x"
                else (
                    "iso" if name == "iso_velocity" else "bearing" if envelope else None
                )
            )
            reason = recorded_reason(missing_in, block)
            if excluded_in:
                parts = [
                    f"the capture of {len(excluded_in)} of the {len(evaluated)} "
                    f"evaluated acquisitions differs from the reference or is not "
                    f"recorded (see capture_comparison)"
                ]
                if missing_in:
                    parts.append(reason or missing_count(name, missing_in))
                reason = "; ".join(parts)
            unavailable[name] = {
                "missing_in": len(set(excluded_in) | set(missing_in)),
                "of": len(evaluated),
                "reason": reason,
            }
        else:
            available.append(name)

    conversion_target: Optional[str] = None
    if point is not None and point.get("expected_signal_unit") is not None:
        conversion_target = str(point["expected_signal_unit"])
    else:
        for slot in reference_slots:
            conversion = slot["assessment"].get("conversion")
            unit = (
                conversion["to"]
                if isinstance(conversion, dict)
                else slot["declaration"].get("signal_unit")
            )
            if unit is not None:
                conversion_target = str(unit)
                break

    def unit_of(name: str) -> Optional[str]:
        if name == "iso_velocity":
            return "mm/s"
        if name in SUPPORT_INDICATORS:
            return None
        return conversion_target

    reference_statistics: dict[str, Any] = {}
    per_indicator: dict[str, Any] = {}
    deltas: dict[str, Any] = {}
    exceedance_runs: dict[str, Any] = {}
    drift: dict[str, Any] = {}
    latest: dict[str, Any] = {}
    for name in available:
        ref_values = [float(values[s["measurement_id"]][name]) for s in reference_slots]
        seq_values = [float(values[s["measurement_id"]][name]) for s in sequence]
        stats = _band(ref_values, params)
        stats["unit"] = unit_of(name)
        reference_statistics[name] = stats
        latest_value = seq_values[-1]
        latest[name] = latest_value
        mean = float(stats["mean"])
        delta_pct = None if mean == 0.0 else (latest_value - mean) / abs(mean) * 100.0
        if name in SUPPORT_INDICATORS:
            deltas[name] = {
                "latest": latest_value,
                "mean": mean,
                "delta_pct": delta_pct,
                "exceeds": None,
                "side": None,
            }
            continue
        verdict = _classify_series(seq_values, stats, params, ref_values[-1])
        if name.startswith(ENVELOPE_INDICATOR_PREFIX):
            verdict["criterion"] += _ENVELOPE_CONTEXT
        per_indicator[name] = verdict
        deltas[name] = {
            "latest": latest_value,
            "mean": mean,
            "delta_pct": delta_pct,
            "exceeds": verdict["sides"][-1] is not None,
            "side": verdict["sides"][-1],
        }
        exceedance_runs[name] = verdict["exceedance_runs"]
        drift[name] = verdict["drift"]

    iso_change: Optional[dict[str, Any]] = None
    if "iso_velocity" in available:
        iso_block = snapshots[latest_slot["measurement_id"]].get("iso") or {}
        group = iso_block.get("machine_group")
        support = iso_block.get("support_type")
        if group is not None and support is not None:
            try:
                boundaries = get_zone_boundaries(group, support)
            except ValueError:
                boundaries = None
            if boundaries is not None:
                boundary_bc = float(boundaries[1])
                threshold = params.iso_change_fraction * boundary_bc
                delta = latest["iso_velocity"] - float(
                    reference_statistics["iso_velocity"]["mean"]
                )
                iso_change = {
                    "machine_group": group,
                    "support_type": support,
                    "boundary_bc_mm_s": boundary_bc,
                    "threshold_mm_s": threshold,
                    "delta_mm_s": delta,
                    "exceeded": abs(delta) > threshold,
                    "fraction": params.iso_change_fraction,
                }

    # Bearing evidence over the last K slots of the sequence.
    last_k_slots = sequence[-params.last_k :]
    labels: list[str] = []
    for slot in evaluated:
        bearing = snapshots[slot["measurement_id"]].get("bearing")
        blocks = bearing.get("labels") if isinstance(bearing, dict) else None
        if isinstance(blocks, dict):
            for label in blocks:
                if label not in labels:
                    labels.append(label)
    labels = _ordered_labels(labels)
    # Bearing evidence: classified against the reference band on the current
    # lineage only; an earlier lineage's evidence is reported as recorded
    # (KTD21) and never drives the overall classification.
    recorded_version = (
        snapshots[latest_slot["measurement_id"]].get("processing") or {}
    ).get("algorithm_version")
    lineage_version = recorded_version if isinstance(recorded_version, int) else None

    def evidence_band(name: str) -> Optional[dict[str, Any]]:
        """The reference band of *name* for the bearing evidence: the
        indicator's own band, or, when the indicator is unavailable because
        some evaluated slot lacks its value or has a differing capture, the
        band of the comparable reference slots that record it, provided at
        least MIN_REFERENCE_MEASUREMENTS do and the latest slot is comparable
        and records it; None otherwise (unavailable)."""
        if name in reference_statistics:
            own: dict[str, Any] = reference_statistics[name]
            return own
        if (
            capture_gap is not None
            or values[latest_slot["measurement_id"]].get(name) is None
        ):
            return None
        recorded = [
            float(values[s["measurement_id"]][name])
            for s in comparable(reference_slots)
            if values[s["measurement_id"]].get(name) is not None
        ]
        if len(recorded) < MIN_REFERENCE_MEASUREMENTS:
            return None
        return _band(recorded, params)

    def evidence_unavailable_reason(name: str) -> str:
        """Why the evidence band of *name* cannot be built: the capture gap,
        else the snapshot's reason for a missing envelope value, else the
        count of evaluated slots without one."""
        if capture_gap is not None:
            return capture_gap
        missing = missing_of(name)
        return recorded_reason(missing, "bearing") or missing_count(name, missing)

    evidence_presence: dict[str, Any] = {}
    evidence_assessed: dict[str, Any] = {}
    evidence_onsets: dict[str, Optional[dict[str, Any]]] = {}
    for label in labels:
        name = f"{ENVELOPE_INDICATOR_PREFIX}{label}"
        presence, evidence, onset = _label_evidence(
            label,
            current=chosen == current_processing,
            version=lineage_version,
            reason=evidence_unavailable_reason,
            window=last_k_slots,
            reference_slots=reference_slots,
            snapshots=snapshots,
            values=values,
            stats=evidence_band(name),
            left_out=capture_left_out,
            params=params,
        )
        evidence_presence[label] = presence
        evidence_assessed[label] = evidence
        evidence_onsets[label] = onset

    # Overall: the most severe across the counted amplitude indicators and the
    # classified evidence. An envelope_<label> indicator is classified and
    # reported as context, never counted: an envelope amplitude at a fault
    # frequency is not bearing evidence on its own, and it reaches the verdict
    # only through its label's evidence (supported and above the band).
    counted: dict[str, Any] = {}
    envelope_verdicts: dict[str, Any] = {}
    for name, verdict in per_indicator.items():
        if name.startswith(ENVELOPE_INDICATOR_PREFIX):
            envelope_verdicts[name] = verdict
        else:
            counted[name] = verdict
    candidates: list[tuple[str, str, str]] = [
        (name, verdict["classification"], verdict["criterion"])
        for name, verdict in counted.items()
    ] + [
        (f"{EVIDENCE_INDICATOR_PREFIX}{label}", v["classification"], v["criterion"])
        for label, v in evidence_assessed.items()
        if v["classification"] is not None
    ]
    overall = "no_change"
    for _, classification, _ in candidates:
        if _SEVERITY[classification] > _SEVERITY[overall]:
            overall = classification
    driving = [
        name for name, cls, _ in candidates if cls == overall and overall != "no_change"
    ]
    uncounted_envelopes = [
        (name, verdict["classification"])
        for name, verdict in envelope_verdicts.items()
        if verdict["classification"] in _UNCOUNTED_ENVELOPE_CLASSES
        and _SEVERITY[verdict["classification"]] > _SEVERITY[overall]
    ]
    # The support indicators are context, never amplitude indicators.
    amplitude_unavailable = [n for n in unavailable if n not in SUPPORT_INDICATORS]
    if driving:
        criterion = (
            "; ".join(
                f"{name}: {text}" for name, cls, text in candidates if cls == overall
            )
            + _evidence_summary(evidence_assessed, lineage_version, driving=True)
            + _uncounted_envelope_summary(uncounted_envelopes)
            + _unavailable_summary(amplitude_unavailable)
        )
    else:
        summary = _evidence_summary(evidence_assessed, lineage_version, driving=False)
        if per_indicator:
            excepted = (
                f" except {', '.join(name for name, _ in uncounted_envelopes)}"
                if uncounted_envelopes
                else ""
            )
            opening = (
                f"latest acquisition inside the band ({_band_text(params)}) of every "
                f"{'available ' if amplitude_unavailable else ''}amplitude "
                f"indicator{excepted}"
            )
        else:
            # No amplitude indicator was compared: never worded as inside a band.
            opening = "no amplitude indicator available to compare with the reference"
            if summary.startswith(" and "):
                summary = "; " + summary[len(" and ") :]
        criterion = (
            opening
            + summary
            + _uncounted_envelope_summary(uncounted_envelopes)
            + _unavailable_summary(amplitude_unavailable)
        )

    direction: Optional[str] = None
    sudden = False
    onset_slot: Optional[dict[str, Any]] = None
    evidence_driven = False
    if driving:
        first = driving[0]
        if first.startswith(EVIDENCE_INDICATOR_PREFIX):
            evidence_driven = True
            onset_slot = evidence_onsets.get(first[len(EVIDENCE_INDICATOR_PREFIX) :])
            amplitude_driving = [
                n for n in driving if not n.startswith(EVIDENCE_INDICATOR_PREFIX)
            ]
            if amplitude_driving:
                direction = per_indicator[amplitude_driving[0]]["direction"]
        else:
            verdict = per_indicator[first]
            direction = verdict["direction"]
            if verdict["onset_index"] is not None:
                onset_slot = sequence[int(verdict["onset_index"])]
        sudden = any(
            per_indicator[n]["sudden"]
            for n in driving
            if not n.startswith(EVIDENCE_INDICATOR_PREFIX)
        )
    coincides = (
        [c for c in _codes_of(onset_slot) if c not in INFORMATIONAL_CODES]
        if onset_slot is not None
        else []
    )

    reference_text = reference_block["message"]
    words = {
        "no_change": "no change",
        "isolated_episode": "isolated episode",
        "unconfirmed_single_acquisition": "unconfirmed single acquisition",
        "persistent_change": "persistent change",
    }
    headline = words[overall]
    if direction is not None:
        headline += f" ({direction})"
    message = (
        f"{headline} at {measurement_point_id} of {asset_id} over "
        f"{len(sequence)} post-reference acquisition(s): {criterion}. Reference: "
        f"{reference_text}. Lineage {chosen}."
    )
    if stale_context or chosen != current_processing:
        actionable, stale_blocked = _split_blocked(
            (
                slot
                for slot in evaluated
                if _lacks_current_snapshot(slot, point, current_processing)
            ),
            point,
            reprocess,
        )
        listed = reprocess is not None and all(
            m in reprocess.blocked for ids in stale_blocked.values() for m in ids
        )
        members = _baseline_ids(view, measurement_point_id)
        if stale_context:
            opening = _stale_evidence(
                stale=stale_context,
                covered=len(evaluated),
                chosen=chosen,
                current=current_processing,
                missing=missing_for_current,
                actionable=actionable,
                call=call,
                blocked=stale_blocked,
                listed=listed,
                members=members,
                library=library,
            )
        else:
            # The sentence names the lineage assessed. Its amplitude indicators
            # are classified as recorded; its bearing evidence is legacy,
            # outside the overall classification, and the criterion says so
            # (_evidence_summary, KTD21).
            opening = _earlier_lineage(
                covered=len(evaluated),
                chosen=chosen,
                current=current_processing,
                missing=missing_for_current,
                actionable=actionable,
                call=call,
                blocked=stale_blocked,
                listed=listed,
                members=members,
                library=library,
            )
            opening = opening[0].upper() + opening[1:]
        message = opening + ". " + message
    message += " " + CHANGE_VALIDATION_NOTE
    if experimental:
        message += " " + _EXPERIMENTAL_ASSESSMENT_NOTE.format(rule=rule)

    return {
        "status": "assessed",
        **base,
        "reference": reference_block,
        "lineage": {
            "processing_id": chosen,
            "algorithm_version": recorded_version,
            "covered": len(evaluated),
            "candidates": lineage["counts"],
            "current_processing_id": current_processing,
            "is_current": chosen == current_processing,
            "missing_for_current": missing_for_current,
            "stale_context": stale_context,
            **({"corroboration_rule": rule} if experimental else {}),
        },
        "observed": {
            "reference_statistics": reference_statistics,
            "latest": latest,
            "latest_measurement_id": latest_slot["measurement_id"],
            "latest_acquired_at": latest_slot["acquired_at"],
            "evidence_presence": evidence_presence,
            "capture_comparison": capture,
            "envelope_quantity": envelope_quantity,
            "indicators_unavailable": unavailable,
            "acquisitions_assessed": len(sequence),
            "slots_assessed": len(evaluated),
            "measurement_ids_assessed": [_slot_ref(s) for s in last_k_slots],
        },
        "derived": {
            "deltas": deltas,
            "exceedance_runs": exceedance_runs,
            "drift": drift,
            "iso_change": iso_change,
            "per_indicator": {
                name: {
                    "classification": v["classification"],
                    "direction": v["direction"],
                    "sudden": v["sudden"],
                    "criterion": v["criterion"],
                    "rules": v["rules"],
                }
                for name, v in per_indicator.items()
            },
        },
        "assessed": {
            "classification": overall,
            "direction": direction,
            "sudden": sudden,
            "criterion": criterion,
            "indicators_driving": driving,
            "onset_measurement_id": (
                None if onset_slot is None else onset_slot["measurement_id"]
            ),
            "onset_acquired_at": (
                None if onset_slot is None else onset_slot["acquired_at"]
            ),
            "onset_coincides_with": coincides,
            "evidence": evidence_assessed,
        },
        "comparability": comparability,
        "suggested_verification": _verification(
            overall,
            coincides,
            evidence_driven,
            stale=bool(stale_context),
            latest_capture_differs=bool(labels)
            and latest_slot["measurement_id"] in capture_left_out,
            reference_capture_recorded=capture["reference_sampling_rate_hz"] is not None
            and capture["reference_duration_s"] is not None,
            envelope_history_excluded=any(
                name.startswith(ENVELOPE_INDICATOR_PREFIX) for name in unavailable
            )
            and any(s["measurement_id"] in capture_left_out for s in sequence),
        ),
        "message": message,
    }
