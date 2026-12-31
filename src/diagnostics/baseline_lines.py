"""Envelope lines of a bearing check, read in one baseline recording too.

ISO 13374 Block 2 (data manipulation): the comparison reports numbers. It
detects no state, assesses no condition and changes nothing in the bearing
check it accompanies.

For each frequency a bearing check tests, :func:`compare_with_baseline` gives
the amplitude of the envelope line in the current record and in one baseline
record of the same machine, both in the unit of the signal, and their ratio
in dB. Five things keep the two amplitudes comparable.

The same machine. The comparison is meant for two records of one machine at
one measurement point. In the asset history both records already belong to
one point, so its comparability rules hold no rule on that; here the two
records are any two stored signals, so the comparison reads what each states:
``asset_id`` and ``measurement_point_id``, as the exact strings stored (no
case folding, no trimming; a value that is not a non-empty string states
nothing). When both records state an identifier and the two values differ,
the result is ``not_comparable``, with a reason of this module's own
(``asset_id_differs``, ``measurement_point_id_differs``: one reason for each
identifier, given on the current record as every difference between the two
records is, and placed before the reasons of the rules) and with no line, no
amplitude and no ratio. When one record or both do not state an identifier,
nothing can be checked: the comparison goes on, and the result lists the
identifier as ``not_compared``. That both records come from one machine is
then the caller's statement.

Comparability. Whether the two records may be compared is decided by the
rules of :mod:`..asset_ledger.comparability` (unit, direction, sensor, speed,
operating condition, acquisition setup, physical amplitudes; ISO 20816-3:2022,
6.3 and ISO 17359:2018, 8.2 and 8.4 as that module cites them), called here
and not repeated:

1. ``assess_measurement_comparability(current, None, context)`` grades the
   current record against ``build_reference_context([baseline])``, the
   baseline taken as its one reference measurement;
2. ``assess_measurement_comparability(baseline)`` grades the baseline alone,
   which reports what the baseline itself does not declare (the first call
   reads the baseline only as an anchor, and an anchor that is not declared
   is no contradiction there).

The records are compared only when both grades are ``comparable``. A grade of
``qualified`` or ``non_comparable`` gives ``not_comparable``, with every
qualification of the rules as a reason, in the rules' own words, and with no
line, no amplitude and no ratio. Two notes on how the rules are read:

- ``unit_converted`` is informational in the rules and stays so here: two
  units of one family are compared after the current amplitudes are
  multiplied by the rules' conversion factor.
- A baseline without a speed is reported once, by the first call
  (``no_rpm_anchor``). The second call's ``rpm_not_declared`` names the same
  missing value and is left out.

The declarations handed to the rules carry no timestamp, so the rules on the
order of a history (time zone, clock, acquisition slot) do not run. A sensor,
an operating state or a load that one record does not declare is not graded
by the rules; the result lists those as ``not_compared``.

Equal durations. A line whose frequency wanders over the record (the slip
between the impacts of a rolling element, a drifting speed) is spread over
more bins as the record grows, so its peak reads lower on a longer record: on
the slip model of the test scenarios an unchanged machine read 2 to 4 dB lower
over 60 s than over 10 s. The comparability rules hold no rule on the record
length, so both records are read over the same duration, the shorter record's:
each over its first ``compared_duration_s`` seconds (the compared part). The
longer record is shortened to that duration, always from its start, so the
part read depends on the two lengths alone and is the same on every call;
``compared_duration_statement`` says which record was shortened. When
the two lengths are equal the compared part is the whole record. When that
duration is too short for the check to test any frequency (every state
``not_testable`` because the search window or its reference holds too few
bins, the check's own rule), nothing is compared and the reason names the
duration.

A line. A record has a line at a tested frequency when the bearing check's own
``state`` for that frequency on the compared part of that record is
``supported``. ``unconfirmed`` and ``shared`` (a significant line the check
does not attribute), ``absent`` and ``not_testable`` are not a line for the
comparison. :func:`significant_lines` reads the amplitude of the line in
``supported``, ``unconfirmed`` and ``shared`` for the rows of the bearing
check. The compared part of each record is checked by the same function, with
the same tolerance and corroboration rule, as the bearing check itself, at
that record's own speed: the comparison cannot hold a line the check does not,
or miss one it has. Each row carries both states. When the current record is
the longer one, they are the states of its compared part, which can differ
from the states the bearing check gives the whole record.

An amplitude. The line is the strongest bin of the check's own search window
on the check's own envelope spectrum (same band, same method), read with
:func:`..signal_processing.spectral.estimate_lines`: the amplitude of the
envelope oscillation in the unit of the signal, interpolated between bins.
For a stationary line it does not depend on the record length, which the
magnitudes of the envelope spectrum do (ten times the samples, ten times the
magnitude). The ratio is given only when the estimator interpolated both
lines; a line it could not interpolate keeps its bin amplitude, a lower
bound, and has no ratio.

No threshold is applied anywhere in this module.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping, Optional

import numpy as np

from ..asset_ledger.comparability import (
    INFORMATIONAL_CODES,
    assess_measurement_comparability,
    build_reference_context,
    grade_of,
)
from ..signal_processing.spectral import (
    HANN_WINDOW,
    LINE_INTERPOLATED,
    SpectralLine,
    envelope_amplitude_scale,
    envelope_analysis_arrays,
    envelope_line_with_ratio_to_mean,
    estimate_lines,
    resolve_envelope_band,
)
from ..signal_validation import validate_signal_and_fs
from .bearing_analyzer import (
    FAULT_TYPE_CANONICAL,
    check_all_bearing_faults,
    check_bearing_faults_from_geometry,
    check_frequency_set,
)
from .bearing_evidence import CORROBORATION_RULE_ANY_LINE, Hypothesis

__all__ = [
    "BLOCK_STATUSES",
    "LINE_STATUSES",
    "LINE_STATE",
    "SIGNIFICANT_LINE_STATES",
    "LIMITATION",
    "CODE_ASSET_DIFFERS",
    "CODE_POINT_DIFFERS",
    "CODE_TOO_SHORT",
    "FIELD_DESCRIPTIONS",
    "LINE_FIELD_DESCRIPTIONS",
    "REASON_FIELD_DESCRIPTIONS",
    "Recording",
    "ComparabilityReason",
    "BaselineLine",
    "BaselineComparison",
    "compare_with_baseline",
    "significant_lines",
]

#: The two statuses of a comparison.
STATUS_COMPARED = "compared"
STATUS_NOT_COMPARABLE = "not_comparable"
BLOCK_STATUSES: tuple[str, ...] = (STATUS_COMPARED, STATUS_NOT_COMPARABLE)

#: The four statuses of one tested frequency.
LINE_IN_BOTH = "line_in_both"
LINE_ONLY_NOW = "line_only_now"
LINE_ONLY_IN_BASELINE = "line_only_in_baseline"
NO_LINE_IN_EITHER = "no_line_in_either"
LINE_STATUSES: tuple[str, ...] = (
    LINE_IN_BOTH,
    LINE_ONLY_NOW,
    LINE_ONLY_IN_BASELINE,
    NO_LINE_IN_EITHER,
)

#: The state of the bearing check that counts as a line.
LINE_STATE = "supported"

#: The states of the bearing check in which it read a significant line at the
#: tested frequency, whether or not the line supports the hypothesis: the
#: states :func:`significant_lines` reads an amplitude in.
SIGNIFICANT_LINE_STATES: tuple[str, ...] = (LINE_STATE, "unconfirmed", "shared")

#: The fixed sentence every result carries.
LIMITATION = (
    "One baseline recording does not show how much this machine varies when "
    "nothing has changed."
)

#: Which record a reason was found on.
RECORD_CURRENT = "current"
RECORD_BASELINE = "baseline"

#: Declarations the rules grade only when both records state them.
_GRADED_WHEN_BOTH_DECLARED: tuple[str, ...] = ("sensor_id", "operating_state", "load")

#: The states of the check as a sentence names them, where the name of the
#: state is not itself the word.
_STATE_IN_WORDS: dict[str, str] = {"not_testable": "not tested"}

#: The identifiers of a record that the comparison itself compares, in the
#: order they are reported: the machine, then the measurement point on it. The
#: rules of the asset history hold no rule on them (there both records already
#: belong to one point), and their declarations are not handed to the rules.
_IDENTIFIERS: tuple[str, ...] = ("asset_id", "measurement_point_id")

#: Codes of the reasons that are not qualifications of the rules. Two records
#: that both state an identifier, with different values:
CODE_ASSET_DIFFERS = "asset_id_differs"
CODE_POINT_DIFFERS = "measurement_point_id_differs"
#: identifier -> (code of its reason, what two different values name).
_IDENTITY_REASONS: dict[str, tuple[str, str]] = {
    "asset_id": (CODE_ASSET_DIFFERS, "machines"),
    "measurement_point_id": (CODE_POINT_DIFFERS, "measurement points"),
}
#: And a compared duration too short for the check to test any frequency.
CODE_TOO_SHORT = "compared_duration_too_short"

#: Why the check cannot test a line on a record that is too short: its search
#: window, or the reference its noise floor is read from, holds too few bins.
_TOO_SHORT_STATE_REASONS: tuple[str, ...] = (
    "search_window_too_narrow",
    "noise_floor_not_estimable",
)

#: Code of the baseline's own grading that the first grading already reports
#: (as ``no_rpm_anchor``): the baseline declares no speed.
_REPORTED_BY_FIRST_GRADING = "rpm_not_declared"

#: Meaning of every field of the result, in the wording shown to a reader.
FIELD_DESCRIPTIONS: dict[str, str] = {
    "status": (
        "`compared` when the two records do not state different asset_id or "
        "measurement_point_id values, the comparability rules of the asset "
        "history grade the current record against the baseline, and the baseline "
        "itself, as comparable, and the compared duration lets the check test at "
        "least one frequency; otherwise `not_comparable`, with the reasons and "
        "with no line, no amplitude and no ratio."
    ),
    "rpm_now": "The shaft speed of the current record: the rpm this check was given.",
    "rpm_in_baseline": (
        "The shaft speed stored with the baseline record; null when it stores "
        "none. The speed of the current record is never used in its place."
    ),
    "length_now_s": "Length of the current record, in seconds.",
    "length_in_baseline_s": "Length of the baseline record, in seconds.",
    "compared_duration_s": (
        "The duration both records were read over, in seconds: the length of the "
        "shorter one. Each record is read over its first compared_duration_s "
        "seconds (its compared part), because a line whose frequency wanders "
        "over the record reads lower on a longer record. Null when a different "
        "asset_id or measurement_point_id, or the comparability rules, stopped "
        "the comparison."
    ),
    "compared_duration_statement": (
        "One sentence saying that both records were read over their first "
        "compared_duration_s seconds and which record was shortened to that "
        "duration, given only when their lengths differ; null otherwise."
    ),
    "unit_now": "Declared unit of the current record; null when not declared.",
    "unit_in_baseline": "Declared unit of the baseline record; null when not declared.",
    "amplitude_conversion_factor": (
        "Factor from the unit of the current record to the unit of the baseline, "
        "applied to the current amplitude inside each ratio; null when both "
        "records declare the same unit or the records are not comparable."
    ),
    "reasons": (
        "Why the records are not comparable: an asset_id or a "
        "measurement_point_id that the two records state with different values, "
        "every qualification the comparability rules give, in their words, or "
        "that the compared duration is too short for the check. Empty when "
        "compared."
    ),
    "not_compared": (
        "Declarations that were not compared because one record or both do not "
        "state them (asset_id, measurement_point_id, sensor_id, operating_state, "
        "load). That is not counted as a difference, and nothing here checked "
        "it. With asset_id or measurement_point_id in the list, that both "
        "records come from the same machine, or from the same measurement point, "
        "is the caller's statement only."
    ),
    "lines": (
        "One row per frequency the check tests, in the order of the check. "
        "Empty when the records are not comparable."
    ),
    "limitation": "What one baseline recording cannot show. The same sentence always.",
}

#: Meaning of every field of one row of ``lines``.
LINE_FIELD_DESCRIPTIONS: dict[str, str] = {
    "label": "Label of the tested frequency, as the check names it.",
    "status": (
        "`line_in_both`, `line_only_now`, `line_only_in_baseline` or "
        "`no_line_in_either`. A record has a line when the check's own state "
        "for this label on the compared part of that record is `supported`; in "
        "every other state "
        "(`unconfirmed`, `shared`, `absent`, or a line the record cannot test) "
        "it has none here. The status states where a line was read and nothing "
        "about the machine."
    ),
    "line_frequency_now_hz": (
        "Frequency of the line tested in the current record (Hz), computed for "
        "its own speed: the expected frequency, or twice the ball spin "
        "frequency for the rolling element."
    ),
    "line_frequency_in_baseline_hz": (
        "Frequency of the line tested in the baseline record (Hz), computed for "
        "the baseline's own speed. On the explicit-frequencies route it is the "
        "frequency given, scaled by the ratio of the two speeds."
    ),
    "compared_state_now": (
        "The check's state for this label on the compared part of the current "
        "record. When the current record is longer than the baseline, that part "
        "is its first compared_duration_s seconds, and this state can differ "
        "from the state in the check's own row, which describes the whole record."
    ),
    "compared_state_in_baseline": (
        "The state the same check gives this label on the compared part of the "
        "baseline record, at the baseline's own speed."
    ),
    "amplitude_now": (
        "Amplitude of the envelope line in the compared part of the current "
        "record, in the unit of that record; null without a line. It does not "
        "grow with the record length, unlike line_amplitude."
    ),
    "amplitude_in_baseline": (
        "Amplitude of the envelope line in the compared part of the baseline "
        "record, in the unit of that record; null without a line."
    ),
    "reading_now": (
        "`interpolated` when the amplitude was interpolated between frequency "
        "bins; `lower_bound` when it could not be and the value is the largest "
        "bin, which for a single line can be up to 15 % below the line; null "
        "without a line."
    ),
    "reading_in_baseline": "The same for the baseline record.",
    "ratio_db": (
        "20 log10 of the current amplitude over the baseline amplitude, both in "
        "the unit of the baseline; null unless both records have a line and both "
        "amplitudes were interpolated. No threshold applies to it. Repeated "
        "recordings of a machine in which nothing has changed also give ratios "
        "that differ from 0 dB."
    ),
    "statement": "One sentence that restates the numbers of this row.",
}

#: Meaning of every field of one reason.
REASON_FIELD_DESCRIPTIONS: dict[str, str] = {
    "record": (
        "`current`: found on the current record, graded against the baseline or "
        "read over the compared duration; every difference between the two "
        "records is given here, an asset_id or a measurement_point_id that "
        "differs included. `baseline`: something the baseline itself does not "
        "declare, or found on it over the compared duration."
    ),
    "code": (
        "The code the comparability rules give this reason, or one of "
        "`asset_id_differs`, `measurement_point_id_differs` and "
        "`compared_duration_too_short`."
    ),
    "detail": (
        "The rules' own text for it, with the values compared; for "
        "`asset_id_differs` and `measurement_point_id_differs`, a sentence that "
        "names the two values stated; for `compared_duration_too_short`, a "
        "sentence that names the duration."
    ),
}


@dataclass(frozen=True)
class Recording:
    """One record of the comparison and what it declares.

    Attributes:
        samples: 1D vibration signal.
        sampling_rate: Sampling frequency (Hz).
        rpm: Declared shaft speed in RPM; None when the record declares none
            (allowed for the baseline only, which is then not comparable).
        signal_unit: Declared unit ("g", "m/s2", "mm/s", "m/s"), or None.
        direction: Declared measurement direction, or None.
        sensor_id: Declared sensor, or None.
        load: Declared load, or None.
        operating_state: Declared operating state, or None.
        raw_format: Effective raw decode parameters of a raw-binary record
            (``sample_format``, ``scale_factor``, ...), or None.
        location: Where the record was loaded from, or None; the rules read
            its extension only.
        asset_id: The machine the record states, or None. Compared with the
            other record's as the exact string stored; a value that is not a
            non-empty string states nothing.
        measurement_point_id: The measurement point the record states, or
            None; read as ``asset_id`` is.
    """

    samples: Any
    sampling_rate: float
    rpm: Optional[float]
    signal_unit: Optional[str] = None
    direction: Optional[str] = None
    sensor_id: Optional[str] = None
    load: Optional[float] = None
    operating_state: Optional[str] = None
    raw_format: Optional[Mapping[str, Any]] = None
    location: Optional[str] = None
    asset_id: Optional[str] = None
    measurement_point_id: Optional[str] = None


@dataclass(frozen=True)
class ComparabilityReason:
    """One reason two records are not comparable: a qualification of the
    comparability rules, or one of this module's own; see
    :data:`REASON_FIELD_DESCRIPTIONS`."""

    record: str
    code: str
    detail: str


@dataclass(frozen=True)
class BaselineLine:
    """One tested frequency in both records; see :data:`LINE_FIELD_DESCRIPTIONS`."""

    label: str
    status: str
    line_frequency_now_hz: float
    line_frequency_in_baseline_hz: float
    compared_state_now: str
    compared_state_in_baseline: str
    amplitude_now: Optional[float]
    amplitude_in_baseline: Optional[float]
    reading_now: Optional[str]
    reading_in_baseline: Optional[str]
    ratio_db: Optional[float]
    statement: str


@dataclass(frozen=True)
class BaselineComparison:
    """Result of :func:`compare_with_baseline`; see :data:`FIELD_DESCRIPTIONS`."""

    status: str
    rpm_now: float
    rpm_in_baseline: Optional[float]
    length_now_s: float
    length_in_baseline_s: float
    compared_duration_s: Optional[float]
    compared_duration_statement: Optional[str]
    unit_now: Optional[str]
    unit_in_baseline: Optional[str]
    amplitude_conversion_factor: Optional[float]
    reasons: tuple[ComparabilityReason, ...]
    not_compared: tuple[str, ...]
    lines: tuple[BaselineLine, ...]
    limitation: str

    def to_dict(self) -> dict[str, Any]:
        """The result as plain dicts and lists, field for field."""
        plain = asdict(self)
        for key in ("reasons", "not_compared", "lines"):
            plain[key] = list(plain[key])
        return plain


@dataclass(frozen=True)
class _Reading:
    """One tested frequency in one record."""

    label: str
    line_hz: float
    state: str
    line: Optional[SpectralLine]


# ---------------------------------------------------------------------------
# Comparability: the rules of the asset history, called and not repeated
# ---------------------------------------------------------------------------


def _declaration(record: Recording) -> dict[str, Any]:
    """What *record* declares, as the bare declaration the rules read."""
    raw_format = record.raw_format
    return {
        "signal_unit": record.signal_unit,
        "direction": record.direction,
        "sensor_id": record.sensor_id,
        "rpm": record.rpm,
        "operating_state": record.operating_state,
        "load": record.load,
        "sampling_rate": float(record.sampling_rate),
        "raw_format": dict(raw_format) if isinstance(raw_format, Mapping) else None,
        "location": record.location,
    }


def _comparability(
    current: Recording, baseline: Recording
) -> tuple[bool, list[ComparabilityReason], Optional[float]]:
    """Whether the rules grade the two records comparable, and why not.

    Returns:
        Whether both gradings are ``comparable``; the qualifications that
        keep a grading from it, as reasons (the rules' informational codes
        are no reasons); and the factor from the current unit to the
        baseline unit (None for one unit).
    """
    now, then = _declaration(current), _declaration(baseline)
    against_baseline = assess_measurement_comparability(
        now, None, build_reference_context([then])
    )
    baseline_alone = assess_measurement_comparability(then)

    comparable = True
    reasons: list[ComparabilityReason] = []
    for record, assessment, left_out in (
        (RECORD_CURRENT, against_baseline, None),
        (RECORD_BASELINE, baseline_alone, _REPORTED_BY_FIRST_GRADING),
    ):
        graded = [
            entry for entry in assessment["qualifications"] if entry["code"] != left_out
        ]
        # The rules' own grade: only ``comparable`` compares. ``qualified`` (a
        # difference no model corrects, or a value not declared) and
        # ``non_comparable`` (a contradiction) both stop the comparison.
        comparable = comparable and grade_of(graded) == "comparable"
        reasons += [
            ComparabilityReason(record, entry["code"], entry["detail"])
            for entry in graded
            if entry["code"] not in INFORMATIONAL_CODES
        ]
    conversion = against_baseline["conversion"]
    factor = None if conversion is None else float(conversion["factor"])
    return comparable, reasons, factor


def _length_s(record: Recording) -> float:
    """Length of *record* in seconds: its samples over its sampling rate."""
    return float(np.size(record.samples)) / float(record.sampling_rate)


def _leading_part(record: Recording, seconds: float) -> Recording:
    """*record* limited to its first *seconds*: its compared part.

    The record itself when it is not longer than that, so a record that is
    compared whole stays the same object.
    """
    samples = np.asarray(record.samples)
    wanted = int(round(seconds * float(record.sampling_rate)))
    if samples.ndim != 1 or wanted >= samples.size:
        return record
    return replace(record, samples=samples[:wanted])


def _duration_statement(
    compared_s: float, length_now: float, length_then: float
) -> Optional[str]:
    """The sentence of two records of different length, or None for one length.

    It names the duration both were read over, the first seconds of each, and
    which record was shortened to it. The part read is fixed by the two
    lengths alone, so it is the same on every call.
    """
    if length_now == length_then:
        return None
    if length_now > length_then:
        shortened, whole = (
            f"the current record ({length_now:.6g} s)",
            f"the baseline ({length_then:.6g} s)",
        )
    else:
        shortened, whole = (
            f"the baseline ({length_then:.6g} s)",
            f"the current record ({length_now:.6g} s)",
        )
    return (
        f"Both records were read over their first {compared_s:.6g} s, the length "
        f"of the shorter one: {shortened} was shortened to it, {whole} was read "
        f"whole."
    )


def _too_short(summary: Mapping[str, Any]) -> bool:
    """Whether the check could test no frequency of *summary* for want of
    frequency bins: the check's own rule for a record that is too short."""
    return all(
        check["state"] == "not_testable"
        and check["state_reason"] in _TOO_SHORT_STATE_REASONS
        for check in summary["fault_checks"]
    )


def _stated(value: Any) -> Optional[str]:
    """The identifier a record states: *value* itself, exactly as stored (no
    case folding, no trimming), when it is a non-empty string; None for any
    other value, which states nothing."""
    return value if isinstance(value, str) and value else None


def _identity_reasons(
    current: Recording, baseline: Recording
) -> list[ComparabilityReason]:
    """The identifiers both records state with different values, as reasons.

    One reason for each identifier of :data:`_IDENTIFIERS`, in that order,
    given on the current record as every difference between the two records
    is. An identifier one record or both do not state gives no reason here:
    :func:`_not_compared` lists it.
    """
    reasons: list[ComparabilityReason] = []
    for key in _IDENTIFIERS:
        now, then = _stated(getattr(current, key)), _stated(getattr(baseline, key))
        if now is None or then is None or now == then:
            continue
        code, named = _IDENTITY_REASONS[key]
        reasons.append(
            ComparabilityReason(
                RECORD_CURRENT,
                code,
                f"{key} {now!r} now and {then!r} in the baseline: the two records "
                f"state different {named}.",
            )
        )
    return reasons


def _not_compared(current: Recording, baseline: Recording) -> tuple[str, ...]:
    """What one record or both do not state, so that nothing compared it.

    First the identifiers of :data:`_IDENTIFIERS`, then the declarations the
    rules grade only when both records state them, each in its fixed order.
    """
    identifiers = tuple(
        key
        for key in _IDENTIFIERS
        if _stated(getattr(current, key)) is None
        or _stated(getattr(baseline, key)) is None
    )
    declarations = tuple(
        key
        for key in _GRADED_WHEN_BOTH_DECLARED
        if getattr(current, key) is None or getattr(baseline, key) is None
    )
    return identifiers + declarations


# ---------------------------------------------------------------------------
# One record: the check's own states, and the lines it supports
# ---------------------------------------------------------------------------


def _check(
    record: Recording,
    rpm: float,
    *,
    bearing_id: Optional[str],
    frequencies: Optional[Mapping[str, float]],
    geometry: Optional[Mapping[str, Any]],
    tolerance_pct: float,
    corroboration_rule: str,
) -> dict[str, Any]:
    """The bearing check of *record* at *rpm*, by the route the check took."""
    fs = float(record.sampling_rate)
    if bearing_id is not None:
        return check_all_bearing_faults(
            record.samples,
            fs,
            bearing_id,
            rpm,
            tolerance_pct=tolerance_pct,
            corroboration_rule=corroboration_rule,
        )
    if frequencies is not None:
        return check_frequency_set(
            record.samples,
            fs,
            dict(frequencies),
            rpm,
            tolerance_pct=tolerance_pct,
            corroboration_rule=corroboration_rule,
        )
    assert geometry is not None
    return check_bearing_faults_from_geometry(
        record.samples,
        fs,
        rpm,
        tolerance_pct=tolerance_pct,
        corroboration_rule=corroboration_rule,
        **geometry,
    )


def _readings(
    samples: Any,
    sampling_rate: float,
    summary: Mapping[str, Any],
    expected: Optional[Mapping[str, float]],
    tolerance_pct: float,
    states: tuple[str, ...] = (LINE_STATE,),
) -> list[_Reading]:
    """Every tested frequency of *summary* in a record, in the check's order.

    The envelope spectrum is the check's: the same validated samples, band
    and function. It is computed only when a check is in one of *states*.
    Each line read carries its ratio to the mean of that envelope
    (``ratio_to_mean``), set by the function the envelope analysis sets it
    with.

    Args:
        samples: The record *summary* was computed on.
        sampling_rate: Its sampling frequency (Hz).
        summary: The bearing check's summary of that record.
        expected: The expected frequencies given to the check, by label, on
            the explicit-frequencies route; None on the other routes, where
            the summary echoes the computed ones.
        tolerance_pct: The tolerance the check ran with.
        states: The states of the check whose line is read; the comparison
            reads the lines the check supports.
    """
    fs = float(sampling_rate)
    echoed = summary["bearing_frequencies"]
    spectrum: Optional[tuple[np.ndarray, np.ndarray, int]] = None
    envelope_mean = 0.0
    readings: list[_Reading] = []
    for check in summary["fault_checks"]:
        label = check["fault_type"]
        expected_hz = float((expected if expected is not None else echoed)[label])
        # The line the check tests: twice the ball spin frequency for the
        # rolling element, the expected frequency otherwise.
        line_hz = Hypothesis(
            label, expected_hz, FAULT_TYPE_CANONICAL.get(label.upper())
        ).line_hz
        line: Optional[SpectralLine] = None
        if check["state"] in states:
            if spectrum is None:
                validated = validate_signal_and_fs(samples, fs)
                _, envelope, freqs, mags = envelope_analysis_arrays(
                    validated, fs, resolve_envelope_band(fs, None)
                )
                spectrum = (freqs, mags, len(validated))
                envelope_mean = float(np.mean(envelope))
            line = envelope_line_with_ratio_to_mean(
                _read_line(*spectrum, fs, line_hz, tolerance_pct, check),
                envelope_mean,
            )
        readings.append(_Reading(label, line_hz, check["state"], line))
    return readings


def significant_lines(
    samples: Any,
    sampling_rate: float,
    summary: Mapping[str, Any],
    expected: Optional[Mapping[str, float]],
    tolerance_pct: float,
) -> list[Optional[SpectralLine]]:
    """The envelope line of each tested frequency of a finished bearing check.

    For a check whose state is one of :data:`SIGNIFICANT_LINE_STATES`, the
    line at its tested frequency on the whole record, read as the comparison
    reads a line (see "An amplitude" in the module docstring): its amplitude
    is that of the envelope oscillation, in the unit of the signal, its
    status says whether the amplitude was interpolated or is a lower bound,
    and its ``ratio_to_mean`` is that amplitude over the mean of the envelope.
    The states are those in which the check read a significant line, whether
    or not it supports the hypothesis, so a line is not evidence of a fault.

    Args:
        samples: The record *summary* was computed on, whole.
        sampling_rate: Its sampling frequency (Hz).
        summary: The bearing check's summary of that record; read, never
            modified.
        expected: The expected frequencies given to the check, by label, on
            the explicit-frequencies route; None on the other routes, where
            the summary echoes the computed ones.
        tolerance_pct: The tolerance the check ran with.

    Returns:
        One entry per check of *summary*, in its order: the line, or None
        for a check in another state (``absent``, ``not_testable``).

    Raises:
        RuntimeError: If a line read here is not the line the check reports
            (see :func:`_read_line`).
    """
    return [
        reading.line
        for reading in _readings(
            samples,
            sampling_rate,
            summary,
            expected,
            tolerance_pct,
            SIGNIFICANT_LINE_STATES,
        )
    ]


def _read_line(
    freqs: np.ndarray,
    mags: np.ndarray,
    n: int,
    fs: float,
    line_hz: float,
    tolerance_pct: float,
    check: Mapping[str, Any],
) -> SpectralLine:
    """The line of a check that found one, read as an amplitude of the signal.

    The peak is the strongest bin of the check's search window, selected as
    the check selects it.

    Raises:
        RuntimeError: If that bin is not the one the check reports
            (``line_peak_hz``): the reading would describe another line.
    """
    window = np.flatnonzero(np.abs(freqs - line_hz) <= line_hz * tolerance_pct / 100.0)
    peak = int(window[np.argmax(mags[window])])
    if round(float(freqs[peak]), 3) != check["line_peak_hz"]:
        raise RuntimeError(
            f"The envelope line read for {check['fault_type']} lies at "
            f"{float(freqs[peak]):.3f} Hz, the bearing check reports it at "
            f"{check['line_peak_hz']} Hz: the reading and the check no longer "
            f"read the same spectrum."
        )
    (line,) = estimate_lines(
        mags,
        np.asarray([peak], dtype=int),
        n,
        fs / n,
        HANN_WINDOW,
        envelope_amplitude_scale(n),
    )
    return line


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def _quantity(value: float, unit: Optional[str]) -> str:
    return f"{value:.4g} {unit}"


def _state(state: str) -> str:
    """A state of the check as a sentence names it."""
    return _STATE_IN_WORDS.get(state, state)


def _row(
    now: _Reading,
    then: _Reading,
    unit_now: Optional[str],
    unit_then: Optional[str],
    factor: Optional[float],
) -> BaselineLine:
    """One tested frequency in both records, with the sentence that says it."""
    opening = (
        f"{now.label}: tested at {now.line_hz:.6g} Hz now and at "
        f"{then.line_hz:.6g} Hz in the baseline."
    )
    ratio_db: Optional[float] = None
    if now.line is not None and then.line is not None:
        status = LINE_IN_BOTH
        text = (
            f"A line in both records: {_quantity(now.line.amplitude, unit_now)} now "
            f"and {_quantity(then.line.amplitude, unit_then)} in the baseline"
        )
        not_interpolated = [
            name
            for name, line in (("now", now.line), ("in the baseline", then.line))
            if line.status != LINE_INTERPOLATED
        ]
        if not_interpolated:
            text += (
                f". No ratio: the amplitude {' and '.join(not_interpolated)} could "
                f"not be interpolated between frequency bins and is a lower bound."
            )
        else:
            in_baseline_unit = now.line.amplitude * (1.0 if factor is None else factor)
            ratio = 20.0 * math.log10(in_baseline_unit / then.line.amplitude)
            # Adding 0.0 turns a rounded -0.0 into 0.0.
            ratio_db = round(ratio, 2) + 0.0
            if factor is not None:
                text += (
                    f" ({_quantity(in_baseline_unit, unit_then)} now, in the unit "
                    f"of the baseline)"
                )
            text += f", ratio {round(ratio, 1) + 0.0:+.1f} dB."
    elif now.line is not None:
        status = LINE_ONLY_NOW
        text = (
            f"A line now only: {_quantity(now.line.amplitude, unit_now)}. In the "
            f"baseline the state of the check is {_state(then.state)}. No ratio."
        )
    elif then.line is not None:
        status = LINE_ONLY_IN_BASELINE
        text = (
            f"A line in the baseline only: "
            f"{_quantity(then.line.amplitude, unit_then)}. Now the state of the "
            f"check is {_state(now.state)}. No ratio."
        )
    else:
        status = NO_LINE_IN_EITHER
        text = (
            f"No line in either record: the state of the check is "
            f"{_state(now.state)} now and {_state(then.state)} in the baseline. "
            f"No ratio."
        )
    return BaselineLine(
        label=now.label,
        status=status,
        line_frequency_now_hz=round(now.line_hz, 3),
        line_frequency_in_baseline_hz=round(then.line_hz, 3),
        compared_state_now=now.state,
        compared_state_in_baseline=then.state,
        amplitude_now=None if now.line is None else now.line.amplitude,
        amplitude_in_baseline=None if then.line is None else then.line.amplitude,
        reading_now=None if now.line is None else now.line.status,
        reading_in_baseline=None if then.line is None else then.line.status,
        ratio_db=ratio_db,
        statement=f"{opening} {text}",
    )


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------


def compare_with_baseline(
    current: Recording,
    baseline: Recording,
    *,
    bearing_id: Optional[str] = None,
    frequencies: Optional[Mapping[str, float]] = None,
    num_balls: Optional[int] = None,
    ball_diameter_mm: Optional[float] = None,
    pitch_diameter_mm: Optional[float] = None,
    contact_angle_deg: float = 0.0,
    tolerance_pct: float = 5.0,
    corroboration_rule: str = CORROBORATION_RULE_ANY_LINE,
    current_summary: Optional[Mapping[str, Any]] = None,
) -> BaselineComparison:
    """Read the lines of a bearing check in the current and a baseline record.

    The expected frequencies are given exactly as the bearing check receives
    them, by one of its three routes: ``bearing_id`` (catalog), ``frequencies``
    (explicit, in Hz at the speed of the current record) or the geometry
    (``num_balls``, ``ball_diameter_mm``, ``pitch_diameter_mm``,
    ``contact_angle_deg``). Each record is checked at its own declared speed.
    On the catalog and geometry routes its frequencies are computed for that
    speed; on the explicit route the baseline is tested at each given
    frequency times the baseline speed over the current speed, which takes
    every given frequency as a multiple of the shaft speed.

    Comparability, what counts as a line and how an amplitude is read are
    defined in the module docstring. In short: two records that state
    different ``asset_id`` or ``measurement_point_id`` values are not
    compared, and for any other two records the comparability rules of the
    asset history decide whether anything is compared; a line is a frequency
    whose state in the bearing check of that record is ``supported``
    (``unconfirmed`` and ``shared`` are not lines); both records are read over
    the duration of the shorter one, each over its first seconds; an amplitude is the
    interpolated estimate of :func:`..signal_processing.spectral.estimate_lines`
    in the unit of the signal, and the ratio needs two interpolated lines.

    Args:
        current: The record being checked. Its ``rpm`` is the speed the check
            uses and must be given.
        baseline: The baseline record. Without an ``rpm`` it is not
            comparable; the speed of *current* is never used for it.
        bearing_id: Bearing designation, for the catalog route.
        frequencies: Expected frequencies {label: Hz}, for the explicit route.
        num_balls: Number of rolling elements, for the geometry route.
        ball_diameter_mm: Ball or roller diameter in mm.
        pitch_diameter_mm: Pitch circle diameter in mm.
        contact_angle_deg: Contact angle in degrees.
        tolerance_pct: Half-width of each search window, in percent of its
            line frequency, as the check uses it.
        corroboration_rule: The corroboration rule of the check.
        current_summary: The summary the bearing check already returned for
            the whole of *current* with these same arguments. It is used when
            the compared part of *current* is the whole record (the baseline
            is not shorter); otherwise, and when None, the check runs here on
            the compared part. It is read, never modified.

    Returns:
        The comparison: ``not_comparable`` with the reasons (an identifier
        the two records state with different values, those of the rules, or
        a compared duration too short for the check) and no row, or
        ``compared`` with one row per tested frequency.

    Raises:
        ValueError: If not exactly one route is given, if the speed of
            *current* is missing, or if the bearing check refuses one of the
            records (an invalid speed or sampling rate, samples that are not
            finite, a designation that is not in the catalog, an expected
            frequency that is not positive and finite).
        RuntimeError: If a line read here is not the line the check reports
            (see :func:`_read_line`).
    """
    geometry_given = [
        value is not None for value in (num_balls, ball_diameter_mm, pitch_diameter_mm)
    ]
    routes = sum([bearing_id is not None, frequencies is not None, all(geometry_given)])
    if routes != 1 or (any(geometry_given) and not all(geometry_given)):
        raise ValueError(
            "compare_with_baseline needs exactly one route to the expected "
            "frequencies: bearing_id, frequencies, or num_balls with "
            "ball_diameter_mm and pitch_diameter_mm."
        )
    if current.rpm is None:
        raise ValueError(
            "compare_with_baseline needs the speed of the current record "
            "(current.rpm): it is the speed the bearing check uses."
        )
    geometry = (
        {
            "num_balls": num_balls,
            "ball_diameter_mm": ball_diameter_mm,
            "pitch_diameter_mm": pitch_diameter_mm,
            "contact_angle_deg": contact_angle_deg,
        }
        if all(geometry_given)
        else None
    )

    # Two records that state different machines or measurement points are not
    # compared, whatever the rules grade; the rules' reasons are named too.
    another = _identity_reasons(current, baseline)
    comparable, reasons, factor = _comparability(current, baseline)
    length_now, length_then = _length_s(current), _length_s(baseline)
    # The result while nothing is compared. The two later results are this
    # one with the fields that differ replaced, by name.
    nothing_compared = BaselineComparison(
        status=STATUS_NOT_COMPARABLE,
        rpm_now=float(current.rpm),
        rpm_in_baseline=None if baseline.rpm is None else float(baseline.rpm),
        length_now_s=length_now,
        length_in_baseline_s=length_then,
        compared_duration_s=None,
        compared_duration_statement=None,
        unit_now=current.signal_unit,
        unit_in_baseline=baseline.signal_unit,
        amplitude_conversion_factor=None,
        reasons=(*another, *reasons),
        not_compared=_not_compared(current, baseline),
        lines=(),
        limitation=LIMITATION,
    )
    if another or not comparable or baseline.rpm is None:
        return nothing_compared

    # Both records over the same duration, the shorter record's.
    compared_s = min(length_now, length_then)
    part_now = _leading_part(current, compared_s)
    part_then = _leading_part(baseline, compared_s)
    over_the_duration = replace(
        nothing_compared,
        compared_duration_s=compared_s,
        compared_duration_statement=_duration_statement(
            compared_s, length_now, length_then
        ),
    )

    speed_ratio = float(baseline.rpm) / float(current.rpm)
    baseline_frequencies = (
        None
        if frequencies is None
        else {label: float(hz) * speed_ratio for label, hz in frequencies.items()}
    )
    # The summary handed in describes the whole current record: it is the
    # check of the compared part only when that part is the whole record.
    summary_now = (
        current_summary
        if current_summary is not None and part_now is current
        else _check(
            part_now,
            float(current.rpm),
            bearing_id=bearing_id,
            frequencies=frequencies,
            geometry=geometry,
            tolerance_pct=tolerance_pct,
            corroboration_rule=corroboration_rule,
        )
    )
    summary_then = _check(
        part_then,
        float(baseline.rpm),
        bearing_id=bearing_id,
        frequencies=baseline_frequencies,
        geometry=geometry,
        tolerance_pct=tolerance_pct,
        corroboration_rule=corroboration_rule,
    )
    too_short = tuple(
        ComparabilityReason(
            record,
            CODE_TOO_SHORT,
            f"Over the {compared_s:.6g} s compared, the bearing check can test none "
            f"of the frequencies on this record: that is too short for its line "
            f"tests.",
        )
        for record, summary in (
            (RECORD_CURRENT, summary_now),
            (RECORD_BASELINE, summary_then),
        )
        if _too_short(summary)
    )
    if too_short:
        return replace(over_the_duration, reasons=too_short)
    now = _readings(
        part_now.samples,
        part_now.sampling_rate,
        summary_now,
        frequencies,
        tolerance_pct,
    )
    then = _readings(
        part_then.samples,
        part_then.sampling_rate,
        summary_then,
        baseline_frequencies,
        tolerance_pct,
    )
    return replace(
        over_the_duration,
        status=STATUS_COMPARED,
        amplitude_conversion_factor=factor,
        reasons=(),
        lines=tuple(
            _row(a, b, current.signal_unit, baseline.signal_unit, factor)
            for a, b in zip(now, then)
        ),
    )
