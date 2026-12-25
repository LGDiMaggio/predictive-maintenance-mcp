"""Declared shaft speed checked against the recording's own spectrum.

A report-only check. Given a vibration record, its sampling rate and the
declared shaft speed, it says what the amplitude spectrum of that record shows
near the declared shaft frequency. It changes no diagnostic outcome, and it
never replaces or modifies the declared speed: every frequency a diagnosis
uses is still computed for the declared speed. Pure functions over arrays: no
I/O, no MCP, no state.

Method. The 1x search of :func:`.shaft_orders.locate_shaft_line` runs on the
server's amplitude spectrum
(:func:`..signal_processing.spectral.amplitude_spectrum`) around the declared
shaft frequency. A single line found there is taken as a shaft line only when
a line at twice or three times its frequency is also significant under the
same line test. A lone line near the declared shaft frequency can belong to
another component (a bearing tone, a belt, the supply frequency), so its
position is reported in words but it is not used as an estimate.

Statuses.

- ``consistent``: one line with a confirming harmonic, within one frequency
  bin of the declared shaft frequency.
- ``deviates``: one line with a confirming harmonic, more than one frequency
  bin away from the declared shaft frequency.
- ``unconfirmed``: one line, but no significant line at twice or three times
  its frequency. No estimate is given.
- ``ambiguous``: more than one line in the search window.
- ``not_observed``: no significant line in the search window, or the window
  cannot be tested (for example on a record too short to estimate the noise
  floor around the shaft frequency).

What the result is. The estimate is supported by spectral evidence; it is not
a measured speed. A supported line is a statement about the spectrum of one
record, not a finding about the machine. ``not_observed``, ``ambiguous`` and
``unconfirmed`` say that this record does not check the declared speed, not
that the declared speed is wrong.

Limits. The line test and its assumptions are those of
:mod:`.shaft_orders`. The 1x search and each harmonic window are tested at the
nominal false-alarm probability
:data:`.shaft_orders.FAMILY_FALSE_ALARM_PROBABILITY`; that figure is nominal
for each line test, and no rate is established for the check as a whole. A
component that is not the shaft but has its own harmonics (for example the
supply frequency) inside the search window is confirmed like a shaft line.

Where it runs. :func:`speed_check_block` gives the ``speed_check`` block of a
bearing summary. The two MCP tools that return a bearing summary
(``check_bearing_faults`` and ``diagnose_vibration``) call it after the
bearing check has finished; the bearing analyzers themselves do not, so the
asset history's snapshot and the reports, which call the same analyzers,
neither compute nor carry it. The check computes its own amplitude spectrum,
once per call: the bearing check holds the envelope spectrum of the record,
not the spectrum of the record itself.

ISO 13374 Block 2 (data manipulation): the check describes a spectrum; it
assesses no state and no health.
"""

from __future__ import annotations

import math
from typing import Any, Optional, TypedDict

import numpy as np
import numpy.typing as npt

from ..signal_processing.spectral import amplitude_spectrum
from ..signal_validation import (
    InvalidInputError,
    validate_positive_finite,
    validate_signal_and_fs,
)
from .shaft_orders import (
    DEFAULT_SPEED_TOLERANCE_PCT,
    FAMILY_FALSE_ALARM_PROBABILITY,
    MAX_ABS_SAMPLE,
    MAX_ANALYSIS_SAMPLES,
    MAX_SPEED_TOLERANCE_PCT,
    MIN_REFERENCE_BINS,
    MIN_SEARCH_BINS,
    _measure_line,
    locate_shaft_line,
)

#: The five statuses of the check.
STATUS_CONSISTENT = "consistent"
STATUS_DEVIATES = "deviates"
STATUS_NOT_OBSERVED = "not_observed"
STATUS_AMBIGUOUS = "ambiguous"
STATUS_UNCONFIRMED = "unconfirmed"
STATUSES = (
    STATUS_CONSISTENT,
    STATUS_DEVIATES,
    STATUS_NOT_OBSERVED,
    STATUS_AMBIGUOUS,
    STATUS_UNCONFIRMED,
)

#: How a declared speed can have been obtained. The value is stated by the
#: caller with the measurement or the measurement point; it is never guessed.
DECLARED_SOURCES = ("measured", "nominal", "estimated", "not_stated")

#: Multiples of the located line's frequency that can confirm it as a shaft
#: line.
CONFIRMING_HARMONICS = (2, 3)

#: Half-width of a harmonic's search window, in percent of the harmonic's
#: frequency; the window is never narrower than
#: :data:`.shaft_orders.MIN_SEARCH_BINS` bins on each side.
HARMONIC_HALF_WIDTH_PCT = 0.5

#: Meaning of every field of the result, in the wording shown to a reader.
FIELD_DESCRIPTIONS: dict[str, str] = {
    "status": (
        "`consistent`, `deviates`, `not_observed`, `ambiguous` or `unconfirmed`: "
        "what this recording's own spectrum says about the declared shaft speed."
    ),
    "declared_rpm": (
        "The shaft speed this check was given. Every frequency in this result "
        "was computed for it."
    ),
    "declared_source": (
        "How the declared speed was obtained, as stated with the measurement or "
        "the measurement point: `measured`, `nominal`, `estimated` or "
        "`not_stated`. The server never guesses it."
    ),
    "estimated_rpm": (
        "A speed estimated from this recording: the single line found near the "
        "declared shaft frequency that also has a line at twice or three times "
        "its frequency. An estimate supported by spectral evidence, not a "
        "measured speed. Null when no such line was found."
    ),
    "deviation_pct": (
        "The estimate against the declared speed, in percent, signed. Null "
        "without an estimate."
    ),
    "resolution_pct": (
        "One frequency bin of this recording's spectrum, as a percentage of the "
        "shaft frequency: the finest difference the estimate can show."
    ),
    "search_tolerance_pct": (
        "Half-width of the search around the declared shaft frequency, in percent."
    ),
    "confirming_harmonics": "Which of 2 and 3 confirmed the line.",
    "statement": "One sentence that says the above in words.",
}

_HARMONIC_WORDS = {(2,): "two", (3,): "three", (2, 3): "two and three"}


class SpeedCheckResult(TypedDict):
    """Result of :func:`check_declared_speed`; see :data:`FIELD_DESCRIPTIONS`."""

    status: str
    declared_rpm: float
    declared_source: str
    estimated_rpm: Optional[float]
    deviation_pct: Optional[float]
    resolution_pct: float
    search_tolerance_pct: float
    confirming_harmonics: list[int]
    statement: str


# ---------------------------------------------------------------------------
# Statements
# ---------------------------------------------------------------------------


def _rpm(value: float) -> str:
    return f"{value:.1f}"


def _pct(value: float) -> str:
    return f"{value:.2f}"


def _consistent_statement(estimated_rpm: float, declared_rpm: float) -> str:
    return (
        f"A shaft line estimated from this recording lies at {_rpm(estimated_rpm)} "
        f"rpm, within the frequency resolution of the declared "
        f"{_rpm(declared_rpm)} rpm."
    )


def _deviates_statement(
    estimated_rpm: float,
    deviation_pct: float,
    declared_rpm: float,
    harmonics: list[int],
    declared_source: str,
) -> str:
    side = "above" if deviation_pct > 0 else "below"
    statement = (
        f"A shaft line estimated from this recording lies at {_rpm(estimated_rpm)} "
        f"rpm, {_pct(abs(deviation_pct))} % {side} the declared "
        f"{_rpm(declared_rpm)} rpm. The estimate rests on a line near the declared "
        f"shaft frequency and a line at {_HARMONIC_WORDS[tuple(harmonics)]} times "
        f"its frequency; it is not a measured speed. Every frequency in this "
        f"result was computed for the declared speed."
    )
    if declared_source == "measured":
        statement += " The declared speed is stated as measured and was kept."
    return statement


def _not_observed_statement(tolerance_pct: float) -> str:
    return (
        f"No shaft line was found within {_pct(tolerance_pct)} % of the declared "
        f"speed, so this recording does not check the declared speed."
    )


_TOO_SHORT_STATEMENT = (
    "This record is too short to check the declared speed: too few frequency "
    "bins lie around the shaft frequency to test for a line."
)


def _ambiguous_statement(tolerance_pct: float) -> str:
    return (
        f"More than one line lies within {_pct(tolerance_pct)} % of the declared "
        f"shaft frequency, so this recording does not check the declared speed."
    )


def _unconfirmed_statement(line_rpm: float) -> str:
    return (
        f"A line at {_rpm(line_rpm)} rpm lies near the declared speed, but no line "
        f"was found at two or three times its frequency, so it was not taken as a "
        f"shaft line."
    )


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------


def _record_too_short(search: dict[str, Any]) -> bool:
    """Whether an untestable 1x search failed for lack of frequency bins.

    True when the search window is too narrow, or when fewer than
    :data:`.shaft_orders.MIN_REFERENCE_BINS` reference bins lie within half a
    shaft order of the window, so the noise floor cannot be estimated: both
    are cured by a longer record. A window above the frequency range, or a
    floor of zero (a constant record), is not a matter of length.
    """
    reason = search.get("untestable_reason")
    if reason == "search_window_too_narrow":
        return True
    return (
        reason == "noise_floor_not_estimable"
        and int(search.get("reference_bins", 0)) < MIN_REFERENCE_BINS
    )


def _confirming_harmonics(
    freqs: np.ndarray, mags: np.ndarray, line_hz: float
) -> list[int]:
    """The multiples (2, 3) of *line_hz* at which a significant line stands.

    Each harmonic is searched within :data:`HARMONIC_HALF_WIDTH_PCT` of its
    frequency (at least :data:`.shaft_orders.MIN_SEARCH_BINS` bins on each
    side) and tested against the noise floor within half of *line_hz* of it,
    with the line test of :mod:`.shaft_orders`. A harmonic that cannot be
    tested (above the frequency range, or no estimable floor) does not
    confirm.
    """
    df = float(freqs[0])
    confirming = []
    for harmonic in CONFIRMING_HARMONICS:
        centre = harmonic * line_hz
        half_width = max(MIN_SEARCH_BINS * df, HARMONIC_HALF_WIDTH_PCT / 100.0 * centre)
        measured = _measure_line(
            freqs,
            mags,
            centre,
            half_width,
            0.5 * line_hz,
            [(centre - half_width, centre + half_width)],
            FAMILY_FALSE_ALARM_PROBABILITY,
        )
        if measured["testable"] and measured["significant"]:
            confirming.append(harmonic)
    return confirming


def check_declared_speed(
    signal: npt.ArrayLike,
    fs: float,
    declared_rpm: float,
    declared_source: str = "not_stated",
    search_tolerance_pct: float = DEFAULT_SPEED_TOLERANCE_PCT,
) -> SpeedCheckResult:
    """Say what a recording's own spectrum shows about its declared shaft speed.

    Searches the amplitude spectrum of the record for a single line within
    ``search_tolerance_pct`` of the declared shaft frequency, and takes it as
    a shaft line only when a line at twice or three times its frequency is
    also significant. The result is a report: the declared speed is returned
    as given and is never replaced or modified. Records longer than
    :data:`.shaft_orders.MAX_ANALYSIS_SAMPLES` are analyzed on their leading
    samples. The function is deterministic and does not modify *signal*.

    Args:
        signal: 1-D vibration samples (at least 3, all finite).
        fs: Sampling frequency in Hz.
        declared_rpm: Declared shaft speed in revolutions per minute.
        declared_source: How the declared speed was obtained, as stated with
            the measurement or the measurement point: ``measured``,
            ``nominal``, ``estimated`` or ``not_stated``. It is echoed in the
            result and never inferred from the data.
        search_tolerance_pct: Half-width of the search around the declared
            shaft frequency, in percent; above 0 and at most
            :data:`.shaft_orders.MAX_SPEED_TOLERANCE_PCT`.

    Returns:
        A dict with exactly the fields of :data:`FIELD_DESCRIPTIONS`:

        - ``status``: ``consistent`` or ``deviates`` for one line with a
          confirming harmonic (within, or beyond, one frequency bin of the
          declared shaft frequency: ``abs(deviation_pct) <= resolution_pct``
          or not); ``unconfirmed`` for one line without a confirming
          harmonic; ``ambiguous`` for more than one line in the window;
          ``not_observed`` when no line is significant or the window cannot
          be tested.
        - ``estimated_rpm`` and ``deviation_pct``: set only for
          ``consistent`` and ``deviates``. For ``unconfirmed`` both are None
          and the line's position appears only in ``statement``.
        - ``resolution_pct``: one frequency bin as a percentage of the
          estimated shaft frequency, or of the declared one when there is no
          estimate.
        - ``confirming_harmonics``: a subset of ``[2, 3]``, empty unless the
          status is ``consistent`` or ``deviates``.

    Raises:
        ValueError: If *fs* or *declared_rpm* is not a positive finite number,
            the signal is not 1-D, has fewer than 3 samples or holds a
            non-finite sample, ``declared_source`` is not one of the four
            values, or ``search_tolerance_pct`` is outside its bounds. Raised
            as :class:`..signal_validation.InvalidInputError`.
    """
    x = np.asarray(validate_signal_and_fs(signal, fs), dtype=np.float64)
    fs = float(fs)
    if x.ndim != 1 or x.size < 3:
        raise InvalidInputError(
            f"The speed check needs a 1-D signal of at least 3 samples, got shape "
            f"{x.shape}; pass the waveform of one channel."
        )
    if float(np.max(np.abs(x))) > MAX_ABS_SAMPLE:
        raise InvalidInputError(
            f"The signal has samples beyond {MAX_ABS_SAMPLE:g} in magnitude, which "
            f"the spectrum cannot square without overflowing; check the unit and "
            f"the scaling of the record."
        )
    rpm = validate_positive_finite(
        declared_rpm,
        name="declared_rpm",
        remedy="pass the declared shaft speed in revolutions per minute",
    )
    tolerance = validate_positive_finite(
        search_tolerance_pct,
        name="search_tolerance_pct",
        remedy=(
            "pass the half-width of the search in percent, above 0 and at most "
            f"{MAX_SPEED_TOLERANCE_PCT:g}"
        ),
    )
    if tolerance > MAX_SPEED_TOLERANCE_PCT:
        raise InvalidInputError(
            f"search_tolerance_pct must be at most {MAX_SPEED_TOLERANCE_PCT:g}, got "
            f"{search_tolerance_pct!r}; with a wider search the windows of the low "
            f"shaft orders approach each other."
        )
    if declared_source not in DECLARED_SOURCES:
        raise InvalidInputError(
            f"declared_source must be one of {', '.join(DECLARED_SOURCES)}, got "
            f"{declared_source!r}; pass 'not_stated' when it is not known how the "
            f"speed was obtained."
        )

    x = x[:MAX_ANALYSIS_SAMPLES]
    freqs, mags = amplitude_spectrum(x, fs)
    df = fs / x.size
    declared_hz = rpm / 60.0
    search = locate_shaft_line(
        freqs, mags, declared_hz, tolerance, FAMILY_FALSE_ALARM_PROBABILITY
    )

    result: SpeedCheckResult = {
        "status": STATUS_NOT_OBSERVED,
        "declared_rpm": rpm,
        "declared_source": declared_source,
        "estimated_rpm": None,
        "deviation_pct": None,
        "resolution_pct": 100.0 * df / declared_hz,
        "search_tolerance_pct": tolerance,
        "confirming_harmonics": [],
        "statement": _not_observed_statement(tolerance),
    }
    if search["status"] == "untestable":
        if _record_too_short(search):
            result["statement"] = _TOO_SHORT_STATEMENT
        return result
    if search["status"] == "not_significant":
        return result
    if search["status"] == "ambiguous":
        result["status"] = STATUS_AMBIGUOUS
        result["statement"] = _ambiguous_statement(tolerance)
        return result

    line_hz = float(search["frequency_hz"])
    line_rpm = 60.0 * line_hz
    harmonics = _confirming_harmonics(freqs, mags, line_hz)
    if not harmonics:
        # The estimate is, by definition, the confirmed line: an unconfirmed
        # line's position is given in the statement only.
        result["status"] = STATUS_UNCONFIRMED
        result["statement"] = _unconfirmed_statement(line_rpm)
        return result

    deviation_pct = 100.0 * (line_hz - declared_hz) / declared_hz
    resolution_pct = 100.0 * df / line_hz
    result["estimated_rpm"] = line_rpm
    result["deviation_pct"] = deviation_pct
    result["resolution_pct"] = resolution_pct
    result["confirming_harmonics"] = harmonics
    if abs(deviation_pct) <= resolution_pct:
        result["status"] = STATUS_CONSISTENT
        result["statement"] = _consistent_statement(line_rpm, rpm)
    else:
        result["status"] = STATUS_DEVIATES
        result["statement"] = _deviates_statement(
            line_rpm, deviation_pct, rpm, harmonics, declared_source
        )
    return result


def speed_check_block(
    signal: Any,
    fs: float,
    rpm: Optional[float],
    declared_source: str = "not_stated",
) -> Optional[dict[str, Any]]:
    """The ``speed_check`` block of a finished bearing check, or None.

    The report of :func:`check_declared_speed` on the signal, sampling rate
    and declared speed of a bearing check that has already succeeded. It
    reads nothing from the check's summary and the summary reads nothing from
    it. The speed check accepts a narrower input than the bearing check, and
    each difference is tested here, so a record the bearing check took never
    fails in this function: there is no block for a check without a speed,
    for a record that is not one real-valued channel of at least 3 samples,
    for samples beyond :data:`.shaft_orders.MAX_ABS_SAMPLE`, or for a speed so
    small that the shaft frequency or the block's percentages are not finite
    numbers.

    Args:
        signal: The samples the bearing check ran on.
        fs: Their sampling frequency in Hz.
        rpm: The declared shaft speed the bearing check used, or None.
        declared_source: How that speed was obtained, one of
            :data:`DECLARED_SOURCES`; echoed in the block.

    Returns:
        The fields of :data:`FIELD_DESCRIPTIONS` as a plain dict, or None when
        the record cannot be given to the speed check.

    Raises:
        ValueError: If ``declared_source`` is not one of the four values, or
            if the signal or the sampling rate is one the bearing check
            itself refuses (a non-finite sample, a sampling rate that is not
            positive and finite).
    """
    if rpm is None:
        return None
    # Already validated by the bearing check; this returns the parsed array.
    x = np.asarray(validate_signal_and_fs(signal, fs))
    if x.dtype.kind == "c" or x.ndim != 1 or x.size < 3:
        return None
    if float(np.max(np.abs(x))) > MAX_ABS_SAMPLE:
        return None
    if not float(rpm) / 60.0 > 0:
        return None
    block: dict[str, Any] = dict(check_declared_speed(x, fs, rpm, declared_source))
    figures = (
        block["estimated_rpm"],
        block["deviation_pct"],
        block["resolution_pct"],
    )
    if not all(value is None or math.isfinite(value) for value in figures):
        return None
    return block
