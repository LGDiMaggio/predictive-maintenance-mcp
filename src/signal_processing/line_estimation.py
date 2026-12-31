"""
Peaks of a spectrum read as lines of the signal.

No MCP dependency, no file I/O. The windows of the two spectra of
``spectral`` (Hamming for the amplitude spectrum, Hann for the envelope
spectrum), their transforms and the bound of their sidelobes; and the
reading of one peak as a line of the signal: amplitude in the signal's unit
and frequency, interpolated between bins (:class:`SpectralLine`,
:func:`estimate_lines`), and the line as text (:func:`describe_line`).

``spectral`` imports every public name of this module, and callers take
them from there.
"""

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

#: A value below this fraction of the largest one of its kind (180 dB down)
#: is numerical residue: a local maximum of a spectrum is then not a peak,
#: and a band that holds less than this share of a record's r.m.s. holds no
#: signal. Floating-point residue lies near 300 dB down; no measurement
#: chain reaches 180 dB of dynamic range.
PEAK_FLOOR_RATIO = 1e-9

#: Half-width of the main lobe of the Hann and Hamming windows, in bins.
MAIN_LOBE_BINS = 2

#: A local maximum is attributed to the sidelobes of a stronger line when it
#: reads below this many times their bound. A bin that holds a sidelobe and
#: a component of its own reads at most their sum. Above twice the bound,
#: the component is larger than anything the sidelobe can put there, so the
#: peak is its own. Below, the component is no larger than the sidelobe it
#: rides on, and the two cannot be told apart.
SIDELOBE_MARGIN = 2.0

#: Accuracy the amplitude of a line is stated to. A larger neighbour that
#: falls short of the value a line on a bin gives by no more than this share
#: of the peak is still read as a line on a bin. What a stronger line can
#: leak into a peak is reported when it exceeds this share of the peak, and a
#: line above the analyzed range need not be read for a peak into whose bin
#: it can put no more than this share of the peak.
AMPLITUDE_TOLERANCE = 0.01

#: Bisection steps of the interpolation: the offset is found to 0.5 / 2**40
#: of a bin, in the same number of steps for every peak.
_BISECTION_STEPS = 40


@dataclass(frozen=True)
class CosineWindow:
    """A window ``w[k] = a0 - a1 cos(2 pi k / (n - 1))`` for ``k = 0 .. n - 1``.

    The symmetric form, as ``numpy.hamming`` and ``numpy.hanning`` build it
    and as this module applies it. Its samples sum to ``a0 n - a1``.

    Attributes:
        name: Name of the window, for texts.
        a0: Constant term.
        a1: Amplitude of the cosine term.
    """

    name: str
    a0: float
    a1: float


#: Window of :func:`amplitude_spectrum` (``numpy.hamming``).
HAMMING_WINDOW = CosineWindow("Hamming", 0.54, 0.46)

#: Window of :func:`envelope_analysis_arrays` (``numpy.hanning``).
HANN_WINDOW = CosineWindow("Hann", 0.5, 0.5)

#: How a peak was read (``SpectralLine.status``).
LINE_INTERPOLATED = "interpolated"
LINE_LOWER_BOUND = "lower_bound"
LINE_UNRESOLVED = "unresolved"
LINE_SIDELOBE = "sidelobe"

_REASON_EDGE = "peak within two bins of the end of the analyzed range"
_REASON_SHAPE = "the bins around the peak do not have the shape of one stationary line"


def hamming_coherent_gain(n: int) -> float:
    """Coherent gain of the *n*-point Hamming window: the mean of its samples.

    The window of :func:`amplitude_spectrum` is ``numpy.hamming(n)``,
    ``w[k] = 0.54 - 0.46 cos(2 pi k / (n - 1))``. Over ``k = 0 .. n - 1`` the
    cosine sums to 1, so the mean is ``0.54 - 0.46 / n``: 0.54 for any
    record long enough to analyze.

    Args:
        n: Number of samples of the window, at least 3.

    Returns:
        ``sum(w) / n``. A value of :func:`amplitude_spectrum` divided by it
        is the amplitude of a sine that sits on that bin.

    Raises:
        ValueError: If *n* is below 3.
    """
    if n < 3:
        raise ValueError(
            f"hamming_coherent_gain needs a window of at least 3 samples, got {n!r}."
        )
    return HAMMING_WINDOW.a0 - HAMMING_WINDOW.a1 / n


def window_transform(offset_bins: float, n: int, window: CosineWindow) -> float:
    """Transform of an *n*-point window *offset_bins* from a line, over its sum.

    What a bin reads of a stationary line of unit amplitude that lies
    *offset_bins* away from it, once the window gain is corrected: 1 on the
    line, 0.85 (Hann) or 0.82 (Hamming) half a bin away.

    With ``D(u) = sin(pi u) / sin(pi u / n)`` and ``rho = n / (n - 1)``, the
    transform of the symmetric window is, up to a linear phase,
    ``K(x) = a0 D(x) + (a1 / 2) (D(x - rho) + D(x + rho))``, and
    ``K(0) = a0 n - a1`` is the sum of the window. The value is exact for
    any *n*. For ``n`` much larger than ``x`` it tends to
    ``sinc(x) (a0 - c x^2) / (a0 (1 - x^2))`` with ``c = a0 - a1``, the
    transform of the periodic form of the window, from which it differs by
    terms of order ``1 / n``.

    Args:
        offset_bins: Distance from the line, in bins. Any real number.
        n: Number of samples of the window, at least 3.
        window: The window.

    Returns:
        ``K(offset_bins) / K(0)``, signed: negative in every other sidelobe.
    """
    rho = n / (n - 1.0)

    def dirichlet(u: float) -> float:
        denominator = math.sin(math.pi * u / n)
        if denominator == 0.0:
            return float(n)
        return math.sin(math.pi * u) / denominator

    kernel = window.a0 * dirichlet(offset_bins) + 0.5 * window.a1 * (
        dirichlet(offset_bins - rho) + dirichlet(offset_bins + rho)
    )
    return kernel / (window.a0 * n - window.a1)


def sidelobe_bound(offset_bins: np.ndarray, n: int, window: CosineWindow) -> np.ndarray:
    """Upper bound of ``|window_transform|`` outside the main lobe.

    In the notation of :func:`window_transform`,
    ``sin(pi (x -/+ rho)) = -sin(pi x -/+ pi / (n - 1))``, so
    ``K(x) = P(x) sin(pi x) + Q(x) cos(pi x)`` with

    - ``P = a0 / s(x) - (a1 / 2) cos(pi / (n - 1)) (1 / s(x - rho) + 1 / s(x + rho))``
    - ``Q = (a1 / 2) sin(pi / (n - 1)) (1 / s(x - rho) - 1 / s(x + rho))``

    and ``s(u) = sin(pi u / n)``. ``P`` and ``Q`` vary slowly with ``x``;
    ``|K| <= sqrt(P^2 + Q^2)`` at every ``x``, with equality once per
    sidelobe. The bound is exact for the symmetric window and any *n*. For
    ``n`` much larger than ``x`` it tends to
    ``|a0 - c x^2| / (a0 pi |x| |1 - x^2|)``, ``c = a0 - a1``: 0.7 % of the
    line a few bins away and ``0.047 / x`` far away for the Hamming window,
    ``1 / (pi x^3)`` for the Hann window.

    Args:
        offset_bins: Distances from the line, in bins. The spectrum of a
            sampled record repeats every *n* bins, and so does the bound.
        n: Number of samples of the window, at least 3.
        window: The window.

    Returns:
        The bound at each offset, as a share of the amplitude of the line;
        0 within ``MAIN_LOBE_BINS`` of the line or of one of its
        repetitions, where no sidelobe exists.
    """
    offsets = np.abs(np.atleast_1d(np.asarray(offset_bins, dtype=float)))
    bound: np.ndarray = np.zeros_like(offsets)
    to_nearest = np.abs((offsets + n / 2.0) % n - n / 2.0)
    outside = to_nearest >= MAIN_LOBE_BINS
    x = offsets[outside]
    rho = n / (n - 1.0)
    centre = 1.0 / np.sin(np.pi * x / n)
    lower = 1.0 / np.sin(np.pi * (x - rho) / n)
    upper = 1.0 / np.sin(np.pi * (x + rho) / n)
    in_phase = window.a0 * centre - 0.5 * window.a1 * math.cos(math.pi / (n - 1.0)) * (
        lower + upper
    )
    quadrature = 0.5 * window.a1 * math.sin(math.pi / (n - 1.0)) * (lower - upper)
    bound[outside] = np.hypot(in_phase, quadrature) / (window.a0 * n - window.a1)
    return bound


def _sidelobe_bound_at(offset_bins: float, n: int, window: CosineWindow) -> float:
    """:func:`sidelobe_bound` at one offset, in plain floating point.

    The same expression, evaluated for one number: the value does not
    depend on what other offsets are evaluated with it.
    """
    x = abs(offset_bins)
    if abs((x + n / 2.0) % n - n / 2.0) < MAIN_LOBE_BINS:
        return 0.0
    rho = n / (n - 1.0)
    centre = 1.0 / math.sin(math.pi * x / n)
    lower = 1.0 / math.sin(math.pi * (x - rho) / n)
    upper = 1.0 / math.sin(math.pi * (x + rho) / n)
    in_phase = window.a0 * centre - 0.5 * window.a1 * math.cos(math.pi / (n - 1.0)) * (
        lower + upper
    )
    quadrature = 0.5 * window.a1 * math.sin(math.pi / (n - 1.0)) * (lower - upper)
    return math.hypot(in_phase, quadrature) / (window.a0 * n - window.a1)


@dataclass(frozen=True)
class SpectralLine:
    """One peak of a spectrum, read as a line of the signal.

    Attributes:
        bin_index: Index of the peak bin in the spectrum arrays.
        bin_frequency_hz: Frequency of the peak bin (Hz).
        bin_amplitude: Value of the peak bin corrected for the window gain,
            in the signal's unit: the amplitude of a line that sits on the
            bin, less for a line beside it.
        status: ``"interpolated"``: *amplitude* and *frequency_hz* estimate
            the line. ``"lower_bound"``: the conditions of the estimate are
            not met (*reason* says which); *amplitude* is *bin_amplitude*,
            for a single line a lower bound. ``"unresolved"``: the peak is
            within the main lobe of a stronger line and includes part of
            it. ``"sidelobe"``: the peak is below ``SIDELOBE_MARGIN`` times
            what the sidelobes of a stronger line can put in its bin.
        frequency_hz: Estimated frequency of the line; the bin frequency
            unless interpolated.
        amplitude: Estimated amplitude of the line in the signal's unit;
            the bin amplitude unless interpolated.
        position_bins: Position of the line in bins: the number of the peak
            bin, plus the estimated offset of the line from it when
            interpolated. *frequency_hz* is this position times the bin
            spacing. Distances between lines and bins are taken from it, so
            that a whole number of bins is exact for any bin spacing.
        reason: Why the peak is not interpolated; empty otherwise.
        worst_case_low: Largest share by which the bin amplitude of a
            single line can fall short of the line (0.18 for the Hamming
            window, 0.15 for the Hann window).
        leakage_bound: Bound of what the sidelobes of ONE stronger line can
            put in the peak bin, in the signal's unit: the largest such
            bound among the stronger lines, when it exceeds
            ``AMPLITUDE_TOLERANCE`` of *bin_amplitude*, and 0 otherwise.
            Several lines together can put more than any one of them. For
            a ``"sidelobe"``, the bound of the line it is attributed to.
        stronger_line_hz: Frequency of the stronger line the status or
            *leakage_bound* refers to; ``None`` without one.
        ratio_to_mean: Amplitude over the mean of the envelope, for the
            lines of an envelope spectrum that have one; ``None`` otherwise.
    """

    bin_index: int
    bin_frequency_hz: float
    bin_amplitude: float
    status: str
    frequency_hz: float
    amplitude: float
    position_bins: float
    reason: str
    worst_case_low: float
    leakage_bound: float
    stronger_line_hz: Optional[float]
    ratio_to_mean: Optional[float] = None


def _offset_from_ratio(ratio: float, n: int, window: CosineWindow) -> Optional[float]:
    """Offset of a line from its peak bin, from the larger neighbour over the peak.

    For a line ``d`` bins from the peak bin, ``0 <= d <= 0.5``, the ratio is
    ``window_transform(1 - d) / window_transform(d)``, which grows with
    ``d`` from its value for a line on the bin to 1 midway between two
    bins. The offset is found by bisection.

    Returns:
        The offset in bins, or ``None`` when *ratio* is lower than a line on
        the bin gives by more than ``AMPLITUDE_TOLERANCE`` of the peak in
        each of the two bins.
    """

    def expected(offset: float) -> float:
        return window_transform(1.0 - offset, n, window) / window_transform(
            offset, n, window
        )

    on_bin = expected(0.0)
    if ratio < on_bin:
        if ratio >= on_bin - AMPLITUDE_TOLERANCE * (1.0 + on_bin):
            return 0.0
        return None
    low, high = 0.0, 0.5
    for _ in range(_BISECTION_STEPS):
        middle = 0.5 * (low + high)
        if expected(middle) < ratio:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _line_offset(
    values: np.ndarray, index: int, n: int, window: CosineWindow
) -> tuple[Optional[float], str]:
    """Signed offset of the line from peak bin *index*, or why there is none."""
    if index < MAIN_LOBE_BINS or index > values.size - 1 - MAIN_LOBE_BINS:
        return None, _REASON_EDGE
    peak = float(values[index])
    left, right = float(values[index - 1]), float(values[index + 1])
    # One stationary line: the peak bin is the largest, and the bins fall
    # away from it on both sides over the whole main lobe.
    one_line = (
        peak > 0.0
        and left <= peak
        and right <= peak
        and min(left, right) < peak
        and float(values[index - 2]) < left
        and float(values[index + 2]) < right
    )
    if one_line:
        offset = _offset_from_ratio(max(left, right) / peak, n, window)
        if offset is not None:
            return (offset if right >= left else -offset), ""
    return None, _REASON_SHAPE


def _leakage(
    bin_numbers: Any,
    positions: Any,
    amplitudes: Any,
    n: int,
    window: CosineWindow,
) -> np.ndarray:
    """Bound of what the sidelobes of one line put in one bin.

    For lines of *amplitudes* at *positions* (in bins) and the bins
    *bin_numbers*; the three broadcast against each other. A real line of
    amplitude ``A`` at ``p`` bins is two complex lines of amplitude
    ``A / 2``, at ``p`` and at ``-p``; each bin reads twice the positive
    half of the spectrum, so each contributes up to ``A`` times the
    sidelobe bound at its own distance.

    Each value bounds one line in one bin. Several lines together can put
    up to the sum of their bounds there.
    """
    bound: np.ndarray = amplitudes * (
        sidelobe_bound(bin_numbers - positions, n, window)
        + sidelobe_bound(bin_numbers + positions, n, window)
    )
    return bound


def _leakage_of_one(
    bin_number: float,
    position: float,
    amplitude: float,
    n: int,
    window: CosineWindow,
) -> float:
    """:func:`_leakage` of one line in one bin, in plain floating point.

    The figure a line is reported with: the same number whatever other
    lines or bins are evaluated with it.
    """
    return amplitude * (
        _sidelobe_bound_at(bin_number - position, n, window)
        + _sidelobe_bound_at(bin_number + position, n, window)
    )


def _read_line(
    values: np.ndarray,
    index: int,
    n: int,
    bin_hz: float,
    window: CosineWindow,
    amplitude_scale: float,
    first_bin: int,
    stronger: list[SpectralLine],
) -> SpectralLine:
    """Read the peak at *index*, given the stronger lines already read.

    The stronger lines are tested one at a time: the peak is unresolved
    within the main lobe of one of them, a sidelobe below
    ``SIDELOBE_MARGIN`` times the bound of one of them, and the leakage
    reported is the largest bound of one of them. No sum over lines enters.
    """
    bin_number = first_bin + index
    bin_frequency = bin_number * bin_hz
    bin_amplitude = float(values[index]) * amplitude_scale

    others = [other for other in stronger if other.status != LINE_SIDELOBE]
    leakage, leaker = 0.0, None
    unresolved_with, sidelobe_of, sidelobe_level = None, None, 0.0
    if others:
        positions = np.array([other.position_bins for other in others])
        near = np.abs(bin_number - positions) < MAIN_LOBE_BINS
        if near.any():
            unresolved_with = others[int(np.argmax(near))]
        far = np.flatnonzero(~near)
        if far.size:
            amplitudes = np.array([others[k].amplitude for k in far])
            bounds = _leakage(float(bin_number), positions[far], amplitudes, n, window)

            def bound_of(k: int) -> float:
                return _leakage_of_one(
                    float(bin_number),
                    float(positions[far[k]]),
                    float(amplitudes[k]),
                    n,
                    window,
                )

            top = int(np.argmax(bounds))
            if bounds[top] > 0.0:
                leakage, leaker = bound_of(top), others[far[top]]
            accounting = np.flatnonzero(bin_amplitude < SIDELOBE_MARGIN * bounds)
            if accounting.size:
                first = int(accounting[0])
                sidelobe_of, sidelobe_level = others[far[first]], bound_of(first)
    if leakage <= AMPLITUDE_TOLERANCE * bin_amplitude:
        # Below the accuracy the amplitude is stated to: not reported.
        leakage, leaker = 0.0, None

    status, reason = LINE_LOWER_BOUND, ""
    frequency, amplitude = bin_frequency, bin_amplitude
    position = float(bin_number)
    if unresolved_with is not None:
        status, leaker = LINE_UNRESOLVED, unresolved_with
    elif sidelobe_of is not None:
        status, leaker, leakage = LINE_SIDELOBE, sidelobe_of, sidelobe_level
    else:
        offset, reason = _line_offset(values, index, n, window)
        if offset is not None:
            status = LINE_INTERPOLATED
            position = bin_number + offset
            frequency = position * bin_hz
            amplitude = bin_amplitude / window_transform(offset, n, window)
    return SpectralLine(
        bin_index=int(index),
        bin_frequency_hz=float(bin_frequency),
        bin_amplitude=bin_amplitude,
        status=status,
        frequency_hz=float(frequency),
        amplitude=float(amplitude),
        position_bins=float(position),
        reason=reason,
        worst_case_low=1.0 - window_transform(0.5, n, window),
        leakage_bound=float(leakage),
        stronger_line_hz=None if leaker is None else leaker.frequency_hz,
    )


def _check_line_arguments(values: np.ndarray, n: int, bin_hz: float) -> np.ndarray:
    """The spectrum as a float array, or a ValueError naming what is wrong."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"A spectrum must be 1-D, got shape {values.shape}.")
    if n < 3:
        raise ValueError(f"The record must have at least 3 samples, got {n!r}.")
    if not bin_hz > 0:
        raise ValueError(f"The bin spacing must be positive, got {bin_hz!r} Hz.")
    return values


def estimate_lines(
    values: np.ndarray,
    peak_indices: np.ndarray,
    n: int,
    bin_hz: float,
    window: CosineWindow,
    amplitude_scale: float,
    first_bin: int = 1,
) -> list[SpectralLine]:
    """Read given peaks of a spectrum as lines of the signal.

    Amplitude and frequency of each line come from its peak bin and the
    larger of the two bins beside it: the interpolated discrete Fourier
    transform for cosine windows (Rife and Vincent 1970; Grandke 1983),
    here with the exact transform of the symmetric window
    (:func:`window_transform`). With ``r`` the larger neighbour over the
    peak, the line lies ``d`` bins from the peak bin, where
    ``window_transform(1 - d) / window_transform(d) = r``; its amplitude is
    the peak bin, corrected for the window gain, over
    ``window_transform(d)``, and its frequency ``(k +/- d)`` bins. For the
    Hann window and many samples this is ``d = (2 r - 1) / (r + 1)``.

    Conditions. The estimate describes one stationary line, narrower than a
    bin, whose main lobe (two bins each side) is clear of other lines, of
    0 Hz and of the end of the analyzed range. They are applied as follows,
    and a peak that fails one keeps its bin amplitude:

    - the peak has two analyzed bins on each side;
    - the peak bin is the largest of the five and the bins fall away from
      it on both sides (two lines closer than the main lobe, or a peak of
      noise, fail this);
    - the larger neighbour is not lower than a line on the bin gives, to
      within ``AMPLITUDE_TOLERANCE`` of the peak;
    - the peak is not within the main lobe of a stronger line
      (``"unresolved"``), nor below ``SIDELOBE_MARGIN`` times the sidelobes
      of one (``"sidelobe"``).

    What the conditions do not detect. Two lines closer than about two bins
    merge into one main lobe and are read as one line, which describes
    neither. A line whose frequency wanders over the record is spread over
    several bins: its peak reads lower than the line and lower still on a
    longer record. A maximum of broadband noise that has the shape of a
    line is read as one; its level tells it apart. Other lines, and the
    mirror image of the line itself about 0 Hz and the Nyquist frequency,
    add their sidelobes at the peak (:func:`sidelobe_bound`).
    ``leakage_bound`` reports what one stronger line of *peak_indices* can
    add: the largest bound among them, when it exceeds
    ``AMPLITUDE_TOLERANCE`` of the peak. It is not a sum: several lines
    together can add more than any one of them.

    Args:
        values: Spectrum on a uniform frequency axis, on any linear scale:
            :func:`amplitude_spectrum` or :func:`envelope_analysis_arrays`.
        peak_indices: Indices into *values* of the peaks to read.
        n: Number of samples of the windowed record.
        bin_hz: Bin spacing, ``fs / n`` (Hz).
        window: The window the spectrum was computed with.
        amplitude_scale: Factor from *values* to amplitudes corrected for
            the window gain: ``1 / hamming_coherent_gain(n)`` for
            :func:`amplitude_spectrum`, ``envelope_amplitude_scale(n)`` for
            the envelope spectrum.
        first_bin: FFT bin number of ``values[0]``; 1 for the two spectra
            above, which leave out the bin at 0 Hz.

    Returns:
        One :class:`SpectralLine` per index, in the order of *peak_indices*.

    Raises:
        ValueError: If *values* is not 1-D, *n* is below 3 or *bin_hz* is
            not positive.
    """
    values = _check_line_arguments(values, n, bin_hz)
    indices = [int(i) for i in peak_indices]
    # Strongest first (among equals, the lower frequency): each peak is read
    # against the lines stronger than it.
    by_strength = sorted(
        range(len(indices)), key=lambda k: (-values[indices[k]], indices[k])
    )
    lines: dict[int, SpectralLine] = {}
    stronger: list[SpectralLine] = []
    for k in by_strength:
        line = _read_line(
            values, indices[k], n, bin_hz, window, amplitude_scale, first_bin, stronger
        )
        lines[k] = line
        stronger.append(line)
    return [lines[k] for k in range(len(indices))]


def describe_line(line: SpectralLine, unit: Optional[str] = None) -> str:
    """One line of a spectrum as text, the same for every spectrum.

    Args:
        line: The line.
        unit: Declared unit of the signal, or ``None`` when none is
            declared.

    Returns:
        The amplitude and frequency of the line when it was interpolated;
        otherwise the largest bin and what it stands for. For a line of an
        envelope spectrum, also its ratio to the envelope mean.
    """

    def quantity(value: float) -> str:
        return f"{value:.4g} {unit}" if unit else f"{value:.4g} (unit not declared)"

    stronger = (
        "" if line.stronger_line_hz is None else f"{line.stronger_line_hz:.6g} Hz"
    )
    largest_bin = (
        f"largest bin {quantity(line.bin_amplitude)} at {line.bin_frequency_hz:.6g} Hz"
    )
    if line.status == LINE_INTERPOLATED:
        text = (
            f"line amplitude {quantity(line.amplitude)} at "
            f"{line.frequency_hz:.6g} Hz, interpolated between bins"
        )
        if line.leakage_bound > AMPLITUDE_TOLERANCE * line.bin_amplitude:
            text += (
                f"; the sidelobes of the stronger line at {stronger} can put up "
                f"to {quantity(line.leakage_bound)} in these bins"
            )
    elif line.status == LINE_UNRESOLVED:
        return (
            f"{largest_bin}, within two bins of the stronger line at {stronger}: "
            f"the two are not resolved and this value includes part of that line"
        )
    elif line.status == LINE_SIDELOBE:
        return (
            f"{largest_bin}, within the window sidelobes of the stronger line at "
            f"{stronger} (up to {quantity(line.leakage_bound)} there): not a "
            f"separate line"
        )
    else:
        text = (
            f"{largest_bin}, not interpolated ({line.reason}): for a single line "
            f"a lower bound that can be up to {100.0 * line.worst_case_low:.0f} % low"
        )
    if line.ratio_to_mean is not None:
        at_least = "" if line.status == LINE_INTERPOLATED else "at least "
        text += (
            f"; ratio of the line to the envelope mean {at_least}"
            f"{line.ratio_to_mean:.3g}"
        )
        if line.ratio_to_mean > 1.0:
            text += " (above 1: impulsive envelope, not a modulation depth)"
    return text
