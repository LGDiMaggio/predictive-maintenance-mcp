"""
Pure spectral analysis functions: amplitude spectrum, PSD, STFT, envelope.

No MCP dependency, no file I/O. Takes numpy arrays, returns arrays or dicts.
Suitable for direct testing and reuse across MCP tools, the diagnosis
pipeline and the asset ledger's health snapshot.

Two scales. :func:`amplitude_spectrum` and :func:`envelope_analysis_arrays`
return the spectra the line tests and the asset history read. Their values
are not corrected for the window: a sine of amplitude ``A`` on a bin reads
about ``0.54 A`` on the first, and a line of the second grows in proportion
to the number of samples. Both are sound wherever a line is compared with
the floor of its own spectrum, and both keep their scale so that stored
values stay comparable with new ones.

Beside them, :func:`find_spectral_lines` and :func:`estimate_lines` read
the peaks of either spectrum as lines of the signal: amplitude in the
signal's unit and frequency, interpolated between bins
(:class:`SpectralLine`). They read the two spectra and change neither.
"""

import logging
import math
from dataclasses import dataclass, replace
from typing import Any, Optional

import numpy as np
from scipy.fft import fft, fftfreq
from scipy.signal import welch, stft, hilbert, butter, sosfiltfilt, find_peaks

logger = logging.getLogger(__name__)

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

#: Candidates the line search draws first, per requested line; each later
#: draw is twice the one before. It sets the cost of the search, not its
#: result.
_HEAD_PER_LINE = 16

#: Lines above the analyzed range that the search evaluates for one peak of
#: the range, in the order of what they can put anywhere in the range,
#: before it turns to what they can put in the bin of that peak. Like the
#: next constant it sets the cost of the search, not its result.
_WALK_READS = 32

#: Peaks above the analyzed range kept in that order.
_WALK_BLOCK = 256


def select_leading_segment(
    signal: np.ndarray, fs: float, duration_s: Optional[float]
) -> np.ndarray:
    """Return the LEADING *duration_s* seconds of *signal*, deterministically.

    ``None`` returns the whole signal; so does a duration that covers it
    (never padded, never an error). This is the deterministic segment rule
    ``analyze_fft`` applies by default and the asset ledger's health
    snapshot uses for the 1x amplitude: the same samples for the same
    input, always, so two analyses of one file are comparable.

    Args:
        signal: 1D time-domain signal.
        fs: Sampling frequency (Hz).
        duration_s: Segment length in seconds, or ``None`` for the whole
            signal.

    Returns:
        A view of the first ``int(duration_s * fs)`` samples, or *signal*
        itself when it is not longer than that.

    Raises:
        ValueError: If *duration_s* is not positive.
    """
    if duration_s is None:
        return signal
    if duration_s <= 0:
        raise ValueError(
            f"duration_s must be positive, got {duration_s!r} — pass the segment "
            f"length in seconds, or None to analyze the whole signal."
        )
    n = int(duration_s * fs)
    if n >= len(signal):
        return signal
    return signal[:n]


def amplitude_spectrum(signal: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Single-sided amplitude spectrum: Hamming window, FFT, ``2|X|/N``.

    THE amplitude-spectrum core of the codebase, extracted from the three
    places that used to inline it (``analyze_fft``, the diagnosis pipeline's
    ``fft_summary`` and ``generate_fft_report``) so that the asset ledger's
    1x amplitude, the tool's peaks and the report's spectrum coincide by
    construction. The operation order is exactly the historical one
    (Hamming window, ``scipy.fft.fft``, positive frequencies only,
    ``2|X|/N``), so the numbers did not change;
    ``tests/fixtures/analyze_fft_golden.json`` pins them.

    A sinusoid of amplitude ``A`` sitting exactly on a bin reads about
    ``0.54 x A`` (the Hamming coherent gain): no gain correction is applied,
    deliberately, so every value stays comparable with every FFT amplitude
    the server ever reported. The shaft-order amplitude estimate and the
    1x amplitude of the asset history are computed on this scale.
    :func:`find_spectral_lines` reads the peaks of this spectrum as
    amplitudes in the signal's unit.

    Args:
        signal: 1D time-domain signal with at least 3 samples (so that at
            least one positive-frequency bin exists).
        fs: Sampling frequency (Hz), > 0.

    Returns:
        ``(frequencies, magnitudes)``: the positive frequencies in Hz (DC
        excluded) and the single-sided amplitudes in the signal's unit. Full
        arrays: callers returning data to an LLM must summarise first.

    Raises:
        ValueError: If *signal* is not 1-D with at least 3 samples, or *fs*
            is not positive.
    """
    signal = np.asarray(signal)
    if signal.ndim != 1 or signal.size < 3:
        raise ValueError(
            f"amplitude_spectrum needs a 1-D signal of at least 3 samples, got "
            f"shape {signal.shape} — pass the raw waveform or a longer segment."
        )
    if not fs > 0:
        raise ValueError(f"amplitude_spectrum needs fs > 0 Hz, got {fs!r}.")

    N = len(signal)

    # Apply Hamming window to reduce spectral leakage
    window = np.hamming(N)
    signal_windowed = signal * window

    fft_values = fft(signal_windowed)
    frequencies = fftfreq(N, 1 / fs)

    # Positive frequencies only (the DC bin, which must not be doubled, is
    # excluded by the strict inequality).
    positive_freq_idx = frequencies > 0
    frequencies = frequencies[positive_freq_idx]

    # Single-sided normalization: x2 for the energy of the negative
    # frequencies, /N for the FFT scaling.
    magnitudes = 2.0 * np.abs(fft_values[positive_freq_idx]) / N
    return frequencies, magnitudes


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
    bound = np.zeros_like(offsets)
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
    return amplitudes * (
        sidelobe_bound(bin_numbers - positions, n, window)
        + sidelobe_bound(bin_numbers + positions, n, window)
    )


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
        positions = np.array([other.frequency_hz for other in others]) / bin_hz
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
    if unresolved_with is not None:
        status, leaker = LINE_UNRESOLVED, unresolved_with
    elif sidelobe_of is not None:
        status, leaker, leakage = LINE_SIDELOBE, sidelobe_of, sidelobe_level
    else:
        offset, reason = _line_offset(values, index, n, window)
        if offset is not None:
            status = LINE_INTERPOLATED
            frequency = (bin_number + offset) * bin_hz
            amplitude = bin_amplitude / window_transform(offset, n, window)
    return SpectralLine(
        bin_index=int(index),
        bin_frequency_hz=float(bin_frequency),
        bin_amplitude=bin_amplitude,
        status=status,
        frequency_hz=float(frequency),
        amplitude=float(amplitude),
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


def _envelope_turn(window: CosineWindow) -> float:
    """Distance from a line, in bins, beyond which its sidelobe bound falls.

    For many samples the bound is ``|a0 - c x^2| / (a0 pi x (x^2 - 1))``,
    ``c = a0 - a1`` (:func:`sidelobe_bound`). With ``c = 0`` (Hann) it falls
    from the main lobe on. With ``c > 0`` (Hamming) it falls to zero at
    ``x^2 = a0 / c``, rises again and falls for good beyond the larger root
    of ``c x^4 - (3 a0 - c) x^2 + a0 = 0``: 4.35 bins for the Hamming
    window. One bin is added for the terms of order ``1 / n``.
    """
    c = window.a0 - window.a1
    if c <= 0.0:
        return float(MAIN_LOBE_BINS)
    b = 3.0 * window.a0 - c
    root = (b + math.sqrt(max(b * b - 4.0 * c * window.a0, 0.0))) / (2.0 * c)
    return max(float(MAIN_LOBE_BINS), math.sqrt(root) + 1.0)


def _crude_sidelobe_bound(
    offset_bins: np.ndarray, n: int, window: CosineWindow
) -> np.ndarray:
    """A bound of :func:`sidelobe_bound` that costs one division.

    With ``rho = n / (n - 1)``, each of the three terms ``1 / s`` of
    :func:`sidelobe_bound` is at most ``n / (2 (x - rho))`` for
    ``rho < x <= n / 2`` (``sin(t) >= 2 t / pi`` up to a quarter turn), so
    the bound is at most
    ``(a0 + a1 (1 + pi / (n - 1))) n / (2 (x - rho) (a0 n - a1))``. It falls
    as ``1 / x`` for any window, about 20 times above the Hamming sidelobes.

    Args:
        offset_bins: Distances from the line in bins, above ``rho`` and up
            to ``n / 2``.
        n: Number of samples of the window, at least 3.
        window: The window.
    """
    rho = n / (n - 1.0)
    scale = (
        (window.a0 + window.a1 * (1.0 + math.pi / (n - 1.0)))
        * n
        / (2.0 * (window.a0 * n - window.a1))
    )
    return scale / (offset_bins - rho)


def _range_is_below_nyquist(num_bins: int, n: int, first_bin: int) -> bool:
    """Whether the spectrum holds bins from 0 Hz to the Nyquist frequency only.

    The distances the two bounds below rest on hold for such a spectrum.
    """
    return first_bin >= 0 and first_bin + num_bins - 0.5 <= n / 2.0


def _bound_into_the_range(
    peaks: np.ndarray,
    peak_values: np.ndarray,
    last_analyzed: int,
    floor: float,
    num_bins: int,
    n: int,
    window: CosineWindow,
    amplitude_scale: float,
    first_bin: int,
) -> np.ndarray:
    """Upper bound of what each peak above the range can put anywhere in it.

    Taken before the peak is read, as ``2 U E(d)``:

    - ``U``, the peak bin over the reading of a line half a bin away
      (:func:`window_transform` at 0.5): no reading of the peak, on the bin
      or interpolated, is larger;
    - ``d``, the distance from the last analyzed bin to the peak bin, less
      half a bin: the line lies within half a bin of its peak bin, so it
      and its mirror images about 0 Hz and the Nyquist frequency are at
      least ``d`` bins from every bin of the range;
    - ``E(d)``, the largest value of :func:`sidelobe_bound` from ``d``
      outwards; the factor 2 stands for the line and its mirror image.

    Nearer to the range than :func:`_envelope_turn` the bound is infinite.
    Beyond it :func:`sidelobe_bound` falls with the distance, so ``E(d)`` is
    its value at ``d`` (a running maximum from the far end guards it against
    rounding). It is computed only where :func:`_crude_sidelobe_bound` gives
    more than *floor*; elsewhere the value returned is that cruder bound.
    For a spectrum that passes the Nyquist frequency every bound is
    infinite.

    Args:
        peaks: Indices of the peaks above the range, ascending.
        peak_values: Their values in the spectrum.
        last_analyzed: Index of the last analyzed bin.
        floor: Value at or below which a bound need not be exact.
        num_bins: Number of bins of the spectrum.
        n: Number of samples of the windowed record.
        window: The window.
        amplitude_scale: Factor from spectrum values to amplitudes.
        first_bin: FFT bin number of the first bin of the spectrum.

    Returns:
        One bound per peak, in the signal's unit.
    """
    bound = np.full(peaks.size, np.inf)
    if not _range_is_below_nyquist(num_bins, n, first_bin):
        return bound
    distance = (peaks - last_analyzed) - 0.5
    reading = peak_values * (2.0 * amplitude_scale / window_transform(0.5, n, window))
    far = np.flatnonzero(distance >= _envelope_turn(window))
    bound[far] = reading[far] * _crude_sidelobe_bound(distance[far], n, window)
    close = far[bound[far] > floor]
    if close.size:
        envelope = sidelobe_bound(distance[close], n, window)
        envelope = np.maximum.accumulate(envelope[::-1])[::-1]
        bound[close] = reading[close] * envelope
    return bound


def _bound_at_a_bin(
    peaks: np.ndarray,
    peak_values: np.ndarray,
    index: int,
    floor: float,
    num_bins: int,
    n: int,
    window: CosineWindow,
    amplitude_scale: float,
    first_bin: int,
) -> np.ndarray:
    """Upper bound of what each peak above the range can put in one bin.

    As :func:`_bound_into_the_range`, with the distances to the bin at
    *index* in place of the distance to the end of the range:
    ``U (E(x) + E(y))``, where ``x`` is the distance from the bin to the
    peak bin and ``y`` the distance from the bin to the nearer mirror image
    of the peak, each less half a bin. It is infinite where either distance
    is below :func:`_envelope_turn`, exact where the cruder bound exceeds
    *floor*, and that cruder bound elsewhere. Past the turn the sidelobe
    bound falls by more over half a bin than rounding can move it, so no
    running maximum is needed here.

    Args:
        peaks: Indices of peaks above the range.
        peak_values: Their values in the spectrum.
        index: Index of the bin, inside the analyzed range.
        floor: Value at or below which a bound need not be exact.
        num_bins: Number of bins of the spectrum.
        n: Number of samples of the windowed record.
        window: The window.
        amplitude_scale: Factor from spectrum values to amplitudes.
        first_bin: FFT bin number of the first bin of the spectrum.

    Returns:
        One bound per peak, in the signal's unit.
    """
    bound = np.full(peaks.size, np.inf)
    if not _range_is_below_nyquist(num_bins, n, first_bin):
        return bound
    direct = (peaks - index) - 0.5
    total = peaks + (index + 2.0 * first_bin)
    mirror = np.minimum(total, n - total) - 0.5
    reading = peak_values * (amplitude_scale / window_transform(0.5, n, window))
    turn = _envelope_turn(window)
    far = np.flatnonzero((direct >= turn) & (mirror >= turn))
    bound[far] = reading[far] * (
        _crude_sidelobe_bound(direct[far], n, window)
        + _crude_sidelobe_bound(mirror[far], n, window)
    )
    close = far[bound[far] > floor]
    if close.size:
        bound[close] = reading[close] * (
            sidelobe_bound(direct[close], n, window)
            + sidelobe_bound(mirror[close], n, window)
        )
    return bound


class _LinesAboveTheRange:
    """The peaks above the analyzed range, read only as far as they matter.

    A peak of the range needs, of the lines above the range that are
    stronger than it, three things: whether one of them is within its main
    lobe, whether twice the bound of one of them reaches it, and the largest
    bound of one of them when that exceeds ``AMPLITUDE_TOLERANCE`` of the
    peak. All three follow from the lines near the range and from the one
    line that can put most into the bin of the peak. Finding that line does
    not take reading every line: a bound taken before reading says how much
    a line can put there at most, the lines are read in descending order of
    that bound, and the reading stops at the first line whose bound is not
    above the largest amount found so far, or not above
    ``AMPLITUDE_TOLERANCE`` of the peak. No line left unread can then put
    more into the bin than the largest found, nor enough for a note, nor
    half the peak; and a line within :func:`_envelope_turn` of the range
    has an infinite bound and is always read. The lines listed are
    therefore, in every field, those of a search that reads every stronger
    peak above the range.

    The order is first that of :func:`_bound_into_the_range`, the same for
    every peak of the range. It is loose for a peak far from the end of the
    range, so after ``_WALK_READS`` lines, or at the end of the
    ``_WALK_BLOCK`` peaks kept in that order, the search turns once to
    :func:`_bound_at_a_bin` for the peaks not yet evaluated. That bound is
    also never below what the line puts in the bin, so the same stopping
    rule leaves the result unchanged.

    A line is read from its own bins, whatever stands beside it, and once:
    a reading does not depend on the peak of the range it is read for.
    """

    def __init__(
        self,
        values: np.ndarray,
        peaks: np.ndarray,
        peak_values: np.ndarray,
        last_analyzed: int,
        smallest_inside: float,
        n: int,
        bin_hz: float,
        window: CosineWindow,
        amplitude_scale: float,
        first_bin: int,
    ) -> None:
        self._values = values
        self._geometry = (values.size, n, window, amplitude_scale, first_bin)
        self._bin_hz = bin_hz
        # A peak that can put no more than this anywhere in the range is
        # below the note threshold of every peak of the range.
        floor = AMPLITUDE_TOLERANCE * smallest_inside
        bound = _bound_into_the_range(
            peaks, peak_values, last_analyzed, floor, *self._geometry
        )
        needed = bound > floor
        self._peaks = peaks[needed]
        self._peak_values = peak_values[needed]
        self._bound = bound[needed]
        size = self._bound.size
        self._block_is_all = size <= _WALK_BLOCK
        top = np.arange(size)
        if not self._block_is_all:
            top = np.argpartition(self._bound, size - _WALK_BLOCK)[size - _WALK_BLOCK :]
        self._block = top[np.argsort(-self._bound[top], kind="stable")]
        self._read: dict[int, SpectralLine] = {}

    def for_peak(
        self, index: int, value: float
    ) -> tuple[list[SpectralLine], float, list[SpectralLine]]:
        """The lines above the range that matter to the peak at *index*.

        Args:
            index: Index of a peak of the analyzed range.
            value: Its value in the spectrum.

        Returns:
            The lines evaluated for the peak, the largest amount one of
            them can put in its bin (0 without one), and those of them read
            for the first time in this call.
        """
        num_bins, n, window, amplitude_scale, first_bin = self._geometry
        bin_number = float(first_bin + index)
        note = AMPLITUDE_TOLERANCE * value * amplitude_scale
        evaluated: list[SpectralLine] = []
        new: list[SpectralLine] = []
        visited: list[int] = []
        largest = 0.0

        def evaluate(k: int) -> float:
            line = self._read.get(k)
            if line is None:
                line = _read_line(
                    self._values,
                    int(self._peaks[k]),
                    n,
                    self._bin_hz,
                    window,
                    amplitude_scale,
                    first_bin,
                    [],
                )
                self._read[k] = line
                new.append(line)
            evaluated.append(line)
            visited.append(k)
            return _leakage_of_one(
                bin_number,
                line.frequency_hz / self._bin_hz,
                line.amplitude,
                n,
                window,
            )

        finished = self._block_is_all
        for k in self._block.tolist():
            if self._bound[k] <= max(largest, note):
                finished = True
                break
            if self._peak_values[k] <= value:
                continue
            if len(visited) >= _WALK_READS:
                finished = False
                break
            largest = max(largest, evaluate(k))
        if not finished:
            floor = max(largest, note)
            rest = (self._bound > floor) & (self._peak_values > value)
            rest[visited] = False
            rest = np.flatnonzero(rest)
            at_the_bin = _bound_at_a_bin(
                self._peaks[rest],
                self._peak_values[rest],
                index,
                floor,
                *self._geometry,
            )
            above = at_the_bin > floor
            rest, at_the_bin = rest[above], at_the_bin[above]
            for j in np.argsort(-at_the_bin, kind="stable").tolist():
                if at_the_bin[j] <= max(largest, note):
                    break
                largest = max(largest, evaluate(int(rest[j])))
        return evaluated, largest, new


def find_spectral_lines(
    values: np.ndarray,
    num_lines: int,
    n: int,
    bin_hz: float,
    window: CosineWindow,
    amplitude_scale: float,
    first_bin: int = 1,
    analyzed_bins: Optional[int] = None,
) -> list[SpectralLine]:
    """The strongest lines of a spectrum, each read once.

    A peak is a bin above both its neighbours, and both must lie inside the
    analyzed range: its first and its last bin are never peaks. The skirt
    of a constant offset next to 0 Hz and the skirt of a line just above
    the end of the range rise towards a bin outside the range and are not
    peaks. A run of equal bins above both its sides is one peak, at its
    middle. A local maximum below ``PEAK_FLOOR_RATIO`` times the strongest
    is numerical residue and is not a peak.

    The largest bins of a spectrum are not its peaks: the window spreads
    one line over adjacent bins, and its sidelobes are local maxima too.
    Peaks are taken strongest first, and a local maximum is attributed to a
    stronger line, and not listed, when it is outside the main lobe of that
    line and reads below ``SIDELOBE_MARGIN`` times the bound of its
    sidelobes there (:func:`sidelobe_bound`, for the line and for its
    mirror image). A local maximum inside the main lobe of a stronger line
    is listed, as ``"unresolved"``: one stationary line has no second
    maximum there.

    When the analyzed range is the lower part of the spectrum
    (*analyzed_bins*), the peaks above it are not listed and do not count
    towards *num_lines*. A peak of the range is tested against every
    stronger peak above the range as against a stronger line of the range:
    it is attributed to it, unresolved with it, or carries its leakage.
    Each peak above the range stands for a line read from its own bins,
    whatever other line stands beside it. Of these lines the search reads
    those near the range and, for each peak of the range, the ones that can
    put most into its bin, until no line left unread can put more there
    than the largest amount found, or enough for a note. The lines listed
    are those of a search that reads every one.

    Each listed peak is read as :func:`estimate_lines` reads it, and the
    same conditions apply. Only the peaks taken are interpolated. The cost
    grows with the square of the lines listed: it suits a list of tens of
    lines, not of thousands.

    Args:
        values: Spectrum on a uniform frequency axis, on any linear scale.
        num_lines: Largest number of lines to return, at least 1.
        n: Number of samples of the windowed record.
        bin_hz: Bin spacing, ``fs / n`` (Hz).
        window: The window the spectrum was computed with.
        amplitude_scale: Factor from *values* to amplitudes corrected for
            the window gain.
        first_bin: FFT bin number of ``values[0]``.
        analyzed_bins: Number of leading bins of *values* that make the
            analyzed range; ``None`` for all of them.

    Returns:
        Up to *num_lines* lines of the analyzed range, sorted by frequency.
        Fewer when it has fewer peaks; none for a spectrum without an
        interior maximum (zeros, a constant, a monotonic skirt).

    Raises:
        ValueError: If *values* is not 1-D, *n* is below 3, *bin_hz* is not
            positive, *num_lines* is below 1 or *analyzed_bins* is not
            between 0 and the number of bins.
    """
    values = _check_line_arguments(values, n, bin_hz)
    if num_lines < 1:
        raise ValueError(f"num_lines must be at least 1, got {num_lines!r}.")
    stop = values.size if analyzed_bins is None else int(analyzed_bins)
    if not 0 <= stop <= values.size:
        raise ValueError(
            f"analyzed_bins must lie between 0 and the {values.size} bins of the "
            f"spectrum, got {analyzed_bins!r}."
        )
    analyzed = values[:stop]

    pool = find_peaks(values)[0]
    pool_values = values[pool]
    if pool.size:
        floor = PEAK_FLOOR_RATIO * float(np.max(pool_values))
        kept = (pool_values > 0.0) & (pool_values >= floor)
        pool, pool_values = pool[kept], pool_values[kept]

    # A peak of the analyzed range has both neighbours inside it: its index
    # is below the last analyzed bin. The pool is in ascending order, so the
    # peaks of the range come first; the others are read only as far as a
    # peak of the range needs them.
    split = int(np.searchsorted(pool, stop - 1))
    if split == 0:
        return []
    above = None
    if split < pool.size:
        above = _LinesAboveTheRange(
            values,
            pool[split:],
            pool_values[split:],
            stop - 1,
            float(np.min(pool_values[:split])) * amplitude_scale,
            n,
            bin_hz,
            window,
            amplitude_scale,
            first_bin,
        )
        pool, pool_values = pool[:split], pool_values[:split]

    def strength(line: SpectralLine) -> tuple[float, int]:
        return -float(values[line.bin_index]), line.bin_index

    def unexplained(candidates: np.ndarray, sources: list[SpectralLine]) -> np.ndarray:
        """The candidates the sidelobes of no line of *sources* account for."""
        if not candidates.size or not sources:
            return candidates
        bin_numbers = candidates + float(first_bin)
        positions = np.array([line.frequency_hz for line in sources]) / bin_hz
        strengths = np.array([line.amplitude for line in sources])
        largest = np.zeros(candidates.size)
        step = max(1, 1_000_000 // candidates.size)
        for first in range(0, len(sources), step):
            bound = _leakage(
                bin_numbers,
                positions[first : first + step, np.newaxis],
                strengths[first : first + step, np.newaxis],
                n,
                window,
            )
            np.maximum(largest, bound.max(axis=0), out=largest)
        keep = values[candidates] * amplitude_scale >= SIDELOBE_MARGIN * largest
        return candidates[keep]

    # The strongest candidates are read first, a head at a time. A head is
    # tested against the lines read so far when it is drawn from the pool,
    # and against each line read from it; the candidates left in the pool
    # are tested only if they are drawn. A candidate is thus read only if no
    # line read before it accounts for it, strongest first and among equals
    # the lower bin, with the result of testing every candidate in turn.
    # This keeps a long record with a noise floor to the candidates drawn.
    # Each head is twice the one before, so that a pool one strong line
    # accounts for is drawn in a few steps. Every line read is stronger than
    # the candidates still in the head and in the pool, a line above the
    # range included: it is read for a candidate it is stronger than.
    head_size = _HEAD_PER_LINE * num_lines
    sources: list[SpectralLine] = []  # every line read, above the range too
    listed: list[SpectralLine] = []  # those inside the analyzed range
    while pool.size and len(listed) < num_lines:
        if pool.size > head_size:
            cut = np.partition(pool_values, pool.size - head_size)[
                pool.size - head_size
            ]
            below = pool_values < cut
            head = pool[pool_values >= cut]
            pool, pool_values = pool[below], pool_values[below]
        else:
            head, pool, pool_values = pool, pool[:0], pool_values[:0]
        head = unexplained(head, sources)
        while head.size and len(listed) < num_lines:
            index = int(head[np.argmax(values[head])])
            head = head[head != index]
            stronger = listed
            if above is not None:
                evaluated, largest, new = above.for_peak(index, float(values[index]))
                if new:
                    sources.extend(new)
                    head = unexplained(head, new)
                if float(values[index]) * amplitude_scale < SIDELOBE_MARGIN * largest:
                    # Within the sidelobes of a line above the range.
                    continue
                stronger = sorted(listed + evaluated, key=strength)
            # Read from the analyzed bins alone.
            line = _read_line(
                analyzed, index, n, bin_hz, window, amplitude_scale, first_bin, stronger
            )
            sources.append(line)
            listed.append(line)
            head = unexplained(head, [line])
        head_size *= 2
    return sorted(listed, key=lambda line: line.bin_index)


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


def amplitude_near_frequency(
    freqs: np.ndarray, mags: np.ndarray, target_hz: float, tolerance_pct: float
) -> dict[str, Any]:
    """Largest amplitude within ``target_hz`` +/- ``tolerance_pct`` percent.

    Pure helper shared by the asset ledger's health snapshot: the 1x
    amplitude on :func:`amplitude_spectrum` and the envelope amplitude at
    every tested bearing line on :func:`envelope_spectrum_arrays`. It
    searches BINS, not detected peaks, so the value exists in every
    spectrum, also when nothing stands out: the emergence of a line over a
    sequence of measurements is trendable from the first snapshot.

    Args:
        freqs: Frequency axis (Hz), any order.
        mags: Amplitudes aligned with *freqs*.
        target_hz: Centre of the search window (Hz), > 0.
        tolerance_pct: Half-width of the window in percent of *target_hz*,
            >= 0.

    Returns:
        Dict with ``target_hz``, ``amplitude`` (the maximum amplitude among
        the bins inside the window), ``frequency_hz`` (where that maximum
        sits), ``tolerance_pct`` and ``bins_searched``. When NO bin falls
        inside the window (frequency resolution coarser than the window, or
        a target beyond the axis) ``amplitude`` is ``0.0`` and
        ``frequency_hz`` is ``None`` with ``bins_searched == 0`` saying why:
        the absence of a bin is reported as such, never raised and never
        replaced by the nearest bin outside the window.

    Raises:
        ValueError: If *target_hz* is not positive, *tolerance_pct* is
            negative, or the two arrays are not 1-D of the same length.
    """
    freqs = np.asarray(freqs, dtype=float)
    mags = np.asarray(mags, dtype=float)
    if freqs.ndim != 1 or freqs.shape != mags.shape:
        raise ValueError(
            f"freqs and mags must be 1-D arrays of the same length, got shapes "
            f"{freqs.shape} and {mags.shape}."
        )
    if not target_hz > 0:
        raise ValueError(f"target_hz must be positive, got {target_hz!r}.")
    if not tolerance_pct >= 0:
        raise ValueError(f"tolerance_pct must be >= 0, got {tolerance_pct!r}.")

    half_width = target_hz * tolerance_pct / 100.0
    inside = np.flatnonzero(np.abs(freqs - target_hz) <= half_width)
    if inside.size == 0:
        return {
            "target_hz": float(target_hz),
            "amplitude": 0.0,
            "frequency_hz": None,
            "tolerance_pct": float(tolerance_pct),
            "bins_searched": 0,
        }
    best = inside[int(np.argmax(mags[inside]))]
    return {
        "target_hz": float(target_hz),
        "amplitude": float(mags[best]),
        "frequency_hz": float(freqs[best]),
        "tolerance_pct": float(tolerance_pct),
        "bins_searched": int(inside.size),
    }


def compute_psd(
    signal: np.ndarray,
    fs: float,
    nperseg: int = 256,
    noverlap: int = 128,
    window: str = "hann",
    num_peaks: int = 20,
) -> dict:
    """Compute Power Spectral Density using Welch's method.

    Args:
        signal: 1D time-domain signal.
        fs: Sampling frequency (Hz).
        nperseg: Samples per FFT segment.
        noverlap: Overlap between segments.
        window: Window function name.
        num_peaks: Number of top peaks to return.

    Returns:
        Dict with keys: top_peaks, total_power, freq_range_hz,
        frequency_resolution, num_freq_bins, and nperseg and noverlap (the
        segment length and overlap actually used, after the reductions
        below).
    """
    if nperseg > len(signal):
        nperseg = len(signal)
    if noverlap >= nperseg:
        noverlap = nperseg // 2

    freqs, pxx = welch(signal, fs=fs, nperseg=nperseg, noverlap=noverlap, window=window)

    # Total integrated power
    total_power = float(np.trapezoid(pxx, freqs))

    # Peak detection
    pxx_db = 10 * np.log10(np.maximum(pxx / np.max(pxx), 1e-12))
    freq_res = freqs[1] - freqs[0] if len(freqs) > 1 else fs / nperseg
    min_dist = max(1, int(1.0 / freq_res))

    peak_idx, _ = find_peaks(pxx_db, distance=min_dist, prominence=3)

    if len(peak_idx) == 0:
        peak_idx = np.argsort(pxx)[::-1][:num_peaks]

    # Sort by power and take top N
    sorted_by_power = peak_idx[np.argsort(pxx[peak_idx])[::-1]]
    top_idx = sorted_by_power[:num_peaks]
    top_idx = np.sort(top_idx)  # re-sort by frequency

    max_pxx = float(np.max(pxx)) if np.max(pxx) > 0 else 1e-12
    top_peaks = []
    for i in top_idx:
        mag = float(pxx[i])
        mag_db = float(10 * np.log10(max(mag, 1e-12) / max_pxx))
        top_peaks.append(
            {
                "frequency_hz": round(float(freqs[i]), 3),
                "magnitude": round(mag, 8),
                "magnitude_db": round(mag_db, 2),
                "note": "",
            }
        )

    return {
        "top_peaks": top_peaks,
        "total_power": round(total_power, 6),
        "freq_range_hz": [round(float(freqs[0]), 3), round(float(freqs[-1]), 3)],
        "frequency_resolution": round(float(freq_res), 4),
        "num_freq_bins": len(freqs),
        "nperseg": int(nperseg),
        "noverlap": int(noverlap),
    }


def compute_stft_spectrogram(
    signal: np.ndarray,
    fs: float,
    nperseg: int = 256,
    noverlap: int = 128,
    window: str = "hann",
) -> dict:
    """Compute STFT spectrogram and return summary statistics.

    Returns a compact summary (no full 2D array) suitable for LLM consumption.

    Args:
        signal: 1D time-domain signal.
        fs: Sampling frequency (Hz).
        nperseg: Samples per STFT segment.
        noverlap: Overlap between segments.
        window: Window function name.

    Returns:
        Dict with summary: time/freq bin counts, max power location,
        energy per frequency band, and nperseg and noverlap (the segment
        length and overlap actually used, after the reductions below).
    """
    if nperseg > len(signal):
        nperseg = len(signal)
    if noverlap >= nperseg:
        noverlap = nperseg // 2

    f, t, Zxx = stft(signal, fs=fs, nperseg=nperseg, noverlap=noverlap, window=window)
    power = np.abs(Zxx) ** 2

    # Find location of maximum power
    max_idx = np.unravel_index(np.argmax(power), power.shape)
    max_power_freq = float(f[max_idx[0]])
    max_power_time = float(t[max_idx[1]])

    # Energy per frequency band
    bands = [
        ("0-100 Hz", 0, 100),
        ("100-500 Hz", 100, 500),
        ("500-2000 Hz", 500, 2000),
        ("2000-5000 Hz", 2000, 5000),
        ("5000+ Hz", 5000, fs / 2),
    ]
    energy_per_band = []
    for label, lo, hi in bands:
        mask = (f >= lo) & (f < hi)
        if np.any(mask):
            band_energy = float(np.sum(power[mask, :]))
            energy_per_band.append({"band": label, "energy": round(band_energy, 6)})

    return {
        "num_time_bins": len(t),
        "num_freq_bins": len(f),
        "freq_range_hz": [round(float(f[0]), 3), round(float(f[-1]), 3)],
        "time_range_s": [round(float(t[0]), 4), round(float(t[-1]), 4)],
        "max_power_freq_hz": round(max_power_freq, 3),
        "max_power_time_s": round(max_power_time, 4),
        "energy_per_band": energy_per_band,
        "nperseg": int(nperseg),
        "noverlap": int(noverlap),
    }


def validate_bandpass_band(filter_low: float, filter_high: float, fs: float) -> None:
    """Validate a bandpass band against the signal's Nyquist limit, or raise.

    Single band-validation path for every envelope/bandpass consumer.
    An invalid band is ALWAYS a ValueError — it is never silently clamped
    to a different band than the one requested (audit 2.8: the old clamp
    could quietly fall back to a quasi-full-band analysis).

    Args:
        filter_low: Requested lower band edge (Hz).
        filter_high: Requested upper band edge (Hz).
        fs: Sampling frequency (Hz).

    Raises:
        ValueError: If filter_low <= 0, filter_high <= filter_low, or
            filter_high exceeds the Nyquist frequency fs/2.
    """
    nyquist = fs / 2.0
    if filter_low <= 0:
        raise ValueError(
            f"Invalid bandpass band: filter_low={filter_low:g} Hz must be "
            f"positive — pass a lower edge above 0 Hz (e.g. 500 Hz for "
            f"bearing envelope analysis)."
        )
    if filter_high <= filter_low:
        raise ValueError(
            f"Invalid bandpass band: filter_high={filter_high:g} Hz must be "
            f"greater than filter_low={filter_low:g} Hz — re-specify the "
            f"band edges in (low, high) order."
        )
    if filter_high > nyquist:
        raise ValueError(
            f"Invalid bandpass band: filter_high={filter_high:g} Hz exceeds "
            f"the Nyquist frequency {nyquist:g} Hz of this signal "
            f"(fs={fs:g} Hz) — choose filter_high <= {nyquist:g} Hz or "
            f"re-acquire at a higher sampling rate. The band is never "
            f"clamped silently."
        )


def resolve_envelope_band(
    fs: float, frequency_range: Optional[tuple[float, float]] = None
) -> tuple[float, float]:
    """Resolve and validate the envelope bandpass band.

    Args:
        fs: Sampling frequency (Hz).
        frequency_range: Explicit band, or ``None`` for the fs-aware default.

    Returns:
        The (low, high) band edges in Hz.

    Raises:
        ValueError: If the band is invalid for this sampling rate, or the
            default band is empty (fs <= 1002 Hz).
    """
    nyquist = fs / 2.0
    if frequency_range is None:
        # fs-AWARE DEFAULT. Cap the upper edge just below Nyquist so the
        # band never exceeds a low-fs signal's Nyquist. This clamp is a
        # NO-OP at fs=10000 Hz (5000 -> nyquist-1 = 4999), the exact edge
        # the historical (500, 5000) default already resolved to.
        band_low, band_high = 500.0, min(5000.0, nyquist - 1.0)
        if band_high <= band_low:
            raise ValueError(
                f"At fs={fs:g} Hz the default envelope band, from 500 Hz to just "
                f"below the Nyquist frequency ({nyquist:g} Hz), is empty, so no "
                f"envelope spectrum can be computed. Re-acquire the signal at a "
                f"higher sampling rate, then re-run the analysis. The default "
                f"envelope band runs from 500 Hz to just below half the sampling "
                f"rate: it is empty at 1002 Hz or less, and it reaches its full "
                f"width, 500 to 5000 Hz, only above 10 kHz."
            )
    else:
        # An EXPLICIT band is honored verbatim (fail loud, never clamp).
        band_low, band_high = float(frequency_range[0]), float(frequency_range[1])

    # Single validation path. The explicit band is checked as requested (an
    # upper edge above Nyquist is a hard error).
    validate_bandpass_band(band_low, band_high, fs)
    return band_low, band_high


def envelope_spectrum_arrays(
    signal: np.ndarray,
    fs: float,
    frequency_range: Optional[tuple[float, float]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the envelope spectrum and return its full arrays.

    Extracted so that anything drawing the envelope spectrum draws the SAME
    one the bearing fault matching consumed. A figure computed by a second,
    subtly different route can show a peak the verdict never saw — and a
    figure that disagrees with the verdict it illustrates is worse than no
    figure at all.

    Args:
        signal: 1D time-domain signal.
        fs: Sampling frequency (Hz).
        frequency_range: Bandpass band (low, high) in Hz. ``None`` resolves
            to the fs-aware default described in
            :func:`compute_envelope_spectrum`.

    Returns:
        Tuple of (positive frequencies, magnitudes) — full arrays, not a
        summary. Callers returning data to an LLM must summarise first.
        The magnitudes are on the scale of
        :func:`envelope_analysis_arrays`, which grows with the record
        length; :func:`estimate_lines` reads its peaks as amplitudes.

    Raises:
        ValueError: If the requested or resolved band is invalid for this
            sampling rate.
    """
    _, _, freqs, mags = envelope_analysis_arrays(signal, fs, frequency_range)
    return freqs, mags


def envelope_analysis_arrays(
    signal: np.ndarray,
    fs: float,
    frequency_range: Optional[tuple[float, float]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Band-pass filter, envelope and envelope spectrum of one signal, in one pass.

    The computation of :func:`envelope_spectrum_arrays`, which returns only
    the last two arrays. A caller that also shows the filtered signal and
    its envelope (the envelope report) takes all four from this single pass,
    so its time-domain view and its spectrum come from the same filter, and
    it can hand the spectrum to the bearing line test instead of computing it
    again.

    Scale of the magnitudes: the absolute value of the FFT of the
    mean-removed, Hann-windowed envelope, with no normalization. A line of
    given amplitude therefore reads in proportion to the number of samples
    (ten times the record, ten times the value), in no physical unit. The
    bearing line test divides a line by the floor of the same spectrum, so
    the scale cancels, and the asset history stores values on this scale.
    Times :func:`envelope_amplitude_scale`, a value is the amplitude, in the
    signal's unit, of an oscillation of the envelope that sits on that bin;
    :func:`estimate_lines` reads a peak wherever it falls between bins.

    Args:
        signal: 1D time-domain signal.
        fs: Sampling frequency (Hz).
        frequency_range: Bandpass band (low, high) in Hz. ``None`` resolves
            to the fs-aware default described in
            :func:`compute_envelope_spectrum`.

    Returns:
        Tuple of (band-pass filtered signal, envelope, positive envelope
        spectrum frequencies, envelope spectrum magnitudes). Full arrays,
        not a summary: callers returning data to an LLM must summarise first.

    Raises:
        ValueError: If the requested or resolved band is invalid for this
            sampling rate.
    """
    nyquist = fs / 2.0
    band_low, band_high = resolve_envelope_band(fs, frequency_range)

    low = band_low / nyquist
    # A digital filter corner cannot sit exactly AT Nyquist: an upper edge
    # equal to Nyquist is realized 1 Hz below it (same realization the
    # pre-U9 code used). Edges ABOVE Nyquist were already rejected — this
    # is filter realizability, not a band clamp.
    high = min(band_high, nyquist - 1.0) / nyquist

    # Bandpass filter (Butterworth, 4th order, SOS for numerical stability)
    sos = butter(4, [low, high], btype="band", output="sos")
    filtered = sosfiltfilt(sos, signal)

    # Hilbert transform -> envelope
    analytic = hilbert(filtered)
    envelope = np.abs(analytic)

    # INTENTIONAL CHANGE (U9, audit 2.8): subtract the envelope mean and
    # apply a Hann window BEFORE the FFT. The envelope is strictly
    # positive, so its mean is a large DC component whose leakage skirt
    # (rectangular window) buried exactly the low-frequency FTF zone.
    N = len(envelope)
    envelope_ac = (envelope - np.mean(envelope)) * np.hanning(N)

    env_fft = fft(envelope_ac)
    env_freqs = fftfreq(N, 1 / fs)

    pos_mask = env_freqs > 0
    return filtered, envelope, env_freqs[pos_mask], np.abs(env_fft[pos_mask])


def envelope_amplitude_scale(n: int) -> float:
    """Factor from envelope spectrum magnitudes to envelope amplitudes.

    :func:`envelope_analysis_arrays` windows the *n*-sample envelope with
    ``numpy.hanning(n)``, whose samples sum to ``(n - 1) / 2``. An
    oscillation of amplitude ``a`` on a bin reads ``a x sum(w) / 2`` there,
    so its amplitude is the magnitude times ``2 / sum(w) = 4 / (n - 1)``.
    An oscillation between two bins reads less at its largest bin;
    :func:`estimate_lines` interpolates it.

    Args:
        n: Number of samples of the envelope, at least 3.

    Returns:
        ``4 / (n - 1)``.

    Raises:
        ValueError: If *n* is below 3.
    """
    if n < 3:
        raise ValueError(
            f"envelope_amplitude_scale needs an envelope of at least 3 samples, "
            f"got {n!r}."
        )
    return 4.0 / (n - 1)


def _envelope_peak_indices(
    env_mags: np.ndarray, freq_res: float, num_peaks: int
) -> np.ndarray:
    """Indices of the peaks :func:`envelope_top_peaks` lists, by frequency.

    An empty array for a spectrum whose largest value is not positive.
    """
    max_mag = float(np.max(env_mags)) if len(env_mags) > 0 else 0.0
    if not max_mag > 0.0:
        return np.empty(0, dtype=np.intp)
    env_mags_db = 20 * np.log10(np.maximum(env_mags / max_mag, 1e-10))

    min_dist = max(1, int(1.0 / freq_res))

    peak_idx, _ = find_peaks(env_mags_db, distance=min_dist, prominence=2)

    if len(peak_idx) == 0:
        peak_idx = np.argsort(env_mags)[::-1][:num_peaks]

    sorted_by_mag = peak_idx[np.argsort(env_mags[peak_idx])[::-1]]
    top_idx = sorted_by_mag[:num_peaks]
    return np.sort(top_idx)


def _envelope_peak_dicts(
    env_freqs: np.ndarray, env_mags: np.ndarray, top_idx: np.ndarray
) -> list[dict]:
    """The peak dicts of :func:`envelope_top_peaks` for the bins *top_idx*."""
    max_mag = float(np.max(env_mags)) if len(top_idx) > 0 else 0.0

    top_peaks = []
    for i in top_idx:
        mag = float(env_mags[i])
        # Floor relative to the spectrum: an absolute one would misstate the
        # levels of a record in a small unit.
        mag_db = float(20 * np.log10(max(mag, 1e-10 * max_mag) / max_mag))
        top_peaks.append(
            {
                "frequency_hz": round(float(env_freqs[i]), 3),
                "magnitude": round(mag, 6),
                "magnitude_db": round(mag_db, 2),
                "note": "",
            }
        )
    return top_peaks


def envelope_top_peaks(
    env_freqs: np.ndarray, env_mags: np.ndarray, freq_res: float, num_peaks: int
) -> list[dict]:
    """The strongest local maxima of an envelope spectrum, in frequency order.

    The peak list of :func:`compute_envelope_spectrum`, split out so that a
    caller holding the arrays of :func:`envelope_spectrum_arrays` gets the
    same list without computing the spectrum twice.

    Args:
        env_freqs: Envelope spectrum frequencies (Hz).
        env_mags: Envelope spectrum magnitudes.
        freq_res: Frequency resolution fs / N (Hz).
        num_peaks: Number of peaks to keep, strongest first.

    Returns:
        Dicts with ``frequency_hz``, ``magnitude``, ``magnitude_db`` (re the
        spectrum maximum) and ``note``, sorted by frequency. Empty for a
        spectrum of zeros. A level is floored 200 dB below the spectrum
        maximum.
    """
    top_idx = _envelope_peak_indices(env_mags, freq_res, num_peaks)
    return _envelope_peak_dicts(env_freqs, env_mags, top_idx)


def compute_envelope_spectrum(
    signal: np.ndarray,
    fs: float,
    frequency_range: Optional[tuple[float, float]] = None,
    method: str = "hilbert",
    num_peaks: int = 20,
    signal_unit: Optional[str] = None,
) -> dict:
    """Compute envelope spectrum via Hilbert transform.

    Steps: bandpass filter -> Hilbert demodulation -> mean subtraction +
    Hann window -> FFT of envelope -> peaks.

    The peaks, their ``magnitude`` and their level in dB are those of
    :func:`envelope_top_peaks` on the spectrum of
    :func:`envelope_analysis_arrays`: the scale the bearing line test and
    the asset history read, which has no unit and grows with the number of
    samples. Beside it, each peak is read as a line of the envelope
    (:func:`estimate_lines`): its amplitude in the signal's unit and its
    frequency, interpolated between bins. For a stationary line the
    amplitude is the same for any record length; a line whose frequency
    wanders over the record (bearing slip, speed drift) is spread over
    several bins and reads lower as the record grows.

    Each line also carries its ratio to the mean of the envelope. For an
    envelope ``E0 (1 + m cos(2 pi fm t))`` the line at ``fm`` has amplitude
    ``E0 m`` and the ratio is the modulation depth ``m``. That holds only
    for a sinusoidal modulation of depth up to 1 with both sidebands inside
    the analysis band: with one sideband cut the ratio is about half the
    depth. The envelope of a train of short impacts is not sinusoidal and
    its lines can exceed the mean (the fundamental of a train of narrow
    pulses approaches twice the mean): a ratio above 1 is not a depth. The
    mean is whatever the band holds, so the share of the signal's r.m.s.
    that lies in the band is returned with it. A peak is a line of this
    spectrum, not a finding about a machine.

    Args:
        signal: 1D time-domain signal.
        fs: Sampling frequency (Hz).
        frequency_range: Bandpass filter range (low, high) in Hz. ``None``
            (the default) resolves to an fs-AWARE band — 500 Hz up to
            ``min(5000, just-below-Nyquist)`` — so a legitimate low-fs
            signal (e.g. fs=8 kHz, analyzable over 500-3999 Hz) is analyzed
            instead of raising. An EXPLICIT band is honored verbatim and
            validated as given: invalid bands (low <= 0, low >= high,
            high > Nyquist) raise ValueError — never a silent clamp. At
            fs=10000 Hz the default resolves to the same 500-4999 Hz edge
            used historically, so byte-level outputs are unchanged.
        method: Envelope method (currently only 'hilbert').
        num_peaks: Number of top peaks to return.
        signal_unit: Declared unit of the signal, for the texts; ``None``
            when none is declared.

    Returns:
        Dict with ``top_peaks`` (``frequency_hz``, ``magnitude``,
        ``magnitude_db`` and ``note``, the text of
        :func:`describe_line`), ``diagnosis`` (text) and
        ``num_envelope_samples``; and, for callers that need the numbers,
        ``lines`` (one :class:`SpectralLine` per peak, in the same order),
        ``envelope_mean``, ``signal_rms``, ``band_rms``, ``band_rms_share``
        (``band_rms / signal_rms``, ``None`` for a record of zeros) and
        ``band_holds_signal``. When the band-pass filtered record is zero
        or numerical residue (below ``PEAK_FLOOR_RATIO`` of the r.m.s. of
        the record: a record of zeros, a constant) ``band_holds_signal`` is
        ``False`` and no peak is listed.

    Raises:
        ValueError: If an explicitly requested band is invalid for this
            sampling rate, or the fs-aware default is unusable (fs so low
            the 500 Hz lower edge meets the clamped upper edge).
    """
    band_low, band_high = resolve_envelope_band(fs, frequency_range)
    filtered, envelope, env_freqs, env_mags = envelope_analysis_arrays(
        signal, fs, (band_low, band_high)
    )
    N = len(signal)
    samples = np.asarray(signal, dtype=float)
    signal_rms = float(np.sqrt(np.dot(samples, samples) / N))
    band_rms = float(np.sqrt(np.dot(filtered, filtered) / N))
    envelope_mean = float(np.mean(envelope))
    band_holds_signal = band_rms > PEAK_FLOOR_RATIO * signal_rms

    def quantity(value: float) -> str:
        return f"{value:.3g} {signal_unit}" if signal_unit else f"{value:.3g}"

    lines = [
        "Envelope Spectrum Analysis:",
        f"  Bandpass filter: {band_low:g}-{band_high:g} Hz",
        f"  Method: {method}",
    ]
    top_peaks: list[dict] = []
    peak_lines: list[SpectralLine] = []
    if band_holds_signal:
        top_idx = _envelope_peak_indices(env_mags, fs / N, num_peaks)
        top_peaks = _envelope_peak_dicts(env_freqs, env_mags, top_idx)
        peak_lines = [
            (
                replace(line, ratio_to_mean=line.amplitude / envelope_mean)
                if line.status in (LINE_INTERPOLATED, LINE_LOWER_BOUND)
                else line
            )
            for line in estimate_lines(
                env_mags, top_idx, N, fs / N, HANN_WINDOW, envelope_amplitude_scale(N)
            )
        ]
        for peak, line in zip(top_peaks, peak_lines):
            peak["note"] = describe_line(line, signal_unit)
        lines += [
            f"  Envelope mean: {quantity(envelope_mean)}",
            f"  Share of the signal's r.m.s. in the analysis band: "
            f"{100.0 * band_rms / signal_rms:.3g} % ({quantity(band_rms)} of "
            f"{quantity(signal_rms)})",
            f"  Top {len(top_peaks)} peaks:",
        ]
        for i, p in enumerate(top_peaks[:10], 1):
            lines.append(
                f"    {i}. {p['frequency_hz']:7.2f} Hz  ({p['magnitude']:.2e}): "
                f"{p['note']}"
            )
        lines.append("")
        lines.append("Compare peaks with bearing fault frequencies for diagnosis.")
    else:
        lines.append(
            f"  The analysis band holds no signal: the r.m.s. of the band-pass "
            f"filtered record is {quantity(band_rms)}, of the whole record "
            f"{quantity(signal_rms)}. No envelope peak is listed."
        )

    return {
        "top_peaks": top_peaks,
        "diagnosis": "\n".join(lines),
        "num_envelope_samples": N,
        "lines": peak_lines,
        "envelope_mean": envelope_mean,
        "signal_rms": signal_rms,
        "band_rms": band_rms,
        "band_rms_share": band_rms / signal_rms if signal_rms > 0.0 else None,
        "band_holds_signal": band_holds_signal,
    }
