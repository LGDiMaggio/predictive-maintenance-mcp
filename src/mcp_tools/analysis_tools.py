"""MCP tools for signal analysis and spectral processing (ISO 13374 Block 2).

Logging note
------------
Every tool here takes a ``ctx`` parameter it never uses. That is deliberate,
not leftover: ``tests/fixtures/tool_inventory.json`` pins ``context_kwarg``
per tool, so dropping the parameter would be a protocol-visible change to
the tool surface.

What changed in 0.12.0 is *how* progress is emitted, not whether tools
accept a context. SEP-2577 deprecated the MCP logging capability with no
in-protocol replacement, so narration goes to this module's logger, which
``server.configure_logging`` binds to stderr — stdout is the stdio
transport's JSON-RPC channel. Clients no longer receive progress
notifications; any fact a caller needs is carried by the return value.
"""

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from mcp.server.mcpserver import MCPServer, Context

from ..signal_acquisition.loaders import extract_segment
from ..models import (
    FFTResult,
    SpectralPeak,
    EnvelopeResult,
    StatisticalResult,
    FeatureExtractionResult,
    PSDResult,
    STFTResult,
)
from ..signal_processing.spectral import (
    HAMMING_WINDOW,
    LINE_INTERPOLATED,
    LINE_LOWER_BOUND,
    SpectralLine,
    amplitude_spectrum,
    compute_psd as _compute_psd,
    compute_stft_spectrogram as _compute_stft,
    compute_envelope_spectrum as _compute_envelope,
    constant_offset_and_first_bin_skirt,
    describe_line,
    find_spectral_lines,
    hamming_coherent_gain,
    select_leading_segment,
)
from ..signal_processing.features import extract_time_domain_features
from ..signal_validation import validate_overlap_ratio
from ._utils import refusal_boundary, resolve_signal

logger = logging.getLogger(__name__)

#: Samples the envelope core's band-pass filter needs: scipy's default
#: sosfiltfilt padding for a 4th-order Butterworth band-pass in second-order
#: sections is 27, and the signal must be longer.
_ENVELOPE_MIN_SAMPLES = 28

#: Largest number of peaks ``analyze_fft`` lists.
_FFT_TOP_PEAKS = 20

#: How to read the peaks of ``analyze_envelope``, appended to its text.
_ENVELOPE_READING = (
    "Reading the peaks:",
    "- magnitude is the value of the spectrum bin on the server's envelope",
    "  scale. It has no unit and grows with the number of samples.",
    "- line amplitude is the amplitude of that oscillation of the envelope, in",
    "  the signal's unit. For a stationary line it is the same for any record",
    "  length. A line whose frequency wanders over the record (bearing slip,",
    "  speed drift) is spread over several bins and reads lower as the record",
    "  grows.",
    "- The ratio of a line to the envelope mean equals the modulation depth",
    "  only for a sinusoidal modulation of depth up to 1 with both sidebands",
    "  inside the filter band. With one sideband cut it is about half the",
    "  depth. Above 1 the envelope is impulsive and the ratio is not a depth.",
    "- A peak is a line of this spectrum, not a finding about the machine.",
)


def _line_fields(line: SpectralLine) -> dict[str, Any]:
    """The typed reading of a listed peak, from the line its note describes.

    The numbers are those of the text of ``describe_line`` for the same
    line: its amplitude when the line was interpolated or is given as a
    lower bound, its frequency when it was interpolated, and how it was
    read. A peak that is not read as a line of its own (within the main lobe
    or the sidelobes of a stronger line) has no amplitude: the largest bin
    its note names includes part of that other line.

    Returns:
        ``amplitude``, ``interpolated_frequency_hz`` and ``amplitude_reading``
        of a ``SpectralPeak``.
    """
    return {
        "amplitude": (
            line.amplitude
            if line.status in (LINE_INTERPOLATED, LINE_LOWER_BOUND)
            else None
        ),
        "interpolated_frequency_hz": (
            line.frequency_hz if line.status == LINE_INTERPOLATED else None
        ),
        "amplitude_reading": line.status,
    }


def _select_segment(
    signal_data: np.ndarray,
    segment_duration: Optional[float],
    sampling_rate: float,
    random_seed: Optional[int],
) -> np.ndarray:
    """Select the analysis segment DETERMINISTICALLY by default.

    None -> full signal. Otherwise the LEADING segment_duration seconds
    (``spectral.select_leading_segment``, the rule the asset ledger's
    health snapshot shares), so two identical calls analyze identical
    samples (reproducibility invariant). Pass random_seed to sample a
    seeded random segment position instead — still reproducible for the
    same seed. A duration that covers the whole signal returns the whole
    signal on both branches.
    """
    if random_seed is None or segment_duration is None:
        return select_leading_segment(signal_data, sampling_rate, segment_duration)
    return extract_segment(
        signal_data, segment_duration, sampling_rate, seed=random_seed
    )


# ================================================================
# TOOLS - FFT ANALYSIS
# ================================================================


async def analyze_fft(
    ctx: Context,
    signal_id: str,
    max_frequency: Optional[float] = None,
    segment_duration: Optional[float] = 1.0,
    random_seed: Optional[int] = None,
) -> FFTResult:
    """
    Perform FFT (Fast Fourier Transform) analysis on a stored signal.

    FFT analysis converts the signal from time domain to frequency domain,
    allowing identification of harmonic components and faults that manifest
    at specific frequencies. Requires the signal loaded via load_signal()
    first; the sampling rate comes from the stored signal metadata.

    By default analyzes the LEADING 1.0-second segment (deterministic:
    two identical calls return identical results). Set
    segment_duration=None to analyze the entire signal, or pass
    random_seed to sample a seeded random segment position instead.

    Peaks: top_peaks lists up to 20 spectral lines, in frequency order. A
    peak is a bin above both its neighbours, and both must lie inside the
    analyzed range, so the first and the last bin are never peaks: the
    skirt of a constant offset next to 0 Hz and the skirt of a line above
    max_frequency are not listed. A local maximum that the window sidelobes
    of a stronger line account for (it reads below twice their bound) is
    not listed either. The list can hold fewer than 20 peaks, or none.
    A listed peak can be a maximum of broadband noise: it is read like a
    line, and only its low level relative to the others tells it apart.
    magnitude_db is relative to the strongest listed peak.
    peak_frequency and peak_magnitude describe the largest bin. The two
    differ when the largest bin is not a listed peak: a bin at an end of
    the range, or a local maximum attributed to the sidelobes of a stronger
    line.

    Amplitudes: magnitude, peak_magnitude and rms_spectral are on the
    server's FFT scale (Hamming window, 2|X|/N, no window gain correction),
    on which a sine of amplitude A on a frequency bin reads about 0.54 A
    and a sine between two bins less. The 1x amplitude of the asset history
    and the shaft-order lines are on the same scale. Each peak's note gives
    the amplitude of the line in the signal's unit and its frequency,
    interpolated from the peak bin and its larger neighbour. For a
    stationary line the amplitude is the same for any record length; a line
    whose frequency wanders over the record (speed drift) is spread over
    several bins and reads lower as the record grows. The estimate holds
    for one stationary line whose peak has two analyzed bins on each side
    and is clear of other lines; two lines closer than about two bins are
    read as one. Where the estimate is known not to hold, the note gives
    the largest bin corrected for the window gain, for a single line a
    lower bound that can be up to 18 % low, and says why.
    A note names the one stronger line that can add most to a peak; several
    stronger lines together can add more, without a note.

    Args:
        ctx: MCP context. Unused — see this module's docstring on logging.
        signal_id: ID of the stored signal (from load_signal).
        max_frequency: Maximum frequency to analyze (default: Nyquist frequency).
            Must be at least the first frequency bin of the analyzed segment
            (sampling rate / segment samples).
        segment_duration: Duration in seconds to analyze (default: leading
            1.0 s). Set to None to analyze the full signal.
        random_seed: Seed for random segment position (default: None =
            deterministic leading segment).

    Returns:
        FFTResult with the spectral lines, the largest bin, and spectrum
        stats.

    Raises:
        ValueError: If the signal_id is not loaded, the stored signal has no
            sampling rate, or max_frequency is below the first frequency bin
            of the analyzed segment.
    """
    signal_data, info = resolve_signal(signal_id)
    sampling_rate = info.sampling_rate

    full_signal_length = len(signal_data)
    signal_duration_sec = full_signal_length / sampling_rate

    signal_data = _select_segment(
        signal_data, segment_duration, sampling_rate, random_seed
    )
    if len(signal_data) < full_signal_length:
        logger.info(
            f"Analyzing {segment_duration}s segment from "
            f"{signal_duration_sec:.1f}s signal"
        )
    else:
        logger.info(
            f"Analyzing full signal ({signal_duration_sec:.1f}s, "
            f"{full_signal_length} samples)"
        )

    # Number of samples
    N = len(signal_data)

    # Single-sided amplitude spectrum (Hamming window, 2|X|/N, DC excluded):
    # the shared core of spectral.py, so the asset ledger's 1x amplitude and
    # the diagnosis pipeline's fft_summary coincide with these numbers.
    frequencies, magnitudes = amplitude_spectrum(signal_data, sampling_rate)
    whole_spectrum = magnitudes

    # Apply maximum frequency limit if specified. A limit below the first bin
    # (zero, negative or NaN included) would leave no bin to analyze; it is
    # judged against the computed first bin, exactly as the mask below is.
    if max_frequency is not None:
        if not max_frequency >= frequencies[0]:
            raise ValueError(
                f"max_frequency must be at least the first frequency bin of the "
                f"analyzed segment, {frequencies[0]:g} Hz ({sampling_rate:g} Hz / "
                f"{N} samples), got {max_frequency!r}. Pass a larger "
                f"max_frequency, omit it to analyze up to the Nyquist frequency, "
                f"or analyze a longer segment (segment_duration) for finer "
                f"frequency bins."
            )
        freq_limit_idx = frequencies <= max_frequency
        frequencies = frequencies[freq_limit_idx]
        magnitudes = magnitudes[freq_limit_idx]

    # Find dominant peak
    peak_idx = np.argmax(magnitudes)
    peak_frequency = float(frequencies[peak_idx])
    peak_magnitude = float(magnitudes[peak_idx])

    # Calculate frequency resolution
    frequency_resolution = sampling_rate / N

    # Build compact summary: spectral lines + stats (no full arrays). The
    # lines are interior local maxima, not the largest bins: the window
    # spreads one line over adjacent bins, which would otherwise fill the
    # list. Only the peaks taken are interpolated. The search sees the whole
    # spectrum, so that the sidelobes of a line above max_frequency are not
    # listed as lines of the analyzed range.
    coherent_gain = hamming_coherent_gain(N)
    lines = find_spectral_lines(
        whole_spectrum,
        _FFT_TOP_PEAKS,
        N,
        frequency_resolution,
        HAMMING_WINDOW,
        1.0 / coherent_gain,
        analyzed_bins=len(magnitudes),
    )
    # Levels are relative to the strongest listed line, never to a bin at
    # the end of the range.
    reference = max((float(magnitudes[line.bin_index]) for line in lines), default=0.0)
    reference_note = ""
    if lines and peak_idx == 0 and peak_magnitude > reference:
        # The largest bin is the first one: the skirt of the constant offset
        # of the record when that skirt makes at least half of it.
        offset, skirt = constant_offset_and_first_bin_skirt(signal_data)
        if skirt >= 0.5 * peak_magnitude:
            unit = info.signal_unit
            offset_text = f"{offset:.4g} {unit}" if unit else f"{offset:.4g}"
            reference_note = (
                f"; 0 dB reference of this list: the largest bin of the spectrum, "
                f"at {peak_frequency:.6g} Hz, is the skirt of the constant offset "
                f"of the record ({offset_text}), not a line"
            )

    top_peaks = []
    for line in lines:
        mag_val = float(magnitudes[line.bin_index])
        mag_db = float(20 * np.log10(mag_val / reference))
        note = describe_line(line, info.signal_unit)
        if mag_val == reference:
            note += reference_note
        top_peaks.append(
            SpectralPeak(
                frequency_hz=round(float(frequencies[line.bin_index]), 3),
                magnitude=round(mag_val, 6),
                magnitude_db=round(mag_db, 2),
                note=note,
                **_line_fields(line),
            )
        )

    rms_spectral = float(np.sqrt(np.mean(magnitudes**2)))

    return FFTResult(
        top_peaks=top_peaks,
        peak_frequency=peak_frequency,
        peak_magnitude=peak_magnitude,
        rms_spectral=round(rms_spectral, 6),
        total_bins=len(frequencies),
        freq_range_hz=(
            [round(float(frequencies[0]), 3), round(float(frequencies[-1]), 3)]
            if len(frequencies) > 0
            else [0, 0]
        ),
        sampling_rate=sampling_rate,
        num_samples=N,
        frequency_resolution=frequency_resolution,
        amplitude_unit=info.signal_unit,
    )


# ================================================================
# TOOLS - ENVELOPE ANALYSIS
# ================================================================


async def analyze_envelope(
    ctx: Context,
    signal_id: str,
    filter_low: float = 500.0,
    filter_high: float = 5000.0,
    num_peaks: int = 5,
    segment_duration: Optional[float] = 1.0,
    random_seed: Optional[int] = None,
) -> EnvelopeResult:
    """
    Envelope-spectrum analysis of a stored signal (bearing fault screening).

    THE unified envelope tool: bandpass filter -> Hilbert
    envelope -> mean subtraction + Hann window -> FFT -> top peaks.
    The mean subtraction/window step is an intentional U9 fix: the
    envelope's DC leakage used to bury the low-frequency FTF zone.
    Requires the signal loaded via load_signal() first; the sampling
    rate comes from the stored signal metadata.

    The requested band must fit the signal: an invalid band (low <= 0,
    low >= high, high > Nyquist) raises a ValueError — it is NEVER
    silently clamped. The band used is echoed in the result.

    Amplitudes: each peak's magnitude is the value of the spectrum bin on
    the server's envelope scale, which has no unit and grows with the
    number of samples; the bearing line test and the asset history read the
    same scale. Each peak's note, repeated in the diagnosis text, gives the
    amplitude of that oscillation of the envelope in the signal's unit and
    its frequency, interpolated from the peak bin and its larger neighbour.
    For a stationary line the amplitude is the same for any record length;
    a line whose frequency wanders over the record (bearing slip, speed
    drift) is spread over several bins and reads lower as the record grows.
    Two lines closer than about two bins are read as one. Where the
    estimate is known not to hold, the note gives the largest bin, for a
    single line a lower bound that can be up to 15 % low, and says why.
    A note names the one stronger line that can add most to a peak; several
    stronger lines together can add more, without a note.
    A listed peak can be a maximum of broadband noise: it is read like a
    line, and only its low level relative to the others tells it apart.

    The note also gives the ratio of the line to the envelope mean. It
    equals the modulation depth only for a sinusoidal modulation of depth
    up to 1 with both sidebands inside the filter band; with one sideband
    cut it is about half the depth. Above 1 the envelope is impulsive and
    the ratio is not a depth. The diagnosis states the envelope mean and
    the share of the signal's r.m.s. that lies in the filter band. When the
    band holds no signal (a record of zeros, a constant) no peak is listed
    and the diagnosis says so. A peak is a line of this spectrum, not a
    finding about the machine.

    By default analyzes the LEADING 1.0-second segment (deterministic:
    two identical calls return identical results). Set
    segment_duration=None to analyze the entire signal, or pass
    random_seed to sample a seeded random segment position instead.

    No reference bearing frequencies are assumed: compare the returned
    peaks against frequencies computed for the actual bearing and
    shaft speed (check_bearing_faults or
    calculate_bearing_characteristic_frequencies).

    Args:
        ctx: MCP context. Unused — see this module's docstring on logging.
        signal_id: ID of the stored signal (from load_signal).
        filter_low: Bandpass low edge in Hz (default: 500).
        filter_high: Bandpass high edge in Hz (default: 5000). Must
            not exceed the signal's Nyquist frequency.
        num_peaks: Number of top peaks to return (default: 5).
        segment_duration: Duration in seconds to analyze (default:
            leading 1.0 s). None analyzes the full signal.
        random_seed: Seed for random segment position (default: None =
            deterministic leading segment).

    Returns:
        EnvelopeResult with the band actually used, top peaks, and
        comparison guidance.

    Raises:
        ValueError: If the signal_id is not loaded, the stored signal
            has no sampling rate, the band is invalid vs Nyquist, or the
            analyzed segment has fewer than 28 samples.
    """
    signal_data, info = resolve_signal(signal_id)
    sampling_rate = info.sampling_rate

    full_signal_length = len(signal_data)
    signal_duration_sec = full_signal_length / sampling_rate

    signal_data = _select_segment(
        signal_data, segment_duration, sampling_rate, random_seed
    )
    if len(signal_data) < full_signal_length:
        logger.info(
            f"Analyzing {segment_duration}s segment from "
            f"{signal_duration_sec:.1f}s signal"
        )
    else:
        logger.info(
            f"Analyzing full signal ({signal_duration_sec:.1f}s, "
            f"{full_signal_length} samples)"
        )

    if len(signal_data) < _ENVELOPE_MIN_SAMPLES:
        raise ValueError(
            f"analyze_envelope needs at least {_ENVELOPE_MIN_SAMPLES} samples for "
            f"its band-pass filter, got {len(signal_data)} in the analyzed "
            f"segment. Load a longer recording, or pass a longer segment_duration "
            f"(None analyzes the whole recording)."
        )

    # Single envelope engine: band validation (raise, never clamp),
    # Hilbert demodulation, detrend + Hann window, FFT, peak picking.
    result = _compute_envelope(
        signal_data,
        sampling_rate,
        frequency_range=(filter_low, filter_high),
        num_peaks=num_peaks,
        signal_unit=info.signal_unit,
    )
    top_peaks = [
        SpectralPeak(**peak, **_line_fields(line))
        for peak, line in zip(result["top_peaks"], result["lines"])
    ]

    unit = info.signal_unit

    def quantity(value: float) -> str:
        return f"{value:.3g} {unit}" if unit else f"{value:.3g}"

    diagnosis_lines = [
        "Envelope Analysis Results:",
        f"Filter band: {filter_low:g}-{filter_high:g} Hz",
        f"Signal unit: {unit if unit else 'not declared'}",
    ]
    if not result["band_holds_signal"]:
        # A record of zeros or a constant: nothing to demodulate.
        diagnosis_lines.append(
            f"The filter band holds no signal: the r.m.s. of the band-pass "
            f"filtered record is {quantity(result['band_rms'])}, of the whole "
            f"record {quantity(result['signal_rms'])}. No envelope peak is listed."
        )
    else:
        # Diagnosis text: peaks + comparison guidance (no invented references)
        diagnosis_lines.extend(
            [
                f"Envelope mean: {quantity(result['envelope_mean'])}",
                f"Share of the signal's r.m.s. in the filter band: "
                f"{100.0 * result['band_rms_share']:.3g} % "
                f"({quantity(result['band_rms'])} of {quantity(result['signal_rms'])})",
                "",
                f"Top {len(top_peaks)} peaks in envelope spectrum:",
            ]
        )
        for i, p in enumerate(top_peaks, 1):
            diagnosis_lines.append(
                f"  {i}. {p.frequency_hz:7.2f} Hz  (magnitude: {p.magnitude:.2e}): "
                f"{p.note}"
            )
        diagnosis_lines.extend(
            [
                "",
                *_ENVELOPE_READING,
                "",
                "No reference bearing frequencies are assumed for this machine.",
                "Compare the peaks above against BPFO/BPFI/BSF/FTF computed for the",
                "actual bearing and shaft speed: use check_bearing_faults(...) with a",
                "catalog bearing_id, explicit frequencies, or the bearing geometry",
                "from the machine manual.",
                "Use generate_envelope_report(...) for visual analysis and harmonic "
                "identification.",
            ]
        )

    return EnvelopeResult(
        signal_id=signal_id,
        num_samples=result["num_envelope_samples"],
        sampling_rate=sampling_rate,
        filter_band=(filter_low, filter_high),
        top_peaks=top_peaks,
        diagnosis="\n".join(diagnosis_lines),
        amplitude_unit=unit,
    )


# ================================================================
# TOOLS - STATISTICAL ANALYSIS
# ================================================================


def analyze_statistics(signal_id: str) -> StatisticalResult:
    """
    Calculate statistical parameters of a stored signal for diagnostics.

    Statistical parameters are key indicators for diagnostics:
    - RMS: Effective value, correlated to signal energy
    - Crest Factor: Indicates presence of impulses (high = possible faults)
    - Kurtosis: Measures impulsiveness (excess kurtosis; >0 = non-Gaussian, >3 = strong impulses)
    - Peak-to-Peak: Signal range

    Requires the signal loaded via load_signal() first. Statistical
    parameters are screening indicators, not definitive diagnostics —
    combine with frequency-domain evidence.

    **Signal units:** all values are in the signal's native unit. The unit
    is reported only when DECLARED — load_signal(signal_unit=...) or the
    companion _metadata.json — and never guessed from signal amplitude.
    ISO 20816-3 severity tools refuse to produce a verdict until the unit
    is declared.

    Args:
        signal_id: ID of the stored signal (from load_signal).

    Returns:
        StatisticalResult with all statistical parameters

    Raises:
        ValueError: If the signal_id is not loaded.
    """
    signal_data, info = resolve_signal(signal_id, require_sampling_rate=False)

    # Calculate statistical parameters
    rms = float(np.sqrt(np.mean(signal_data**2)))
    peak = float(np.max(np.abs(signal_data)))
    peak_to_peak = float(np.max(signal_data) - np.min(signal_data))
    mean_val = float(np.mean(signal_data))
    std_dev = float(np.std(signal_data))

    # Crest Factor
    crest_factor = peak / rms if rms > 0 else 0.0

    # Kurtosis (using scipy)
    kurtosis_val = float(
        kurtosis(signal_data, fisher=True)
    )  # Fisher=True for excess kurtosis
    skewness_val = float(skew(signal_data))

    # Signal unit: DECLARED only (load_signal parameter or companion
    # metadata, already normalized by the repository) — never guessed
    # from amplitude.
    declared_unit = info.signal_unit

    if declared_unit is not None:
        unit_note = (
            f"Signal unit declared as '{declared_unit}' for "
            f"'{signal_id}'. All values above are in this unit."
        )
    else:
        unit_note = (
            "Signal unit NOT declared — values are in the signal's native "
            "(unknown) unit; the unit is never guessed from amplitude. For "
            "ISO 20816-3 severity assessment, declare it via "
            "load_signal(filepath=..., signal_unit='g'|'m/s2'|'mm/s'|'m/s') "
            "or add a 'signal_unit' field to the companion _metadata.json."
        )

    return StatisticalResult(
        rms=rms,
        peak_to_peak=peak_to_peak,
        peak=peak,
        crest_factor=crest_factor,
        kurtosis=kurtosis_val,
        skewness=skewness_val,
        mean=mean_val,
        std_dev=std_dev,
        signal_unit=declared_unit,
        unit_note=unit_note,
    )


# ================================================================
# TOOLS - FEATURE EXTRACTION
# ================================================================


async def extract_features_from_signal(
    signal_id: str,
    segment_duration: float = 0.1,
    overlap_ratio: float = 0.5,
    ctx: Context = None,
) -> FeatureExtractionResult:
    """
    Extract time-domain features from a stored signal using sliding windows.

    Segments the signal into overlapping windows and extracts 17 statistical features
    from each segment. Features include: mean, std, RMS, kurtosis, crest factor, entropy, etc.
    Requires the signal loaded via load_signal() first; the sampling rate
    comes from the stored signal metadata. Returns an in-memory summary
    only — no CSV is written to data/signals/.

    Args:
        signal_id: ID of the stored signal (from load_signal).
        segment_duration: Duration of each segment in seconds (default: 0.1)
        overlap_ratio: Overlap between segments, at least 0 and below 1 (default: 0.5 = 50%)
        ctx: MCP context. Unused — see this module's docstring on logging.

    Returns:
        FeatureExtractionResult with features matrix and metadata

    Raises:
        ValueError: If the signal_id is not loaded, the stored signal has
            no sampling rate, or overlap_ratio is not at least 0 and below 1.

    Example:
        extract_features_from_signal(
            "healthy_motor",
            segment_duration=0.2,
            overlap_ratio=0.5
        )
    """
    overlap_ratio = validate_overlap_ratio(overlap_ratio)
    logger.info(f"Extracting features from '{signal_id}'...")

    signal_data, info = resolve_signal(signal_id)
    sampling_rate = info.sampling_rate
    logger.info(f"Using sampling rate: {sampling_rate} Hz")

    # Calculate segment parameters. A ratio close to 1 can leave less than one
    # sample between segment starts: advance one sample, as the anomaly tools'
    # segmentation does. A segment of no samples keeps its earlier outcome.
    segment_length_samples = int(segment_duration * sampling_rate)
    hop_length = int(segment_length_samples * (1 - overlap_ratio))
    if segment_length_samples >= 1:
        hop_length = max(1, hop_length)

    # Extract segments
    segments = []
    num_samples = len(signal_data)

    for start in range(0, num_samples - segment_length_samples + 1, hop_length):
        end = start + segment_length_samples
        segment = signal_data[start:end]
        segments.append(segment)

    logger.info(f"Created {len(segments)} segments from signal")

    # Extract features from each segment
    features_list = []
    for segment in segments:
        features = extract_time_domain_features(segment)
        features_list.append(features)

    # Convert to DataFrame for easier handling
    features_df = pd.DataFrame(features_list)
    feature_names = list(features_df.columns)

    logger.info(f"Feature matrix shape: {features_df.shape}")

    return FeatureExtractionResult(
        num_segments=len(segments),
        segment_length_samples=segment_length_samples,
        segment_duration_s=segment_duration,
        overlap_ratio=overlap_ratio,
        features_shape=list(features_df.shape),
        feature_names=feature_names,
        features_preview=[features_list[i] for i in range(min(5, len(features_list)))],
    )


# ================================================================
# TOOLS - SPECTRAL ANALYSIS (Phase 1 — signal_id based)
# ================================================================


async def compute_power_spectral_density(
    ctx: Context,
    signal_id: str,
    nperseg: int = 256,
    noverlap: int = 128,
    window: str = "hann",
) -> PSDResult:
    """Compute Power Spectral Density (Welch method) for a stored signal.

    Requires signal loaded via load_signal() first.

    Args:
        signal_id: ID of the stored signal.
        nperseg: Samples per FFT segment (default 256). A value larger than
            the signal is reduced to the signal length; the result reports the
            value used.
        noverlap: Overlap between segments (default 128). A value not smaller
            than the segment is set to half the segment; the result reports
            the value used.
        window: Window function (default 'hann').
    """
    signal_data, info = resolve_signal(signal_id)
    fs = info.sampling_rate

    logger.info(
        f"Computing PSD for '{signal_id}' ({info.num_samples} samples, {fs} Hz)"
    )

    result = _compute_psd(
        signal_data, fs, nperseg=nperseg, noverlap=noverlap, window=window
    )

    return PSDResult(
        signal_id=signal_id,
        num_samples=info.num_samples,
        sampling_rate=fs,
        nperseg=result["nperseg"],
        noverlap=result["noverlap"],
        window=window,
        top_peaks=[SpectralPeak(**p) for p in result["top_peaks"]],
        total_power=result["total_power"],
        freq_range_hz=result["freq_range_hz"],
        frequency_resolution=result["frequency_resolution"],
    )


async def compute_spectrogram_stft(
    ctx: Context,
    signal_id: str,
    nperseg: int = 256,
    noverlap: int = 128,
    window: str = "hann",
) -> STFTResult:
    """Compute STFT spectrogram for a stored signal.

    Returns time-frequency summary (no full 2D array). Use for detecting
    time-varying frequency content (transient faults, speed changes).

    Args:
        signal_id: ID of the stored signal.
        nperseg: Samples per STFT segment (default 256). A value larger than
            the signal is reduced to the signal length; the result reports the
            value used.
        noverlap: Overlap between segments (default 128). A value not smaller
            than the segment is set to half the segment; the result reports
            the value used.
        window: Window function (default 'hann').
    """
    signal_data, info = resolve_signal(signal_id)
    fs = info.sampling_rate

    logger.info(f"Computing STFT for '{signal_id}'")

    result = _compute_stft(
        signal_data, fs, nperseg=nperseg, noverlap=noverlap, window=window
    )

    return STFTResult(
        signal_id=signal_id,
        num_samples=info.num_samples,
        sampling_rate=fs,
        nperseg=result["nperseg"],
        noverlap=result["noverlap"],
        window=window,
        num_time_bins=result["num_time_bins"],
        num_freq_bins=result["num_freq_bins"],
        freq_range_hz=result["freq_range_hz"],
        time_range_s=result["time_range_s"],
        max_power_freq_hz=result["max_power_freq_hz"],
        max_power_time_s=result["max_power_time_s"],
        energy_per_band=result["energy_per_band"],
    )


def register(mcp: MCPServer) -> None:
    """Register signal-analysis MCP tools on *mcp*."""
    mcp.tool()(refusal_boundary(analyze_fft))
    mcp.tool()(refusal_boundary(analyze_envelope))
    mcp.tool()(refusal_boundary(analyze_statistics))
    mcp.tool()(refusal_boundary(extract_features_from_signal))
    mcp.tool()(refusal_boundary(compute_power_spectral_density))
    mcp.tool()(refusal_boundary(compute_spectrogram_stft))
