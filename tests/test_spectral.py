"""Tests for spectral analysis functions (amplitude spectrum, PSD, STFT, envelope)."""

import ast
from pathlib import Path

import numpy as np
import pytest
from scipy.fft import fft, fftfreq
from scipy.signal import butter, hilbert, sosfiltfilt

from predictive_maintenance_mcp.signal_processing import (
    line_estimation,
    line_search,
    spectral,
)
from predictive_maintenance_mcp.signal_processing.spectral import (
    amplitude_near_frequency,
    amplitude_spectrum,
    compute_psd,
    compute_stft_spectrogram,
    compute_envelope_spectrum,
    envelope_analysis_arrays,
    envelope_spectrum_arrays,
    select_leading_segment,
    validate_bandpass_band,
)


@pytest.fixture
def sine_signal():
    """50 Hz sine wave at 10 kHz sampling, 1 second."""
    fs = 10000
    t = np.linspace(0, 1.0, fs, endpoint=False)
    signal = np.sin(2 * np.pi * 50 * t)
    return signal, fs


@pytest.fixture
def multi_sine_signal():
    """Signal with 50 Hz + 150 Hz components."""
    fs = 10000
    t = np.linspace(0, 1.0, fs, endpoint=False)
    signal = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 150 * t)
    return signal, fs


@pytest.fixture
def bearing_fault_signal():
    """Synthetic signal with amplitude modulation at 81 Hz (simulated BPFO)."""
    fs = 10000
    t = np.linspace(0, 1.0, fs, endpoint=False)
    # Carrier at 2000 Hz, modulated by 81 Hz (BPFO)
    carrier = np.sin(2 * np.pi * 2000 * t)
    modulation = 1.0 + 0.5 * np.sin(2 * np.pi * 81 * t)
    signal = carrier * modulation + 0.1 * np.random.randn(fs)
    return signal, fs


class TestSelectLeadingSegment:
    """The deterministic segment rule shared by analyze_fft and the ledger."""

    def test_none_returns_the_whole_signal(self):
        signal = np.arange(100.0)
        assert select_leading_segment(signal, 1000.0, None) is signal

    def test_duration_covering_the_signal_returns_it_whole(self):
        signal = np.arange(100.0)
        assert select_leading_segment(signal, 100.0, 1.0) is signal
        assert select_leading_segment(signal, 100.0, 5.0) is signal

    def test_leading_samples(self):
        signal = np.arange(1000.0)
        segment = select_leading_segment(signal, 1000.0, 0.25)
        assert len(segment) == 250
        np.testing.assert_array_equal(segment, signal[:250])

    def test_same_samples_on_every_call(self):
        rng = np.random.default_rng(1)
        signal = rng.standard_normal(5000)
        a = select_leading_segment(signal, 1000.0, 0.5)
        b = select_leading_segment(signal, 1000.0, 0.5)
        np.testing.assert_array_equal(a, b)

    @pytest.mark.parametrize("duration", [0.0, -1.0])
    def test_non_positive_duration_raises(self, duration):
        with pytest.raises(ValueError, match="duration_s must be positive"):
            select_leading_segment(np.arange(10.0), 10.0, duration)


class TestAmplitudeSpectrum:
    """Hamming window, scipy.fft.fft, positive frequencies, 2|X|/N."""

    def test_matches_the_historical_inline_formula_exactly(self, multi_sine_signal):
        """The extraction preserved the operation order: bit-identical to
        the block analyze_fft, the diagnosis pipeline and the FFT report
        used to inline."""
        signal, fs = multi_sine_signal
        N = len(signal)
        expected_values = fft(signal * np.hamming(N))
        expected_freqs = fftfreq(N, 1 / fs)
        positive = expected_freqs > 0
        expected_mags = 2.0 * np.abs(expected_values[positive]) / N

        freqs, mags = amplitude_spectrum(signal, fs)
        np.testing.assert_array_equal(freqs, expected_freqs[positive])
        np.testing.assert_array_equal(mags, expected_mags)

    def test_sine_reads_amplitude_times_hamming_coherent_gain(self):
        """A 2.0-amplitude sine on an exact bin reads 2.0 x mean(hamming):
        no coherent-gain correction, by design (the numbers stay comparable
        with every FFT amplitude the server ever reported)."""
        fs = 10000
        t = np.arange(fs) / fs
        signal = 2.0 * np.sin(2 * np.pi * 25.0 * t)
        freqs, mags = amplitude_spectrum(signal, fs)
        peak = int(np.argmax(mags))
        assert freqs[peak] == pytest.approx(25.0)
        assert mags[peak] == pytest.approx(2.0 * np.mean(np.hamming(fs)), rel=1e-6)

    def test_positive_frequencies_only_and_nyquist(self, sine_signal):
        signal, fs = sine_signal
        freqs, mags = amplitude_spectrum(signal, fs)
        assert len(freqs) == len(mags) == (len(signal) - 1) // 2
        assert freqs[0] > 0
        assert freqs[-1] <= fs / 2
        assert np.all(np.diff(freqs) > 0)

    def test_too_short_signal_raises(self):
        with pytest.raises(ValueError, match="at least 3 samples"):
            amplitude_spectrum(np.array([1.0, 2.0]), 100.0)

    def test_two_dimensional_signal_raises(self):
        with pytest.raises(ValueError, match="1-D"):
            amplitude_spectrum(np.zeros((4, 4)), 100.0)

    @pytest.mark.parametrize("fs", [0.0, -100.0])
    def test_non_positive_fs_raises(self, fs):
        with pytest.raises(ValueError, match="fs > 0"):
            amplitude_spectrum(np.arange(10.0), fs)


class TestAmplitudeNearFrequency:
    """Bin search around a target: max inside the window, explicit absence."""

    def test_returns_the_largest_bin_inside_the_window(self):
        freqs = np.arange(1.0, 101.0)  # 1..100 Hz, 1 Hz bins
        mags = np.zeros_like(freqs)
        mags[48] = 0.5  # 49 Hz
        mags[49] = 0.2  # 50 Hz (the target itself, smaller)
        mags[59] = 9.0  # 60 Hz, outside +/-5 % of 50 Hz
        result = amplitude_near_frequency(freqs, mags, 50.0, 5.0)
        assert result == {
            "target_hz": 50.0,
            "amplitude": 0.5,
            "frequency_hz": 49.0,
            "tolerance_pct": 5.0,
            "bins_searched": 5,  # 48, 49, 50, 51, 52
        }

    def test_window_edges_are_inclusive(self):
        freqs = np.array([95.0, 100.0, 105.0])
        mags = np.array([1.0, 0.0, 2.0])
        result = amplitude_near_frequency(freqs, mags, 100.0, 5.0)
        assert result["bins_searched"] == 3
        assert result["amplitude"] == 2.0
        assert result["frequency_hz"] == 105.0

    def test_no_bin_inside_the_window_is_reported_not_raised(self):
        """Coarse resolution or a target beyond the axis: amplitude 0.0,
        frequency None, bins_searched 0 (never the nearest outside bin)."""
        freqs = np.array([10.0, 20.0, 30.0])
        mags = np.array([1.0, 1.0, 1.0])
        result = amplitude_near_frequency(freqs, mags, 15.0, 5.0)
        assert result == {
            "target_hz": 15.0,
            "amplitude": 0.0,
            "frequency_hz": None,
            "tolerance_pct": 5.0,
            "bins_searched": 0,
        }
        beyond = amplitude_near_frequency(freqs, mags, 500.0, 5.0)
        assert beyond["bins_searched"] == 0 and beyond["frequency_hz"] is None

    def test_zero_tolerance_needs_an_exact_bin(self):
        freqs = np.array([10.0, 20.0])
        mags = np.array([3.0, 4.0])
        assert amplitude_near_frequency(freqs, mags, 20.0, 0.0)["amplitude"] == 4.0
        assert amplitude_near_frequency(freqs, mags, 21.0, 0.0)["amplitude"] == 0.0

    def test_tie_goes_to_the_first_bin(self):
        freqs = np.array([49.0, 50.0, 51.0])
        mags = np.array([1.0, 1.0, 1.0])
        assert amplitude_near_frequency(freqs, mags, 50.0, 5.0)["frequency_hz"] == 49.0

    def test_values_are_plain_python_types(self):
        freqs = np.arange(1.0, 11.0)
        mags = np.linspace(0.1, 1.0, 10)
        result = amplitude_near_frequency(freqs, mags, 5.0, 20.0)
        assert type(result["amplitude"]) is float
        assert type(result["frequency_hz"]) is float
        assert type(result["bins_searched"]) is int

    def test_on_a_real_amplitude_spectrum(self):
        fs = 10000
        t = np.arange(fs) / fs
        signal = 2.0 * np.sin(2 * np.pi * 25.0 * t)
        freqs, mags = amplitude_spectrum(signal, fs)
        hit = amplitude_near_frequency(freqs, mags, 25.0, 5.0)
        miss = amplitude_near_frequency(freqs, mags, 50.0, 5.0)
        assert hit["frequency_hz"] == pytest.approx(25.0)
        assert hit["amplitude"] == pytest.approx(
            2.0 * np.mean(np.hamming(fs)), rel=1e-6
        )
        assert miss["amplitude"] < 0.01

    @pytest.mark.parametrize(
        "target, tolerance, message",
        [
            (0.0, 5.0, "target_hz must be positive"),
            (-10.0, 5.0, "target_hz must be positive"),
            (float("nan"), 5.0, "target_hz must be positive"),
            (10.0, -1.0, "tolerance_pct must be >= 0"),
        ],
    )
    def test_invalid_arguments_raise(self, target, tolerance, message):
        freqs = np.arange(1.0, 11.0)
        with pytest.raises(ValueError, match=message):
            amplitude_near_frequency(freqs, freqs, target, tolerance)

    def test_mismatched_arrays_raise(self):
        with pytest.raises(ValueError, match="same length"):
            amplitude_near_frequency(np.arange(5.0), np.arange(4.0), 2.0, 5.0)


class TestComputePSD:
    def test_psd_detects_dominant_frequency(self, sine_signal):
        signal, fs = sine_signal
        result = compute_psd(signal, fs, nperseg=1024)
        # The top peak should be near 50 Hz
        top_freq = result["top_peaks"][0]["frequency_hz"]
        assert abs(top_freq - 50) < 5, f"Expected ~50 Hz, got {top_freq}"

    def test_psd_total_power_positive(self, sine_signal):
        signal, fs = sine_signal
        result = compute_psd(signal, fs)
        assert result["total_power"] > 0

    def test_psd_freq_range(self, sine_signal):
        signal, fs = sine_signal
        result = compute_psd(signal, fs)
        assert result["freq_range_hz"][0] >= 0
        assert result["freq_range_hz"][1] <= fs / 2

    def test_psd_returns_peaks(self, multi_sine_signal):
        signal, fs = multi_sine_signal
        result = compute_psd(signal, fs, nperseg=1024)
        freqs = [p["frequency_hz"] for p in result["top_peaks"]]
        # Should detect both 50 and 150 Hz
        has_50 = any(abs(f - 50) < 5 for f in freqs)
        has_150 = any(abs(f - 150) < 5 for f in freqs)
        assert has_50, "Should detect 50 Hz"
        assert has_150, "Should detect 150 Hz"

    def test_psd_handles_short_signal(self):
        signal = np.random.randn(100)
        result = compute_psd(signal, fs=1000, nperseg=256)
        assert len(result["top_peaks"]) > 0

    def test_psd_returns_the_segment_it_used(self):
        """nperseg is reduced to the signal length, noverlap to half of it."""
        signal = np.random.default_rng(0).standard_normal(100)
        result = compute_psd(signal, fs=1000, nperseg=256, noverlap=128)
        assert (result["nperseg"], result["noverlap"]) == (100, 50)

    def test_psd_frequency_resolution(self, sine_signal):
        signal, fs = sine_signal
        result = compute_psd(signal, fs, nperseg=1024)
        assert result["frequency_resolution"] > 0


class TestComputeSTFT:
    def test_stft_dimensions(self, sine_signal):
        signal, fs = sine_signal
        result = compute_stft_spectrogram(signal, fs, nperseg=256)
        assert result["num_time_bins"] > 0
        assert result["num_freq_bins"] > 0

    def test_stft_freq_range(self, sine_signal):
        signal, fs = sine_signal
        result = compute_stft_spectrogram(signal, fs)
        assert result["freq_range_hz"][0] >= 0
        assert result["freq_range_hz"][1] <= fs / 2

    def test_stft_max_power_location(self, sine_signal):
        signal, fs = sine_signal
        result = compute_stft_spectrogram(signal, fs, nperseg=256)
        # Max power should be near 50 Hz
        assert abs(result["max_power_freq_hz"] - 50) < 20

    def test_stft_energy_per_band(self, sine_signal):
        signal, fs = sine_signal
        result = compute_stft_spectrogram(signal, fs)
        assert len(result["energy_per_band"]) > 0
        for band in result["energy_per_band"]:
            assert "band" in band
            assert "energy" in band
            assert band["energy"] >= 0

    def test_stft_handles_short_signal(self):
        signal = np.random.randn(100)
        result = compute_stft_spectrogram(signal, fs=1000, nperseg=256)
        assert result["num_time_bins"] > 0

    def test_stft_returns_the_segment_it_used(self):
        """nperseg is reduced to the signal length, noverlap to half of it."""
        signal = np.random.default_rng(1).standard_normal(100)
        result = compute_stft_spectrogram(signal, fs=1000, nperseg=256, noverlap=128)
        assert (result["nperseg"], result["noverlap"]) == (100, 50)


class TestComputeEnvelopeSpectrum:
    def test_envelope_detects_modulation(self, bearing_fault_signal):
        signal, fs = bearing_fault_signal
        result = compute_envelope_spectrum(
            signal, fs, frequency_range=(1000, 4000), num_peaks=10
        )
        # Should detect modulation at ~81 Hz
        freqs = [p["frequency_hz"] for p in result["top_peaks"]]
        has_81 = any(abs(f - 81) < 10 for f in freqs)
        assert has_81, f"Expected peak near 81 Hz, got {freqs[:5]}"

    def test_envelope_returns_peaks(self, sine_signal):
        signal, fs = sine_signal
        result = compute_envelope_spectrum(signal, fs)
        assert len(result["top_peaks"]) > 0

    def test_envelope_diagnosis_text(self, sine_signal):
        signal, fs = sine_signal
        result = compute_envelope_spectrum(signal, fs)
        assert "Envelope Spectrum Analysis" in result["diagnosis"]

    def test_envelope_handles_narrow_band(self, bearing_fault_signal):
        signal, fs = bearing_fault_signal
        result = compute_envelope_spectrum(signal, fs, frequency_range=(1500, 2500))
        assert len(result["top_peaks"]) > 0

    def test_envelope_num_samples(self, sine_signal):
        signal, fs = sine_signal
        result = compute_envelope_spectrum(signal, fs)
        assert result["num_envelope_samples"] == len(signal)


class TestBandValidation:
    """U9 (audit 2.8): invalid bands RAISE — the silent clamp/fallback that
    could quietly analyze a quasi-full band is gone."""

    def test_low_above_high_raises(self, sine_signal):
        signal, fs = sine_signal
        with pytest.raises(ValueError, match="filter_high"):
            compute_envelope_spectrum(signal, fs, frequency_range=(4000, 500))

    def test_high_above_nyquist_raises(self, sine_signal):
        signal, fs = sine_signal  # fs = 10 kHz, Nyquist 5 kHz
        with pytest.raises(ValueError, match="Nyquist"):
            compute_envelope_spectrum(signal, fs, frequency_range=(500, 6000))

    def test_non_positive_low_raises(self, sine_signal):
        signal, fs = sine_signal
        with pytest.raises(ValueError, match="filter_low"):
            compute_envelope_spectrum(signal, fs, frequency_range=(0, 2000))

    def test_band_at_nyquist_is_realizable(self, sine_signal):
        """An upper edge exactly AT Nyquist is allowed (realized 1 Hz
        below — a digital filter corner cannot sit at Nyquist)."""
        signal, fs = sine_signal
        result = compute_envelope_spectrum(signal, fs, frequency_range=(500, fs / 2))
        assert len(result["top_peaks"]) > 0

    def test_validator_direct(self):
        validate_bandpass_band(500, 4000, 10000)  # valid: no raise
        with pytest.raises(ValueError):
            validate_bandpass_band(500, 5001, 10000)

    def test_default_band_fs_aware_low_fs_no_raise(self):
        """The DEFAULT band (frequency_range omitted) must NOT raise on a
        legitimate low-fs signal: at fs=8 kHz (Nyquist 4 kHz) the old fixed
        (500, 5000) default raised because 5000 > 4000, even though
        500-3999 Hz is perfectly analyzable."""
        fs = 8000
        t = np.linspace(0, 1.0, fs, endpoint=False)
        signal = np.sin(2 * np.pi * 1500 * t)  # inside the 500-3999 band
        result = compute_envelope_spectrum(signal, fs)  # default band
        assert len(result["top_peaks"]) > 0

    def test_explicit_band_above_nyquist_still_raises_low_fs(self):
        """An EXPLICIT band above Nyquist is still a hard error (only the
        default is fs-aware; explicit bands are never silently clamped)."""
        fs = 8000  # Nyquist 4000 Hz
        t = np.linspace(0, 1.0, fs, endpoint=False)
        signal = np.sin(2 * np.pi * 1500 * t)
        with pytest.raises(ValueError, match="Nyquist"):
            compute_envelope_spectrum(signal, fs, frequency_range=(500, 5000))

    def test_default_band_matches_explicit_500_5000_at_10khz(self):
        """No-op guarantee: at fs=10000 Hz the fs-aware default resolves to
        the exact same band as the historical explicit (500, 5000), so the
        envelope peaks are byte-identical."""
        fs = 10000
        t = np.linspace(0, 1.0, fs, endpoint=False)
        carrier = np.sin(2 * np.pi * 2000 * t)
        signal = carrier * (1.0 + 0.5 * np.sin(2 * np.pi * 81 * t))
        default = compute_envelope_spectrum(signal, fs)
        explicit = compute_envelope_spectrum(signal, fs, frequency_range=(500, 5000))
        assert default["top_peaks"] == explicit["top_peaks"]


class TestEnvelopeDetrendWindow:
    """U9 INTENTIONAL CHANGE (audit 2.8): envelope mean subtraction + Hann
    window before the FFT. Expected-value tests, not golden — the old
    rectangular-window DC skirt buried the FTF zone."""

    def _am_signal(self, mod_freq, duration, depth=0.1, fs=10000):
        # Non-integer number of periods (duration 0.95 s) so the envelope's
        # DC component leaks across bins under a rectangular window.
        n = int(duration * fs)
        t = np.arange(n) / fs
        carrier = np.sin(2 * np.pi * 3000 * t)
        modulation = 1.0 + depth * np.sin(2 * np.pi * mod_freq * t)
        rng = np.random.default_rng(99)
        return carrier * modulation + 0.01 * rng.standard_normal(n), fs

    def test_ftf_zone_modulation_detected(self):
        """A weak 11 Hz (FTF-zone) modulation on a non-integer-period
        record is now visible: mean subtraction kills the DC skirt that
        used to dominate the low-frequency bins."""
        signal, fs = self._am_signal(mod_freq=11.0, duration=0.95, depth=0.1)
        result = compute_envelope_spectrum(
            signal, fs, frequency_range=(1000, 4000), num_peaks=5
        )
        freqs = [p["frequency_hz"] for p in result["top_peaks"]]
        assert any(abs(f - 11.0) < 2.0 for f in freqs), (
            f"Expected the 11 Hz FTF-zone modulation in the top peaks, " f"got {freqs}"
        )

    def test_unmodulated_carrier_no_low_freq_peaks(self):
        """With a constant envelope there is no genuine low-frequency
        content: the top peaks must not report DC-skirt artifacts."""
        fs = 10000
        n = int(0.95 * fs)  # non-integer periods -> worst case for leakage
        t = np.arange(n) / fs
        signal = np.sin(2 * np.pi * 3000 * t)
        result = compute_envelope_spectrum(
            signal, fs, frequency_range=(1000, 4000), num_peaks=5
        )
        # Any reported peak below 30 Hz must be far below full scale.
        for p in result["top_peaks"]:
            if p["frequency_hz"] < 30.0:
                assert p["magnitude_db"] < -20.0, (
                    f"DC-skirt artifact at {p['frequency_hz']} Hz "
                    f"({p['magnitude_db']} dB)"
                )


# ---------------------------------------------------------------------------
# Peaks read as lines of the signal. Every expected value below follows from
# how the signal is built (a sine of stated amplitude and frequency; a
# carrier whose amplitude is modulated with a stated depth), never from the
# engine.
# ---------------------------------------------------------------------------

AM_FS = 12000.0
AM_CARRIER_HZ = 3000.0

#: Window name -> (the engine's description of it, the numpy builder the two
#: spectra use).
WINDOWS = {
    "hamming": (spectral.HAMMING_WINDOW, np.hamming),
    "hann": (spectral.HANN_WINDOW, np.hanning),
}


def _windowed_spectrum(samples: np.ndarray, window_name: str):
    """Positive bins of ``|FFT(samples * window)|`` and the factor from them
    to amplitudes: ``2 / sum(window)``, written out here from numpy alone."""
    n = samples.size
    weights = WINDOWS[window_name][1](n)
    values = np.abs(fft(samples * weights))[1 : (n - 1) // 2 + 1]
    return values, 2.0 / float(np.sum(weights))


def _tone(amplitude: float, bins: float, n: int, phase: float = 0.7) -> np.ndarray:
    """A sine of the stated amplitude, *bins* cycles long over *n* samples."""
    return amplitude * np.cos(2 * np.pi * bins * np.arange(n) / n + phase)


def _lines(samples: np.ndarray, window_name: str, num_lines: int = 20, **kwargs):
    values, scale = _windowed_spectrum(samples, window_name)
    return spectral.find_spectral_lines(
        values,
        num_lines,
        samples.size,
        AM_FS / samples.size,
        WINDOWS[window_name][0],
        scale,
        **kwargs,
    )


def _read_every_line_above(patch) -> None:
    """Make the line search read every stronger peak above the analyzed
    range for each peak of the range: with bounds that are infinite, no
    line is ever left unread. The exhaustive search the search must agree
    with."""

    def unbounded(peaks, *args):
        return np.full(peaks.size, np.inf)

    patch.setattr(line_search, "_bound_into_the_range", unbounded)
    patch.setattr(line_search, "_bound_at_a_bin", unbounded)


def _count_reads(patch) -> list[int]:
    """The index of every peak read from now on, in the order read."""
    reads: list[int] = []
    read_line = line_search._read_line

    def counted(values, index, *args):
        reads.append(int(index))
        return read_line(values, index, *args)

    patch.setattr(line_search, "_read_line", counted)
    return reads


def _count_bounds(patch) -> list[tuple[int, int]]:
    """For every call of the sidelobe bound of lines in bins from now on:
    the number of bins handed over and the number of bounds computed (bins
    times lines)."""
    calls: list[tuple[int, int]] = []
    leakage = line_search._leakage

    def counted(bin_numbers, positions, *args):
        calls.append(
            (
                int(np.size(bin_numbers)),
                int(np.broadcast(bin_numbers, positions).size),
            )
        )
        return leakage(bin_numbers, positions, *args)

    patch.setattr(line_search, "_leakage", counted)
    return calls


def _interior_maxima(values: np.ndarray) -> int:
    """Number of bins above both their neighbours."""
    interior = values[1:-1]
    return int(np.sum((interior > values[:-2]) & (interior > values[2:])))


#: Record length of the spectra built from isolated bins, and their size.
SPIKE_N = 8000
SPIKE_BINS = (SPIKE_N - 1) // 2


def _spike_values(spikes: dict[int, float]) -> np.ndarray:
    """A spectrum of zeros with the given values at the given indices.

    Each isolated bin is a peak that does not have the shape of a line, so
    it is read as its bin: with a bin spacing of 1 Hz, a first bin of 1 and
    a scale of 1, index ``i`` reads the value at ``i + 1`` Hz."""
    values = np.zeros(SPIKE_BINS)
    for index, value in spikes.items():
        values[index] = value
    return values


def _spike_lines(spikes: dict[int, float], analyzed_bins=None, num_lines=50):
    return spectral.find_spectral_lines(
        _spike_values(spikes),
        num_lines,
        SPIKE_N,
        1.0,
        spectral.HAMMING_WINDOW,
        1.0,
        analyzed_bins=analyzed_bins,
    )


def _spike_bound(amplitude: float, line_index: int, at_index: int) -> float:
    """What one line of *amplitude* on the bin of *line_index* can put in the
    bin of *at_index*: the sidelobe bound at the distance of the line and at
    the distance of its mirror image about 0 Hz."""
    line_bin, at_bin = line_index + 1, at_index + 1
    window = spectral.HAMMING_WINDOW
    return amplitude * float(
        spectral.sidelobe_bound(at_bin - line_bin, SPIKE_N, window)[0]
        + spectral.sidelobe_bound(at_bin + line_bin, SPIKE_N, window)[0]
    )


def _modulated_carrier(
    depth: float,
    seconds: float,
    carrier_amplitude: float = 1.0,
    rate_hz: float = 100.0,
) -> np.ndarray:
    """``E0 (1 + m cos(2 pi fm t)) sin(2 pi fc t)``: the envelope is
    ``E0 (1 + m cos(2 pi fm t))``, of mean ``E0``, with one line of
    amplitude ``E0 m`` at ``fm``."""
    t = np.arange(int(round(AM_FS * seconds))) / AM_FS
    envelope = carrier_amplitude * (1.0 + depth * np.cos(2 * np.pi * rate_hz * t))
    return envelope * np.sin(2 * np.pi * AM_CARRIER_HZ * t)


def _strongest(result: dict):
    """The strongest peak of ``compute_envelope_spectrum`` and its line."""
    return max(
        zip(result["top_peaks"], result["lines"]), key=lambda pair: pair[0]["magnitude"]
    )


class TestWindowGains:
    @pytest.mark.parametrize("n", [3, 4, 10, 1001, 12000])
    def test_coherent_gain_is_the_mean_of_the_window(self, n):
        assert spectral.hamming_coherent_gain(n) == pytest.approx(
            float(np.sum(np.hamming(n))) / n, rel=1e-12
        )

    @pytest.mark.parametrize("n", [2, 1, 0, -5])
    def test_coherent_gain_needs_three_samples(self, n):
        with pytest.raises(ValueError, match="at least 3 samples"):
            spectral.hamming_coherent_gain(n)

    @pytest.mark.parametrize("n", [3, 4, 28, 1001, 12000])
    def test_envelope_scale_is_two_over_the_sum_of_the_window(self, n):
        assert spectral.envelope_amplitude_scale(n) == pytest.approx(
            2.0 / float(np.sum(np.hanning(n))), rel=1e-12
        )

    @pytest.mark.parametrize("n", [2, 1, 0, -3])
    def test_envelope_scale_needs_three_samples(self, n):
        with pytest.raises(ValueError, match="at least 3 samples"):
            spectral.envelope_amplitude_scale(n)

    def test_amplitude_spectrum_over_the_coherent_gain_is_two_x_over_sum_w(self):
        """The factor ``analyze_fft`` hands to the line reading."""
        rng = np.random.default_rng(3)
        samples = rng.standard_normal(4001)
        _, mags = amplitude_spectrum(samples, AM_FS)
        values, scale = _windowed_spectrum(samples, "hamming")
        np.testing.assert_allclose(
            mags / spectral.hamming_coherent_gain(samples.size),
            values * scale,
            rtol=1e-12,
        )


class TestWindowTransform:
    """The transform of the windows as numpy builds them (symmetric form)."""

    @pytest.mark.parametrize("window_name", sorted(WINDOWS))
    @pytest.mark.parametrize("n", [28, 29, 1000, 1001])
    def test_matches_the_window_as_numpy_builds_it(self, window_name, n):
        window, builder = WINDOWS[window_name]
        weights = builder(n)
        k = np.arange(n)
        for offset in np.linspace(-6.0, 6.0, 241):
            direct = abs(np.sum(weights * np.exp(-2j * np.pi * offset * k / n)))
            direct /= np.sum(weights)
            assert abs(spectral.window_transform(offset, n, window)) == pytest.approx(
                direct, abs=1e-12
            ), offset

    @pytest.mark.parametrize("window_name", sorted(WINDOWS))
    def test_tends_to_the_closed_form_of_the_periodic_window(self, window_name):
        """``sinc(x) (a0 - c x^2) / (a0 (1 - x^2))``, ``c = a0 - a1``: the
        difference falls as ``1 / n``, and is not negligible on a short
        record."""
        window, _ = WINDOWS[window_name]
        c = window.a0 - window.a1
        offsets = [x for x in np.linspace(0.0, 6.0, 121) if abs(x - 1.0) > 1e-9]

        def worst(n: int) -> float:
            return max(
                abs(
                    spectral.window_transform(x, n, window)
                    - np.sinc(x) * (window.a0 - c * x * x) / (window.a0 * (1 - x * x))
                )
                for x in offsets
            )

        assert worst(100_000) < 1e-5
        assert worst(1000) < 1e-3
        assert worst(28) > 1e-2

    @pytest.mark.parametrize(
        "window_name, reading", [("hamming", 0.8174), ("hann", 0.8488)]
    )
    def test_half_a_bin_off_reads_the_scalloping_loss(self, window_name, reading):
        """The largest bin of a line midway between two bins: 18 % low with
        the Hamming window, 15 % low with the Hann window. The values are
        those of the closed form at ``x = 0.5``."""
        window, _ = WINDOWS[window_name]
        c = window.a0 - window.a1
        closed_form = np.sinc(0.5) * (window.a0 - c / 4.0) / (window.a0 * 0.75)
        assert closed_form == pytest.approx(reading, abs=1e-4)
        assert spectral.window_transform(0.5, 12000, window) == pytest.approx(
            closed_form, abs=1e-4
        )

    @pytest.mark.parametrize("window_name", sorted(WINDOWS))
    @pytest.mark.parametrize("n", [64, 65, 1000, 1001])
    def test_sidelobe_bound_holds_everywhere_outside_the_main_lobe(
        self, window_name, n
    ):
        """Against the transform of the window itself, sampled 32 times per
        bin from 2 bins to ``n - 2`` bins."""
        window, builder = WINDOWS[window_name]
        weights = builder(n)
        pad = 32
        transform = np.abs(fft(weights, n * pad)) / np.sum(weights)
        offsets = np.arange(n * pad) / pad
        outside = (offsets >= 2.0) & (offsets <= n - 2.0)
        bound = spectral.sidelobe_bound(offsets[outside], n, window)
        # 1e-13: the rounding of the FFT where the transform vanishes.
        assert np.all(transform[outside] <= bound * (1.0 + 1e-9) + 1e-13)
        # The bound is reached at the top of each sidelobe, not a loose one.
        near = offsets[outside] <= 20.0
        assert np.max(transform[outside][near] / bound[near]) > 0.99

    @pytest.mark.parametrize("window_name", sorted(WINDOWS))
    def test_sidelobe_bound_tends_to_its_closed_form(self, window_name):
        """``|a0 - c x^2| / (a0 pi |x| |1 - x^2|)`` for many samples."""
        window, _ = WINDOWS[window_name]
        c = window.a0 - window.a1
        x = np.linspace(3.0, 60.0, 400)
        closed_form = np.abs(window.a0 - c * x * x) / (
            window.a0 * np.pi * x * np.abs(1 - x * x)
        )
        np.testing.assert_allclose(
            spectral.sidelobe_bound(x, 1_000_000, window), closed_form, rtol=1e-3
        )

    def test_sidelobe_bound_is_zero_inside_the_main_lobe_and_repeats(self):
        n = 1000
        window = spectral.HAMMING_WINDOW
        inside = spectral.sidelobe_bound(np.array([0.0, 0.5, -1.9, 1.99]), n, window)
        assert np.all(inside == 0.0)
        # The spectrum of a sampled record repeats every n bins.
        assert np.all(
            spectral.sidelobe_bound(np.array([n - 1.0, n + 1.5]), n, window) == 0.0
        )
        np.testing.assert_allclose(
            spectral.sidelobe_bound(np.array([7.3, -7.3, n + 7.3]), n, window),
            spectral.sidelobe_bound(np.array([7.3]), n, window)[0],
            rtol=1e-9,
        )

    @pytest.mark.parametrize("window_name", sorted(WINDOWS))
    @pytest.mark.parametrize("n", [64, 4001, 100_000, 6_000_000])
    def test_the_bound_of_one_offset_agrees_with_the_bound_of_many(
        self, window_name, n
    ):
        """The plain floating-point bound of one offset and the array bound
        are the same expression: equal to rounding at offsets inside and
        outside the main lobe, on both sides and one record length away."""
        window, _ = WINDOWS[window_name]
        rng = np.random.default_rng(3)
        offsets = np.concatenate(
            [
                rng.uniform(-n / 2.0, n / 2.0, 400),
                [0.0, 1.9, 2.0, -2.5, n - 3.3, n / 2.0],
            ]
        )
        together = spectral.sidelobe_bound(offsets, n, window)
        alone = [
            line_estimation._sidelobe_bound_at(float(x), n, window) for x in offsets
        ]
        assert np.count_nonzero(together) > 350
        assert alone == pytest.approx(together, rel=1e-9, abs=1e-18)
        assert [a == 0.0 for a in alone] == [t == 0.0 for t in together]


#: Offsets of a line from its nearest bin, both sides.
BIN_OFFSETS = [round(0.1 * k, 1) for k in range(-5, 6)]


class TestLineInterpolation:
    """A sine of amplitude A reads A wherever it falls between two bins."""

    @pytest.mark.parametrize("window_name", sorted(WINDOWS))
    @pytest.mark.parametrize("n", [4000, 4001])
    @pytest.mark.parametrize("offset", BIN_OFFSETS)
    def test_noise_free_sine_reads_its_amplitude_and_frequency(
        self, window_name, n, offset
    ):
        amplitude, position = 2.5, 400.0 + offset
        lines = _lines(_tone(amplitude, position, n), window_name)

        assert len(lines) == 1
        (line,) = lines
        assert line.status == spectral.LINE_INTERPOLATED
        assert line.reason == ""
        assert line.amplitude == pytest.approx(amplitude, rel=0.005)
        bin_hz = AM_FS / n
        assert abs(line.frequency_hz / bin_hz - position) <= 0.02
        # The largest bin alone never exceeds the line.
        assert line.bin_amplitude <= amplitude * (1.0 + 1e-6)
        assert abs(line.bin_frequency_hz / bin_hz - position) <= 0.5 + 1e-9

    @pytest.mark.parametrize(
        "window_name, percent_low", [("hamming", 18), ("hann", 15)]
    )
    def test_the_largest_bin_alone_reads_up_to_18_or_15_percent_low(
        self, window_name, percent_low
    ):
        """What the interpolation removes: midway between two bins the
        largest bin is low by the scalloping loss of the window."""
        (line,) = _lines(_tone(1.0, 400.5, 4000), window_name)
        assert round(100.0 * (1.0 - line.bin_amplitude)) == percent_low
        assert round(100.0 * line.worst_case_low) == percent_low
        assert line.amplitude == pytest.approx(1.0, rel=0.005)

    @pytest.mark.parametrize("window_name", sorted(WINDOWS))
    def test_same_line_reads_the_same_at_three_record_lengths(self, window_name):
        """A 1000.47 Hz sine of amplitude 1.7, 0.5 s, 2 s and 10 s long: off
        a bin at every length, by 0.235, 0.06 and 0.3 of a bin."""
        readings, largest_bins = [], []
        for seconds in (0.5, 2.0, 10.0):
            n = int(AM_FS * seconds)
            (line,) = _lines(_tone(1.7, 1000.47 * seconds, n), window_name)
            readings.append(line.amplitude)
            largest_bins.append(line.bin_amplitude)
        assert readings == pytest.approx([1.7, 1.7, 1.7], rel=1e-3)
        # The largest bins alone differ by several percent between lengths.
        assert max(largest_bins) / min(largest_bins) > 1.05

    @pytest.mark.parametrize("window_name", sorted(WINDOWS))
    def test_noisy_sine_stays_within_the_noise_of_its_bins(self, window_name):
        """White noise of standard deviation ``sigma`` puts, in each
        quadrature of a gain-corrected bin, a deviation
        ``s = sigma sqrt(2 sum(w^2)) / sum(w)``. The estimate is built from
        two such bins. Stated bounds over 60 seeded records: every amplitude
        within ``5 s`` of the truth, every frequency within ``5 s / A``
        bins, and a root-mean-square amplitude error below ``1.5 s``."""
        window, builder = WINDOWS[window_name]
        n, amplitude, sigma = 4000, 1.0, 0.05
        weights = builder(n)
        s = sigma * np.sqrt(2.0 * np.sum(weights**2)) / np.sum(weights)
        assert s < 0.002  # the bounds below are tighter than 1 % of the line

        errors = []
        for seed in range(60):
            position = 400.0 + BIN_OFFSETS[seed % len(BIN_OFFSETS)]
            noise = sigma * np.random.default_rng([8421, seed]).standard_normal(n)
            lines = _lines(_tone(amplitude, position, n) + noise, window_name)
            line = max(lines, key=lambda found: found.bin_amplitude)
            assert line.status == spectral.LINE_INTERPOLATED, seed
            assert abs(line.amplitude - amplitude) <= 5.0 * s, seed
            assert abs(line.frequency_hz / (AM_FS / n) - position) <= 5.0 * s, seed
            errors.append(line.amplitude - amplitude)
        assert np.sqrt(np.mean(np.square(errors))) < 1.5 * s


class TestLineConditions:
    """Where the conditions of the estimate fail, the peak keeps its largest
    bin and says why."""

    def test_peak_two_bins_from_0_hz_is_a_lower_bound(self):
        """A sine 2.3 bins long: its peak has one analyzed bin below it."""
        lines = _lines(_tone(1.0, 2.3, 4000), "hamming")
        line = lines[0]
        assert line.bin_index == 1
        assert line.status == spectral.LINE_LOWER_BOUND
        assert line.reason == ("peak within two bins of the end of the analyzed range")
        assert line.amplitude == line.bin_amplitude
        assert line.frequency_hz == line.bin_frequency_hz

    def test_peak_two_bins_from_the_end_of_the_range_is_a_lower_bound(self):
        samples = _tone(1.0, 400.3, 4000)
        values, scale = _windowed_spectrum(samples, "hamming")
        # Range cut one bin above the peak bin (bin 400 is index 399).
        cut = spectral.find_spectral_lines(
            values, 20, 4000, 3.0, spectral.HAMMING_WINDOW, scale, analyzed_bins=401
        )
        (line,) = cut
        assert line.bin_index == 399
        assert line.status == spectral.LINE_LOWER_BOUND
        assert 0.82 <= line.amplitude <= 1.0
        # One bin more and the same peak is interpolated.
        (line,) = spectral.find_spectral_lines(
            values, 20, 4000, 3.0, spectral.HAMMING_WINDOW, scale, analyzed_bins=402
        )
        assert line.status == spectral.LINE_INTERPOLATED
        assert line.amplitude == pytest.approx(1.0, rel=0.005)

    def test_weaker_of_two_lines_three_bins_apart_is_not_interpolated(self):
        """The main lobes overlap: the bins beside the weaker peak do not
        fall away towards the stronger line."""
        n = 4000
        samples = _tone(1.0, 400.2, n) + _tone(0.5, 403.2, n, phase=1.7)
        lines = _lines(samples, "hamming")
        strong, weak = lines[0], lines[1]
        assert strong.status == spectral.LINE_INTERPOLATED
        assert strong.amplitude == pytest.approx(1.0, rel=0.01)
        assert weak.status == spectral.LINE_LOWER_BOUND
        assert weak.reason == (
            "the bins around the peak do not have the shape of one stationary line"
        )
        assert weak.amplitude == weak.bin_amplitude

    def test_larger_neighbour_too_low_for_a_line_is_not_interpolated(self):
        """A lone bin: no window spreads a stationary line so little. A
        neighbour short of the on-bin value by less than the tolerance is
        read as a line on the bin."""
        window = spectral.HANN_WINDOW
        on_bin = spectral.window_transform(1.0, 4000, window)
        assert on_bin == pytest.approx(0.5, abs=1e-3)

        def read(neighbour: float):
            values = np.zeros(41)
            values[19:22] = [neighbour, 1.0, neighbour]
            (line,) = spectral.estimate_lines(values, [20], 4000, 1.0, window, 2.0)
            return line

        assert read(0.2).status == spectral.LINE_LOWER_BOUND
        assert read(0.2).amplitude == 2.0
        close = read(on_bin - 0.5 * spectral.AMPLITUDE_TOLERANCE * (1.0 + on_bin))
        assert close.status == spectral.LINE_INTERPOLATED
        assert close.amplitude == pytest.approx(2.0, rel=1e-12)
        assert close.frequency_hz == pytest.approx(21.0, rel=1e-12)
        far = read(on_bin - 2.0 * spectral.AMPLITUDE_TOLERANCE * (1.0 + on_bin))
        assert far.status == spectral.LINE_LOWER_BOUND

    def test_a_bin_inside_the_main_lobe_of_a_stronger_line_is_unresolved(self):
        """The bin beside the peak of one line, read as a peak of its own."""
        samples = _tone(1.0, 400.0, 4000)
        values, scale = _windowed_spectrum(samples, "hann")
        strong, beside = spectral.estimate_lines(
            values, [399, 400], 4000, 3.0, spectral.HANN_WINDOW, scale
        )
        assert strong.status == spectral.LINE_INTERPOLATED
        assert beside.status == spectral.LINE_UNRESOLVED
        assert beside.stronger_line_hz == pytest.approx(strong.frequency_hz)
        assert beside.amplitude == beside.bin_amplitude

    def test_two_bins_from_a_stronger_line_reads_the_same_below_and_above(self):
        """10 000 samples at 25 600 Hz: bins 2.56 Hz apart, a spacing that is
        not exact in binary (148.48 Hz over 2.56 Hz is not 58). A sine of
        amplitude 1 on bin 58 and one of 0.6, a quarter turn apart, on bin 56
        or on bin 60: exactly two bins away, where the main lobe of the
        stronger line ends. Two bins away the Hamming sidelobe bound is
        ``|a0 - 4 c| / (6 pi a0)``, 2.2 % of the line, and the weaker sine
        stands far above twice that: it is a peak of its own. Neither peak
        has the shape of one line (the other is inside its main lobe), so
        each is read as its bin. The weaker one reads the same on both
        sides: in a given list of peaks, in the search over the whole
        spectrum, and with the stronger line above the analyzed range."""
        n, fs = 10_000, 25_600.0
        bin_hz = fs / n
        assert bin_hz == 2.56 and (58 * bin_hz) / bin_hz != 58
        bound = abs(0.54 - 4 * 0.08) / (6 * np.pi * 0.54)
        assert spectral.SIDELOBE_MARGIN * bound == pytest.approx(0.043, abs=0.001)
        scale = 1.0 / spectral.hamming_coherent_gain(n)
        window = spectral.HAMMING_WINDOW

        read = {}
        for weak_bin in (56, 60):
            samples = _tone(1.0, 58.0, n, phase=0.0) + _tone(
                0.6, float(weak_bin), n, phase=np.pi / 2
            )
            _, values = amplitude_spectrum(samples, fs)
            # Bin number b is index b - 1.
            strong, weak = spectral.estimate_lines(
                values, [57, weak_bin - 1], n, bin_hz, window, scale
            )
            assert strong.status == spectral.LINE_LOWER_BOUND
            assert strong.position_bins == 58.0
            assert strong.frequency_hz == 58 * bin_hz
            assert weak.bin_amplitude == pytest.approx(0.6, rel=0.01)
            read[weak_bin] = weak
            searched = spectral.find_spectral_lines(
                values, 20, n, bin_hz, window, scale
            )
            assert {57: strong, weak_bin - 1: weak}.items() <= {
                line.bin_index: line for line in searched
            }.items(), weak_bin
        assert read[56].status == read[60].status == spectral.LINE_LOWER_BOUND
        assert read[56].position_bins == 56.0 and read[60].position_bins == 60.0

        # Bins 1 to 57 analyzed: the stronger line is above the range.
        samples = _tone(1.0, 58.0, n, phase=0.0) + _tone(0.6, 56.0, n, phase=np.pi / 2)
        _, values = amplitude_spectrum(samples, fs)
        below = spectral.find_spectral_lines(
            values, 20, n, bin_hz, window, scale, analyzed_bins=57
        )
        assert [line.status for line in below if line.bin_index == 55] == [
            spectral.LINE_LOWER_BOUND
        ]

    def test_two_bins_from_a_stronger_bin_is_a_sidelobe_below_and_above(self):
        """The same bins, 2.56 Hz apart, as isolated values: 1 on bin 58 and
        0.02 on bin 56 or on bin 60, below twice the sidelobe bound two bins
        from the stronger one (0.043). It is attributed to the sidelobes on
        both sides. The search lists the stronger bin alone, and nothing
        when the stronger bin is above the analyzed range.

        The record has 123 samples, 61 bins. The sidelobe bound folds a
        distance into one period of the spectrum by adding half the number
        of samples; on a longer record that sum rounds a distance one
        rounding step short of two bins back to two, and only the test for
        the main lobe in the reading of a peak tells the two apart."""
        n, bin_hz = 123, 2.56
        short_of_two = abs(56 - (58 * bin_hz) / bin_hz)
        assert short_of_two < 2 and short_of_two + n / 2 < 2 + n / 2
        window = spectral.HAMMING_WINDOW
        read = {}
        for weak_bin in (56, 60):
            values = np.zeros(61)
            values[[57, weak_bin - 1]] = [1.0, 0.02]
            strong, weak = spectral.estimate_lines(
                values, [57, weak_bin - 1], n, bin_hz, window, 1.0
            )
            assert strong.position_bins == 58.0
            read[weak_bin] = weak
            assert spectral.find_spectral_lines(values, 20, n, bin_hz, window, 1.0) == [
                strong
            ]
        assert read[56].status == read[60].status == spectral.LINE_SIDELOBE
        assert read[56].stronger_line_hz == read[60].stronger_line_hz == 58 * bin_hz
        # 0.0216 for the line two bins away, plus its mirror image, which on
        # this short record is 9 and 5 bins away.
        assert 0.0216 < read[56].leakage_bound < 0.035
        assert 0.0216 < read[60].leakage_bound < 0.035

        # Bins 1 to 57 analyzed: the stronger bin is above the range.
        values = np.zeros(61)
        values[[57, 55]] = [1.0, 0.02]
        assert (
            spectral.find_spectral_lines(
                values, 20, n, bin_hz, window, 1.0, analyzed_bins=57
            )
            == []
        )

    def test_a_sidelobe_maximum_is_attributed_to_its_line(self):
        samples = _tone(1.0, 400.4, 4000)
        values, scale = _windowed_spectrum(samples, "hamming")
        # The local maximum of the sidelobes above the line.
        candidates = [
            i for i in range(401, 420) if values[i - 1] < values[i] > values[i + 1]
        ]
        strong, lobe = spectral.estimate_lines(
            values, [399, candidates[0]], 4000, 3.0, spectral.HAMMING_WINDOW, scale
        )
        assert strong.status == spectral.LINE_INTERPOLATED
        assert lobe.status == spectral.LINE_SIDELOBE
        assert lobe.stronger_line_hz == pytest.approx(400.4 * 3.0, abs=0.06)
        assert lobe.bin_amplitude < spectral.SIDELOBE_MARGIN * lobe.leakage_bound
        assert lobe.bin_amplitude < 0.01  # Hamming sidelobes: below 1 % of the line

    def test_leakage_of_a_stronger_line_is_reported_with_the_estimate(self):
        """Two lines 6.3 bins apart: the weaker one is interpolated, and the
        bound of what the stronger one leaks into it is stated. The estimate
        is off by no more than that bound over the window's reading."""
        n = 4000
        samples = _tone(1.0, 400.2, n) + _tone(0.5, 406.5, n, phase=1.7)
        strong, weak = _lines(samples, "hamming")
        assert weak.status == spectral.LINE_INTERPOLATED
        assert weak.stronger_line_hz == pytest.approx(strong.frequency_hz)
        assert weak.leakage_bound > spectral.AMPLITUDE_TOLERANCE * weak.bin_amplitude
        assert weak.leakage_bound < 0.01  # under 1 % of the stronger line
        assert abs(weak.amplitude - 0.5) <= weak.leakage_bound / 0.8
        assert strong.leakage_bound == 0.0 and strong.stronger_line_hz is None

    def test_the_leakage_is_the_largest_bound_of_one_line_not_a_sum(self):
        """Lines of 1.0 at 100 Hz and 0.8 at 400 Hz and a weak one of 0.02
        at 250 Hz, 150 bins from each (isolated bins, read as their bins).
        The first can put more into the weak bin than the second: it is
        stronger and its mirror image about 0 Hz is nearer. Each bound is
        above 1 % of the weak bin. The figure is the bound of the first
        alone, and the first is the line named."""
        first, second = _spike_bound(1.0, 99, 249), _spike_bound(0.8, 399, 249)
        assert first > second > spectral.AMPLITUDE_TOLERANCE * 0.02
        weak = spectral.estimate_lines(
            _spike_values({99: 1.0, 399: 0.8, 249: 0.02}),
            [99, 399, 249],
            SPIKE_N,
            1.0,
            spectral.HAMMING_WINDOW,
            1.0,
        )[2]
        assert weak.leakage_bound == pytest.approx(first, rel=1e-12)
        assert weak.stronger_line_hz == 100.0
        assert weak.leakage_bound < 0.7 * (first + second)

    def test_no_figure_when_no_single_line_reaches_the_note_threshold(self):
        """The same two lines and a weak one of 0.06: each line alone can
        put less than 1 % of it into its bin, the two together more. No
        figure and no line are reported, and the text has no sentence on
        sidelobes."""
        first, second = _spike_bound(1.0, 99, 249), _spike_bound(0.8, 399, 249)
        assert first < spectral.AMPLITUDE_TOLERANCE * 0.06 < first + second
        weak = spectral.estimate_lines(
            _spike_values({99: 1.0, 399: 0.8, 249: 0.06}),
            [99, 399, 249],
            SPIKE_N,
            1.0,
            spectral.HAMMING_WINDOW,
            1.0,
        )[2]
        assert weak.leakage_bound == 0.0
        assert weak.stronger_line_hz is None
        assert "sidelobes" not in spectral.describe_line(weak, "g")

    def test_two_lines_closer_than_the_main_lobe_are_read_as_one(self):
        """A stated limit, not a feature: 1.5 bins apart, the two lines merge
        into one main lobe and the reading describes neither."""
        n = 4000
        samples = _tone(1.0, 400.2, n, phase=0.0) + _tone(0.8, 401.7, n, phase=0.0)
        lines = _lines(samples, "hamming")
        assert len(lines) == 1
        assert lines[0].status == spectral.LINE_INTERPOLATED
        assert lines[0].amplitude not in (
            pytest.approx(1.0, rel=0.02),
            pytest.approx(0.8, rel=0.02),
        )


class TestFindSpectralLines:
    """The lines of a spectrum: interior local maxima, strongest first, the
    sidelobes of a stronger line left out."""

    def _find(self, values, num_lines=20, **kwargs):
        return spectral.find_spectral_lines(
            np.asarray(values, dtype=float),
            num_lines,
            4000,
            1.0,
            spectral.HAMMING_WINDOW,
            1.0,
            **kwargs,
        )

    def test_the_first_and_the_last_bin_are_never_peaks(self):
        assert self._find([3.0, 1.0, 2.0, 5.0]) == []
        assert [line.bin_index for line in self._find([3.0, 1.0, 4.0, 1.0, 5.0])] == [2]

    def test_the_skirt_of_a_constant_offset_is_not_a_peak(self):
        """Offset 2.5 and a sine of amplitude 1.0 at 120.3 bins. The first
        bin, on the skirt of the offset, is the largest bin of the spectrum;
        the only line is the sine."""
        n = 4000
        samples = 2.5 + _tone(1.0, 120.3, n)
        values, scale = _windowed_spectrum(samples, "hamming")
        assert int(np.argmax(values)) == 0
        lines = spectral.find_spectral_lines(
            values, 20, n, 3.0, spectral.HAMMING_WINDOW, scale
        )
        assert len(lines) == 1
        assert lines[0].bin_index == 119
        assert lines[0].amplitude == pytest.approx(1.0, rel=0.005)

    def test_a_line_above_the_analyzed_range_is_not_a_peak_of_it(self):
        """A sine at 400.4 bins and a range that ends below it: neither the
        last bin, on the skirt of the line, nor the sidelobes of the line
        inside the range are listed."""
        n = 4000
        values, scale = _windowed_spectrum(_tone(1.0, 400.4, n), "hamming")
        for analyzed_bins in (398, 390, 300):
            found = spectral.find_spectral_lines(
                values,
                20,
                n,
                3.0,
                spectral.HAMMING_WINDOW,
                scale,
                analyzed_bins=analyzed_bins,
            )
            assert found == [], analyzed_bins
        # A weaker line inside the range is still found.
        values, scale = _windowed_spectrum(
            _tone(1.0, 400.4, n) + _tone(0.05, 250.3, n), "hamming"
        )
        (line,) = spectral.find_spectral_lines(
            values, 20, n, 3.0, spectral.HAMMING_WINDOW, scale, analyzed_bins=390
        )
        assert line.bin_index == 249
        assert line.amplitude == pytest.approx(0.05, rel=0.01)

    @pytest.mark.parametrize("window_name", sorted(WINDOWS))
    @pytest.mark.parametrize("n", [4000, 4001])
    @pytest.mark.parametrize("position", [100.1, 100.3, 100.45, 1500.2, 1500.4])
    def test_one_line_without_noise_is_listed_once(self, window_name, n, position):
        """A noise-free sine between two bins: the whole list holds the line
        alone. With the Hamming window the spectrum has two more local
        maxima, the first sidelobe on each side, 43 dB below the line."""
        values, _ = _windowed_spectrum(_tone(1.0, position, n), window_name)
        if window_name == "hamming":
            interior = values[1:-1]
            maxima = (interior > values[:-2]) & (interior > values[2:])
            assert np.sum(maxima & (interior > 1e-3 * np.max(values))) == 3
        lines = _lines(_tone(1.0, position, n), window_name)
        assert [line.bin_index for line in lines] == [int(round(position)) - 1]

    def test_two_lines_without_noise_are_listed_once_each(self):
        """Two noise-free sines between bins, 800 bins apart, amplitudes 1.0
        and 0.3: the list holds the two lines and nothing else."""
        n = 4000
        samples = _tone(1.0, 400.3, n) + _tone(0.3, 1200.45, n, phase=2.1)
        lines = _lines(samples, "hamming")
        assert [line.bin_index for line in lines] == [399, 1199]
        assert lines[0].amplitude == pytest.approx(1.0, rel=0.005)
        assert lines[1].amplitude == pytest.approx(0.3, rel=0.005)

    @pytest.mark.parametrize("seconds", [1.0, 2.0, 10.0])
    def test_a_sine_on_a_bin_without_noise_is_one_line(self, seconds):
        n = int(AM_FS * seconds)
        _, mags = amplitude_spectrum(_tone(1.0, 1000.0 * seconds, n), AM_FS)
        lines = spectral.find_spectral_lines(
            mags,
            20,
            n,
            AM_FS / n,
            spectral.HAMMING_WINDOW,
            1.0 / spectral.hamming_coherent_gain(n),
        )
        assert [line.bin_frequency_hz for line in lines] == [pytest.approx(1000.0)]
        assert lines[0].amplitude == pytest.approx(1.0, rel=1e-6)

    def test_a_second_line_is_listed_above_the_sidelobes_and_not_below(self):
        """50 bins from a line of amplitude 1 the Hamming sidelobes are
        bounded by ``|a0 - c x^2| / (a0 pi x |1 - x^2|)``, about 0.001. A
        second line of 0.05 stands far above twice that and is listed; one
        of 0.0001 lies below it and is attributed to the sidelobes."""
        n = 4000
        bound = abs(0.54 - 0.08 * 50.0**2) / (0.54 * np.pi * 50.0 * (50.0**2 - 1))
        assert 0.0009 < bound < 0.001
        assert 0.0001 < spectral.SIDELOBE_MARGIN * bound < 0.05

        listed = _lines(_tone(1.0, 400.3, n) + _tone(0.05, 450.4, n), "hamming")
        assert [line.bin_index for line in listed] == [399, 449]
        assert listed[1].amplitude == pytest.approx(0.05, rel=0.03)

        alone = _lines(_tone(1.0, 400.3, n) + _tone(0.0001, 450.4, n), "hamming")
        assert [line.bin_index for line in alone] == [399]

    def test_strongest_first_then_frequency_order(self):
        values = [0.0, 5.0, 0.0, 9.0, 0.0, 2.0, 0.0, 7.0, 0.0]
        assert [line.bin_index for line in self._find(values, 2)] == [3, 7]
        assert [line.bin_index for line in self._find(values, 3)] == [1, 3, 7]
        assert [line.bin_index for line in self._find(values, 10)] == [1, 3, 5, 7]

    def test_equal_peaks_keep_the_lower_frequencies(self):
        values = [0.0, 4.0, 0.0, 4.0, 0.0, 4.0, 0.0]
        assert [line.bin_index for line in self._find(values, 2)] == [1, 3]

    def test_a_flat_top_is_one_peak(self):
        values = [0.0, 2.0, 2.0, 0.0, 1.0, 0.0]
        assert [line.bin_index for line in self._find(values, 5)] == [1, 4]

    def test_a_spectrum_without_an_interior_maximum_has_no_line(self):
        assert self._find(np.zeros(100)) == []
        assert self._find(np.zeros(0)) == []
        assert self._find(np.full(50, 3.0)) == []
        assert self._find(np.linspace(5.0, 1.0, 50)) == []

    def test_a_local_maximum_far_below_the_strongest_is_not_a_peak(self):
        """Half the sampling rate away from a line the sidelobes of the Hann
        window vanish, so only the floor decides between the two small
        maxima."""
        floor = spectral.PEAK_FLOOR_RATIO
        assert floor == 1e-9
        values = np.zeros(2500)
        values[[10, 2009, 2011]] = [1.0, 2 * floor, floor / 2]
        lines = spectral.find_spectral_lines(
            values, 5, 4000, 1.0, spectral.HANN_WINDOW, 1.0
        )
        assert [line.bin_index for line in lines] == [10, 2009]

    def test_the_search_order_does_not_change_the_result(self, monkeypatch):
        """Reading a few candidates at a time, or all at once, lists the
        same lines: noise with five sines, and a noise-free pair."""
        n = 4000
        rng = np.random.default_rng(77)
        noisy = 0.3 * rng.standard_normal(n) + sum(
            _tone(a, p, n, phase=p)
            for a, p in ((1.0, 211.3), (0.7, 508.5), (0.2, 730.1), (0.05, 99.9))
        )
        clean = _tone(1.0, 300.4, n) + _tone(0.02, 1200.3, n)
        for samples in (noisy, clean):
            for num_lines in (1, 3, 20):
                results = []
                for per_line in (1, 16, 10**9):
                    monkeypatch.setattr(line_search, "_HEAD_PER_LINE", per_line)
                    results.append(_lines(samples, "hamming", num_lines))
                assert results[0] == results[1] == results[2], num_lines
                assert 1 <= len(results[0]) <= num_lines

    def test_lines_are_in_frequency_order_and_never_adjacent(self):
        rng = np.random.default_rng(31)
        samples = _tone(1.0, 333.3, 4000) + rng.standard_normal(4000)
        lines = _lines(samples, "hamming")
        indices = [line.bin_index for line in lines]
        assert len(indices) == 20
        assert indices == sorted(indices)
        assert all(b - a > 1 for a, b in zip(indices, indices[1:]))

    @pytest.mark.parametrize("num_lines", [0, -1])
    def test_num_lines_must_be_positive(self, num_lines):
        with pytest.raises(ValueError, match="num_lines must be at least 1"):
            self._find(np.arange(5.0), num_lines)

    def test_arguments_are_checked(self):
        with pytest.raises(ValueError, match="1-D"):
            self._find(np.zeros((3, 3)))
        with pytest.raises(ValueError, match="analyzed_bins"):
            self._find(np.zeros(10), analyzed_bins=11)
        with pytest.raises(ValueError, match="at least 3 samples"):
            spectral.find_spectral_lines(
                np.zeros(10), 5, 2, 1.0, spectral.HAMMING_WINDOW, 1.0
            )
        with pytest.raises(ValueError, match="bin spacing"):
            spectral.estimate_lines(
                np.zeros(10), [3], 100, 0.0, spectral.HANN_WINDOW, 1.0
            )

    def test_lines_below_a_strong_line_just_above_the_range(self):
        """4000 samples, analyzed range bins 1 to 200. A line of amplitude 2
        at 203.4 bins, 3.4 bins above the range; inside it, lines of 1.0 at
        60.3 bins, 0.5 at 120 bins and 0.3 at 170.45 bins; noise of r.m.s.
        0.001 (seeded), whose bins read about 0.0001.

        Far from a line of amplitude ``A`` the Hamming sidelobes are bounded
        by ``0.047 A / x``, ``x`` bins away. The line above the range puts
        up to 0.0005 at the bottom of the range and 0.003 at 170 bins: the
        noise maxima inside the range lie below twice that and belong to
        its sidelobes, and each of the three lines stands far above it. The
        list holds the three lines, in frequency order, each interpolated.
        At the weakest of them the line above the range leaks more than the
        other two (0.047 x 2 / 33 against 0.047 / 110 and 0.047 x 0.5 / 50),
        so that line is the one its leakage bound names."""
        n = 4000
        above = (2.0, 203.4)
        inside = ((1.0, 60.3), (0.5, 120.0), (0.3, 170.45))
        rng = np.random.default_rng(404)
        samples = 0.001 * rng.standard_normal(n) + sum(
            _tone(amplitude, position, n, phase=position)
            for amplitude, position in (above, *inside)
        )
        lines = _lines(samples, "hamming", analyzed_bins=200)

        bin_hz = AM_FS / n
        tolerance_hz = 0.05 * bin_hz
        # Bin number b is index b - 1: the peak bin of each line, in order.
        assert [line.bin_index for line in lines] == [59, 119, 169]
        assert [line.status for line in lines] == [spectral.LINE_INTERPOLATED] * 3
        for line, (amplitude, position) in zip(lines, inside):
            assert line.amplitude == pytest.approx(amplitude, rel=0.02)
            assert line.frequency_hz == pytest.approx(
                position * bin_hz, abs=tolerance_hz
            )
        weakest = lines[2]
        assert weakest.stronger_line_hz == pytest.approx(
            above[1] * bin_hz, abs=tolerance_hz
        )
        assert 0.002 < weakest.leakage_bound < 0.006
        # The same record read up to the Nyquist frequency lists the line
        # above the range as well (bin 203, index 202), and reads the three
        # lines below it the same.
        whole = {line.bin_index: line for line in _lines(samples, "hamming")}
        assert 202 in whole
        assert [whole[line.bin_index] for line in lines] == lines


class TestTheCostOfTestingCandidates:
    """How many sidelobe bounds the line search computes over the whole
    spectrum: counted, never timed."""

    @pytest.mark.parametrize("sines", [10, 19])
    @pytest.mark.parametrize("between_bins", [0.0, 0.37])
    def test_a_clean_record_costs_its_candidates_not_candidates_times_lines(
        self, monkeypatch, sines, between_bins
    ):
        """200 000 samples: *sines* sines evenly spread over the spectrum,
        on bins or 0.37 bins above them, of amplitude 1.0 down to 0.46, and
        noise of r.m.s. 1e-6 (seeded). The noise puts a local maximum in
        about every third bin, some 29 000 in all (10 000 to 19 000 with the
        sines between bins, whose skirts are smooth and stand above the
        noise), each below twice the sidelobe bound of a line: every one is
        drawn and attributed to a line, and the list holds the sines alone.

        A candidate one line accounts for is not tested against another, and
        the nearest lines are tried first, so the bounds computed stay within
        twice the candidates plus the lines. Testing every candidate against
        every line computes their product, several times that. So does
        trying the lines in the order they were read when the sines lie
        between bins: their sidelobes are then at their bound in every bin,
        a candidate reads up to their sum, and the first line tried seldom
        accounts for it."""
        n = 200_000
        rng = np.random.default_rng(606)
        on_bins = [round((j + 0.5) * (n // 2) / sines) for j in range(sines)]
        samples = 1e-6 * rng.standard_normal(n) + sum(
            _tone(1.0 - 0.03 * j, position + between_bins, n, phase=j)
            for j, position in enumerate(on_bins)
        )
        values, scale = _windowed_spectrum(samples, "hamming")
        maxima = _interior_maxima(values)
        assert maxima > 10_000

        bounds = _count_bounds(monkeypatch)
        lines = spectral.find_spectral_lines(
            values, 20, n, AM_FS / n, spectral.HAMMING_WINDOW, scale
        )
        assert [line.bin_index for line in lines] == [p - 1 for p in on_bins]
        computed = sum(count for _, count in bounds)
        # Every candidate was drawn and tested, none of them against every
        # line.
        assert maxima - sines <= computed <= 2 * (maxima + sines)
        assert maxima * sines > 4 * computed

    def test_a_long_noise_record_tests_a_head_per_line_not_every_candidate(
        self, monkeypatch
    ):
        """Noise alone, 200 000 samples, 20 lines asked for over the whole
        spectrum, which holds some 29 000 local maxima. The search draws the
        strongest 16 per line asked for and tests only those against each
        line it reads: the candidates handed to the sidelobe bound number at
        most that head for each line listed. Testing every candidate against
        every line hands over all 29 000 for each line."""
        n, num_lines = 200_000, 20
        rng = np.random.default_rng(707)
        values, scale = _windowed_spectrum(rng.standard_normal(n), "hamming")
        maxima = _interior_maxima(values)
        assert maxima > 25_000

        bounds = _count_bounds(monkeypatch)
        lines = spectral.find_spectral_lines(
            values, num_lines, n, AM_FS / n, spectral.HAMMING_WINDOW, scale
        )
        assert len(lines) == num_lines
        head = line_search._HEAD_PER_LINE * num_lines
        assert 50 * head < maxima
        tested = sum(bins for bins, _ in bounds)
        assert len(lines) <= tested <= head * len(lines)


class TestLinesAboveTheAnalyzedRange:
    """Which peaks above the analyzed range the line search reads, and that
    leaving the others unread changes no listed line."""

    #: Isolated bins inside an analyzed range of 200 bins: 0.2 at 50 Hz and
    #: 0.05 at 120 Hz, the smallest peak of the range.
    INSIDE = {49: 0.2, 119: 0.05}
    RANGE = 200
    #: Index of a bin at 3000 Hz, 2800 bins above the range.
    FAR = 2999

    def _bound_before_reading(self, value: float, index: int) -> float:
        """What the peak at *index* can put anywhere in the range, as the
        search bounds it before reading it: the peak over the reading of a
        line half a bin off, times the sidelobe bound half a bin nearer than
        the last analyzed bin, twice (the line and its mirror image)."""
        window = spectral.HAMMING_WINDOW
        distance = index - (self.RANGE - 1) - 0.5
        return (
            2.0
            * value
            / spectral.window_transform(0.5, SPIKE_N, window)
            * float(spectral.sidelobe_bound(distance, SPIKE_N, window)[0])
        )

    @pytest.mark.parametrize("window_name", sorted(WINDOWS))
    @pytest.mark.parametrize("n", [64, 4096, 100_000, 6_000_000])
    def test_beyond_the_turn_the_sidelobe_bound_falls(self, window_name, n):
        """From the turn outwards the bound never rises (to rounding), and
        the bound that costs one division is above it."""
        window, _ = WINDOWS[window_name]
        turn = line_search._sidelobe_turn(window)
        offsets = np.unique(
            np.concatenate(
                [
                    np.arange(turn, min(turn + 60.0, n / 2.0), 0.01),
                    np.geomspace(turn, n / 2.0, 20_000),
                ]
            )
        )
        bound = spectral.sidelobe_bound(offsets, n, window)
        assert np.all(np.diff(bound) <= 1e-18)
        assert np.all(line_search._crude_sidelobe_bound(offsets, n, window) >= bound)

    def test_the_hamming_bound_rises_before_its_turn(self):
        """The Hamming bound falls to nearly zero 2.6 bins from the line and
        is larger again 4.35 bins away; the Hann bound falls throughout."""
        hamming, hann = spectral.HAMMING_WINDOW, spectral.HANN_WINDOW
        assert line_search._sidelobe_turn(hamming) == pytest.approx(5.35, abs=0.01)
        assert line_search._sidelobe_turn(hann) == spectral.MAIN_LOBE_BINS
        near_zero, larger = spectral.sidelobe_bound([2.6, 4.35], 100_000, hamming)
        assert near_zero < 0.01 * larger

    def test_the_bounds_are_infinite_for_a_spectrum_that_passes_the_nyquist_frequency(
        self,
    ):
        """The distances the bounds use hold for the bins from 0 Hz to the
        Nyquist frequency. Two weak peaks far above the range: bounded in
        such a spectrum, unbounded in one that has more bins than half the
        record, so that there every line is read."""
        peaks, peak_values = np.array([500, 1500]), np.array([1e-6, 1e-6])
        window = spectral.HAMMING_WINDOW
        for num_bins, bounded in ((1999, True), (2500, False)):
            into_the_range = line_search._bound_into_the_range(
                peaks, peak_values, 199, 0.0, num_bins, 4000, window, 1.0, 1
            )
            at_a_bin = line_search._bound_at_a_bin(
                peaks, peak_values, 100, 0.0, num_bins, 4000, window, 1.0, 1
            )
            assert bool(np.all(np.isfinite(into_the_range))) is bounded
            assert bool(np.all(np.isfinite(at_a_bin))) is bounded

    @pytest.mark.parametrize("window_name", sorted(WINDOWS))
    @pytest.mark.parametrize("share", [0.0, 0.01])
    def test_no_line_puts_more_into_a_bin_than_its_bounds(self, window_name, share):
        """Noise, a line of 30 at 6000.4 bins and one of 5 at 306.4 bins; the
        range is the first 300 bins. Every peak above the range is read here
        on its own, and what it can put into each bin of the range is
        computed from that reading. The bound taken before reading is not
        below the largest of these, and the bound at one bin not below the
        amount in that bin: with the bounds computed everywhere (floor 0)
        and with the cruder bound where it is below 1 % of the smallest
        peak of the range."""
        n, analyzed = 20_000, 300
        window, _ = WINDOWS[window_name]
        rng = np.random.default_rng(5)
        samples = (
            0.1 * rng.standard_normal(n) + _tone(30.0, 6000.4, n) + _tone(5.0, 306.4, n)
        )
        values, scale = _windowed_spectrum(samples, window_name)
        peaks = np.array(
            [
                i
                for i in range(analyzed - 1, values.size - 1)
                if values[i - 1] < values[i] > values[i + 1]
            ]
        )
        inside = [
            i
            for i in range(1, analyzed - 1)
            if values[i - 1] < values[i] > values[i + 1]
        ]
        floor = share * scale * min(values[i] for i in inside)
        read = [
            line_estimation._read_line(
                values, int(i), n, AM_FS / n, window, scale, 1, []
            )
            for i in peaks
        ]
        positions = np.array([line.frequency_hz for line in read]) / (AM_FS / n)
        amplitudes = np.array([line.amplitude for line in read])
        exact = line_estimation._leakage(
            np.arange(1.0, analyzed + 1.0),
            positions[:, np.newaxis],
            amplitudes[:, np.newaxis],
            n,
            window,
        )
        assert exact.shape == (peaks.size, analyzed)
        geometry = (values.size, n, window, scale, 1)
        into_the_range = line_search._bound_into_the_range(
            peaks, values[peaks], analyzed - 1, floor, *geometry
        )
        assert np.all(into_the_range >= exact.max(axis=1))
        # Infinite within the turn of the last analyzed bin, finite beyond.
        near = (peaks - (analyzed - 1)) - 0.5 < line_search._sidelobe_turn(window)
        assert not near.all()
        assert np.array_equal(np.isinf(into_the_range), near)
        for index in (1, 150, analyzed - 2):
            at_the_bin = line_search._bound_at_a_bin(
                peaks, values[peaks], index, floor, *geometry
            )
            # Bin number index + 1 is column index of the amounts.
            assert np.all(at_the_bin >= exact[:, index])
            if share == 0.0:
                assert np.all(at_the_bin <= into_the_range)

    @pytest.mark.parametrize("share, is_read", [(0.99, False), (1.01, True)])
    def test_a_far_peak_is_read_from_one_percent_of_the_smallest_peak_on(
        self, monkeypatch, share, is_read
    ):
        """A bin at 3000 Hz whose bound into the range, before it is read, is
        0.99 or 1.01 times 1 % of the smallest peak of the range (0.05): it
        is left unread in the first case and read in the second. Either way
        the two peaks of the range are listed as a search that keeps every
        peak lists them, and neither carries a figure: read, the far line
        can put less into the bin of a peak than the bound taken before."""
        threshold = spectral.AMPLITUDE_TOLERANCE * 0.05
        far_value = share * threshold / self._bound_before_reading(1.0, self.FAR)
        assert far_value > 0.2  # the strongest peak of the spectrum
        spikes = {**self.INSIDE, self.FAR: far_value}
        reads = _count_reads(monkeypatch)
        fast = _spike_lines(spikes, analyzed_bins=self.RANGE)
        assert sorted(reads) == ([49, 119, self.FAR] if is_read else [49, 119])
        del reads[:]
        _read_every_line_above(monkeypatch)
        exhaustive = _spike_lines(spikes, analyzed_bins=self.RANGE)
        assert sorted(reads) == [49, 119, self.FAR]
        assert fast == exhaustive
        assert [line.bin_index for line in fast] == [49, 119]
        assert [line.leakage_bound for line in fast] == [0.0, 0.0]
        assert [line.stronger_line_hz for line in fast] == [None, None]

    def test_a_strong_line_far_above_the_range_is_read_and_named(self, monkeypatch):
        """30 at 3000 Hz, 2800 bins above the range. Into the bin of the
        smallest peak (0.05 at 120 Hz) it can put 30 times the sidelobe
        bound 2880 bins away plus the bound 3120 bins away (its mirror
        image): more than 1 % of that peak, and more than the peak at 50 Hz
        can put there. It is read, the figure is that bound and it is the
        line named."""
        expected = _spike_bound(30.0, self.FAR, 119)
        assert expected > spectral.AMPLITUDE_TOLERANCE * 0.05
        assert expected > _spike_bound(0.2, 49, 119)
        reads = _count_reads(monkeypatch)
        lines = _spike_lines({**self.INSIDE, self.FAR: 30.0}, analyzed_bins=self.RANGE)
        assert sorted(reads) == [49, 119, self.FAR]
        assert [line.bin_index for line in lines] == [49, 119]
        weak = lines[1]
        assert weak.leakage_bound == pytest.approx(expected, rel=1e-12)
        assert weak.stronger_line_hz == 3000.0

    def test_the_note_names_a_line_far_above_the_range(self):
        """8000 samples without noise: 0.05 at 120.3 bins inside a range of
        200 bins, and 30 at 3000.4 bins. Into bin 120 the far line can put
        30 times the sidelobe bound at 2880.4 and at 3120.4 bins, about
        0.0011: above 1 % of the weak line. The weak line is interpolated
        and its note names the far line with that figure."""
        n = 8000
        samples = _tone(0.05, 120.3, n) + _tone(30.0, 3000.4, n, phase=0.2)
        lines = _lines(samples, "hamming", analyzed_bins=200)
        assert [line.bin_index for line in lines] == [119]
        weak = lines[0]
        bound = spectral.sidelobe_bound(
            [120 - 3000.4, 120 + 3000.4], n, spectral.HAMMING_WINDOW
        )
        expected = 30.0 * float(bound.sum())
        assert 0.0009 < expected < 0.0013
        assert weak.status == spectral.LINE_INTERPOLATED
        assert weak.amplitude == pytest.approx(0.05, abs=expected)
        assert weak.leakage_bound == pytest.approx(expected, rel=1e-3)
        bin_hz = AM_FS / n
        assert weak.stronger_line_hz == pytest.approx(3000.4 * bin_hz, abs=0.01)
        assert (
            f"the sidelobes of the stronger line at {3000.4 * bin_hz:.6g} Hz can "
            f"put up to {weak.leakage_bound:.4g} g in these bins"
        ) in spectral.describe_line(weak, "g")

    def test_one_line_above_the_range_can_turn_a_peak_into_its_sidelobe(
        self, monkeypatch
    ):
        """A bin at 3000 Hz that can put 0.45 or 0.55 of the peak at 120 Hz
        into its bin. A peak is a sidelobe of a line below twice the bound
        of that one line: at 0.45 the peak is listed and its figure is the
        bound, at 0.55 it is attributed to the line and not listed. The
        line is 2800 bins above the range and is read in both cases. Without
        it both peaks are listed and carry no figure."""
        per_unit = _spike_bound(1.0, self.FAR, 119)
        for share, listed in ((0.45, [49, 119]), (0.55, [49])):
            spikes = {**self.INSIDE, self.FAR: share * 0.05 / per_unit}
            with monkeypatch.context() as patch:
                reads = _count_reads(patch)
                fast = _spike_lines(spikes, analyzed_bins=self.RANGE)
            assert self.FAR in reads
            assert [line.bin_index for line in fast] == listed
            assert fast[0].stronger_line_hz == 3000.0
            with monkeypatch.context() as patch:
                _read_every_line_above(patch)
                assert _spike_lines(spikes, analyzed_bins=self.RANGE) == fast
            if share == 0.45:
                assert fast[1].leakage_bound == pytest.approx(0.45 * 0.05, rel=1e-9)
                assert fast[1].stronger_line_hz == 3000.0
        alone = _spike_lines(self.INSIDE, analyzed_bins=self.RANGE)
        assert [line.bin_index for line in alone] == [49, 119]
        assert [line.leakage_bound for line in alone] == [0.0, 0.0]

    def test_a_dropped_line_that_accounts_for_a_weaker_peak_beyond_it(
        self, monkeypatch
    ):
        """1.0 at 2500 Hz, 2300 bins above the range, and 0.012 at 2505 Hz,
        five bins beyond it and below twice what the first can put there:
        on that evidence a sidelobe of the first. The smallest peak of the
        range is 0.008 at 120 Hz. The line at 2500 Hz can put less than 1 %
        of it into the range, so neither peak above the range is read. A
        search that keeps every peak reads both, the weaker one too: a peak
        above the range is read whatever line it may belong to. Both list
        the same two lines, and the figure of the weaker one is what the
        line at 50 Hz can put in its bin."""
        inside = {49: 0.2, 119: 0.008}
        line, beyond = 2499, 2504
        assert self._bound_before_reading(1.0, line) < 0.01 * 0.008
        assert (
            0.008 < 0.012 < spectral.SIDELOBE_MARGIN * _spike_bound(1.0, line, beyond)
        )
        spikes = {**inside, line: 1.0, beyond: 0.012}
        reads = _count_reads(monkeypatch)
        fast = _spike_lines(spikes, analyzed_bins=self.RANGE)
        assert sorted(reads) == [49, 119]
        del reads[:]
        _read_every_line_above(monkeypatch)
        exhaustive = _spike_lines(spikes, analyzed_bins=self.RANGE)
        assert reads == [line, 49, beyond, 119]
        assert fast == exhaustive
        assert [entry.bin_index for entry in fast] == [49, 119]
        from_50_hz = _spike_bound(0.2, 49, 119)
        assert from_50_hz > 0.01 * 0.008 > _spike_bound(1.0, line, 119)
        assert fast[1].leakage_bound == pytest.approx(from_50_hz, rel=1e-12)
        assert fast[1].stronger_line_hz == 50.0

    @pytest.mark.parametrize(
        "window_name, n",
        [
            ("hamming", 4096),
            ("hann", 4096),
            ("hamming", 100_000),
            ("hann", 100_000),
            ("hamming", 1_000_000),
        ],
    )
    def test_the_fast_search_lists_what_the_exhaustive_search_lists(
        self, monkeypatch, window_name, n
    ):
        """Seeded noise with lines at 0.2 %, 1.5 %, 7 %, 30 % and 60 % of the
        spectrum (the last of amplitude 30, far above every narrow range)
        and a line of 5 six bins above the end of the range. Ranges of
        100 %, 10 %, 2 % and 0.5 % of the spectrum. The search and the same
        search with every peak above the range kept list the same lines,
        equal in every field, with the same texts."""
        window, _ = WINDOWS[window_name]
        bins = (n - 1) // 2
        rng = np.random.default_rng(n + len(window_name))
        base = 0.1 * rng.standard_normal(n) + sum(
            _tone(amplitude, round(share * bins) + offset, n, phase=offset)
            for amplitude, share, offset in (
                (0.5, 0.002, 0.3),
                (0.05, 0.015, 0.45),
                (0.3, 0.07, 0.0),
                (0.02, 0.3, 0.2),
                (30.0, 0.6, 0.4),
            )
        )
        figures = unread = 0
        for share in (1.0, 0.1, 0.02, 0.005):
            analyzed = int(share * bins)
            samples = base
            if share < 1.0:
                samples = base + _tone(5.0, analyzed + 6.4, n)
            values, scale = _windowed_spectrum(samples, window_name)
            results, reads = [], []
            for read_every_line in (False, True):
                with monkeypatch.context() as patch:
                    if read_every_line:
                        _read_every_line_above(patch)
                    reads.append(_count_reads(patch))
                    results.append(
                        spectral.find_spectral_lines(
                            values,
                            20,
                            n,
                            AM_FS / n,
                            window,
                            scale,
                            analyzed_bins=analyzed,
                        )
                    )
            fast, exhaustive = results
            assert fast == exhaustive, share
            assert [spectral.describe_line(line, "g") for line in fast] == [
                spectral.describe_line(line, "g") for line in exhaustive
            ]
            assert set(reads[0]) <= set(reads[1])
            figures += sum(line.leakage_bound > 0.0 for line in fast)
            unread += len(reads[1]) - len(reads[0])
        # The cases are not empty ones: lines carry figures, and the fast
        # search left peaks unread that the exhaustive one read.
        assert figures > 0
        assert unread > 0

    def test_the_lines_read_do_not_grow_as_the_range_narrows(self, monkeypatch):
        """Noise alone, 200 000 samples, 5 lines asked for in the lowest
        10 %, 2 % and 0.5 % of the spectrum. The peaks above the range that
        are stronger than the fifth line of the range number about 5 over
        the share of the range: 45, 250 and 1000. Nearly all of them can put
        less than 1 % of a listed line into its bin, so the number of peaks
        read stays within 4 times the lines listed, the same for every
        range. Reading every stronger peak lists the same lines and reads
        more than that at each range."""
        n = 200_000
        num_lines = 5
        rng = np.random.default_rng(2026)
        values, scale = _windowed_spectrum(rng.standard_normal(n), "hamming")

        def search(analyzed_bins):
            return spectral.find_spectral_lines(
                values,
                num_lines,
                n,
                AM_FS / n,
                spectral.HAMMING_WINDOW,
                scale,
                analyzed_bins=analyzed_bins,
            )

        for share in (0.1, 0.02, 0.005):
            analyzed_bins = int(share * values.size)
            with monkeypatch.context() as patch:
                reads = _count_reads(patch)
                lines = search(analyzed_bins)
            assert len(lines) == num_lines
            assert all(line.bin_index < analyzed_bins - 1 for line in lines)
            assert len(reads) <= 4 * num_lines, share
            with monkeypatch.context() as patch:
                _read_every_line_above(patch)
                every_read = _count_reads(patch)
                assert search(analyzed_bins) == lines
            assert len(every_read) > 4 * num_lines, share

    def test_a_range_with_fewer_peaks_than_asked(self, monkeypatch):
        """Noise alone, 20 000 samples, 20 lines asked for in the first 40
        bins, which hold fewer peaks. They are all listed. The search ends
        with them: of the peaks above the range it reads none that can put
        less than 1 % of the smallest peak of the range into it, and those
        are most of them. Reading every stronger peak lists the same lines
        and reads several times as many."""
        n = 20_000
        analyzed_bins = 40
        rng = np.random.default_rng(9)
        values, scale = _windowed_spectrum(rng.standard_normal(n), "hamming")
        inside = [
            i
            for i in range(1, analyzed_bins - 1)
            if values[i - 1] < values[i] > values[i + 1]
        ]
        assert 5 <= len(inside) < 20
        calls = []
        bound_into_the_range = line_search._bound_into_the_range

        def recorded(peaks, *args):
            bound = bound_into_the_range(peaks, *args)
            calls.append((peaks, bound))
            return bound

        def search():
            return spectral.find_spectral_lines(
                values,
                20,
                n,
                AM_FS / n,
                spectral.HAMMING_WINDOW,
                scale,
                analyzed_bins=analyzed_bins,
            )

        with monkeypatch.context() as patch:
            patch.setattr(line_search, "_bound_into_the_range", recorded)
            reads = _count_reads(patch)
            lines = search()
        assert [line.bin_index for line in lines] == inside
        ((peaks, bound),) = calls
        smallest = scale * min(values[i] for i in inside)
        too_weak = set(peaks[bound <= spectral.AMPLITUDE_TOLERANCE * smallest].tolist())
        assert len(too_weak) > 0.9 * peaks.size
        assert not too_weak & set(reads)
        assert set(reads) <= set(inside) | set(peaks.tolist())
        with monkeypatch.context() as patch:
            _read_every_line_above(patch)
            every_read = _count_reads(patch)
            assert search() == lines
        assert len(every_read) > 5 * len(reads)

    @staticmethod
    def _louder_above(n: int, share: float, gain: float, lines: int, seed: int):
        """Noise whose spectrum from twice the analyzed range upwards is
        *gain* times louder, with *lines* sines of 0.02 times *gain* spread
        over that band (the noise has an r.m.s. of 0.1 times *gain* there,
        about 0.001 times *gain* in a bin); the Hamming spectrum and its
        scale."""
        rng = np.random.default_rng(seed)
        transform = np.fft.rfft(0.1 * rng.standard_normal(n))
        first_loud = int(2 * share * transform.size)
        transform[first_loud:] *= gain
        samples = np.fft.irfft(transform, n)
        for k in range(lines):
            position = first_loud + (k + 0.5) * (transform.size - first_loud) / lines
            samples = samples + _tone(0.02 * gain, round(position) + 0.37, n, phase=k)
        return _windowed_spectrum(samples, "hamming")

    def test_a_quiet_range_under_a_louder_band_lists_the_same_lines(self, monkeypatch):
        """20 000 samples; the band from twice the range upwards is 100,
        1000 or 10 000 times louder than the range, as noise alone or with
        20 lines of 200 times the noise in a bin, for ranges of 2 % and
        0.5 %. Nearly every peak above the range is stronger than every peak
        of the range. The search and the search that reads every one of
        them list the same lines, equal in every field; the first reads a
        small part of what the second reads. Under the loudest band every
        peak of the range lies within the sidelobes of a line above it and
        nothing is listed."""
        n = 20_000
        listed = figures = 0
        for share in (0.02, 0.005):
            for gain in (100.0, 1000.0, 10_000.0):
                for lines in (0, 20):
                    values, scale = self._louder_above(n, share, gain, lines, seed=17)
                    results, reads = [], []
                    for read_every_line in (False, True):
                        with monkeypatch.context() as patch:
                            if read_every_line:
                                _read_every_line_above(patch)
                            reads.append(_count_reads(patch))
                            results.append(
                                spectral.find_spectral_lines(
                                    values,
                                    20,
                                    n,
                                    AM_FS / n,
                                    spectral.HAMMING_WINDOW,
                                    scale,
                                    analyzed_bins=int(share * values.size),
                                )
                            )
                    case = (share, gain, lines)
                    assert results[0] == results[1], case
                    assert len(reads[1]) > 1000, case
                    assert len(reads[0]) < len(reads[1]) / 10, case
                    listed += len(results[0])
                    figures += sum(line.leakage_bound > 0.0 for line in results[0])
                    if gain == 10_000.0:
                        assert results[0] == [], case
        # The cases are not empty ones: lines are listed and carry figures.
        assert listed > 50
        assert figures > 50

    def test_under_a_louder_band_the_lines_read_stay_few_per_peak(self, monkeypatch):
        """1 000 000 samples, 20 lines asked for in the lowest 0.5 % under a
        band 1000 times louder. About 17 000 peaks above the range can put
        more than 1 % of the smallest peak of the range into it, and each
        is stronger than every peak of the range. For each peak of the
        range the search evaluates lines above it in the order of what they
        can put anywhere in the range, turns at most once to what they can
        put in the bin of that peak, and stops when no line left can put
        more there than the largest amount found. Counted: the peaks of the
        range processed, the turns, and the lines read above the range,
        which stay within 3 per peak processed (a line is read once and
        serves every peak)."""
        n = 1_000_000
        values, scale = self._louder_above(n, 0.005, 1000.0, 0, seed=23)
        analyzed_bins = int(0.005 * values.size)
        processed, turns = [], []
        for_peak = line_search._LinesAboveTheRange.for_peak
        bound_at_a_bin = line_search._bound_at_a_bin

        def counted_peak(self, index, value):
            processed.append(index)
            turns.append(0)
            return for_peak(self, index, value)

        def counted_turn(*args):
            turns[-1] += 1
            return bound_at_a_bin(*args)

        monkeypatch.setattr(line_search._LinesAboveTheRange, "for_peak", counted_peak)
        monkeypatch.setattr(line_search, "_bound_at_a_bin", counted_turn)
        reads = _count_reads(monkeypatch)
        lines = spectral.find_spectral_lines(
            values,
            20,
            n,
            AM_FS / n,
            spectral.HAMMING_WINDOW,
            scale,
            analyzed_bins=analyzed_bins,
        )
        assert len(lines) == 20
        assert 20 <= len(processed) <= 60
        assert max(turns) == 1
        above = [index for index in reads if index >= analyzed_bins - 1]
        assert line_search._WALK_READS <= len(above) <= 3 * len(processed)


class TestWeakLineBesideStrongHarmonics:
    """What the single-line figure does not flag: a weak line beside ten
    strong harmonics, none of which alone reaches the note threshold."""

    N = 8000
    FUNDAMENTAL = 40.37  # bins; the harmonics lie off the bins
    WEAK = (1.0, 222.3)  # amplitude and position in bins
    SHARE = 0.85  # single bound of each harmonic over the note threshold

    def _transform(self, offset: float) -> float:
        return spectral.window_transform(offset, self.N, spectral.HAMMING_WINDOW)

    def _one_bound(self, position: float, at_bin: int) -> float:
        """What a line of amplitude 1 at *position* can put in *at_bin*."""
        bound = spectral.sidelobe_bound(
            [at_bin - position, at_bin + position], self.N, spectral.HAMMING_WINDOW
        )
        return float(bound.sum())

    def _harmonics(self) -> list[tuple[float, float]]:
        """Ten harmonics, each of the amplitude whose bound in the peak bin
        of the weak line is 0.85 % of what that bin reads of the weak line."""
        weak_bin = self.WEAK[0] * self._transform(0.3)
        limit = self.SHARE * spectral.AMPLITUDE_TOLERANCE * weak_bin
        positions = [k * self.FUNDAMENTAL for k in range(1, 11)]
        return [(limit / self._one_bound(p, 222), p) for p in positions]

    def _aligned_phases(self, sign: float) -> list[float]:
        """Phases that put each harmonic in phase (or in antiphase) with the
        weak line in its peak bin: what each adds there is then largest."""
        weights = np.hamming(self.N)
        own = fft(weights * _tone(*self.WEAK, self.N))[222]
        phases = []
        for amplitude, position in self._harmonics():
            cosine = fft(weights * _tone(amplitude, position, self.N, phase=0.0))[222]
            sine = fft(weights * _tone(amplitude, position, self.N, phase=np.pi / 2))[
                222
            ]
            # The bin reads cos(phase) cosine + sin(phase) sine.
            phases.append(
                np.arctan2(
                    sign * (np.conj(own) * sine).real,
                    sign * (np.conj(own) * cosine).real,
                )
            )
        return phases

    def _reading(self, peak: float, neighbour: float) -> float:
        """Amplitude of the line whose peak bin reads *peak* and whose larger
        neighbour reads *neighbour* (both corrected for the window gain)."""
        low, high = 0.0, 0.5
        for _ in range(60):
            middle = 0.5 * (low + high)
            ratio = self._transform(1.0 - middle) / self._transform(middle)
            low, high = (middle, high) if ratio < neighbour / peak else (low, middle)
        return peak / self._transform(0.5 * (low + high))

    def _weak_line(self, phases) -> spectral.SpectralLine:
        samples = _tone(*self.WEAK, self.N) + sum(
            _tone(amplitude, position, self.N, phase=phase)
            for (amplitude, position), phase in zip(self._harmonics(), phases)
        )
        lines = _lines(samples, "hamming")
        return next(line for line in lines if line.bin_index == 221)

    def test_the_harmonics_are_a_few_to_24_times_the_weak_line(self):
        amplitudes = [amplitude for amplitude, _ in self._harmonics()]
        assert 3.0 < min(amplitudes) < 4.0
        assert 20.0 < max(amplitudes) < 25.0

    @pytest.mark.parametrize(
        "sign, low, high", [(1.0, 1.013, 1.023), (-1.0, 0.983, 0.992)]
    )
    def test_no_note_and_an_error_within_the_sum_of_the_ten_bounds(
        self, sign, low, high
    ):
        """A line of 1.0 at 222.3 bins among the harmonics of 40.37 bins,
        each harmonic of the amplitude whose single bound in bin 222 is
        0.85 % of that bin: no harmonic alone reaches the 1 % of the note,
        and together they can put up to 8.5 % there.

        The peak bin reads between its own value less the sum of the ten
        bounds and that value plus the sum, and so does the larger
        neighbour, bin 223. The interpolated amplitude grows with each of
        the two bins, so it lies between the reading of both bins at their
        least and at their most: within about 9 % of the line.

        With the phases that put every harmonic in phase with the weak line
        in its peak bin, the reading is 1.8 % high; in antiphase, 1.3 % low.
        The harmonics add nearly the same to both bins while the line itself
        reads with opposite signs in them, so most of what they add shifts
        the frequency and not the amplitude. No note is printed: the
        single-line figure does not flag this case."""
        weak = self._weak_line(self._aligned_phases(sign))
        assert weak.status == spectral.LINE_INTERPOLATED
        assert weak.leakage_bound == 0.0
        assert "sidelobes" not in spectral.describe_line(weak, "g")
        harmonics = self._harmonics()
        peak, neighbour = self._transform(0.3), self._transform(0.7)
        in_peak = sum(a * self._one_bound(p, 222) for a, p in harmonics)
        in_neighbour = sum(a * self._one_bound(p, 223) for a, p in harmonics)
        assert in_peak == pytest.approx(10 * 0.0085 * peak, rel=1e-9)
        least = self._reading(peak - in_peak, neighbour - in_neighbour)
        most = self._reading(peak + in_peak, neighbour + in_neighbour)
        assert 0.90 < least < 0.92 and 1.08 < most < 1.10
        assert least < weak.amplitude < most
        assert low < weak.amplitude < high

    def test_with_random_phases_the_reading_stays_within_the_same_bound(self):
        """Twenty seeded draws of the eleven phases: every reading is within
        1.5 % of the line (over 200 draws the median error is 0.3 % and the
        largest 1.1 %), and none carries a note."""
        for seed in range(20):
            rng = np.random.default_rng(seed)
            weak = self._weak_line(rng.uniform(0.0, 2.0 * np.pi, 10))
            assert weak.leakage_bound == 0.0
            assert weak.amplitude == pytest.approx(1.0, abs=0.015), seed


def _line(**changes) -> spectral.SpectralLine:
    base = dict(
        bin_index=107,
        bin_frequency_hz=108.0,
        bin_amplitude=0.694,
        status=spectral.LINE_INTERPOLATED,
        frequency_hz=107.54,
        amplitude=0.8,
        position_bins=107.54,
        reason="",
        worst_case_low=0.151,
        leakage_bound=0.0,
        stronger_line_hz=None,
    )
    base.update(changes)
    return spectral.SpectralLine(**base)


class TestDescribeLine:
    """The sentences of the two tools, word for word."""

    def test_interpolated_line(self):
        assert spectral.describe_line(_line(), "g") == (
            "line amplitude 0.8 g at 107.54 Hz, interpolated between bins"
        )

    def test_unit_not_declared(self):
        assert spectral.describe_line(_line()) == (
            "line amplitude 0.8 (unit not declared) at 107.54 Hz, interpolated "
            "between bins"
        )

    def test_leakage_above_the_tolerance_is_stated(self):
        line = _line(leakage_bound=0.02, stronger_line_hz=3000.2)
        assert spectral.describe_line(line, "g") == (
            "line amplitude 0.8 g at 107.54 Hz, interpolated between bins; the "
            "sidelobes of the stronger line at 3000.2 Hz can put up to 0.02 g in "
            "these bins"
        )
        quiet = _line(leakage_bound=0.001, stronger_line_hz=3000.2)
        assert spectral.describe_line(quiet, "g") == spectral.describe_line(
            _line(), "g"
        )

    def test_lower_bound_says_why_and_by_how_much(self):
        line = _line(
            status=spectral.LINE_LOWER_BOUND,
            amplitude=0.694,
            frequency_hz=108.0,
            reason="peak within two bins of the end of the analyzed range",
        )
        assert spectral.describe_line(line, "g") == (
            "largest bin 0.694 g at 108 Hz, not interpolated (peak within two bins "
            "of the end of the analyzed range): for a single line a lower bound "
            "that can be up to 15 % low"
        )
        hamming = _line(
            status=spectral.LINE_LOWER_BOUND,
            reason="the bins around the peak do not have the shape of one "
            "stationary line",
            worst_case_low=0.1826,
        )
        assert spectral.describe_line(hamming, "mm/s").endswith(
            "not interpolated (the bins around the peak do not have the shape of "
            "one stationary line): for a single line a lower bound that can be up "
            "to 18 % low"
        )

    def test_unresolved_and_sidelobe(self):
        unresolved = _line(status=spectral.LINE_UNRESOLVED, stronger_line_hz=107.0)
        assert spectral.describe_line(unresolved, "g") == (
            "largest bin 0.694 g at 108 Hz, within two bins of the stronger line at "
            "107 Hz: the two are not resolved and this value includes part of that "
            "line"
        )
        sidelobe = _line(
            status=spectral.LINE_SIDELOBE, stronger_line_hz=95.3, leakage_bound=0.5
        )
        assert spectral.describe_line(sidelobe, "g") == (
            "largest bin 0.694 g at 108 Hz, within the window sidelobes of the "
            "stronger line at 95.3 Hz (up to 0.5 g there): not a separate line"
        )

    def test_ratio_to_the_envelope_mean(self):
        assert spectral.describe_line(_line(ratio_to_mean=0.792), "g").endswith(
            "interpolated between bins; ratio of the line to the envelope mean 0.792"
        )
        assert spectral.describe_line(_line(ratio_to_mean=1.66), "g").endswith(
            "ratio of the line to the envelope mean 1.66 (above 1: impulsive "
            "envelope, not a modulation depth)"
        )
        bound = _line(status=spectral.LINE_LOWER_BOUND, reason="why", ratio_to_mean=0.4)
        assert spectral.describe_line(bound, "g").endswith(
            "; ratio of the line to the envelope mean at least 0.4"
        )

    def test_every_sentence_is_plain_ascii(self):
        lines = [
            _line(ratio_to_mean=1.2, leakage_bound=0.1, stronger_line_hz=1.0),
            _line(status=spectral.LINE_LOWER_BOUND, reason="why", ratio_to_mean=0.1),
            _line(status=spectral.LINE_UNRESOLVED, stronger_line_hz=1.0),
            _line(status=spectral.LINE_SIDELOBE, stronger_line_hz=1.0),
        ]
        for line in lines:
            for unit in ("g", None):
                assert spectral.describe_line(line, unit).isascii()


class TestUncorrectedEnvelopeSpectrum:
    """``envelope_analysis_arrays`` keeps its scale: the magnitude of the FFT
    of the mean-removed, Hann-windowed envelope, with no normalization."""

    def test_matches_the_formula_written_out(self):
        rng = np.random.default_rng(8)
        signal = _modulated_carrier(0.5, 1.0) + 0.1 * rng.standard_normal(12000)
        nyquist = AM_FS / 2.0
        sos = butter(4, [500.0 / nyquist, 5000.0 / nyquist], btype="band", output="sos")
        expected_filtered = sosfiltfilt(sos, signal)
        expected_envelope = np.abs(hilbert(expected_filtered))
        n = signal.size
        windowed = (expected_envelope - np.mean(expected_envelope)) * np.hanning(n)
        axis = fftfreq(n, 1 / AM_FS)
        expected_mags = np.abs(fft(windowed)[axis > 0])

        filtered, envelope, freqs, mags = envelope_analysis_arrays(signal, AM_FS)
        np.testing.assert_array_equal(filtered, expected_filtered)
        np.testing.assert_array_equal(envelope, expected_envelope)
        np.testing.assert_array_equal(freqs, axis[axis > 0])
        np.testing.assert_array_equal(mags, expected_mags)
        arr_freqs, arr_mags = envelope_spectrum_arrays(signal, AM_FS)
        np.testing.assert_array_equal(arr_freqs, freqs)
        np.testing.assert_array_equal(arr_mags, mags)

    def test_grows_with_the_record_length(self):
        """Ten times the samples, ten times the magnitude of the same line:
        the property that makes this spectrum a ratio-only quantity."""
        readings = []
        for seconds in (1.0, 10.0):
            freqs, mags = envelope_spectrum_arrays(
                _modulated_carrier(0.5, seconds), AM_FS
            )
            readings.append(float(np.max(mags[np.abs(freqs - 100.0) <= 3.0])))
        assert readings[1] / readings[0] == pytest.approx(10.0, rel=0.01)


class TestEnvelopePeaksKeepTheirValues:
    """``magnitude`` of an envelope peak is the spectrum bin, as before; the
    line reading stands beside it."""

    def test_magnitude_is_the_bin_of_the_uncorrected_spectrum(self):
        rng = np.random.default_rng(21)
        signal = _modulated_carrier(0.5, 1.0) + 0.2 * rng.standard_normal(12000)
        result = compute_envelope_spectrum(signal, AM_FS, num_peaks=12)
        freqs, mags = envelope_spectrum_arrays(signal, AM_FS)
        assert len(result["top_peaks"]) == len(result["lines"]) == 12
        for peak, line in zip(result["top_peaks"], result["lines"]):
            assert set(peak) == {"frequency_hz", "magnitude", "magnitude_db", "note"}
            assert peak["frequency_hz"] == round(float(freqs[line.bin_index]), 3)
            assert peak["magnitude"] == round(float(mags[line.bin_index]), 6)
            assert peak["magnitude_db"] == round(
                float(20 * np.log10(mags[line.bin_index] / np.max(mags))), 2
            )
        strongest, _ = _strongest(result)
        # On this scale a line of amplitude 0.5 reads in the thousands.
        assert strongest["magnitude"] > 1000.0
        assert strongest["magnitude_db"] == 0.0

    def test_peak_list_from_arrays_is_the_same_list(self):
        rng = np.random.default_rng(22)
        signal = _modulated_carrier(0.25, 2.0) + 0.2 * rng.standard_normal(24000)
        result = compute_envelope_spectrum(signal, AM_FS, num_peaks=7)
        freqs, mags = envelope_spectrum_arrays(signal, AM_FS)
        from_arrays = spectral.envelope_top_peaks(freqs, mags, AM_FS / signal.size, 7)
        assert [p["note"] for p in from_arrays] == [""] * 7
        for peak, plain in zip(result["top_peaks"], from_arrays):
            assert {**peak, "note": ""} == plain

    def test_result_keeps_its_three_keys_and_adds_the_numbers(self):
        result = compute_envelope_spectrum(_modulated_carrier(0.5, 1.0), AM_FS)
        assert set(result) == {
            "top_peaks",
            "diagnosis",
            "num_envelope_samples",
            "lines",
            "envelope_mean",
            "signal_rms",
            "band_rms",
            "band_rms_share",
            "band_holds_signal",
        }
        assert result["num_envelope_samples"] == 12000

    def test_levels_do_not_depend_on_the_unit_of_the_record(self):
        """The same record in a unit 1e14 times larger: same peaks, same
        levels in dB. An absolute floor on the magnitudes would misstate the
        levels of the small one."""
        rng = np.random.default_rng(23)
        signal = _modulated_carrier(0.5, 1.0) + 0.05 * rng.standard_normal(12000)
        large = compute_envelope_spectrum(signal, AM_FS, num_peaks=8)
        small = compute_envelope_spectrum(1e-14 * signal, AM_FS, num_peaks=8)
        assert min(p["magnitude_db"] for p in large["top_peaks"]) < -30.0
        assert [(p["frequency_hz"], p["magnitude_db"]) for p in small["top_peaks"]] == [
            (p["frequency_hz"], p["magnitude_db"]) for p in large["top_peaks"]
        ]


class TestEnvelopeLines:
    """Each envelope peak read as a line: amplitude in the signal's unit,
    frequency, and ratio to the envelope mean."""

    #: Off a bin at 0.5 s, 2 s and 10 s: by 0.235, 0.06 and 0.3 of a bin.
    RATE_HZ = 100.47

    @pytest.mark.parametrize("seconds", [0.5, 2.0, 10.0])
    @pytest.mark.parametrize("noise", [0.0, 0.05])
    def test_line_reads_carrier_amplitude_times_depth(self, seconds, noise):
        """Depth 0.5 on a carrier of amplitude 2.0: the line reads 1.0 at
        100.47 Hz and its ratio to the envelope mean is 0.5, at every record
        length."""
        signal = _modulated_carrier(0.5, seconds, 2.0, self.RATE_HZ)
        if noise:
            signal = signal + noise * np.random.default_rng(5).standard_normal(
                signal.size
            )
        result = compute_envelope_spectrum(signal, AM_FS, num_peaks=5)
        _, line = _strongest(result)
        assert line.status == spectral.LINE_INTERPOLATED
        assert line.amplitude == pytest.approx(1.0, rel=0.01)
        assert abs(line.frequency_hz - self.RATE_HZ) <= 0.02 / seconds
        assert line.ratio_to_mean == pytest.approx(0.5, rel=0.01)
        assert result["envelope_mean"] == pytest.approx(2.0, rel=0.01)

    def test_the_spectrum_bin_alone_would_not_agree_between_lengths(self):
        """The largest bin of the same line, corrected for the window gain,
        differs by several percent between the three record lengths."""
        bins = []
        for seconds in (0.5, 2.0, 10.0):
            result = compute_envelope_spectrum(
                _modulated_carrier(0.5, seconds, 2.0, self.RATE_HZ), AM_FS
            )
            bins.append(_strongest(result)[1].bin_amplitude)
        assert max(bins) / min(bins) > 1.05
        assert max(bins) <= 1.0 + 1e-3

    def test_ratio_with_one_sideband_is_about_half_the_depth(self):
        """A carrier and the upper sideband of a depth 0.5 modulation, the
        lower one cut. The envelope is ``sqrt(1 + m^2/4 + m cos(theta))``;
        its first harmonic over its mean, integrated here, is 0.244: about
        half the depth."""
        m = 0.5
        t = np.arange(int(AM_FS * 2)) / AM_FS
        signal = np.sin(2 * np.pi * 2000.0 * t) + (m / 2.0) * np.sin(
            2 * np.pi * (2000.0 + self.RATE_HZ) * t
        )
        theta = np.linspace(0.0, 2 * np.pi, 4096, endpoint=False)
        envelope = np.sqrt(1.0 + m * m / 4.0 + m * np.cos(theta))
        expected = (
            2.0 * abs(np.mean(envelope * np.exp(-1j * theta))) / np.mean(envelope)
        )
        assert expected == pytest.approx(m / 2.0, rel=0.05)

        _, line = _strongest(compute_envelope_spectrum(signal, AM_FS))
        assert abs(line.frequency_hz - self.RATE_HZ) <= 0.01
        assert line.ratio_to_mean == pytest.approx(expected, rel=0.01)

    def test_ratio_with_a_sideband_cut_by_the_band_is_about_half_the_depth(self):
        """The same reading when the filter band does the cutting: carrier
        3 kHz, modulation 1000.3 Hz, band from 2.7 kHz. The lower sideband
        at 2 kHz is filtered out."""
        t = np.arange(int(AM_FS * 2)) / AM_FS
        signal = (1.0 + 0.5 * np.cos(2 * np.pi * 1000.3 * t)) * np.sin(
            2 * np.pi * 3000.0 * t
        )
        whole = compute_envelope_spectrum(signal, AM_FS, (500.0, 5000.0))
        cut = compute_envelope_spectrum(signal, AM_FS, (2700.0, 5000.0))
        assert _strongest(whole)[1].ratio_to_mean == pytest.approx(0.5, rel=0.02)
        assert _strongest(cut)[1].ratio_to_mean == pytest.approx(0.25, rel=0.15)

    def test_ratio_of_an_impulse_train_exceeds_one(self):
        """Bursts of a 3 kHz resonance decaying in 1 ms, every 10.03 ms. The
        envelope is a train of pulses ``exp(-t / tau)`` of period ``T``:
        mean ``tau / T``, first harmonic ``2 (tau / T) / sqrt(1 + (2 pi tau
        / T)^2)``, so the ratio is ``2 / sqrt(1 + (2 pi tau / T)^2)`` = 1.69.
        It is not a modulation depth, and the text says so."""
        tau, period = 0.001, 0.01003
        t = np.arange(int(AM_FS * 2)) / AM_FS
        signal = np.zeros_like(t)
        for k in range(int(t[-1] / period) + 1):
            since = t - k * period
            on = since >= 0
            signal[on] += np.exp(-since[on] / tau) * np.sin(
                2 * np.pi * AM_CARRIER_HZ * since[on]
            )
        expected = 2.0 / np.sqrt(1.0 + (2 * np.pi * tau / period) ** 2)
        assert expected == pytest.approx(1.69, abs=0.01)

        result = compute_envelope_spectrum(signal, AM_FS, signal_unit="g")
        peak, line = _strongest(result)
        assert abs(line.frequency_hz - 1.0 / period) <= 0.05
        assert line.ratio_to_mean == pytest.approx(expected, rel=0.05)
        assert line.ratio_to_mean > 1.0
        assert peak["note"].endswith(
            "(above 1: impulsive envelope, not a modulation depth)"
        )
        assert result["envelope_mean"] == pytest.approx(tau / period, rel=0.1)

    def test_share_of_the_rms_in_the_band(self):
        """A 3 kHz sine of amplitude 1 inside the band and a 50 Hz sine of
        amplitude 3 below it: the band holds ``1 / sqrt(1 + 9)`` of the
        r.m.s. of the record."""
        t = np.arange(int(AM_FS)) / AM_FS
        signal = np.sin(2 * np.pi * 3000.0 * t) + 3.0 * np.sin(2 * np.pi * 50.0 * t)
        result = compute_envelope_spectrum(signal, AM_FS)
        assert result["signal_rms"] == pytest.approx(np.sqrt(5.0), rel=1e-6)
        assert result["band_rms"] == pytest.approx(np.sqrt(0.5), rel=0.01)
        assert result["band_rms_share"] == pytest.approx(1.0 / np.sqrt(10.0), rel=0.01)
        assert "Share of the signal's r.m.s. in the analysis band: 31.6 %" in (
            result["diagnosis"]
        )

    def test_notes_and_text_carry_the_line_reading(self):
        result = compute_envelope_spectrum(
            _modulated_carrier(0.5, 1.0, 2.0, self.RATE_HZ), AM_FS, signal_unit="g"
        )
        peak, line = _strongest(result)
        assert peak["note"] == spectral.describe_line(line, "g")
        assert peak["note"].startswith("line amplitude 1 g at 100.47 Hz, interpolated")
        assert peak["note"] in result["diagnosis"]
        assert "Envelope mean: 2 g" in result["diagnosis"]


class TestEnvelopeOfARecordWithoutSignal:
    """A record of zeros and a constant: nothing in the band, no peak, no
    exception."""

    @pytest.mark.parametrize("level", [0.0, 2.5, -1e6])
    def test_no_peak_and_a_text_that_says_so(self, level):
        result = compute_envelope_spectrum(np.full(12000, level), AM_FS)
        assert result["top_peaks"] == []
        assert result["lines"] == []
        assert result["band_holds_signal"] is False
        assert result["signal_rms"] == pytest.approx(abs(level))
        assert result["band_rms"] <= 1e-9 * abs(level)
        assert "The analysis band holds no signal" in result["diagnosis"]
        assert "No envelope peak is listed." in result["diagnosis"]

    def test_a_record_with_signal_in_the_band_is_not_refused(self):
        """A large offset beside a small in-band sine: the band still holds
        a signal, a millionth of the r.m.s. of the record."""
        signal = 1000.0 + 1e-3 * _modulated_carrier(0.5, 1.0)
        result = compute_envelope_spectrum(signal, AM_FS)
        assert result["band_holds_signal"] is True
        assert result["band_rms_share"] == pytest.approx(7.5e-7, rel=0.1)
        assert _strongest(result)[1].amplitude == pytest.approx(0.5e-3, rel=0.02)

    def test_peak_list_of_a_spectrum_of_zeros_is_empty(self):
        freqs = np.arange(1.0, 101.0)
        assert spectral.envelope_top_peaks(freqs, np.zeros(100), 1.0, 5) == []
        assert spectral.envelope_top_peaks(freqs[:0], np.zeros(0), 1.0, 5) == []

    def test_peak_list_of_plain_arrays_is_unchanged(self):
        freqs = np.arange(1.0, 101.0)
        mags = np.zeros(100)
        mags[[20, 60]] = [2.0, 1.0]
        assert spectral.envelope_top_peaks(freqs, mags, 1.0, 2) == [
            {"frequency_hz": 21.0, "magnitude": 2.0, "magnitude_db": 0.0, "note": ""},
            {"frequency_hz": 61.0, "magnitude": 1.0, "magnitude_db": -6.02, "note": ""},
        ]


class TestConstantOffsetAndFirstBinSkirt:
    """The offset of a record under the Hamming window and what it puts in
    the first bin of ``amplitude_spectrum``."""

    @pytest.mark.parametrize("n", [1000, 10_000, 10_001])
    @pytest.mark.parametrize("level", [2.5, -0.3])
    def test_the_skirt_of_a_constant_is_its_first_bin(self, n, level):
        """A constant record has nothing but its offset: the offset is the
        constant, with its sign, and the skirt is the first bin of its
        spectrum, ``2 |c|`` times ``a1 / 2 = 0.23`` for a long record."""
        samples = np.full(n, level)
        offset, skirt = spectral.constant_offset_and_first_bin_skirt(samples)
        _, mags = amplitude_spectrum(samples, 10_000.0)
        assert offset == pytest.approx(level, rel=1e-12)
        assert skirt == pytest.approx(float(mags[0]), rel=1e-9)
        assert skirt == pytest.approx(0.46 * abs(level), rel=0.005)

    def test_the_offset_is_the_mean_under_the_window(self):
        """An offset of 2.5 under a sine of amplitude 1 at 120.3 bins, which
        ends on a partial cycle: the plain mean is off by the mean of that
        cycle, the mean under the window by several times less."""
        n = 10_000
        samples = 2.5 + _tone(1.0, 120.3, n)
        offset, skirt = spectral.constant_offset_and_first_bin_skirt(samples)
        assert offset == pytest.approx(2.5, abs=1e-4)
        assert abs(float(np.mean(samples)) - 2.5) > 5 * abs(offset - 2.5)
        assert skirt == pytest.approx(0.46 * 2.5, rel=0.005)

    def test_a_slow_component_without_a_mean_is_not_an_offset(self):
        """Amplitude 3 at 1.2 bins, antisymmetric about the middle of the
        record: it fills the first bin and its mean under the window is
        zero, so the skirt of the offset is nothing beside that bin."""
        n = 10_000
        k = np.arange(n) - (n - 1) / 2.0
        samples = 3.0 * np.sin(2 * np.pi * 1.2 * k / n)
        offset, skirt = spectral.constant_offset_and_first_bin_skirt(samples)
        _, mags = amplitude_spectrum(samples, 10_000.0)
        assert int(np.argmax(mags)) == 0 and mags[0] > 1.0
        assert abs(offset) < 1e-12
        assert skirt < 1e-12

    def test_a_record_too_short_is_refused(self):
        with pytest.raises(ValueError, match="at least 3 samples"):
            spectral.constant_offset_and_first_bin_skirt(np.ones(2))


#: Every public name of ``signal_processing.spectral``: those it defines and
#: those of the line reading and of the line search, which it imports.
SPECTRAL_PUBLIC_NAMES = (
    "AMPLITUDE_TOLERANCE",
    "CosineWindow",
    "HAMMING_WINDOW",
    "HANN_WINDOW",
    "LINE_INTERPOLATED",
    "LINE_LOWER_BOUND",
    "LINE_SIDELOBE",
    "LINE_UNRESOLVED",
    "MAIN_LOBE_BINS",
    "PEAK_FLOOR_RATIO",
    "SIDELOBE_MARGIN",
    "SpectralLine",
    "amplitude_near_frequency",
    "amplitude_spectrum",
    "compute_envelope_spectrum",
    "compute_psd",
    "compute_stft_spectrogram",
    "constant_offset_and_first_bin_skirt",
    "describe_line",
    "envelope_amplitude_scale",
    "envelope_analysis_arrays",
    "envelope_line_with_ratio_to_mean",
    "envelope_spectrum_arrays",
    "envelope_top_peaks",
    "estimate_lines",
    "find_spectral_lines",
    "hamming_coherent_gain",
    "resolve_envelope_band",
    "select_leading_segment",
    "sidelobe_bound",
    "validate_bandpass_band",
    "window_transform",
)


def _own_public_names(module) -> set[str]:
    """Public functions and classes a module defines, and its public
    constants."""
    names = set()
    for name, value in vars(module).items():
        if name.startswith("_"):
            continue
        if getattr(value, "__module__", None) == module.__name__ or name.isupper():
            names.add(name)
    return names


class TestPublicNamesOfSpectral:
    """The line reading and the line search live in two modules of their
    own; every public name is still imported from ``spectral``."""

    @pytest.mark.parametrize("name", SPECTRAL_PUBLIC_NAMES)
    def test_the_name_is_imported_from_spectral(self, name):
        namespace: dict = {}
        exec(
            "from predictive_maintenance_mcp.signal_processing.spectral "
            f"import {name}",
            namespace,
        )
        assert namespace[name] is getattr(spectral, name)

    def test_the_list_is_the_list_spectral_declares(self):
        assert sorted(spectral.__all__) == sorted(SPECTRAL_PUBLIC_NAMES)
        assert len(set(SPECTRAL_PUBLIC_NAMES)) == len(SPECTRAL_PUBLIC_NAMES) == 32

    def test_no_public_name_of_the_three_modules_is_left_out(self):
        own = (
            _own_public_names(spectral)
            | _own_public_names(line_estimation)
            | _own_public_names(line_search)
        )
        assert own - {"logger"} == set(SPECTRAL_PUBLIC_NAMES)

    def test_the_moved_names_are_the_same_objects(self):
        for module in (line_estimation, line_search):
            moved = _own_public_names(module)
            assert moved
            for name in moved:
                assert getattr(spectral, name) is getattr(module, name), name
        assert spectral.find_spectral_lines.__module__ == line_search.__name__
        assert spectral.estimate_lines.__module__ == line_estimation.__name__

    def test_the_two_modules_do_not_import_spectral(self):
        """``spectral`` imports both; neither may import it back. The line
        reading imports nothing of the package, the search only the line
        reading."""
        imported = {}
        for module in (line_estimation, line_search):
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
            imported[module] = {
                node.module
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.level > 0
            }
        assert imported[line_estimation] == set()
        assert imported[line_search] == {"line_estimation"}
