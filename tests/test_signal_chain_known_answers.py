"""Known answers of the signal chain on signals built from closed forms.

Each test feeds a signal whose content is known by construction through one
stage of the chain the diagnostic tools share (the ISO 20816-3 velocity band,
the time-domain statistics, the amplitude spectrum, the envelope spectrum, the
bearing check) and compares the reading with the value the construction
fixes. On the constructions below:

- a velocity sine inside the 10 to 1000 Hz evaluation band is read at its
  RMS, one two octaves above the band and one at 2 Hz, below it, are
  rejected, and an acceleration sine is read at the RMS of the velocity it
  integrates to;
- a sine on an offset is read at its closed-form RMS, peak, crest factor and
  excess kurtosis;
- a sine on a frequency bin lies at the strongest bin of the amplitude
  spectrum, on the raw scale that function documents;
- the envelope spectrum of an amplitude-modulated carrier holds one line, at
  the modulation frequency and proportional to the modulation depth, with
  none at twice that frequency and none from a tone below the envelope band;
- an outer-race impact train whose line is clear of every whole shaft order
  leaves the outer-race line supported when the declared shaft speed is the
  true one;
- a source that strikes three times per shaft turn, with no bearing defect,
  leaves every bearing line unsupported when the declared shaft speed is the
  true one.

Rules this module follows:

- Every expectation comes from how the signal was built or from a closed form
  stated beside it, never from what the engine returns. Two things are taken
  from the engine's documentation instead, and say so where they stand: the
  raw scale of the amplitude spectrum and the names of the bearing check's
  states.
- Every random source is seeded. The seeds start at ``SEED``, and the range
  84000 to 84999 is used by no other test.
- No test writes or reads a file, and none depends on another having run.
- Every test here passes on the shipped engine. Properties of the same chain
  that the shipped engine violates are held as strict tripwires in
  ``tests/test_signal_chain_known_defects.py``, which reuses the signals
  built here and, with them, this seed range.

Severity readings follow ISO 20816-3:2022 (evaluation band 10 to 1000 Hz);
the band limit outside that band is the one ISO 2954 gives for a vibration
severity instrument. Bearing kinematics follow Randall & Antoni (2011),
"Rolling element bearing diagnostics - A tutorial", MSSP 25(2), 485-520.
"""

import math
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

from _bearing_scenarios import bearing_kinematics, defect
from predictive_maintenance_mcp.diagnostics.bearing_analyzer import (
    check_all_bearing_faults,
)
from predictive_maintenance_mcp.diagnostics.iso20816 import assess_severity_raw
from predictive_maintenance_mcp.mcp_tools import analysis_tools
from predictive_maintenance_mcp.signal_processing.features import (
    extract_time_domain_features,
)
from predictive_maintenance_mcp.signal_processing.spectral import (
    amplitude_spectrum,
    envelope_analysis_arrays,
)

#: Seed base of this module and of the tripwires built on it. The range
#: 84000 to 84999 is used by no other test.
SEED = 84_000

# ---------------------------------------------------------------------------
# ISO 20816-3 velocity band
# ---------------------------------------------------------------------------

#: Sampling rate of the severity records (Hz), well above the 2106 Hz the
#: severity assessment needs to cover its band.
ISO_FS = 10000.0

#: Length of the severity records (s). Every frequency used below is a
#: multiple of 0.1 Hz, so each record holds whole cycles.
ISO_SECONDS = 10.0

#: Machine group and support the severity assessment is asked for. Neither
#: changes the velocity reading; they select the zone boundaries only.
MACHINE_GROUP = 2
SUPPORT_TYPE = "rigid"

#: Frequencies inside the evaluation band, each two octaves or more from the
#: nearer band end (Hz). The band limit of ISO 2954, a third-order response
#: 3 dB down at 10 and at 1000 Hz, has a gain of
#: 1 / sqrt(1 + (1/4)^6) = 0.99988 at 40 and at 250 Hz and more at 100 Hz. A
#: steeper band limit, or a response flat over the whole band, is closer to 1.
IN_BAND_HZ = (40.0, 100.0, 250.0)

#: Relative tolerance of a reading well inside the band: the 0.012 % of that
#: band limit, plus the end effects of a 10 s record.
IN_BAND_REL = 0.002

#: Highest reading (mm/s) accepted for a 1 mm/s sine two octaves or more
#: outside the band: 20 dB down.
REJECTED_BELOW_MM_S = 0.1

#: Standard acceleration of gravity (m/s^2), exact by definition.
STANDARD_GRAVITY = 9.80665

#: Frequency of the acceleration records (Hz), in the middle of the band.
ACCELERATION_HZ = 100.0

#: RMS velocity (mm/s) of an acceleration of 1 g peak at 100 Hz. Integrating
#: a cos(2 pi f t) gives a / (2 pi f) sin(2 pi f t), so the velocity peak is
#: 9.80665 / (2 pi 100) m/s = 15.608 mm/s and its RMS, the peak over sqrt(2),
#: is 11.036 mm/s.
ONE_G_PEAK_AT_100_HZ_MM_S = (
    STANDARD_GRAVITY / (2.0 * math.pi * ACCELERATION_HZ) * 1000.0 / math.sqrt(2.0)
)


def iso_time() -> np.ndarray:
    """Sample times (s) of a severity record."""
    return np.arange(int(round(ISO_FS * ISO_SECONDS))) / ISO_FS


def velocity_sine(freq_hz: float, rms_mm_s: float = 1.0) -> np.ndarray:
    """A velocity sine of the given RMS (mm/s): amplitude ``sqrt(2) x RMS``."""
    return rms_mm_s * math.sqrt(2.0) * np.sin(2.0 * np.pi * freq_hz * iso_time())


def acceleration_cosine(peak: float) -> np.ndarray:
    """An acceleration ``peak x cos(2 pi 100 t)``, in the unit of ``peak``.

    A cosine, so that the velocity it integrates to,
    ``peak / (2 pi 100) x sin(2 pi 100 t)``, starts at zero as the velocity
    sines above do. A record that starts on a velocity crest carries a
    larger end effect of the band filter, which is not the subject here.
    """
    return peak * np.cos(2.0 * np.pi * ACCELERATION_HZ * iso_time())


def severity_rms(signal: np.ndarray, signal_unit: str) -> float:
    """The RMS velocity (mm/s) the severity assessment reads for a record.

    No shaft speed is declared, so the band is the 10 to 1000 Hz one.
    """
    result = assess_severity_raw(
        signal,
        ISO_FS,
        MACHINE_GROUP,
        SUPPORT_TYPE,
        signal_unit=signal_unit,
    )
    return float(result["rms_velocity_mm_s"])


def severity_reading(freq_hz: float) -> float:
    """The RMS velocity (mm/s) the severity assessment reads for a 1 mm/s sine."""
    return severity_rms(velocity_sine(freq_hz), "mm/s")


class TestSeverityVelocityBand:
    """A sine has one frequency, so its reading is its RMS times the gain of
    the band at that frequency: 1 well inside the band, close to 0 well
    outside it. The band ends, where the gain lies in between, are the
    subject of a tripwire in the known-defect module."""

    @pytest.mark.parametrize("freq_hz", IN_BAND_HZ)
    def test_a_sine_inside_the_band_is_read_at_its_rms(self, freq_hz):
        """The sine was built at 1.000 mm/s RMS and lies two octaves or more
        inside the band, where the third-order band limit of ISO 2954 has
        a gain of 0.99988 or more, so the band-limited RMS is 1.000 mm/s.
        The 0.2 % covers that gain and the end effects of a 10 s record. A
        band whose 3 dB points lie an octave inside the nominal ones (20
        and 500 Hz, third order) reads 1 / sqrt(1 + (1/2)^6) = 0.992 at 40
        and at 250 Hz and fails."""
        assert severity_reading(freq_hz) == pytest.approx(1.0, rel=IN_BAND_REL)

    def test_a_sine_two_octaves_above_the_band_is_rejected(self):
        """4000 Hz is two octaves above the 1000 Hz upper end of the band.
        ISO 20816-3 asks for a response that is flat over at least 10 to
        1000 Hz and does not ask for this rejection: it follows from the
        band limit of an ISO 2954 severity instrument, a third-order
        low-pass 3 dB down at 1000 Hz, which reads (1/4)^3 = 0.016 mm/s
        here. The bar of 0.1 mm/s (20 dB down) is loose on purpose: it
        leaves room for the end effects of the record and for a gentler
        roll-off, and a reading above it would mean the component reaches
        the severity value almost unattenuated."""
        reading = severity_reading(4000.0)

        assert (
            reading < REJECTED_BELOW_MM_S
        ), f"a 1 mm/s sine at 4000 Hz reads {reading} mm/s"

    def test_a_sine_below_the_band_is_rejected_when_no_speed_is_declared(self):
        """2 Hz is more than two octaves below the 10 Hz lower end of the
        band, the one that applies when no shaft speed is declared (the
        lower end of 2 Hz is for machines running below 600 r/min, which
        needs the speed). The 10 s record holds 20 whole cycles, so the
        sine's RMS is 1.000 mm/s exactly. A third-order high-pass 3 dB down
        at 10 Hz reads (2/10)^3 = 0.008 mm/s and one 3 dB down at 6.3 Hz
        reads 0.032 mm/s, so the bar of 0.1 mm/s (20 dB down) leaves room
        for a gentler roll-off and fails a band that has no lower limit or
        that reaches down to 2 Hz without a declared speed."""
        reading = severity_reading(2.0)

        assert (
            reading < REJECTED_BELOW_MM_S
        ), f"a 1 mm/s sine at 2 Hz reads {reading} mm/s"


class TestSeverityUnitConversion:
    """One vibration at 100 Hz, in the middle of the band, declared in each
    unit the severity assessment accepts besides mm/s."""

    @pytest.mark.parametrize(
        ("peak", "unit"),
        [(1.0, "g"), (STANDARD_GRAVITY, "m/s2")],
        ids=["g", "m_s2"],
    )
    def test_an_acceleration_of_1_g_peak_at_100_hz_is_read_at_its_velocity_rms(
        self, peak, unit
    ):
        """1 g peak is 9.80665 m/s^2 peak, the same acceleration in either
        unit. At 100 Hz it is a velocity of 9.80665 / (2 pi 100) m/s =
        15.608 mm/s peak, 11.036 mm/s RMS, and 100 Hz is in the middle of
        the band, so that is the severity reading within the in-band
        tolerance."""
        assert ONE_G_PEAK_AT_100_HZ_MM_S == pytest.approx(11.036, abs=0.0005)

        reading = severity_rms(acceleration_cosine(peak), unit)

        assert reading == pytest.approx(ONE_G_PEAK_AT_100_HZ_MM_S, rel=IN_BAND_REL)

    def test_a_velocity_declared_in_m_s_is_read_in_mm_s(self):
        """The 1.000 mm/s sine at 100 Hz, expressed in m/s: 0.001 m/s RMS."""
        reading = severity_rms(velocity_sine(100.0) / 1000.0, "m/s")

        assert reading == pytest.approx(1.0, rel=IN_BAND_REL)


# ---------------------------------------------------------------------------
# Time-domain statistics
# ---------------------------------------------------------------------------

#: A sine of amplitude 2 at 50 Hz on an offset of 0.5, one second at 10 kHz:
#: 50 whole cycles of 200 samples, of which sample 50 lies on the crest.
STATISTICS_FS = 10000.0
STATISTICS_SAMPLES = 10000
SINE_HZ = 50.0
SINE_AMPLITUDE = 2.0
SINE_OFFSET = 0.5

#: Relative tolerance of a closed form evaluated in floating point.
EXACT_REL = 1e-9


def offset_sine() -> np.ndarray:
    """``c + A sin(2 pi 50 t)`` with ``A = 2`` and ``c = 0.5``.

    Over whole cycles the sine has mean 0 and mean square ``A^2 / 2``, so:

    - mean ``c = 0.5`` and standard deviation ``A / sqrt(2) = 1.41421``;
    - RMS ``sqrt(c^2 + A^2 / 2) = sqrt(0.25 + 2) = 1.5``;
    - peak, the largest absolute value, ``c + A = 2.5``, reached on a sample;
    - peak-to-peak ``2 A = 4``;
    - crest factor, peak over RMS, ``2.5 / 1.5 = 5/3``;
    - kurtosis: the fourth central moment is ``3 A^4 / 8`` and the variance
      ``A^2 / 2``, so their ratio ``m4 / m2^2`` is 1.5, and the excess over
      the 3 of a Gaussian signal is -1.5.

    The offset keeps the RMS apart from the standard deviation and the peak
    apart from the amplitude, which coincide for a sine alone.
    """
    t = np.arange(STATISTICS_SAMPLES) / STATISTICS_FS
    return SINE_OFFSET + SINE_AMPLITUDE * np.sin(2.0 * np.pi * SINE_HZ * t)


class TestStatisticsOfASine:
    def test_the_statistics_tool_reads_the_closed_forms(self, monkeypatch):
        """``analyze_statistics`` on the record of :func:`offset_sine`,
        handed over in memory in place of a stored signal. The docstring of
        that tool states that the kurtosis it returns is the excess
        kurtosis, the fourth standardized moment minus 3, so the expected
        value is -1.5 and not 1.5; the first assertion holds the test to
        that statement."""
        signal = offset_sine()
        monkeypatch.setattr(
            analysis_tools,
            "resolve_signal",
            lambda signal_id, **_: (signal, SimpleNamespace(signal_unit=None)),
        )
        assert "excess kurtosis" in analysis_tools.analyze_statistics.__doc__

        result = analysis_tools.analyze_statistics("offset-sine")

        assert result.mean == pytest.approx(0.5, rel=EXACT_REL)
        assert result.std_dev == pytest.approx(math.sqrt(2.0), rel=EXACT_REL)
        assert result.rms == pytest.approx(1.5, rel=EXACT_REL)
        assert result.peak == pytest.approx(2.5, rel=EXACT_REL)
        assert result.peak_to_peak == pytest.approx(4.0, rel=EXACT_REL)
        assert result.crest_factor == pytest.approx(5.0 / 3.0, rel=EXACT_REL)
        assert result.kurtosis == pytest.approx(-1.5, rel=EXACT_REL)

    def test_the_feature_extraction_reads_the_same_rms_and_crest_factor(self):
        """``extract_time_domain_features``, the source of the indicators
        the asset ledger records, on the same record. Its docstring does
        not say which kurtosis it returns, so that value is not compared
        here."""
        features = extract_time_domain_features(offset_sine())

        assert features["mean"] == pytest.approx(0.5, rel=EXACT_REL)
        assert features["std"] == pytest.approx(math.sqrt(2.0), rel=EXACT_REL)
        assert features["rms"] == pytest.approx(1.5, rel=EXACT_REL)
        assert features["max"] == pytest.approx(2.5, rel=EXACT_REL)
        assert features["min"] == pytest.approx(-1.5, rel=EXACT_REL)
        assert features["crest_factor"] == pytest.approx(5.0 / 3.0, rel=EXACT_REL)


# ---------------------------------------------------------------------------
# Amplitude spectrum
# ---------------------------------------------------------------------------

#: Coherent gain of the Hamming window, 0.54 - 0.46 cos(2 pi n / (N - 1)):
#: its mean, 0.54 - 0.46 / N, which is 0.54 to within 0.01 % for N = 10000.
HAMMING_COHERENT_GAIN = 0.54

#: One second at 10 kHz: 1 Hz bins, so every whole frequency lies on a bin.
SPECTRUM_FS = 10000.0
SPECTRUM_SAMPLES = 10000


class TestAmplitudeSpectrumRawScale:
    """The documented raw scale of ``amplitude_spectrum``, not an independent
    known answer of amplitude: the physical amplitude of the sine is A."""

    @pytest.mark.parametrize("amplitude", [1.0, 2.5])
    @pytest.mark.parametrize("freq_hz", [50.0, 1250.0])
    def test_a_sine_on_a_bin_reads_the_documented_raw_scale_of_the_function(
        self, amplitude, freq_hz
    ):
        """Known by construction: the sine lies on a bin, so that bin is the
        strongest of the spectrum. Taken from the function's docstring: it
        applies a Hamming window and no gain correction, so the bin reads
        about 0.54 A, the window's coherent gain times the amplitude, and
        not A. The raw scale is pinned because other code reads these
        arrays as they are (the FFT tool's peaks, the FFT report and the
        1x amplitude of the asset ledger): a gain correction applied in
        this function alone would move all of them away from the values
        already reported and recorded."""
        t = np.arange(SPECTRUM_SAMPLES) / SPECTRUM_FS
        freqs, magnitudes = amplitude_spectrum(
            amplitude * np.sin(2.0 * np.pi * freq_hz * t), SPECTRUM_FS
        )
        strongest = int(np.argmax(magnitudes))

        assert freqs[strongest] == pytest.approx(freq_hz, abs=1e-6)
        assert magnitudes[strongest] == pytest.approx(
            HAMMING_COHERENT_GAIN * amplitude, rel=0.005
        )


# ---------------------------------------------------------------------------
# Envelope spectrum
# ---------------------------------------------------------------------------

#: Amplitude-modulated carrier: sampling rate, carrier and modulation (Hz).
#: The carrier and its two sidebands (2900 and 3100 Hz) lie well inside the
#: default envelope band, 500 to 5000 Hz at this sampling rate.
ENVELOPE_FS = 12000.0
CARRIER_HZ = 3000.0
MODULATION_HZ = 100.0

#: A tone below the envelope band: 60 Hz, a factor of eight below the 500 Hz
#: lower edge, at five times the amplitude of the carrier.
TONE_HZ = 60.0
TONE_AMPLITUDE = 5.0

#: Largest spectrum value accepted where the envelope holds no line, as a
#: fraction of the line at the modulation frequency.
NO_LINE_FRACTION = 0.02


class EnvelopeLine(NamedTuple):
    """The strongest line of an envelope spectrum."""

    frequency_hz: float
    amplitude: float
    bin_hz: float
    samples: int


def modulated_carrier(depth: float, seconds: float) -> np.ndarray:
    """``(1 + depth sin(2 pi 100 t)) sin(2 pi 3000 t)`` sampled at 12 kHz.

    For a depth below 1 the modulation stays positive, so the envelope is
    ``1 + depth sin(2 pi 100 t)`` exactly: a constant and one line at 100 Hz
    whose amplitude is the depth.
    """
    t = np.arange(int(round(ENVELOPE_FS * seconds))) / ENVELOPE_FS
    modulation = 1.0 + depth * np.sin(2.0 * np.pi * MODULATION_HZ * t)
    return modulation * np.sin(2.0 * np.pi * CARRIER_HZ * t)


def envelope_spectrum(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies (Hz) and magnitudes of the envelope spectrum of a record."""
    _, _, freqs, magnitudes = envelope_analysis_arrays(signal, ENVELOPE_FS)
    return freqs, magnitudes


def envelope_line(depth: float, seconds: float) -> EnvelopeLine:
    """The strongest line of the envelope spectrum of :func:`modulated_carrier`.

    Searched over the whole spectrum: the envelope holds one line, so no
    search window is needed to find it.
    """
    signal = modulated_carrier(depth, seconds)
    freqs, magnitudes = envelope_spectrum(signal)
    strongest = int(np.argmax(magnitudes))
    return EnvelopeLine(
        frequency_hz=float(freqs[strongest]),
        amplitude=float(magnitudes[strongest]),
        bin_hz=ENVELOPE_FS / len(signal),
        samples=len(signal),
    )


def largest_within(
    freqs: np.ndarray, magnitudes: np.ndarray, freq_hz: float, bins: int
) -> float:
    """Largest spectrum value within ``bins`` bins of ``freq_hz``."""
    near = np.abs(freqs - freq_hz) <= bins * (freqs[1] - freqs[0])
    return float(np.max(magnitudes[near]))


def largest_beyond(
    freqs: np.ndarray, magnitudes: np.ndarray, freq_hz: float, bins: int
) -> tuple[float, float]:
    """Largest spectrum value more than ``bins`` bins from ``freq_hz``, and
    the frequency (Hz) it lies at."""
    away = np.abs(freqs - freq_hz) > bins * (freqs[1] - freqs[0])
    strongest = int(np.argmax(magnitudes[away]))
    return float(magnitudes[away][strongest]), float(freqs[away][strongest])


class TestEnvelopeSpectrum:
    @pytest.mark.parametrize("depth", [0.25, 0.5])
    def test_the_envelope_line_lies_at_the_modulation_frequency(self, depth):
        line = envelope_line(depth, 2.0)

        assert abs(line.frequency_hz - MODULATION_HZ) <= line.bin_hz

    def test_the_envelope_line_is_proportional_to_the_modulation_depth(self):
        """The envelope line's amplitude is the modulation depth times a
        factor that depends on the record only, so at equal record length
        twice the depth reads twice the line."""
        deep, shallow = envelope_line(0.5, 2.0), envelope_line(0.25, 2.0)

        assert deep.amplitude / shallow.amplitude == pytest.approx(2.0, rel=0.02)

    def test_the_envelope_holds_no_line_at_twice_the_modulation_frequency(self):
        """For a depth m below 1 the envelope is ``1 + m sin(2 pi 100 t)``:
        its spectrum holds the line at 100 Hz and nothing at 200 Hz. A
        squared envelope, ``1 + m^2 / 2 + 2 m sin(2 pi 100 t)
        - (m^2 / 2) cos(2 pi 200 t)``, holds a line at 200 Hz of m / 4 of
        its line at 100 Hz: 0.125 at the depth of 0.5 used here, against a
        bar of 0.02. Both frequencies lie on a bin of the 2 s record, and
        each line is read as the largest value within two bins of it."""
        freqs, magnitudes = envelope_spectrum(modulated_carrier(0.5, 2.0))
        fundamental = largest_within(freqs, magnitudes, MODULATION_HZ, bins=2)
        second = largest_within(freqs, magnitudes, 2.0 * MODULATION_HZ, bins=2)

        assert second < NO_LINE_FRACTION * fundamental, (
            f"the line at {2.0 * MODULATION_HZ:g} Hz is {second / fundamental:.3f} "
            f"of the line at {MODULATION_HZ:g} Hz"
        )

    def test_a_tone_below_the_envelope_band_leaves_no_line(self):
        """A 60 Hz tone of five times the carrier's amplitude is added to
        the carrier of depth 0.5. The tone lies a factor of eight below the
        500 Hz lower edge of the envelope band, so the band-pass removes it
        and the envelope is still ``1 + 0.5 sin(2 pi 100 t)``: the
        strongest line stays at 100 Hz, and no value more than three bins
        from it reaches 0.02 of it. Without the band-pass the tone would
        dominate the analytic signal and the envelope would be its beat
        with the carrier, a line at 3000 - 60 = 2940 Hz far above what is
        left of the line at 100 Hz."""
        carrier = modulated_carrier(0.5, 2.0)
        t = np.arange(len(carrier)) / ENVELOPE_FS
        tone = TONE_AMPLITUDE * np.sin(2.0 * np.pi * TONE_HZ * t)
        freqs, magnitudes = envelope_spectrum(carrier + tone)
        strongest_hz = float(freqs[int(np.argmax(magnitudes))])
        line = largest_within(freqs, magnitudes, MODULATION_HZ, bins=2)
        other, other_hz = largest_beyond(freqs, magnitudes, MODULATION_HZ, bins=3)

        assert abs(strongest_hz - MODULATION_HZ) <= ENVELOPE_FS / len(carrier)
        assert other < NO_LINE_FRACTION * line, (
            f"the envelope spectrum holds {other / line:.3f} of the line at "
            f"{MODULATION_HZ:g} Hz at {other_hz:g} Hz"
        )


# ---------------------------------------------------------------------------
# Bearing check
# ---------------------------------------------------------------------------

#: 6203 deep-groove ball bearing as the bundled bearing catalog lists it:
#: Z, Bd (mm), Pd (mm), contact angle 0. Its outer-race defect frequency is
#: Z/2 (1 - Bd/Pd) = 3.053 times the shaft frequency, so a source at 3 per
#: turn lies 1.7 % below it, inside the 5 % window the check searches.
BEARING_ID = "6203"
Z_6203, BD_6203, PD_6203 = 8, 6.746, 28.499

#: 6205 deep-groove ball bearing as the bundled bearing catalog lists it.
#: Its outer-race defect frequency is Z/2 (1 - Bd/Pd) = 3.585 times the shaft
#: frequency: 0.415 of the shaft frequency from the nearest whole shaft
#: order, the fourth.
CLEAR_BEARING_ID = "6205"
Z_6205, BD_6205, PD_6205 = 9, 7.94, 39.04

#: Sampling rate (Hz), record length (s) and impact-to-noise ratio (dB) of
#: the records the bearing check reads.
BEARING_FS = 12000.0
BEARING_SECONDS = 10.0
SNR_DB = 0.0

#: The shaft speed declared to the bearing check (rpm).
DECLARED_RPM = 1500.0

#: Strikes of the fault-free source per shaft turn.
STRIKES_PER_TURN = 3

#: Records per sweep, and the seed offset of the sweep at the true speed.
BEARING_SEEDS = 10
TRUE_SPEED_SEED_OFFSET = 0

#: Records per outer-race sweep, and the seed offset of the 6205 sweep.
OUTER_RACE_SEEDS = 5
CLEAR_SEED_OFFSET = 200

#: The states the bearing check gives a tested line, in the engine's own
#: vocabulary (``bearing_evidence.evaluate_hypotheses`` assigns them). Only
#: ``supported`` stands for a line that is significant and corroborated; it
#: describes the line, not the condition of the bearing.
KNOWN_STATES = frozenset(
    {"supported", "unconfirmed", "shared", "absent", "not_testable"}
)


def three_per_turn_source(seed: int, true_rpm: float) -> np.ndarray:
    """A record of a source striking exactly three times per shaft turn.

    No bearing defect: an impact train locked to the shaft, as a three-jaw
    coupling or a three-vane impeller produces, exciting a 3 kHz resonance,
    plus white noise and the 1x and 2x shaft lines at the true shaft speed.
    Built by the outer-race generator of ``_bearing_scenarios`` with its
    impact rate set to three times the true shaft frequency and no slip. The
    generator reads all four frequencies of its dict but uses only that one
    for this kind of source.
    """
    true_shaft_hz = true_rpm / 60.0
    frequencies = {
        **bearing_kinematics(Z_6203, BD_6203, PD_6203, 0.0, true_rpm),
        "BPFO": STRIKES_PER_TURN * true_shaft_hz,
    }
    return defect(
        "outer",
        np.random.default_rng(seed),
        BEARING_FS,
        BEARING_SECONDS,
        frequencies,
        true_shaft_hz,
        SNR_DB,
        slip=0.0,
    )


def three_per_turn_records(seed_offset: int, true_rpm: float) -> list[np.ndarray]:
    """``BEARING_SEEDS`` seeded records of :func:`three_per_turn_source`."""
    return [
        three_per_turn_source(SEED + seed_offset + i, true_rpm)
        for i in range(BEARING_SEEDS)
    ]


def outer_race_impact_records(
    z: int, bd_mm: float, pd_mm: float, seed_offset: int, rpm: float = DECLARED_RPM
) -> list[np.ndarray]:
    """``OUTER_RACE_SEEDS`` seeded records of an outer-race impact train.

    The outer-race scenario of ``_bearing_scenarios`` as it stands, for the
    given geometry (contact angle 0) at the shaft speed ``rpm``: impacts at
    Z/2 (1 - Bd/Pd) per shaft turn with 1 % random slip between them,
    exciting a 3 kHz resonance, plus white noise and the 1x and 2x shaft
    lines. Sampling rate, record length and impact-to-noise ratio are those
    of :func:`three_per_turn_source`.
    """
    frequencies = bearing_kinematics(z, bd_mm, pd_mm, 0.0, rpm)
    return [
        defect(
            "outer",
            np.random.default_rng(SEED + seed_offset + i),
            BEARING_FS,
            BEARING_SECONDS,
            frequencies,
            rpm / 60.0,
            SNR_DB,
        )
        for i in range(OUTER_RACE_SEEDS)
    ]


def check_bearing(
    signal: np.ndarray, bearing_id: str, declared_rpm: float = DECLARED_RPM
) -> dict:
    """The catalog bearing check of one record at the declared speed."""
    return check_all_bearing_faults(signal, BEARING_FS, bearing_id, declared_rpm)


def check_6203(signal: np.ndarray, declared_rpm: float = DECLARED_RPM) -> dict:
    """The 6203 check of one record at the declared speed."""
    return check_bearing(signal, BEARING_ID, declared_rpm)


def fault_check(result: dict, fault_type: str) -> dict:
    """The check of one fault frequency (BPFO, BPFI, BSF or FTF) in a result."""
    return next(c for c in result["fault_checks"] if c["fault_type"] == fault_type)


def catalog_geometry(result: dict) -> tuple:
    """Z, Bd (mm), Pd (mm) and contact angle (degrees) a result echoes."""
    geometry = result["bearing_geometry"]
    return (
        geometry["num_balls"],
        geometry["ball_diameter_mm"],
        geometry["pitch_diameter_mm"],
        geometry["contact_angle_deg"],
    )


def supported_by_record(results: list[dict]) -> dict[int, list[str]]:
    """Fault frequencies whose line is ``supported``, by index of the record.

    ``supported`` is the check's state for a characteristic-frequency line
    that is significant and corroborated. It describes the line, not the
    condition of the bearing. Records with no supported line are left out,
    so an empty dict means that no record supports any.
    """
    supported = {
        i: [c["fault_type"] for c in r["fault_checks"] if c["state"] == "supported"]
        for i, r in enumerate(results)
    }
    return {i: types for i, types in supported.items() if types}


def states_outside_the_known_set(results: list[dict]) -> set[str]:
    """States of the checks in ``results`` that ``KNOWN_STATES`` does not hold."""
    return {c["state"] for r in results for c in r["fault_checks"]} - KNOWN_STATES


@pytest.fixture(scope="module")
def true_speed_checks() -> list[dict]:
    """The 6203 check of ten records whose true speed is the declared one."""
    return [
        check_6203(signal)
        for signal in three_per_turn_records(TRUE_SPEED_SEED_OFFSET, DECLARED_RPM)
    ]


@pytest.fixture(scope="module")
def clear_line_checks() -> list[dict]:
    """The 6205 check of five outer-race impact records at the declared speed."""
    return [
        check_bearing(signal, CLEAR_BEARING_ID)
        for signal in outer_race_impact_records(
            Z_6205, BD_6205, PD_6205, CLEAR_SEED_OFFSET
        )
    ]


class TestOuterRaceLineClearOfShaftOrders:
    """An outer-race impact train on a 6205 at the declared 1500 rpm, which
    is also the true speed: an envelope line at 3.585 x 25 = 89.6 Hz, with
    its harmonics, 10.4 Hz from the nearest whole shaft order (the fourth,
    at 100 Hz). The positive anchor of the bearing tests: the check must be
    able to report a line as supported."""

    def test_the_catalog_geometry_is_the_one_stated_here(self, clear_line_checks):
        assert catalog_geometry(clear_line_checks[0]) == (
            Z_6205,
            BD_6205,
            PD_6205,
            0.0,
        )

    def test_the_outer_race_check_finds_the_line_at_its_frequency(
        self, clear_line_checks
    ):
        """The slip between impacts is random with zero mean, so over the
        896 impacts of a record the mean rate stays within about
        1 % / sqrt(896) = 0.03 % of Z/2 (1 - Bd/Pd) times the shaft
        frequency. The line is asked for within 0.5 % of it, a tenth of
        the window the check searches."""
        line_hz = Z_6205 / 2.0 * (1.0 - BD_6205 / PD_6205) * DECLARED_RPM / 60.0
        found = [fault_check(r, "BPFO")["line_peak_hz"] for r in clear_line_checks]

        assert line_hz == pytest.approx(89.62, abs=0.005)
        assert all(
            peak is not None and abs(peak - line_hz) <= 0.005 * line_hz
            for peak in found
        ), f"expected {line_hz:.2f} Hz on every record, found {found}"

    def test_the_outer_race_line_and_no_other_is_supported(self, clear_line_checks):
        """The record holds the outer-race line and its harmonics (89.6,
        179.2, 268.9 Hz and so on), none of them in the window of another
        bearing line of the 6205 at this speed (inner race 128.6 to
        142.1 Hz, rolling element 111.9 to 123.7 Hz, cage 9.5 to 10.5 Hz),
        so on every record the outer-race line is supported and no other
        is. ``supported`` describes that line; it is not a statement about
        the condition of a bearing."""
        assert supported_by_record(clear_line_checks) == {
            i: ["BPFO"] for i in range(OUTER_RACE_SEEDS)
        }


class TestStatesOfTheBearingCheck:
    def test_every_state_is_one_of_the_known_states(
        self, clear_line_checks, true_speed_checks
    ):
        """The bearing tests of this module and the tripwire built on them
        read the ``state`` of each check and compare it with ``supported``.
        A state outside the known set, such as a renamed ``supported``,
        would make every test that expects no supported line pass for the
        wrong reason, so it fails here."""
        results = clear_line_checks + true_speed_checks

        assert len(results) == OUTER_RACE_SEEDS + BEARING_SEEDS
        assert not states_outside_the_known_set(results)


class TestSourceAtAShaftOrder:
    """Three strikes per turn at the declared 1500 rpm: a 75 Hz envelope
    line inside the outer-race window that is a shaft order, not a defect."""

    def test_the_catalog_geometry_is_the_one_stated_here(self, true_speed_checks):
        """The orders quoted in this module follow from this geometry, so a
        change of the catalog entry fails here and not in a test that reads
        a line."""
        assert catalog_geometry(true_speed_checks[0]) == (
            Z_6203,
            BD_6203,
            PD_6203,
            0.0,
        )

    def test_the_outer_race_check_finds_the_line_at_three_per_turn(
        self, true_speed_checks
    ):
        line_hz = STRIKES_PER_TURN * DECLARED_RPM / 60.0
        bin_hz = 1.0 / BEARING_SECONDS
        found = [fault_check(r, "BPFO")["line_peak_hz"] for r in true_speed_checks]

        assert all(
            peak is not None and abs(peak - line_hz) <= bin_hz for peak in found
        ), f"expected {line_hz} Hz on every record, found {found}"

    def test_the_line_is_reported_as_lying_at_a_shaft_order(self, true_speed_checks):
        states = [
            (c["state"], c["state_reason"])
            for c in (fault_check(r, "BPFO") for r in true_speed_checks)
        ]

        assert set(states) == {("unconfirmed", "line_at_shaft_order")}, states

    def test_no_bearing_line_is_supported(self, true_speed_checks):
        supported = supported_by_record(true_speed_checks)

        assert not supported, (
            f"a bearing line is supported on {len(supported)} of {BEARING_SEEDS} "
            f"records with no bearing defect: {supported}"
        )
