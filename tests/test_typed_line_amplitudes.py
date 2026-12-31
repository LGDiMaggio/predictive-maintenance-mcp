"""The amplitude of a spectral line as a typed number.

``analyze_fft`` and ``analyze_envelope`` give each listed peak three typed
fields beside its text (``amplitude``, ``interpolated_frequency_hz``
and ``amplitude_reading``) and name the unit once per result
(``amplitude_unit``). The rows of a bearing check carry the amplitude of
their envelope line (``envelope_line_amplitude``, ``envelope_line_reading``)
and its ratio to the mean of the envelope (``envelope_modulation_depth``),
and the summary names the unit, on ``check_bearing_faults`` and in the
bearing block of ``diagnose_vibration``. These tests pin:

- the numbers, on records whose content is known by construction;
- that a typed number is the number the peak's note states;
- when a field is null: a peak that is not read as a line of its own, a peak
  of ``compute_power_spectral_density``, a row whose state is ``absent`` or
  ``not_testable``, a signal without a declared unit;
- that the amplitude of a stationary line is the same for a 10 s and a 60 s
  record, where the legacy field follows the length.

What a test expects from a record follows from how the record was built,
never from what a tool returns.

The sine. ``a sin(2 pi f t)`` is one line of amplitude ``a`` at ``f``,
wherever ``f`` falls between two frequency bins.

The modulated carrier. ``C (1 + sum_k m_k cos(2 pi f_k t)) cos(2 pi f_c t)``
with ``sum_k m_k < 1``, every ``f_k`` far below ``f_c`` and every sideband
``f_c +/- f_k`` inside the 500 to 5000 Hz envelope band. The band-pass
filter leaves it as it is; its analytic signal is the same modulation times
``exp(j 2 pi f_c t)``, and the magnitude of that, the envelope, is
``C + sum_k C m_k cos(2 pi f_k t)``. The envelope line at ``f_k`` therefore
has amplitude ``C m_k`` in the unit of the signal, for any record length.
The mean of the envelope is ``C``, so the ratio of that line to the mean is
the depth ``m_k``, whatever the unit or the gain of the signal.

Seeds 83_000 to 83_999 are used by no other test.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Optional
from unittest.mock import AsyncMock

import numpy as np
import pytest

from _bearing_scenarios import FREQUENCIES_6205, RPM_6205
from test_diagnostics_tools import data_dir  # noqa: F401  (a fixture)
from predictive_maintenance_mcp.mcp_tools import analysis_tools, diagnostics_tools
from predictive_maintenance_mcp.models import BearingFaultsSummary, StoredSignalInfo
from predictive_maintenance_mcp.signal_processing.spectral import (
    envelope_analysis_arrays,
)

SEED = 83_000

#: Sampling rate of the built records (Hz).
FS = 12_000.0

#: The carrier of a modulated record: its frequency, inside the default
#: envelope band, and its amplitude in the unit of the signal.
CARRIER_HZ = 3000.0
CARRIER = 2.0

#: The speed declared for the built machine, and envelope lines it can carry
#: (Hz). None lies at a multiple of the 25 Hz shaft frequency, and no
#: multiple of one falls within 5 % of a multiple of another. 107.73 Hz lies
#: between two frequency bins of a 10 s record and of a 60 s record; 107.5 Hz
#: lies on a bin of both.
RPM = 1500.0
OFF_BIN_HZ = 107.73
ON_BIN_HZ = 107.5
SECOND_LINE_HZ = 141.3
NO_LINE_HZ = 181.9

#: Depths of the modulation at the two lines. The first line also has a
#: second harmonic, which the bearing check counts as corroboration.
DEPTH = 0.3
SECOND_DEPTH = 0.2

#: Standard deviation of the white noise of a record of the built machine.
#: One amplitude read over N samples then has a standard deviation of
#: ``sigma sqrt(6 / N)``: 0.00014 over 10 s, 0.035 % of the smaller
#: tested line (0.4).
SIGMA = 0.02


def modulated(
    seconds: float,
    lines: list[tuple[float, float]],
    *,
    sigma: float = 0.0,
    seed: int = 0,
    phases: Optional[list[float]] = None,
) -> np.ndarray:
    """The carrier, modulated at each ``(frequency, depth)`` of *lines*.

    Its envelope line at each frequency has amplitude ``CARRIER x depth``
    (see the module docstring). White noise of standard deviation *sigma* is
    added when it is not zero.
    """
    n = int(round(FS * seconds))
    t = np.arange(n) / FS
    modulation = np.ones(n)
    for k, (frequency, depth) in enumerate(lines):
        phase = 0.0 if phases is None else phases[k]
        modulation += depth * np.cos(2 * np.pi * frequency * t + phase)
    assert modulation.min() > 0
    samples = CARRIER * modulation * np.cos(2 * np.pi * CARRIER_HZ * t)
    if sigma:
        samples = samples + sigma * np.random.default_rng(SEED + seed).standard_normal(
            n
        )
    return samples


def machine(seconds: float, seed: int, line_hz: float = OFF_BIN_HZ) -> np.ndarray:
    """A record of the built machine: a line of amplitude ``CARRIER x DEPTH``
    at *line_hz* with a second harmonic of half that, and a line of amplitude
    ``CARRIER x SECOND_DEPTH`` at ``SECOND_LINE_HZ`` without one, in noise."""
    lines = [
        (line_hz, DEPTH),
        (2 * line_hz, DEPTH / 2),
        (SECOND_LINE_HZ, SECOND_DEPTH),
    ]
    return modulated(seconds, lines, sigma=SIGMA, seed=seed)


def _info(
    signal_id: str,
    samples: int,
    fs: float,
    unit: Optional[str],
    measurement: Optional[dict[str, Any]],
) -> StoredSignalInfo:
    return StoredSignalInfo(
        signal_id=signal_id,
        filepath=f"{signal_id}.csv",
        load_timestamp="2026-01-01T00:00:00+00:00",
        shape=[samples],
        num_samples=samples,
        sampling_rate=fs,
        duration_s=samples / fs,
        size_bytes=8 * samples,
        signal_unit=unit,
        measurement=measurement,
    )


@pytest.fixture
def store(monkeypatch) -> Callable[..., str]:
    """Serve records as stored signals to the analysis and the diagnostics
    tools; the arrays are read-only, as the signal store's are."""
    held: dict[str, tuple[np.ndarray, StoredSignalInfo]] = {}

    def put(
        signal_id: str,
        samples: np.ndarray,
        *,
        fs: float = FS,
        unit: Optional[str] = "g",
        measurement: Optional[dict[str, Any]] = None,
    ) -> str:
        frozen = np.array(samples, dtype=float)
        frozen.setflags(write=False)
        held[signal_id] = (
            frozen,
            _info(signal_id, frozen.size, fs, unit, measurement),
        )
        return signal_id

    def resolve(signal_id: str) -> tuple[np.ndarray, StoredSignalInfo]:
        if signal_id not in held:
            raise ValueError(f"no stored signal {signal_id!r}")
        return held[signal_id]

    monkeypatch.setattr(analysis_tools, "resolve_signal", resolve)
    monkeypatch.setattr(diagnostics_tools, "resolve_signal", resolve)
    return put


def _fft(signal_id: str, **arguments: Any):
    return analysis_tools.analyze_fft(ctx=AsyncMock(), signal_id=signal_id, **arguments)


def _envelope(signal_id: str, **arguments: Any):
    return analysis_tools.analyze_envelope(
        ctx=AsyncMock(), signal_id=signal_id, **arguments
    )


def _check(signal_id: str, **arguments: Any):
    return diagnostics_tools.check_bearing_faults(
        ctx=AsyncMock(), signal_id=signal_id, **arguments
    )


def _strongest(result):
    return max(result.top_peaks, key=lambda peak: peak.magnitude)


def _rows(summary: BearingFaultsSummary) -> dict[str, Any]:
    return {row.fault_type: row for row in summary.fault_checks}


def _reading(row) -> tuple[Optional[float], Optional[str], Optional[float]]:
    return (
        row.envelope_line_amplitude,
        row.envelope_line_reading,
        row.envelope_modulation_depth,
    )


# --- A sine through analyze_fft (Hamming window) ------------------------------


class TestASineThroughAnalyzeFft:
    """``analyze_fft`` has one window, the Hamming window; the Hann window is
    the envelope spectrum's (next section)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("frequency_hz", [1000.5, 1000.37, 333.21, 2499.75])
    async def test_a_sine_between_two_bins_reads_its_amplitude(
        self, store, frequency_hz
    ):
        """A sine of amplitude 1.5 over 1 s at 10 kHz, between two of the
        1 Hz bins: by 0.5, 0.37, 0.21 and 0.25 of a bin. The amplitude reads
        1.5 within 0.1 %, where the peak bin on the FFT scale reads less than
        0.54 x 1.5 (the Hamming gain of a sine on a bin)."""
        t = np.arange(10_000) / 10_000.0
        samples = 1.5 * np.sin(2 * np.pi * frequency_hz * t + 0.3)
        result = await _fft(store("sine", samples, fs=10_000.0))

        (peak,) = result.top_peaks
        assert peak.amplitude == pytest.approx(1.5, rel=1e-3)
        assert peak.interpolated_frequency_hz == pytest.approx(frequency_hz, abs=1e-3)
        assert peak.amplitude_reading == "interpolated"
        assert result.amplitude_unit == "g"
        assert peak.magnitude < 0.54 * 1.5
        assert abs(peak.frequency_hz - frequency_hz) <= 0.5

    @pytest.mark.asyncio
    async def test_a_peak_that_is_not_interpolated_holds_the_lower_bound(self, store):
        """A sine of amplitude 1 at 2.3 Hz in a 1 s record: its peak has one
        analyzed bin below it, so it is not interpolated. The amplitude is
        the largest bin corrected for the window gain, which for a single
        line can be up to 18 % below the line, and no line frequency is
        given."""
        t = np.arange(10_000) / 10_000.0
        result = await _fft(store("low", np.sin(2 * np.pi * 2.3 * t), fs=10_000.0))

        peak = result.top_peaks[0]
        assert peak.frequency_hz == 2.0
        assert peak.amplitude_reading == "lower_bound"
        assert 0.82 <= peak.amplitude <= 1.0
        assert peak.interpolated_frequency_hz is None


# --- A modulated carrier through analyze_envelope (Hann window) ---------------


class TestAModulatedCarrierThroughAnalyzeEnvelope:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("seconds", [1.0, 2.0])
    async def test_the_envelope_line_reads_carrier_times_depth(self, store, seconds):
        """Depth 0.25 at 100.47 Hz on the carrier of amplitude 2: an envelope
        line of amplitude 0.5, between two bins by 0.47 of a bin over 1 s
        and by 0.06 over 2 s. It reads 0.5 within 0.1 %."""
        samples = modulated(seconds, [(100.47, 0.25)])
        result = await _envelope(store("am", samples), segment_duration=None)

        peak = _strongest(result)
        assert peak.amplitude == pytest.approx(CARRIER * 0.25, rel=1e-3)
        assert peak.interpolated_frequency_hz == pytest.approx(100.47, abs=1e-3)
        assert peak.amplitude_reading == "interpolated"
        assert result.amplitude_unit == "g"

    @pytest.mark.asyncio
    async def test_the_amplitude_does_not_follow_the_record_length(self, store):
        """The same record analyzed over its first 0.5 s and whole (10 s):
        the amplitude is the same within 0.1 %, where ``magnitude`` grows
        twenty times with the samples."""
        signal_id = store("am_10s", modulated(10.0, [(100.47, 0.25)]))
        short = _strongest(await _envelope(signal_id, segment_duration=0.5))
        whole = _strongest(await _envelope(signal_id, segment_duration=None))

        assert short.amplitude == pytest.approx(CARRIER * 0.25, rel=1e-3)
        assert whole.amplitude == pytest.approx(CARRIER * 0.25, rel=1e-3)
        assert whole.magnitude / short.magnitude == pytest.approx(20.0, rel=0.15)

    @pytest.mark.asyncio
    async def test_a_peak_inside_the_sidelobes_of_a_line_has_no_amplitude(self, store):
        """Beside the line of amplitude 0.5 at 100.47 Hz, one of 0.002 at
        104.6 Hz: four bins away, where the Hann sidelobes of the first are
        of its own size. The peak it leaves is not read as a line of its own:
        the note says so, and the typed fields hold no amplitude."""
        samples = modulated(1.0, [(100.47, 0.25), (104.6, 0.001)])
        result = await _envelope(store("near", samples), num_peaks=5)

        (peak,) = [p for p in result.top_peaks if "not a separate line" in p.note]
        assert (peak.amplitude, peak.interpolated_frequency_hz) == (None, None)
        assert peak.amplitude_reading == "sidelobe"
        # The line itself keeps its amplitude.
        assert _strongest(result).amplitude == pytest.approx(0.5, rel=0.01)


# --- The typed numbers are the numbers of the note ----------------------------

#: What a note states first: the amplitude of the line, or the largest bin.
_STATED = re.compile(
    r"(line amplitude|largest bin) (\S+) (?:g|\(unit not declared\)) at (\S+) Hz"
)


def _assert_typed_fields_match_the_note(peak) -> str:
    """Compare the typed fields of *peak* with its note; return the reading."""
    match = _STATED.match(peak.note)
    assert match, peak.note
    kind, amplitude, frequency = match.group(1), match.group(2), match.group(3)
    reading = peak.amplitude_reading
    if reading == "interpolated":
        assert kind == "line amplitude" and "interpolated between bins" in peak.note
        assert float(f"{peak.amplitude:.4g}") == float(amplitude)
        assert float(f"{peak.interpolated_frequency_hz:.6g}") == float(frequency)
    elif reading == "lower_bound":
        assert kind == "largest bin" and "a lower bound" in peak.note
        assert float(f"{peak.amplitude:.4g}") == float(amplitude)
        assert peak.interpolated_frequency_hz is None
    else:
        assert reading in ("unresolved", "sidelobe"), reading
        assert kind == "largest bin" and "a lower bound" not in peak.note
        assert (peak.amplitude, peak.interpolated_frequency_hz) == (None, None)
    return reading


class TestTheNumbersOfTheNote:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("unit", ["g", None])
    async def test_every_peak_of_analyze_fft(self, store, unit):
        """A sine at 2.3 Hz, next to the start of the range, one at 333.3 Hz
        and noise: twenty peaks, of both readings."""
        rng = np.random.default_rng(SEED + 1)
        t = np.arange(10_000) / 10_000.0
        samples = (
            np.sin(2 * np.pi * 2.3 * t)
            + np.sin(2 * np.pi * 333.3 * t)
            + 0.1 * rng.standard_normal(t.size)
        )
        result = await _fft(store("noisy", samples, fs=10_000.0, unit=unit))

        assert len(result.top_peaks) == 20
        readings = {
            _assert_typed_fields_match_the_note(peak) for peak in result.top_peaks
        }
        assert readings == {"interpolated", "lower_bound"}
        assert result.amplitude_unit == unit

    @pytest.mark.asyncio
    @pytest.mark.parametrize("unit", ["g", None])
    async def test_every_peak_of_analyze_envelope(self, store, unit):
        """A modulated carrier in noise: twenty peaks, of both readings."""
        samples = modulated(1.0, [(100.47, 0.25)], sigma=0.02, seed=2)
        result = await _envelope(store("noisy_am", samples, unit=unit), num_peaks=20)

        assert len(result.top_peaks) == 20
        readings = {
            _assert_typed_fields_match_the_note(peak) for peak in result.top_peaks
        }
        assert readings == {"interpolated", "lower_bound"}
        assert result.amplitude_unit == unit
        # The amplitude is in the signal's own numbers either way.
        assert _strongest(result).amplitude == pytest.approx(0.5, rel=0.01)

    @pytest.mark.asyncio
    async def test_a_peak_that_is_not_a_line_of_its_own(self, store):
        samples = modulated(1.0, [(100.47, 0.25), (104.6, 0.001)])
        result = await _envelope(store("near", samples), num_peaks=5)
        readings = [
            _assert_typed_fields_match_the_note(peak) for peak in result.top_peaks
        ]
        assert "sidelobe" in readings

    @pytest.mark.asyncio
    async def test_the_unit_is_the_declared_one(self, store):
        samples = modulated(1.0, [(100.47, 0.25)])
        signal_id = store("velocity", samples, unit="mm/s")
        assert (await _fft(signal_id)).amplitude_unit == "mm/s"
        assert (await _envelope(signal_id)).amplitude_unit == "mm/s"


class TestPowerSpectralDensity:
    @pytest.mark.asyncio
    async def test_its_peaks_carry_no_line_reading(self, store):
        """A density is not an amplitude: the three fields stay null."""
        samples = modulated(2.0, [(100.47, 0.25)], sigma=0.02, seed=3)
        result = await analysis_tools.compute_power_spectral_density(
            ctx=AsyncMock(), signal_id=store("psd", samples)
        )
        assert result.top_peaks
        for peak in result.top_peaks:
            assert (
                peak.amplitude,
                peak.interpolated_frequency_hz,
                peak.amplitude_reading,
            ) == (None, None, None)
        assert "amplitude_unit" not in result.model_dump()


# --- The rows of a bearing check ----------------------------------------------

#: The frequencies checked on the built machine, by label, and the state each
#: is built for: a line with its second harmonic, a line without one, no line,
#: and a frequency above the envelope band of a 12 kHz record. The label
#: without a line is tested on noise alone, and the line test of the check has
#: a false-alarm budget: a noise maximum passes it in some records (the record
#: of seed 10 is one, by 0.1 dB). The records used below are not among them.
CHECKED = {
    "BPFO": OFF_BIN_HZ,
    "BPFI": SECOND_LINE_HZ,
    "X": NO_LINE_HZ,
    "HIGH": 9000.0,
}
STATES = {
    "BPFO": "supported",
    "BPFI": "unconfirmed",
    "X": "absent",
    "HIGH": "not_testable",
}

#: The amplitude each line is built with, in the unit of the signal.
BUILT = {"BPFO": CARRIER * DEPTH, "BPFI": CARRIER * SECOND_DEPTH}


class TestBearingCheckRows:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("unit", ["g", "mm/s", None])
    async def test_each_significant_line_reads_the_amplitude_it_was_built_with(
        self, store, unit
    ):
        """10 s of the built machine. The two rows whose state says that a
        significant line was read give its amplitude, 0.6 and 0.4, within
        0.5 % (21 standard deviations of the noise for the first, 14 for the
        second); the two others give none."""
        result = await _check(
            store("now", machine(10.0, 11), unit=unit), rpm=RPM, frequencies=CHECKED
        )
        rows = _rows(result)

        assert {label: row.state for label, row in rows.items()} == STATES
        for label, built in BUILT.items():
            assert rows[label].envelope_line_amplitude == pytest.approx(
                built, rel=0.005
            )
            assert rows[label].envelope_line_reading == "interpolated"
        assert _reading(rows["X"]) == (None, None, None)
        assert _reading(rows["HIGH"]) == (None, None, None)
        assert result.amplitude_unit == unit

    @pytest.mark.asyncio
    async def test_the_modulation_depth_is_the_depth_each_line_was_built_with(
        self, store
    ):
        """10 s of the built machine. Its envelope is ``CARRIER (1 + sum of
        depth x cos)`` with mean ``CARRIER``, so the two rows with a
        significant line read the depth they were built with, 0.3 and 0.2,
        within 0.5 %. The two rows without one give None, never 0."""
        result = await _check(
            store("now", machine(10.0, 11)), rpm=RPM, frequencies=CHECKED
        )
        rows = _rows(result)

        assert rows["BPFO"].envelope_modulation_depth == pytest.approx(DEPTH, rel=0.005)
        assert rows["BPFI"].envelope_modulation_depth == pytest.approx(
            SECOND_DEPTH, rel=0.005
        )
        assert rows["X"].envelope_modulation_depth is None
        assert rows["HIGH"].envelope_modulation_depth is None

    @pytest.mark.asyncio
    async def test_the_modulation_depth_is_the_amplitude_over_the_envelope_mean(
        self, store
    ):
        """The normalization, computed apart from the tool: the mean of the
        envelope of the band-pass filtered record, on the band of the check."""
        samples = machine(10.0, 11)
        result = await _check(store("now", samples), rpm=RPM, frequencies=CHECKED)
        _, envelope, _, _ = envelope_analysis_arrays(samples, FS, None)
        mean = float(np.mean(envelope))

        assert mean == pytest.approx(CARRIER, rel=1e-3)
        for label in BUILT:
            row = _rows(result)[label]
            assert row.envelope_modulation_depth == pytest.approx(
                row.envelope_line_amplitude / mean, rel=1e-12
            )

    @pytest.mark.asyncio
    async def test_the_modulation_depth_is_the_ratio_analyze_envelope_states(
        self, store
    ):
        """One computation for both tools: over the whole record, the peak of
        ``analyze_envelope`` at the tested line has the amplitude of the row,
        and its note states the ratio of the row."""
        signal_id = store("now", machine(10.0, 11))
        row = _rows(await _check(signal_id, rpm=RPM, frequencies=CHECKED))["BPFO"]
        analysed = await _envelope(signal_id, segment_duration=None)
        peak = min(
            analysed.top_peaks, key=lambda peak: abs(peak.frequency_hz - OFF_BIN_HZ)
        )

        assert peak.amplitude == pytest.approx(row.envelope_line_amplitude, rel=1e-12)
        assert (
            f"ratio of the line to the envelope mean "
            f"{row.envelope_modulation_depth:.3g}" in peak.note
        )

    @pytest.mark.asyncio
    async def test_the_modulation_depth_ignores_the_unit_and_the_gain(self, store):
        """The same record in g and in m/s2: every amplitude is 9.80665 times
        larger, every depth is the same."""
        samples = machine(10.0, 11)
        in_g = _rows(await _check(store("g", samples), rpm=RPM, frequencies=CHECKED))
        in_ms2 = _rows(
            await _check(
                store("ms2", 9.80665 * samples, unit="m/s2"),
                rpm=RPM,
                frequencies=CHECKED,
            )
        )

        for label in BUILT:
            assert in_g[label].envelope_modulation_depth is not None
            assert in_ms2[label].envelope_line_amplitude == pytest.approx(
                9.80665 * in_g[label].envelope_line_amplitude, rel=1e-9
            )
            assert in_ms2[label].envelope_modulation_depth == pytest.approx(
                in_g[label].envelope_modulation_depth, rel=1e-9
            )

    @pytest.mark.asyncio
    async def test_the_line_is_read_in_the_search_window_the_check_ran_with(
        self, store
    ):
        """A stronger envelope line 3.5 % above the tested frequency: outside
        the 1 % window this check runs with, inside the default 5 % window.
        The row gives the amplitude of the line at the tested frequency."""
        samples = modulated(
            10.0,
            [
                (OFF_BIN_HZ, DEPTH),
                (2 * OFF_BIN_HZ, DEPTH / 2),
                (1.035 * OFF_BIN_HZ, 0.4),
            ],
            sigma=SIGMA,
            seed=18,
        )
        result = await _check(
            store("now", samples),
            rpm=RPM,
            frequencies={"BPFO": OFF_BIN_HZ},
            tolerance_pct=1.0,
        )
        (row,) = result.fault_checks

        assert row.envelope_line_amplitude == pytest.approx(BUILT["BPFO"], rel=0.005)
        assert row.envelope_line_reading == "interpolated"

    @pytest.mark.asyncio
    async def test_a_line_that_is_not_interpolated_reads_a_lower_bound(self, store):
        """The line at the tested frequency, on a bin, and a weaker one in
        antiphase two bins above it. In the bin between them their window
        skirts nearly cancel, so the bins do not fall away from the peak as
        those of one line do: the amplitude is the largest bin corrected for
        the window gain, for a single line at most 15.2 % below the line."""
        samples = modulated(
            10.0,
            [
                (ON_BIN_HZ, DEPTH),
                (2 * ON_BIN_HZ, DEPTH / 2),
                (ON_BIN_HZ + 0.2, 0.9 * DEPTH),
            ],
            sigma=SIGMA,
            seed=19,
            phases=[0.0, 0.0, np.pi],
        )
        result = await _check(
            store("now", samples), rpm=RPM, frequencies={"BPFO": ON_BIN_HZ}
        )
        (row,) = result.fault_checks

        assert row.envelope_line_reading == "lower_bound"
        built = BUILT["BPFO"]
        assert (1 - 0.152) * built <= row.envelope_line_amplitude <= 1.005 * built
        # A lower bound of the amplitude gives no depth: None, not a number.
        assert row.envelope_modulation_depth is None

    @pytest.mark.asyncio
    async def test_a_shared_line_is_read_in_both_rows(self, store):
        """Two labels 0.4 % apart hold the same line: both rows are shared,
        and both give the amplitude of that one line."""
        result = await _check(
            store("now", machine(10.0, 12)),
            rpm=RPM,
            frequencies={"BPFI": SECOND_LINE_HZ, "TWIN": SECOND_LINE_HZ * 1.004},
        )
        rows = _rows(result)

        assert {row.state for row in rows.values()} == {"shared"}
        for row in rows.values():
            assert row.envelope_line_amplitude == pytest.approx(
                BUILT["BPFI"], rel=0.005
            )
        assert (
            rows["BPFI"].envelope_line_amplitude == rows["TWIN"].envelope_line_amplitude
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "line_hz, legacy_tolerance",
        [(ON_BIN_HZ, 0.01), (OFF_BIN_HZ, 0.15)],
        ids=["on_a_bin", "between_two_bins"],
    )
    async def test_ten_seconds_and_sixty_seconds_read_the_same_amplitude(
        self, store, line_hz, legacy_tolerance
    ):
        """The same stationary line recorded for 10 s and for 60 s: the
        amplitude agrees within 0.5 %. ``line_amplitude`` and ``magnitude``
        follow the length instead: six times the samples, six times the
        value for a line on a bin, and within 15 % of that for a line
        between two bins, whose largest bin falls short of the line by a
        share that differs with the length."""
        readings = {}
        for seconds, seed in ((10.0, 13), (60.0, 14)):
            result = await _check(
                store(f"r{seconds:g}", machine(seconds, seed, line_hz)),
                rpm=RPM,
                frequencies={"BPFO": line_hz},
            )
            (row,) = result.fault_checks
            assert row.state == "supported"
            assert row.magnitude == row.line_amplitude
            readings[seconds] = row
        short, long = readings[10.0], readings[60.0]

        assert long.envelope_line_amplitude == pytest.approx(
            short.envelope_line_amplitude, rel=0.005
        )
        assert short.envelope_line_amplitude == pytest.approx(BUILT["BPFO"], rel=0.005)
        assert short.envelope_modulation_depth == pytest.approx(DEPTH, rel=0.005)
        assert long.envelope_modulation_depth == pytest.approx(
            short.envelope_modulation_depth, rel=0.005
        )
        assert long.line_amplitude / short.line_amplitude == pytest.approx(
            6.0, rel=legacy_tolerance
        )

    @pytest.mark.asyncio
    async def test_a_line_on_a_bin_is_the_legacy_value_on_the_amplitude_scale(
        self, store
    ):
        """The envelope spectrum is windowed with ``numpy.hanning(n)``, whose
        samples sum to ``(n - 1) / 2``: an oscillation of amplitude ``a`` on
        a bin reads ``a (n - 1) / 4`` there. For a line on a bin the legacy
        ``line_amplitude`` times ``4 / (n - 1)`` is therefore the amplitude."""
        samples = machine(10.0, 15, ON_BIN_HZ)
        result = await _check(
            store("now", samples), rpm=RPM, frequencies={"BPFO": ON_BIN_HZ}
        )
        (row,) = result.fault_checks
        assert row.line_peak_hz == ON_BIN_HZ
        assert row.line_amplitude * 4.0 / (samples.size - 1) == pytest.approx(
            row.envelope_line_amplitude, rel=1e-3
        )

    @pytest.mark.asyncio
    async def test_the_number_is_the_one_the_baseline_comparison_reports(self, store):
        """With a baseline of the same length, the comparison reads the whole
        record too: its amplitude for a line is the amplitude of the row."""
        declared = {"rpm": RPM, "direction": "horizontal"}
        store("now", machine(10.0, 16), measurement=declared)
        store("then", machine(10.0, 17), measurement=declared)
        result = await _check(
            "now",
            rpm=RPM,
            frequencies={"BPFO": OFF_BIN_HZ},
            baseline_signal_id="then",
        )
        (row,) = result.fault_checks
        (line,) = result.baseline_comparison.lines

        assert line.status == "line_in_both"
        assert (line.amplitude_now, line.reading_now) == _reading(row)[:2]
        assert result.baseline_comparison.unit_now == result.amplitude_unit == "g"


# --- The two tools and the three routes ---------------------------------------


def _bearing_6205(seconds: float, seed: int) -> np.ndarray:
    """A record of a machine with a 6205 bearing at its nominal speed: an
    envelope line of amplitude ``CARRIER x DEPTH`` at the outer-race
    frequency, with a second harmonic of half that, in noise."""
    bpfo = FREQUENCIES_6205["BPFO"]
    return modulated(
        seconds, [(bpfo, DEPTH), (2 * bpfo, DEPTH / 2)], sigma=SIGMA, seed=seed
    )


class TestBothToolsAndEveryRoute:
    @pytest.mark.asyncio
    async def test_the_three_routes_of_the_check_give_the_row_one_amplitude(
        self, store
    ):
        signal_id = store("b6205", _bearing_6205(10.0, 20))
        catalog = await _check(signal_id, rpm=RPM_6205, bearing_id="6205")
        geometry = catalog.bearing_geometry.model_dump()
        del geometry["provenance"]
        by_geometry = await _check(signal_id, rpm=RPM_6205, **geometry)
        by_frequencies = await _check(
            signal_id, rpm=RPM_6205, frequencies=dict(FREQUENCIES_6205)
        )

        row = _rows(catalog)["BPFO"]
        assert row.state in ("supported", "unconfirmed", "shared")
        assert row.envelope_line_amplitude == pytest.approx(BUILT["BPFO"], rel=0.005)
        assert row.envelope_line_reading == "interpolated"
        assert row.envelope_modulation_depth == pytest.approx(DEPTH, rel=0.005)
        for other in (by_geometry, by_frequencies):
            assert _reading(_rows(other)["BPFO"]) == _reading(row)
            assert other.amplitude_unit == "g"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("unit", ["g", None])
    async def test_the_bearing_block_of_a_diagnosis_carries_the_same_rows(
        self, data_dir, store, unit  # noqa: F811
    ):
        signal_id = store("b6205", _bearing_6205(10.0, 21), unit=unit)
        checked = await _check(signal_id, rpm=RPM_6205, bearing_id="6205")
        diagnosis = await diagnostics_tools.diagnose_vibration(
            ctx=AsyncMock(), signal_id=signal_id, rpm=RPM_6205, bearing_id="6205"
        )
        block = diagnosis.bearing_faults

        assert block.amplitude_unit == unit
        assert _rows(block)["BPFO"].envelope_line_amplitude == pytest.approx(
            BUILT["BPFO"], rel=0.005
        )
        states = {row.state for row in block.fault_checks}
        assert states & {"absent", "not_testable"}
        for row, checked_row in zip(block.fault_checks, checked.fault_checks):
            assert row.state == checked_row.state
            assert _reading(row) == _reading(checked_row)
            significant = row.state in ("supported", "unconfirmed", "shared")
            assert (row.envelope_line_amplitude is not None) == significant
            interpolated = row.envelope_line_reading == "interpolated"
            assert (row.envelope_modulation_depth is not None) == interpolated
