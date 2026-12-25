"""Tests for MCP analysis tools (ISO 13374 Block 2).

Since U8 every analysis tool takes signal_id as its only signal handle:
signals are loaded once via the repository and referenced by id.
"""

import asyncio
import json
import re
import tempfile
from pathlib import Path

import pytest
import numpy as np
import pandas as pd
from unittest.mock import AsyncMock

from mcp.server.mcpserver import MCPServer

from predictive_maintenance_mcp.mcp_tools.analysis_tools import analyze_fft, register
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository

from _golden_signals import load_golden_signals

#: Characterization snapshot of ``analyze_fft`` on the golden signals.
ANALYZE_FFT_GOLDEN_FILE = Path(__file__).parent / "fixtures" / "analyze_fft_golden.json"

#: The ``analyze_fft`` calls frozen in the snapshot (keyword arguments only;
#: ``ctx`` is added by the caller). Default segment (leading 1 s), the whole
#: signal, and a ``max_frequency`` cut, on both golden signals.
ANALYZE_FFT_GOLDEN_CASES: dict[str, dict] = {
    "golden_iso_default": {"signal_id": "golden_iso"},
    "golden_iso_full_signal": {"signal_id": "golden_iso", "segment_duration": None},
    "golden_bearing_default": {"signal_id": "golden_bearing"},
    "golden_bearing_max_4000": {"signal_id": "golden_bearing", "max_frequency": 4000.0},
}


def build_analyze_fft_golden() -> dict:
    """Run every golden ``analyze_fft`` case and return the snapshot payload.

    Loads the deterministic golden signals into the repository (temporary
    directory, explicit rate and unit, no companions), runs each case of
    :data:`ANALYZE_FFT_GOLDEN_CASES` and dumps the ``FFTResult`` as JSON.
    Clears the repository afterwards. Not for use inside a running event
    loop: the capture recipe calls it from a plain interpreter.
    """
    repo = get_repository()
    repo.clear_all()
    payload: dict = {}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            load_golden_signals(repo, Path(tmp))
            ctx = AsyncMock()
            for name, kwargs in ANALYZE_FFT_GOLDEN_CASES.items():
                result = asyncio.run(analyze_fft(ctx=ctx, **kwargs))
                payload[name] = {
                    "call": kwargs,
                    "result": result.model_dump(mode="json"),
                }
    finally:
        repo.clear_all()
    return payload


def write_analyze_fft_golden() -> Path:
    """Regenerate the characterization fixture ON PURPOSE (see the recipe)."""
    ANALYZE_FFT_GOLDEN_FILE.write_text(
        json.dumps(build_analyze_fft_golden(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return ANALYZE_FFT_GOLDEN_FILE


def assert_close_tree(
    new, old, path: str = "", rel: float = 1e-7, abs_tol: float = 1e-9
):
    """Recursive equality of a JSON tree, numbers via ``pytest.approx``.

    Every key of the golden tree must be present with the same value; the
    tolerance is tight on purpose (same platform: bit-identical; across the
    CI matrix: a few ulps at most). Any algorithmic drift (window, scaling,
    segment choice) differs by orders of magnitude more.
    """
    if isinstance(old, dict):
        assert isinstance(new, dict), f"{path}: expected dict, got {type(new)}"
        for key, old_val in old.items():
            assert key in new, f"{path}.{key}: missing in new output"
            assert_close_tree(new[key], old_val, f"{path}.{key}", rel, abs_tol)
    elif isinstance(old, list):
        assert isinstance(new, (list, tuple)), f"{path}: expected list"
        assert len(new) == len(old), f"{path}: length {len(new)} != golden {len(old)}"
        for i, (n, o) in enumerate(zip(new, old)):
            assert_close_tree(n, o, f"{path}[{i}]", rel, abs_tol)
    elif isinstance(old, bool) or old is None or isinstance(old, str):
        assert new == old, f"{path}: {new!r} != golden {old!r}"
    else:
        assert new == pytest.approx(
            old, rel=rel, abs=abs_tol
        ), f"{path}: {new} != golden {old}"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mcp():
    server = MCPServer("test-analysis")
    register(server)
    return server


@pytest.fixture
def tools(mcp):
    return {t.name: t.fn for t in mcp._tool_manager._tools.values()}


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Temp directory with synthetic test signals."""
    signals_dir = tmp_path / "data" / "signals"
    signals_dir.mkdir(parents=True)

    fs = 10000
    t = np.linspace(0, 1.0, fs, endpoint=False)

    # Pure 50 Hz sine
    sig = np.sin(2 * np.pi * 50 * t)
    pd.DataFrame(sig).to_csv(signals_dir / "sine50.csv", index=False, header=False)
    with open(signals_dir / "sine50_metadata.json", "w") as f:
        json.dump({"sampling_rate": fs, "signal_unit": "g"}, f)

    # Multi-frequency signal: 50 + 150 Hz
    sig2 = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 150 * t)
    pd.DataFrame(sig2).to_csv(signals_dir / "multi.csv", index=False, header=False)
    with open(signals_dir / "multi_metadata.json", "w") as f:
        json.dump({"sampling_rate": fs, "signal_unit": "g"}, f)

    # Patch all relevant modules
    monkeypatch.setattr("predictive_maintenance_mcp.config.DATA_DIR", signals_dir)
    monkeypatch.setattr(
        "predictive_maintenance_mcp.signal_acquisition.loaders.DATA_DIR", signals_dir
    )
    monkeypatch.setattr(
        "predictive_maintenance_mcp.signal_acquisition.repository.DATA_DIR", signals_dir
    )
    return signals_dir


@pytest.fixture
def repo(data_dir):
    """Repository with the synthetic signals loaded; cleaned afterwards."""
    repo = get_repository()
    repo.clear_all()
    repo.load_signal("sine50.csv")  # metadata: fs=10000, unit 'g'
    repo.load_signal("multi.csv")
    yield repo
    repo.clear_all()


@pytest.fixture
def mock_ctx():
    ctx = AsyncMock()
    ctx.info = AsyncMock()
    ctx.warning = AsyncMock()
    return ctx


@pytest.fixture
def golden_repo(tmp_path):
    """Repository holding the deterministic golden signals (function scope:
    the ``repo`` fixture of this module clears the shared repository)."""
    repo = get_repository()
    repo.clear_all()
    load_golden_signals(repo, tmp_path)
    yield repo
    repo.clear_all()


# ---------------------------------------------------------------------------
# analyze_fft: characterization against the frozen snapshot
# ---------------------------------------------------------------------------


class TestAnalyzeFFTCharacterization:
    """``analyze_fft`` output is frozen in tests/fixtures/analyze_fft_golden.json.

    Captured BEFORE the amplitude-spectrum core (Hamming window,
    ``scipy.fft.fft``, positive frequencies, single-sided ``2|X|/N``) was
    extracted from the tool into ``signal_processing.spectral.amplitude_spectrum``
    and the deterministic leading-segment rule into ``select_leading_segment``
    (asset-ledger U3). The extraction must be numerically invisible: every
    peak frequency, magnitude and summary field of the ``FFTResult`` must
    still match the snapshot within ``assert_close_tree``'s tight tolerance.

    Fixture history:
    - U3 (2026-09-08): initial capture on the inline implementation, four
      cases of :data:`ANALYZE_FFT_GOLDEN_CASES`.
    - 2026-12-24: ``top_peaks`` regenerated. It lists spectral lines
      (interior local maxima, window sidelobes of a stronger line left out)
      in place of the 20 largest bins; each peak's ``note`` states the
      amplitude and frequency of the line; ``magnitude_db`` is relative to
      the strongest listed line. Every other field, and the ``magnitude`` of
      every bin that is still listed, is unchanged
      (``test_only_the_peak_list_differs_from_the_previous_snapshot``).
    - 2026-12-24: 22 notes of the two ``golden_bearing`` cases regenerated.
      The sentence on the sidelobes of a stronger line states what that one
      line can put in the bins, in place of a sum over every stronger peak.
      Only the figure of that sentence differs; no other value changed.

    Regenerate ON PURPOSE only when ``analyze_fft``'s numbers are meant to
    change (never to make a red test green), adding a line to the history
    above. From the repo root, with the checkout's interpreter:

        python -c "import sys; sys.path.insert(0, 'tests'); \\
                   from test_analysis_tools import write_analyze_fft_golden; \\
                   print(write_analyze_fft_golden())"
    """

    @pytest.fixture(scope="class")
    def golden(self) -> dict:
        with open(ANALYZE_FFT_GOLDEN_FILE, encoding="utf-8") as fh:
            return json.load(fh)

    def test_fixture_covers_every_case(self, golden):
        assert set(golden) == set(ANALYZE_FFT_GOLDEN_CASES)
        for name, kwargs in ANALYZE_FFT_GOLDEN_CASES.items():
            assert golden[name]["call"] == kwargs, name

    @pytest.mark.asyncio
    @pytest.mark.parametrize("case", sorted(ANALYZE_FFT_GOLDEN_CASES))
    async def test_matches_golden(self, case, golden, golden_repo, mock_ctx):
        result = await analyze_fft(ctx=mock_ctx, **ANALYZE_FFT_GOLDEN_CASES[case])
        assert_close_tree(result.model_dump(mode="json"), golden[case]["result"], case)

    @pytest.mark.asyncio
    async def test_golden_peaks_are_where_the_fixtures_put_them(
        self, golden, golden_repo, mock_ctx
    ):
        """Sanity anchor independent of the snapshot: the golden_iso sine
        peaks at 50 Hz and golden_bearing at its 3 kHz carrier."""
        iso = await analyze_fft(ctx=mock_ctx, signal_id="golden_iso")
        bearing = await analyze_fft(ctx=mock_ctx, signal_id="golden_bearing")
        assert iso.peak_frequency == pytest.approx(50.0, abs=1.0)
        assert bearing.peak_frequency == pytest.approx(3000.0, abs=1.0)

    #: Every field outside ``top_peaks`` as the snapshot held it before the
    #: 2026-12-24 regeneration: (peak_frequency, peak_magnitude,
    #: rms_spectral, total_bins, freq_range_hz).
    FIELDS_BEFORE_THE_PEAK_LIST_CHANGED = {
        "golden_bearing_default": (
            3000.0,
            0.5415730828777038,
            0.010462,
            4999,
            [1.0, 4999.0],
        ),
        "golden_bearing_max_4000": (
            3000.0,
            0.5415730828777038,
            0.011692,
            4000,
            [1.0, 4000.0],
        ),
        "golden_iso_default": (50.0, 0.2699769977008235, 0.004458, 4999, [1.0, 4999.0]),
        "golden_iso_full_signal": (
            50.0,
            0.2699884997126532,
            0.003152,
            9999,
            [0.5, 4999.5],
        ),
    }

    #: ``top_peaks`` of the two ``golden_bearing`` cases as the snapshot held
    #: it before the 2026-12-24 regeneration, the 20 largest bins: frequency
    #: (Hz) -> ``magnitude``.
    _BEARING_PEAKS_BEFORE = {
        2784.0: 0.039721,
        2785.0: 0.080444,
        2786.0: 0.029277,
        2891.0: 0.027733,
        2892.0: 0.182392,
        2893.0: 0.171293,
        2894.0: 0.021376,
        2897.0: 0.002357,
        2899.0: 0.00241,
        2918.0: 0.002006,
        2999.0: 0.230757,
        3000.0: 0.541573,
        3001.0: 0.230534,
        3106.0: 0.021275,
        3107.0: 0.170874,
        3108.0: 0.182185,
        3109.0: 0.028095,
        3214.0: 0.029377,
        3215.0: 0.081114,
        3216.0: 0.040084,
    }

    #: The same for every case: the peak list of the previous snapshot.
    PEAKS_BEFORE_THE_PEAK_LIST_CHANGED = {
        "golden_bearing_default": _BEARING_PEAKS_BEFORE,
        "golden_bearing_max_4000": _BEARING_PEAKS_BEFORE,
        "golden_iso_default": {
            41.0: 0.0,
            42.0: 0.0,
            43.0: 0.0,
            44.0: 1e-06,
            45.0: 1e-06,
            46.0: 2e-06,
            47.0: 3e-06,
            48.0: 8e-06,
            49.0: 0.115006,
            50.0: 0.269977,
            51.0: 0.115006,
            52.0: 8e-06,
            53.0: 3e-06,
            54.0: 2e-06,
            55.0: 1e-06,
            56.0: 1e-06,
            57.0: 0.0,
            58.0: 0.0,
            59.0: 0.0,
            60.0: 0.0,
        },
        "golden_iso_full_signal": {
            45.5: 0.0,
            46.0: 0.0,
            46.5: 0.0,
            47.0: 0.0,
            47.5: 0.0,
            48.0: 1e-06,
            48.5: 1e-06,
            49.0: 4e-06,
            49.5: 0.115003,
            50.0: 0.269988,
            50.5: 0.115003,
            51.0: 4e-06,
            51.5: 1e-06,
            52.0: 1e-06,
            52.5: 0.0,
            53.0: 0.0,
            53.5: 0.0,
            54.0: 0.0,
            54.5: 0.0,
            55.0: 0.0,
        },
    }

    #: Bins listed in both snapshots: for ``golden_bearing`` the carrier, two
    #: peaks on each side of it and one more local maximum; for
    #: ``golden_iso`` its one line.
    BINS_STILL_LISTED = {
        "golden_bearing_default": 6,
        "golden_bearing_max_4000": 6,
        "golden_iso_default": 1,
        "golden_iso_full_signal": 1,
    }

    @pytest.mark.parametrize("case", sorted(ANALYZE_FFT_GOLDEN_CASES))
    def test_only_the_peak_list_differs_from_the_previous_snapshot(self, case, golden):
        """The regenerated snapshot holds the same values outside
        ``top_peaks`` and the same ``magnitude`` for every bin listed in
        both snapshots, and its strongest peak is still the largest bin, on
        the FFT scale and at 0 dB."""
        result = golden[case]["result"]
        before = self.PEAKS_BEFORE_THE_PEAK_LIST_CHANGED[case]
        assert len(before) == 20
        still_listed = [p for p in result["top_peaks"] if p["frequency_hz"] in before]
        assert len(still_listed) == self.BINS_STILL_LISTED[case]
        for peak in still_listed:
            assert peak["magnitude"] == before[peak["frequency_hz"]], peak
        assert (
            result["peak_frequency"],
            result["peak_magnitude"],
            result["rms_spectral"],
            result["total_bins"],
            result["freq_range_hz"],
        ) == self.FIELDS_BEFORE_THE_PEAK_LIST_CHANGED[case]
        assert 1 <= len(result["top_peaks"]) <= 20
        strongest = max(result["top_peaks"], key=lambda p: p["magnitude"])
        assert strongest["frequency_hz"] == result["peak_frequency"]
        assert strongest["magnitude"] == round(result["peak_magnitude"], 6)
        assert strongest["magnitude_db"] == 0.0
        assert all(p["note"] for p in result["top_peaks"])


# ---------------------------------------------------------------------------
# analyze_fft
# ---------------------------------------------------------------------------


class TestAnalyzeFFT:
    """Tests for analyze_fft tool (signal_id handle)."""

    @pytest.mark.asyncio
    async def test_detects_50hz(self, tools, repo, mock_ctx):
        result = await tools["analyze_fft"](ctx=mock_ctx, signal_id="sine50")
        # FFTResult model — dominant frequency should be ~50 Hz
        assert abs(result.peak_frequency - 50.0) < 2.0

    @pytest.mark.asyncio
    async def test_uses_stored_sampling_rate(self, tools, repo, mock_ctx):
        """The rate comes from the stored signal (metadata at load time)."""
        result = await tools["analyze_fft"](ctx=mock_ctx, signal_id="sine50")
        assert result.sampling_rate == 10000
        assert result.peak_frequency > 0

    @pytest.mark.asyncio
    async def test_returns_peaks(self, tools, repo, mock_ctx):
        result = await tools["analyze_fft"](ctx=mock_ctx, signal_id="multi")
        assert len(result.top_peaks) > 0

    @pytest.mark.asyncio
    async def test_signal_not_loaded_names_remedy(self, tools, repo, mock_ctx):
        """Unknown signal_id → error listing the loaded ids and naming
        load_signal/list_signals as the remedy."""
        with pytest.raises(ValueError) as exc:
            await tools["analyze_fft"](ctx=mock_ctx, signal_id="nonexistent")
        msg = str(exc.value)
        assert "load_signal" in msg
        assert "list_signals" in msg
        assert "sine50" in msg  # available ids listed

    @pytest.mark.asyncio
    async def test_no_rate_anywhere_raises(self, tools, data_dir, repo, mock_ctx):
        """Signal stored without a rate → structured error, never a silent
        default."""
        fs = 10000
        t = np.linspace(0, 0.5, fs // 2, endpoint=False)
        sig = np.sin(2 * np.pi * 50 * t)
        pd.DataFrame(sig).to_csv(
            data_dir / "no_meta_fft.csv", index=False, header=False
        )
        repo.load_signal("no_meta_fft.csv")  # no metadata → no rate

        with pytest.raises(ValueError, match="No sampling rate"):
            await tools["analyze_fft"](ctx=mock_ctx, signal_id="no_meta_fft")

    @pytest.mark.asyncio
    async def test_deterministic_repeat_calls(self, tools, repo, mock_ctx):
        """Two identical calls analyze identical samples (audit 2.15: the
        random default segment is gone)."""
        r1 = await tools["analyze_fft"](
            ctx=mock_ctx, signal_id="multi", segment_duration=0.25
        )
        r2 = await tools["analyze_fft"](
            ctx=mock_ctx, signal_id="multi", segment_duration=0.25
        )
        assert r1.peak_frequency == r2.peak_frequency
        assert r1.peak_magnitude == r2.peak_magnitude
        assert [p.model_dump() for p in r1.top_peaks] == [
            p.model_dump() for p in r2.top_peaks
        ]

    @pytest.mark.asyncio
    async def test_random_seed_is_explicit_and_reproducible(
        self, tools, repo, mock_ctx
    ):
        """Seeded random segment position is opt-in and reproducible."""
        r1 = await tools["analyze_fft"](
            ctx=mock_ctx, signal_id="multi", segment_duration=0.25, random_seed=7
        )
        r2 = await tools["analyze_fft"](
            ctx=mock_ctx, signal_id="multi", segment_duration=0.25, random_seed=7
        )
        assert r1.peak_magnitude == r2.peak_magnitude


# ---------------------------------------------------------------------------
# analyze_envelope
# ---------------------------------------------------------------------------


class TestAnalyzeEnvelope:
    """Tests for the unified analyze_envelope tool (signal_id handle)."""

    @pytest.mark.asyncio
    async def test_envelope_returns_result(self, tools, repo, mock_ctx):
        result = await tools["analyze_envelope"](ctx=mock_ctx, signal_id="sine50")
        assert result is not None
        assert len(result.top_peaks) > 0
        assert result.signal_id == "sine50"

    @pytest.mark.asyncio
    async def test_envelope_default_band_echoed(self, tools, repo, mock_ctx):
        """Unified default band is 500-5000 Hz, echoed in the output."""
        result = await tools["analyze_envelope"](ctx=mock_ctx, signal_id="sine50")
        assert tuple(result.filter_band) == (500.0, 5000.0)

    @pytest.mark.asyncio
    async def test_envelope_invalid_band_raises(self, tools, repo, mock_ctx):
        """Band above Nyquist raises — never a silent clamp (U9)."""
        with pytest.raises(ValueError, match="Nyquist"):
            await tools["analyze_envelope"](
                ctx=mock_ctx, signal_id="sine50", filter_high=6000.0
            )

    @pytest.mark.asyncio
    async def test_envelope_deterministic_repeat_calls(self, tools, repo, mock_ctx):
        r1 = await tools["analyze_envelope"](ctx=mock_ctx, signal_id="multi")
        r2 = await tools["analyze_envelope"](ctx=mock_ctx, signal_id="multi")
        assert [p.model_dump() for p in r1.top_peaks] == [
            p.model_dump() for p in r2.top_peaks
        ]

    @pytest.mark.asyncio
    async def test_old_spectrum_tool_gone(self, tools):
        """compute_envelope_spectrum_tool merged into analyze_envelope."""
        assert "compute_envelope_spectrum_tool" not in tools


# ---------------------------------------------------------------------------
# Peaks of the two spectral tools read as lines, from signals whose content
# is known by construction (stated amplitudes, frequencies and depth). The
# amplitude statements are read from the text fields, as a client reads them.
# ---------------------------------------------------------------------------


@pytest.fixture
def store(data_dir, repo):
    """Write samples as a CSV with its companion metadata and load them."""

    def _store(
        signal_id: str, samples: np.ndarray, fs: float = 10000.0, unit="g"
    ) -> str:
        pd.DataFrame(samples).to_csv(
            data_dir / f"{signal_id}.csv", index=False, header=False
        )
        metadata = {"sampling_rate": fs}
        if unit is not None:
            metadata["signal_unit"] = unit
        with open(data_dir / f"{signal_id}_metadata.json", "w") as handle:
            json.dump(metadata, handle)
        repo.load_signal(f"{signal_id}.csv")
        return signal_id

    return _store


_LINE_NOTE = re.compile(
    r"line amplitude (\S+) g at (\S+) Hz, interpolated between bins"
)
_RATIO_NOTE = re.compile(r"; ratio of the line to the envelope mean (\S+)")


def _stated_line(peak) -> tuple[float, float]:
    """Amplitude (g) and frequency (Hz) of the line a peak states in its note."""
    match = _LINE_NOTE.match(peak.note)
    assert match, f"no interpolated line in the note {peak.note!r}"
    return float(match.group(1)), float(match.group(2))


def _stated_ratio(peak) -> float:
    """Ratio of the line to the envelope mean a peak states in its note."""
    match = _RATIO_NOTE.search(peak.note)
    assert match, f"no ratio in the note {peak.note!r}"
    return float(match.group(1))


def _strongest(result):
    return max(result.top_peaks, key=lambda p: p.magnitude)


class TestAnalyzeFFTLines:
    """``top_peaks`` lists spectral lines; the numbers keep the FFT scale and
    each note states the amplitude and the frequency of the line."""

    @pytest.mark.asyncio
    async def test_a_line_between_two_bins_is_listed_once(self, store, mock_ctx):
        """Two sines, each midway between two 1 Hz bins: one peak each, where
        the largest bins of the spectrum are the neighbors of the stronger."""
        t = np.arange(10000) / 10000.0
        samples = np.sin(2 * np.pi * 1000.5 * t) + 0.5 * np.sin(2 * np.pi * 2200.5 * t)
        result = await analyze_fft(
            ctx=mock_ctx, signal_id=store("between_bins", samples)
        )

        assert len(result.top_peaks) == 2
        strong, weak = result.top_peaks
        assert _stated_line(strong) == (
            pytest.approx(1.0, rel=0.005),
            pytest.approx(1000.5, abs=0.02),
        )
        assert _stated_line(weak) == (
            pytest.approx(0.5, rel=0.005),
            pytest.approx(2200.5, abs=0.02),
        )

    @pytest.mark.asyncio
    async def test_no_two_listed_peaks_are_adjacent_bins(self, store, mock_ctx):
        rng = np.random.default_rng(31)
        t = np.arange(10000) / 10000.0
        samples = np.sin(2 * np.pi * 333.3 * t) + rng.standard_normal(10000)
        result = await analyze_fft(ctx=mock_ctx, signal_id=store("noisy_line", samples))

        freqs = [p.frequency_hz for p in result.top_peaks]
        assert len(freqs) == 20
        assert freqs == sorted(freqs)
        assert all(
            b - a > 1.5 * result.frequency_resolution for a, b in zip(freqs, freqs[1:])
        )

    @pytest.mark.asyncio
    async def test_the_largest_bin_is_among_the_peaks(self, tools, repo, mock_ctx):
        result = await tools["analyze_fft"](ctx=mock_ctx, signal_id="multi")
        dominant = [
            p for p in result.top_peaks if p.frequency_hz == result.peak_frequency
        ]
        assert len(dominant) == 1
        assert dominant[0].magnitude == pytest.approx(result.peak_magnitude, abs=1e-6)
        assert dominant[0].magnitude_db == 0.0

    @pytest.mark.asyncio
    async def test_noise_free_sines_list_one_peak_each(self, tools, repo, mock_ctx):
        """``sine50`` is one sine on a bin and ``multi`` two: the lists hold
        exactly those lines, not the skirt of the window around them."""
        one = await tools["analyze_fft"](ctx=mock_ctx, signal_id="sine50")
        two = await tools["analyze_fft"](ctx=mock_ctx, signal_id="multi")
        assert [p.frequency_hz for p in one.top_peaks] == [50.0]
        assert [p.frequency_hz for p in two.top_peaks] == [50.0, 150.0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("frequency_hz", [1000.1, 1000.3, 1000.45, 3210.2])
    async def test_one_line_between_bins_without_noise_is_one_listed_line(
        self, store, mock_ctx, frequency_hz
    ):
        """The whole list, not a window around the line: no sidelobe of the
        window is listed beside it."""
        t = np.arange(10000) / 10000.0
        samples = 1.5 * np.sin(2 * np.pi * frequency_hz * t)
        result = await analyze_fft(ctx=mock_ctx, signal_id=store("one_line", samples))

        assert len(result.top_peaks) == 1
        amplitude, frequency = _stated_line(result.top_peaks[0])
        assert amplitude == pytest.approx(1.5, rel=0.005)
        assert frequency == pytest.approx(frequency_hz, abs=0.02)
        assert result.top_peaks[0].magnitude_db == 0.0

    @pytest.mark.asyncio
    async def test_magnitudes_keep_the_uncorrected_scale(self, tools, repo, mock_ctx):
        """A unit sine on a bin: ``peak_magnitude`` and the peak's
        ``magnitude`` read the Hamming coherent gain, as before."""
        result = await tools["analyze_fft"](ctx=mock_ctx, signal_id="sine50")
        coherent_gain = float(np.mean(np.hamming(10000)))
        assert result.peak_frequency == 50.0
        assert result.peak_magnitude == pytest.approx(coherent_gain, rel=1e-6)
        peak = next(p for p in result.top_peaks if p.frequency_hz == 50.0)
        assert peak.magnitude == pytest.approx(coherent_gain, abs=1e-6)

    @pytest.mark.asyncio
    async def test_note_states_the_amplitude_and_frequency_of_the_line(
        self, tools, repo, mock_ctx
    ):
        """``multi`` is a sine of amplitude 1.0 at 50 Hz plus one of 0.5 at
        150 Hz, both on a bin, declared in g."""
        result = await tools["analyze_fft"](ctx=mock_ctx, signal_id="multi")
        assert [p.note for p in result.top_peaks] == [
            "line amplitude 1 g at 50 Hz, interpolated between bins",
            "line amplitude 0.5 g at 150 Hz, interpolated between bins",
        ]

    @pytest.mark.asyncio
    async def test_the_same_process_reads_the_same_at_three_record_lengths(
        self, store, mock_ctx
    ):
        """A 120.47 Hz sine of amplitude 2.5 in noise, 10 s long, analyzed
        over its first 0.5 s, its first 2 s and whole: off a bin every time
        (by 0.235, 0.06 and 0.3 of a bin). The three amplitude statements
        agree within 1 %, where the three ``magnitude`` values, which keep
        the largest bin, differ by more than 5 %."""
        rng = np.random.default_rng(1204)
        t = np.arange(100000) / 10000.0
        samples = 2.5 * np.sin(2 * np.pi * 120.47 * t) + 0.05 * rng.standard_normal(
            t.size
        )
        signal_id = store("sine_10s", samples)

        stated, magnitudes = [], []
        for duration in (0.5, 2.0, None):
            result = await analyze_fft(
                ctx=mock_ctx, signal_id=signal_id, segment_duration=duration
            )
            peak = _strongest(result)
            amplitude, frequency = _stated_line(peak)
            assert frequency == pytest.approx(120.47, abs=0.05), duration
            stated.append(amplitude)
            magnitudes.append(peak.magnitude)
        assert stated == pytest.approx([2.5, 2.5, 2.5], rel=0.01)
        assert max(stated) / min(stated) < 1.01
        assert max(magnitudes) / min(magnitudes) > 1.05

    @pytest.mark.asyncio
    async def test_a_constant_offset_is_not_a_peak_nor_the_reference(
        self, store, mock_ctx
    ):
        """An offset of 2.5 g under a sine of amplitude 1.0 at 120.3 Hz. The
        first bin, on the skirt of the offset, is the largest bin of the
        spectrum (2 x 2.5 x 0.23 = 1.15 on the FFT scale) and stays in
        ``peak_frequency``; it is not listed, and 0 dB is the sine."""
        t = np.arange(10000) / 10000.0
        samples = 2.5 + np.sin(2 * np.pi * 120.3 * t)
        result = await analyze_fft(ctx=mock_ctx, signal_id=store("offset", samples))

        assert result.peak_frequency == 1.0
        assert result.peak_magnitude == pytest.approx(1.15, rel=0.01)
        assert len(result.top_peaks) == 1
        (peak,) = result.top_peaks
        assert peak.frequency_hz == 120.0
        assert peak.magnitude_db == 0.0
        assert _stated_line(peak) == (
            pytest.approx(1.0, rel=0.005),
            pytest.approx(120.3, abs=0.02),
        )
        assert peak.note.endswith(
            "; 0 dB reference of this list: the largest bin of the spectrum, at "
            "1 Hz, is the skirt of the constant offset of the record (2.5 g), not "
            "a line"
        )

    @pytest.mark.asyncio
    async def test_without_an_offset_the_note_does_not_mention_one(
        self, tools, repo, mock_ctx
    ):
        result = await tools["analyze_fft"](ctx=mock_ctx, signal_id="multi")
        assert all("offset" not in p.note for p in result.top_peaks)

    @pytest.mark.asyncio
    async def test_a_large_first_bin_that_is_not_an_offset_is_not_called_one(
        self, store, mock_ctx
    ):
        """A component of amplitude 3 at 1.2 Hz, antisymmetric about the
        middle of a 1 s record, under a sine of amplitude 1 at 100.3 Hz. The
        slow component fills the first bin, the largest of the spectrum, and
        its mean under the window is zero: the record has no constant
        offset. The first bin stays in ``peak_frequency``, the sine is
        listed, and no note speaks of an offset."""
        fs = 10000
        t = np.arange(10000) / fs
        slow = 3 * np.sin(2 * np.pi * 1.2 * (t - t.mean()))
        samples = slow + np.sin(2 * np.pi * 100.3 * t)
        assert abs(np.dot(slow, np.hamming(10000))) < 1e-9
        result = await analyze_fft(ctx=mock_ctx, signal_id=store("slow", samples))

        assert result.peak_frequency == 1.0
        assert result.peak_magnitude > 1.0
        assert result.top_peaks
        assert all("offset" not in p.note for p in result.top_peaks)
        sine = min(result.top_peaks, key=lambda p: abs(p.frequency_hz - 100.0))
        assert sine.frequency_hz == 100.0
        assert _stated_line(sine) == (
            pytest.approx(1.0, rel=0.02),
            pytest.approx(100.3, abs=0.05),
        )

    @pytest.mark.asyncio
    async def test_a_line_above_max_frequency_is_not_a_peak(self, store, mock_ctx):
        """A sine at 1000.4 Hz and a range cut at 990 Hz: the last bin, on
        the skirt of the line, is the largest and stays in
        ``peak_frequency``; neither it nor a sidelobe of the line is
        listed."""
        t = np.arange(10000) / 10000.0
        samples = np.sin(2 * np.pi * 1000.4 * t)
        result = await analyze_fft(
            ctx=mock_ctx, signal_id=store("above", samples), max_frequency=990.0
        )
        assert result.peak_frequency == 990.0
        assert result.top_peaks == []

    @pytest.mark.asyncio
    async def test_the_largest_bin_can_be_a_sidelobe_maximum_and_not_the_reference(
        self, store, mock_ctx
    ):
        """A sine of amplitude 1 at 1000.6 Hz, a range cut at 998 Hz, and a
        sine of 0.002 at 500.3 Hz inside it. Below their main lobe the
        Hamming sidelobes dip, 2.6 bins from the line, and rise again: the
        bin at 996 Hz is a local maximum of them, inside the range and its
        largest bin (0.7 % of the line, 0.0038 on the FFT scale). It is
        attributed to the line above the range and not listed. The list
        holds the small sine, which is the 0 dB reference and reads below
        the largest bin."""
        t = np.arange(10000) / 10000.0
        samples = np.sin(2 * np.pi * 1000.6 * t) + 0.002 * np.sin(2 * np.pi * 500.3 * t)
        result = await analyze_fft(
            ctx=mock_ctx, signal_id=store("lobe", samples), max_frequency=998.0
        )
        assert result.freq_range_hz == [1.0, 998.0]
        assert result.peak_frequency == 996.0
        assert result.peak_magnitude == pytest.approx(0.0038, rel=0.02)
        (peak,) = result.top_peaks
        assert peak.frequency_hz == 500.0
        assert peak.magnitude_db == 0.0
        assert peak.magnitude == pytest.approx(0.00105, rel=0.02)
        assert peak.magnitude < 0.3 * result.peak_magnitude
        # The sidelobes of the line above the range reach 5 % of the small
        # sine in its bins, and its reading is off by as much.
        assert _stated_line(peak) == (
            pytest.approx(0.002, rel=0.05),
            pytest.approx(500.3, abs=0.1),
        )

    @pytest.mark.asyncio
    async def test_a_peak_two_bins_from_0_hz_is_given_as_a_lower_bound(
        self, store, mock_ctx
    ):
        """A sine at 2.3 Hz in a 1 s record: its peak has one analyzed bin
        below it, so the note keeps the largest bin and says why."""
        t = np.arange(10000) / 10000.0
        result = await analyze_fft(
            ctx=mock_ctx, signal_id=store("low", np.sin(2 * np.pi * 2.3 * t))
        )
        peak = result.top_peaks[0]
        assert peak.frequency_hz == 2.0
        match = re.fullmatch(
            r"largest bin (\S+) g at 2 Hz, not interpolated \(peak within two bins "
            r"of the end of the analyzed range\): for a single line a lower bound "
            r"that can be up to 18 % low",
            peak.note,
        )
        assert match, peak.note
        assert 0.82 <= float(match.group(1)) <= 1.0

    @pytest.mark.asyncio
    async def test_note_says_when_the_unit_is_not_declared(self, store, mock_ctx):
        t = np.arange(10000) / 10000.0
        signal_id = store("no_unit_fft", np.sin(2 * np.pi * 50.0 * t), unit=None)
        result = await analyze_fft(ctx=mock_ctx, signal_id=signal_id)
        assert [p.note for p in result.top_peaks] == [
            "line amplitude 1 (unit not declared) at 50 Hz, interpolated between bins"
        ]

    @pytest.mark.asyncio
    async def test_a_signal_of_zeros_lists_no_peak(self, store, mock_ctx):
        result = await analyze_fft(
            ctx=mock_ctx, signal_id=store("zeros", np.zeros(10000))
        )
        assert result.top_peaks == []
        assert result.peak_magnitude == 0.0

    @pytest.mark.asyncio
    async def test_a_constant_signal_lists_no_peak(self, store, mock_ctx):
        result = await analyze_fft(
            ctx=mock_ctx, signal_id=store("constant", np.full(10000, 2.5))
        )
        assert result.top_peaks == []
        assert result.peak_frequency == 1.0
        assert result.peak_magnitude == pytest.approx(1.15, rel=0.01)

    def test_description_states_what_holds(self):
        text = " ".join(analyze_fft.__doc__.split())
        assert "The list can hold fewer than 20 peaks, or none." in text
        assert (
            "For a stationary line the amplitude is the same for any record length; "
            "a line whose frequency wanders over the record (speed drift) is spread "
            "over several bins and reads lower as the record grows."
        ) in text
        assert "listed once" not in text
        assert (
            "A listed peak can be a maximum of broadband noise: it is read like a "
            "line, and only its low level relative to the others tells it apart."
        ) in text
        assert (
            "peak_frequency and peak_magnitude describe the largest bin. The two "
            "differ when the largest bin is not a listed peak: a bin at an end of "
            "the range, or a local maximum attributed to the sidelobes of a "
            "stronger line."
        ) in text
        assert "only when the largest bin" not in text
        assert len(analyze_fft.__doc__) < 4000


class TestAnalyzeEnvelopeLines:
    """Each envelope peak keeps its ``magnitude``; its note states the
    amplitude of the line in the signal's unit, its frequency and its ratio
    to the envelope mean."""

    FS = 12000.0
    #: Off a bin at 0.5 s, 2 s and 10 s: by 0.235, 0.06 and 0.3 of a bin.
    RATE_HZ = 100.47

    def _modulated(self, seconds: float, depth: float, carrier_amplitude: float):
        """A 3 kHz carrier of the stated amplitude, modulated at RATE_HZ."""
        t = np.arange(int(round(self.FS * seconds))) / self.FS
        envelope = carrier_amplitude * (
            1.0 + depth * np.cos(2 * np.pi * self.RATE_HZ * t)
        )
        return envelope * np.sin(2 * np.pi * 3000.0 * t)

    @pytest.mark.asyncio
    async def test_the_fixture_line_reads_its_amplitude(
        self, tools, golden_repo, mock_ctx
    ):
        """``golden_bearing``: a carrier of amplitude 1 whose envelope has a
        line of amplitude 0.8 at 107.54 Hz and one of 0.3 at 215.08 Hz, 1 s
        at 10 kHz. ``magnitude`` keeps the value of the spectrum bin
        (1734.21 at 108 Hz, no unit); the note states 0.8 g at 107.54 Hz.
        The largest bin alone, corrected for the window gain, reads 0.694."""
        result = await tools["analyze_envelope"](
            ctx=mock_ctx, signal_id="golden_bearing", segment_duration=None
        )
        first, second = sorted(result.top_peaks, key=lambda p: -p.magnitude)[:2]
        assert (first.frequency_hz, first.magnitude) == (108.0, 1734.210812)
        assert first.magnitude * 4.0 / 9999.0 == pytest.approx(0.694, abs=0.001)
        assert _stated_line(first) == (
            pytest.approx(0.8, rel=0.02),
            pytest.approx(107.54, abs=0.02),
        )
        assert _stated_line(second) == (
            pytest.approx(0.3, rel=0.02),
            pytest.approx(215.08, abs=0.02),
        )
        assert _stated_ratio(first) == pytest.approx(0.8, rel=0.03)

    @pytest.mark.asyncio
    async def test_the_same_process_reads_the_same_at_three_record_lengths(
        self, tools, store, mock_ctx
    ):
        """Depth 0.5 on a carrier of amplitude 2.0 in noise, 10 s long,
        analyzed over its first 0.5 s, its first 2 s and whole: the line
        reads 1.0 g and its ratio to the envelope mean 0.5 every time, within
        1 %, where ``magnitude`` grows twenty times with the record."""
        rng = np.random.default_rng(1004)
        samples = self._modulated(10.0, 0.5, 2.0)
        samples = samples + 0.05 * rng.standard_normal(samples.size)
        signal_id = store("modulated_10s", samples, self.FS)

        stated, ratios, magnitudes = [], [], []
        for duration in (0.5, 2.0, None):
            result = await tools["analyze_envelope"](
                ctx=mock_ctx, signal_id=signal_id, segment_duration=duration
            )
            peak = _strongest(result)
            amplitude, frequency = _stated_line(peak)
            assert frequency == pytest.approx(self.RATE_HZ, abs=0.05), duration
            stated.append(amplitude)
            ratios.append(_stated_ratio(peak))
            magnitudes.append(peak.magnitude)
        assert stated == pytest.approx([1.0, 1.0, 1.0], rel=0.01)
        assert max(stated) / min(stated) < 1.01
        assert ratios == pytest.approx([0.5, 0.5, 0.5], rel=0.01)
        assert magnitudes[2] / magnitudes[0] == pytest.approx(20.0, rel=0.1)

    @pytest.mark.asyncio
    async def test_peaks_are_those_of_the_engine(self, tools, store, mock_ctx):
        """The tool passes the engine's peaks through: frequency,
        ``magnitude``, level and note. Beside them, each peak carries the
        reading of the engine's line for the same peak, as typed fields."""
        from predictive_maintenance_mcp.signal_processing.spectral import (
            compute_envelope_spectrum,
        )

        rng = np.random.default_rng(7)
        samples = self._modulated(1.0, 0.25, 2.0) + 0.1 * rng.standard_normal(12000)
        signal_id = store("pass_through", samples, self.FS)
        result = await tools["analyze_envelope"](
            ctx=mock_ctx, signal_id=signal_id, num_peaks=8
        )
        engine = compute_envelope_spectrum(
            samples, self.FS, (500.0, 5000.0), num_peaks=8, signal_unit="g"
        )
        passed_through = ("frequency_hz", "magnitude", "magnitude_db", "note")
        assert [
            {key: getattr(p, key) for key in passed_through} for p in result.top_peaks
        ] == engine["top_peaks"]
        assert len(result.top_peaks) == 8
        # The stored samples went through a text file: the last digits of an
        # unrounded number can differ from the engine's on the array itself.
        for peak, line in zip(result.top_peaks, engine["lines"]):
            assert line.status in ("interpolated", "lower_bound")
            assert peak.amplitude_reading == line.status
            assert peak.amplitude == pytest.approx(line.amplitude, rel=1e-9)
            if line.status == "interpolated":
                assert peak.interpolated_frequency_hz == pytest.approx(
                    line.frequency_hz, rel=1e-9
                )
            else:
                assert peak.interpolated_frequency_hz is None

    @pytest.mark.asyncio
    async def test_ratio_of_a_sinusoidal_modulation_is_its_depth(
        self, tools, store, mock_ctx
    ):
        """Depth 0.5, both sidebands (2899.53 Hz and 3100.47 Hz) inside the
        500 to 5000 Hz band."""
        signal_id = store("depth_half", self._modulated(2.0, 0.5, 2.0), self.FS)
        result = await tools["analyze_envelope"](
            ctx=mock_ctx, signal_id=signal_id, segment_duration=None
        )
        peak = _strongest(result)
        assert _stated_ratio(peak) == pytest.approx(0.5, rel=0.01)
        assert "impulsive" not in peak.note

    @pytest.mark.asyncio
    async def test_ratio_with_one_sideband_cut_is_about_half_the_depth(
        self, tools, store, mock_ctx
    ):
        """The carrier and the upper sideband of a depth 0.5 modulation. The
        envelope is ``sqrt(1 + m^2/4 + m cos(theta))``, whose first harmonic
        over its mean is 0.244."""
        m = 0.5
        t = np.arange(int(self.FS * 2)) / self.FS
        samples = np.sin(2 * np.pi * 2000.0 * t) + (m / 2.0) * np.sin(
            2 * np.pi * (2000.0 + self.RATE_HZ) * t
        )
        theta = np.linspace(0.0, 2 * np.pi, 4096, endpoint=False)
        envelope = np.sqrt(1.0 + m * m / 4.0 + m * np.cos(theta))
        expected = (
            2.0 * abs(np.mean(envelope * np.exp(-1j * theta))) / np.mean(envelope)
        )

        result = await tools["analyze_envelope"](
            ctx=mock_ctx,
            signal_id=store("one_sideband", samples, self.FS),
            segment_duration=None,
        )
        assert _stated_ratio(_strongest(result)) == pytest.approx(expected, rel=0.01)
        assert expected == pytest.approx(m / 2.0, rel=0.05)

    @pytest.mark.asyncio
    async def test_ratio_of_an_impulse_train_is_above_one_and_called_impulsive(
        self, tools, store, mock_ctx
    ):
        """Bursts of a 3 kHz resonance decaying in 1 ms, every 10.03 ms: a
        train of pulses ``exp(-t / tau)`` of period ``T`` has a first
        harmonic of ``2 / sqrt(1 + (2 pi tau / T)^2)`` = 1.69 times its
        mean."""
        tau, period = 0.001, 0.01003
        t = np.arange(int(self.FS * 2)) / self.FS
        samples = np.zeros_like(t)
        for k in range(int(t[-1] / period) + 1):
            since = t - k * period
            on = since >= 0
            samples[on] += np.exp(-since[on] / tau) * np.sin(
                2 * np.pi * 3000.0 * since[on]
            )
        expected = 2.0 / np.sqrt(1.0 + (2 * np.pi * tau / period) ** 2)

        result = await tools["analyze_envelope"](
            ctx=mock_ctx,
            signal_id=store("impacts", samples, self.FS),
            segment_duration=None,
        )
        peak = _strongest(result)
        assert _stated_ratio(peak) == pytest.approx(expected, rel=0.05)
        assert _stated_ratio(peak) > 1.0
        assert peak.note.endswith(
            "(above 1: impulsive envelope, not a modulation depth)"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("level", [0.0, 2.5])
    async def test_a_record_of_zeros_or_a_constant_has_no_peak(
        self, tools, store, mock_ctx, level
    ):
        """No exception, no peak, and a text that says the band is empty."""
        signal_id = store("flat", np.full(10000, level))
        result = await tools["analyze_envelope"](ctx=mock_ctx, signal_id=signal_id)
        assert result.top_peaks == []
        assert result.num_samples == 10000
        assert tuple(result.filter_band) == (500.0, 5000.0)
        assert "The filter band holds no signal" in result.diagnosis
        assert "No envelope peak is listed." in result.diagnosis
        assert f"of the whole record {level:.3g} g" in result.diagnosis

    @pytest.mark.asyncio
    async def test_text_states_the_mean_the_share_and_what_holds(
        self, tools, store, mock_ctx
    ):
        signal_id = store("modulated", self._modulated(1.0, 0.25, 2.0), self.FS)
        result = await tools["analyze_envelope"](ctx=mock_ctx, signal_id=signal_id)
        text = result.diagnosis
        assert "Signal unit: g" in text
        assert "Envelope mean: 2 g" in text
        assert "Share of the signal's r.m.s. in the filter band: 100 %" in text
        for peak in result.top_peaks:
            assert peak.note in text
        flat = " ".join(text.split())
        assert (
            "For a stationary line it is the same for any record length. A line "
            "whose frequency wanders over the record (bearing slip, speed drift) "
            "is spread over several bins and reads lower as the record grows."
        ) in flat
        assert (
            "The ratio of a line to the envelope mean equals the modulation depth "
            "only for a sinusoidal modulation of depth up to 1 with both sidebands "
            "inside the filter band. With one sideband cut it is about half the "
            "depth. Above 1 the envelope is impulsive and the ratio is not a depth."
        ) in flat
        assert "does not depend on the record length" not in flat
        assert "not a finding about the machine" in flat
        assert "check_bearing_faults" in flat
        assert text.isascii()

    @pytest.mark.asyncio
    async def test_share_of_the_rms_shows_a_nearly_empty_band(
        self, tools, store, mock_ctx
    ):
        """A 50 Hz sine of amplitude 3 below the band and a 3 kHz sine of
        amplitude 0.003 inside it: the band holds a thousandth of the r.m.s.
        of the record, and the text says so."""
        t = np.arange(int(self.FS)) / self.FS
        samples = 3.0 * np.sin(2 * np.pi * 50.0 * t) + 0.003 * np.sin(
            2 * np.pi * 3000.0 * t
        )
        result = await tools["analyze_envelope"](
            ctx=mock_ctx, signal_id=store("empty_band", samples, self.FS)
        )
        match = re.search(
            r"Share of the signal's r\.m\.s\. in the filter band: (\S+) %",
            result.diagnosis,
        )
        assert match and float(match.group(1)) == pytest.approx(0.1, rel=0.05)

    @pytest.mark.asyncio
    async def test_text_says_when_the_unit_is_not_declared(
        self, tools, store, mock_ctx
    ):
        signal_id = store("no_unit", self._modulated(1.0, 0.5, 1.0), self.FS, unit=None)
        result = await tools["analyze_envelope"](ctx=mock_ctx, signal_id=signal_id)
        assert "Signal unit: not declared" in result.diagnosis
        assert "line amplitude 0.5 (unit not declared) at 100.47 Hz" in (
            _strongest(result).note
        )

    def test_description_states_what_holds(self, tools):
        text = " ".join(tools["analyze_envelope"].__doc__.split())
        assert (
            "For a stationary line the amplitude is the same for any record length; "
            "a line whose frequency wanders over the record (bearing slip, speed "
            "drift) is spread over several bins and reads lower as the record grows."
        ) in text
        assert "whatever the record length" not in text
        assert "ratio of the line to the envelope mean" in text
        assert "modulation depth only for a sinusoidal modulation" in text
        assert (
            "A listed peak can be a maximum of broadband noise: it is read like a "
            "line, and only its low level relative to the others tells it apart."
        ) in text
        assert len(tools["analyze_envelope"].__doc__) < 4000


# ---------------------------------------------------------------------------
# extract_features_from_signal
# ---------------------------------------------------------------------------


class TestExtractFeatures:
    """Tests for extract_features_from_signal tool (signal_id handle)."""

    @pytest.mark.asyncio
    async def test_extracts_features(self, tools, repo, mock_ctx):
        result = await tools["extract_features_from_signal"](
            signal_id="sine50",
            segment_duration=0.5,
            ctx=mock_ctx,
        )
        assert result.num_segments > 0
        assert len(result.feature_names) == 17

    @pytest.mark.asyncio
    async def test_segment_count(self, tools, repo, mock_ctx):
        # 1s signal, 0.5s segments, 0 overlap → 2 segments
        result = await tools["extract_features_from_signal"](
            signal_id="sine50",
            segment_duration=0.5,
            overlap_ratio=0.0,
            ctx=mock_ctx,
        )
        assert result.num_segments == 2

    @pytest.mark.asyncio
    async def test_overlap_just_below_one_advances_one_sample(
        self, tools, repo, mock_ctx
    ):
        """A ratio below 1 that leaves less than one sample between segment
        starts advances one sample at a time: 10000 samples and 9000-sample
        segments give 1001 segments."""
        result = await tools["extract_features_from_signal"](
            signal_id="sine50",
            segment_duration=0.9,
            overlap_ratio=0.9999,
            ctx=mock_ctx,
        )
        assert result.segment_length_samples == 9000
        assert result.num_segments == 10000 - 9000 + 1

    @pytest.mark.asyncio
    async def test_negative_segment_duration_keeps_its_empty_outcome(
        self, tools, repo, mock_ctx
    ):
        """The one-sample hop applies only to a segment of at least one
        sample; a negative duration still yields no segment at once."""
        result = await tools["extract_features_from_signal"](
            signal_id="sine50",
            segment_duration=-0.1,
            overlap_ratio=0.5,
            ctx=mock_ctx,
        )
        assert result.num_segments == 0

    @pytest.mark.asyncio
    async def test_unknown_signal_id_raises(self, tools, repo, mock_ctx):
        with pytest.raises(ValueError, match="load_signal"):
            await tools["extract_features_from_signal"](
                signal_id="__ghost__", ctx=mock_ctx
            )


# ---------------------------------------------------------------------------
# PSD, STFT, Envelope Spectrum (delegation tools)
# ---------------------------------------------------------------------------


class TestSpectralDelegation:
    """Tests for PSD/STFT/envelope tools that delegate to spectral.py."""

    @pytest.mark.asyncio
    async def test_compute_psd(self, tools, repo, mock_ctx):
        result = await tools["compute_power_spectral_density"](
            ctx=mock_ctx, signal_id="sine50"
        )
        assert result is not None

    @pytest.mark.asyncio
    async def test_compute_stft(self, tools, repo, mock_ctx):
        result = await tools["compute_spectrogram_stft"](
            ctx=mock_ctx, signal_id="sine50"
        )
        assert result is not None


# ---------------------------------------------------------------------------
# analyze_statistics
# ---------------------------------------------------------------------------


class TestAnalyzeStatistics:
    """Tests for analyze_statistics tool (signal_id handle)."""

    def test_returns_stats(self, tools, repo):
        result = tools["analyze_statistics"](signal_id="sine50")
        assert result is not None
        assert hasattr(result, "rms")

    def test_unit_reported_only_when_declared(self, tools, repo):
        """Declared metadata unit is reported as-is (no amplitude heuristic)."""
        result = tools["analyze_statistics"](signal_id="sine50")
        assert result.signal_unit == "g"  # from sine50_metadata.json at load
        assert "declared" in result.unit_note

    def test_undeclared_unit_not_guessed(self, tools, data_dir, repo):
        """High-RMS signal without declaration: the old heuristic guessed
        'g'; now the unit stays None and the note names the declaration
        path."""
        fs = 10000
        t = np.linspace(0, 0.5, fs // 2, endpoint=False)
        sig = 4.0 * np.sqrt(2) * np.sin(2 * np.pi * 50 * t)  # RMS ~4 > 0.5
        pd.DataFrame(sig).to_csv(
            data_dir / "loud_no_meta.csv", index=False, header=False
        )
        repo.load_signal("loud_no_meta.csv", sampling_rate=fs)

        result = tools["analyze_statistics"](signal_id="loud_no_meta")
        assert result.signal_unit is None
        assert "load_signal" in result.unit_note
        assert "signal_unit=" in result.unit_note

    def test_unknown_signal_id_raises(self, tools, repo):
        with pytest.raises(ValueError, match="load_signal"):
            tools["analyze_statistics"](signal_id="__ghost__")
