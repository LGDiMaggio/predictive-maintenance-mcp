"""The ``baseline_comparison`` block of the bearing check.

With ``baseline_signal_id``, ``check_bearing_faults`` reads the envelope line
of each tested frequency in the checked record and in one baseline record,
and reports the two amplitudes and their ratio
(``diagnostics.baseline_lines.compare_with_baseline``). These tests pin:

- an unchanged machine recorded for another length compares to 0 dB, and the
  raw envelope magnitude in place of the amplitude would show the length;
- two records of different length are read over the duration of the shorter
  one, so a line that is not coherent over the record (the slip model of the
  bearing scenarios) compares to 0 dB too, and a duration too short for the
  check stops the comparison;
- an unchanged machine recorded at another speed is not compared at all;
- the four statuses of a row, and a ratio of 6.0 dB for a line twice as large;
- each comparability rule of the asset history stops the comparison with its
  own reason, and so does a declaration that is missing;
- two records that state different machines or measurement points are not
  compared, and an identifier one record or both do not state is listed as
  not compared;
- nothing else in a bearing summary depends on the block, on seeded signals
  that cover every outcome of the bearing check, through the three routes;
- the refusals of the tool, and the speed a baseline states for itself;
- the wording: numbers and where a line was read, nothing about a machine.

What a test expects from a record follows from how the record was built,
never from what the comparison returns. Seeds 79_000 to 79_999 are used by no
other test.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Optional
from unittest.mock import AsyncMock

import numpy as np
import pytest

from _bearing_scenarios import FREQUENCIES_6205, RPM_6205, defect
from test_bearing_check_speed_block import (
    BEARING_FS,
    BEARING_OUTCOMES,
    GEOMETRY_6205,
    NO_CHANGE_CASES,
    _canonical,
    _defect,
)
from predictive_maintenance_mcp.asset_ledger import comparability
from predictive_maintenance_mcp.diagnostics import baseline_lines
from predictive_maintenance_mcp.diagnostics.baseline_lines import (
    BLOCK_STATUSES,
    CODE_ASSET_DIFFERS,
    CODE_POINT_DIFFERS,
    CODE_TOO_SHORT,
    FIELD_DESCRIPTIONS,
    LIMITATION,
    LINE_FIELD_DESCRIPTIONS,
    LINE_STATE,
    LINE_STATUSES,
    REASON_FIELD_DESCRIPTIONS,
    BaselineComparison,
    BaselineLine,
    ComparabilityReason,
    Recording,
    compare_with_baseline,
)
from predictive_maintenance_mcp.diagnostics.bearing_analyzer import (
    check_all_bearing_faults,
    check_frequency_set,
)
from predictive_maintenance_mcp.mcp_tools import diagnostics_tools
from predictive_maintenance_mcp.mcp_tools.diagnostics_tools import stored_rpm
from predictive_maintenance_mcp.models import (
    BearingBaselineComparison,
    BearingBaselineLine,
    BearingBaselineReason,
    BearingFaultsSummary,
    StoredSignalInfo,
)
from predictive_maintenance_mcp.signal_acquisition.repository import (
    DecodedChannel,
    get_repository,
)
from predictive_maintenance_mcp.signal_processing.spectral import (
    LINE_INTERPOLATED,
    LINE_LOWER_BOUND,
    estimate_lines,
)

SEED = 79_000

# --- The synthetic machine ----------------------------------------------------

#: Sampling rate of the synthetic machine (Hz) and the speed it is built for.
FS = 25_600.0
RPM = 1500.0

#: Its resonance: a carrier inside the default envelope band (500 to 5000 Hz),
#: of amplitude 1 in the unit of the signal.
CARRIER_HZ = 3000.0

#: Envelope lines it can carry, in Hz at ``RPM``; each follows the speed. No
#: multiple of one falls within 1 % of a multiple of another, none lies at a
#: multiple of the 25 Hz shaft frequency, and 107.73 Hz lies between two
#: frequency bins of a 2 s record and of a 10 s record.
LINE_HZ = {"BPFO": 107.73, "BPFI": 141.3, "X": 181.9, "Y": 233.3}

#: A frequency that lies on a bin of a 2 s record and of a 10 s record.
ON_BIN_HZ = 107.5
OFF_BIN_HZ = LINE_HZ["BPFO"]

#: Standard deviation of the white noise of a quiet record.
QUIET = 0.05


def machine(
    seconds: float,
    seed: int,
    lines: dict[str, tuple[float, float]],
    *,
    rpm: float = RPM,
    sigma: float = QUIET,
    hz: Optional[dict[str, float]] = None,
    extra: tuple[tuple[float, float, float], ...] = (),
) -> np.ndarray:
    """A record of the synthetic machine.

    The carrier is amplitude-modulated at each line of *lines*, ``label:
    (depth, depth of its second harmonic)``, and white noise of standard
    deviation *sigma* is added. The modulation stays positive, so the envelope
    is ``1 + sum(depth cos(2 pi f t) + second cos(2 pi 2 f t))``: its line at
    ``f`` has amplitude ``depth`` in the unit of the signal, whatever the
    length of the record. ``extra`` adds ``(frequency, depth, phase)`` terms.
    """
    frequencies = LINE_HZ if hz is None else hz
    n = int(round(FS * seconds))
    t = np.arange(n) / FS
    modulation = np.ones(n)
    for label, (depth, second) in lines.items():
        f = frequencies[label] * rpm / RPM
        modulation += depth * np.cos(2 * np.pi * f * t)
        modulation += second * np.cos(2 * np.pi * 2 * f * t)
    for f, depth, phase in extra:
        modulation += depth * np.cos(2 * np.pi * f * t + phase)
    assert modulation.min() > 0
    noise = sigma * np.random.default_rng(SEED + seed).standard_normal(n)
    return modulation * np.cos(2 * np.pi * CARRIER_HZ * t) + noise


def record(samples: np.ndarray, **declared: Any) -> Recording:
    """A record that declares what the comparability rules need."""
    fields: dict[str, Any] = {
        "sampling_rate": FS,
        "rpm": RPM,
        "signal_unit": "g",
        "direction": "horizontal",
    }
    return Recording(samples=samples, **{**fields, **declared})


def frequencies_at(rpm: float, *labels: str) -> dict[str, float]:
    return {label: LINE_HZ[label] * rpm / RPM for label in labels or LINE_HZ}


def amplitude_std(sigma: float, samples: int) -> float:
    """Standard deviation of one amplitude read in white noise.

    White noise of standard deviation ``sigma`` at ``FS`` has the one-sided
    density ``sigma^2 / (FS / 2)``. Around the carrier, the part in phase with
    it is what adds to the envelope, with the one-sided density
    ``4 sigma^2 / FS`` at envelope frequencies well inside the band. The
    Hann-windowed estimate of a line over ``T`` seconds has the equivalent
    noise bandwidth ``1.5 / T``, and the noise in phase with the line is what
    moves its amplitude: variance ``(4 sigma^2 / FS) (1.5 / T) = 6 sigma^2 / N``.
    """
    return sigma * math.sqrt(6.0 / samples)


def ratio_std_db(
    sigma: float, depth_now: float, n_now: int, depth_then: float, n_then: int
) -> float:
    """Standard deviation of the ratio of two such amplitudes, in dB."""
    relative = math.hypot(
        amplitude_std(sigma, n_now) / depth_now,
        amplitude_std(sigma, n_then) / depth_then,
    )
    return 20.0 / math.log(10.0) * relative


def serialized(result: Any) -> str:
    plain = result.to_dict() if isinstance(result, BaselineComparison) else result
    return json.dumps(plain, sort_keys=True)


def only_row(result: BaselineComparison) -> BaselineLine:
    (row,) = result.lines
    return row


def printed_ratio(row: BaselineLine) -> str:
    """The ratio of a row as its sentence prints it: one decimal, signed."""
    ratio = 20.0 * math.log10(row.amplitude_now / row.amplitude_in_baseline)
    return f"{round(ratio, 1) + 0.0:+.1f} dB"


#: A line and its second harmonic: the bearing check supports it.
SUPPORTED = (0.3, 0.15)

#: One machine and one measurement point on it, as a record states them. The
#: stored signals of ``_info`` state the same two values.
ONE_POINT = {"asset_id": "P-101", "measurement_point_id": "motor_de_h"}


# --- T1: an unchanged machine, another record length --------------------------


#: Noise of the records of this section: ten times the line's standard error
#: of a quiet record, so the bound below is about noise and not about nothing.
T1_SIGMA = 0.2
T1_LENGTHS = [(10.0, 2.0), (2.0, 10.0)]


def _unchanged(seconds_now: float, seconds_then: float) -> BaselineComparison:
    """One process, the same line of amplitude 0.3 in noise, recorded twice."""
    lines = {"BPFO": SUPPORTED}
    return compare_with_baseline(
        record(machine(seconds_now, 1, lines, sigma=T1_SIGMA)),
        record(machine(seconds_then, 2, lines, sigma=T1_SIGMA)),
        frequencies=frequencies_at(RPM, "BPFO"),
    )


@pytest.fixture
def whole_records(monkeypatch) -> None:
    """Take out the equal-duration step: every record is read whole."""
    monkeypatch.setattr(baseline_lines, "_leading_part", lambda record, seconds: record)


def raw_magnitude(values, peak_indices, *args, **kwargs):
    """In place of the amplitude estimate: the magnitude of the envelope
    spectrum at the peak, as the comparison that was removed read it. The
    line is the estimator's own, with that magnitude as its amplitude, so
    this depends on no field of a line but the two the comparison reads."""
    (index,) = peak_indices
    (line,) = estimate_lines(values, peak_indices, *args, **kwargs)
    return [
        dataclasses.replace(
            line, amplitude=float(values[index]), status=LINE_INTERPOLATED
        )
    ]


class TestAnotherRecordLength:
    @pytest.mark.parametrize("seconds_now, seconds_then", T1_LENGTHS)
    def test_an_unchanged_machine_compares_to_zero_db(self, seconds_now, seconds_then):
        result = _unchanged(seconds_now, seconds_then)
        row = only_row(result)
        assert result.status == "compared"
        assert result.reasons == ()
        assert (result.length_now_s, result.length_in_baseline_s) == (
            seconds_now,
            seconds_then,
        )
        # Both records are read over the 2 s of the shorter one.
        assert result.compared_duration_s == 2.0
        shortened, whole = (
            ("the current record (10 s)", "the baseline (2 s)")
            if seconds_now > seconds_then
            else ("the baseline (10 s)", "the current record (2 s)")
        )
        assert result.compared_duration_statement == (
            "Both records were read over their first 2 s, the length of the "
            f"shorter one: {shortened} was shortened to it, {whole} was read whole."
        )
        assert row.status == "line_in_both"
        assert (row.reading_now, row.reading_in_baseline) == (
            LINE_INTERPOLATED,
            LINE_INTERPOLATED,
        )
        # The bound. Each amplitude is one line read in white noise over 2 s:
        # its standard deviation is sigma sqrt(6 / N) (see amplitude_std),
        # 0.72 % of the line. The ratio of the two then has a standard
        # deviation of 0.09 dB, so 1 dB is eleven of them, and the result is
        # also held to five.
        std_db = ratio_std_db(T1_SIGMA, 0.3, int(FS * 2), 0.3, int(FS * 2))
        assert std_db == pytest.approx(0.0887, abs=0.0005)
        assert abs(row.ratio_db) <= 1.0
        assert abs(row.ratio_db) <= 5 * std_db
        # Both amplitudes are the line built in, in the unit of the signal.
        # The noise lowers the mean of the envelope line a little (by about
        # 1 % at this level), the same in both records.
        assert row.amplitude_now == pytest.approx(0.3, rel=0.03)
        assert row.amplitude_in_baseline == pytest.approx(0.3, rel=0.03)

    def test_records_of_one_length_are_compared_whole(self):
        result = _unchanged(2.0, 2.0)
        assert result.compared_duration_s == 2.0
        assert result.compared_duration_statement is None
        assert abs(only_row(result).ratio_db) <= 1.0

    def test_the_leading_two_seconds_of_a_record_compare_to_zero_db_with_it(self):
        # The compared part of the 10 s record is the baseline itself.
        whole = machine(10.0, 1, {"BPFO": SUPPORTED}, sigma=T1_SIGMA)
        result = compare_with_baseline(
            record(whole),
            record(whole[: int(FS * 2.0)]),
            frequencies=frequencies_at(RPM, "BPFO"),
        )
        row = only_row(result)
        assert row.status == "line_in_both"
        assert row.amplitude_now == row.amplitude_in_baseline
        assert row.ratio_db == 0.0

    @pytest.mark.parametrize("seconds_now, seconds_then", T1_LENGTHS)
    def test_the_amplitude_of_a_coherent_line_does_not_depend_on_the_length(
        self, whole_records, seconds_now, seconds_then
    ):
        # Without the equal-duration step: the estimate itself. A line that
        # is coherent over the record has the same amplitude over 2 s and
        # over 10 s. Standard deviation sigma sqrt(6 / N) per amplitude,
        # 0.72 % over 2 s and 0.32 % over 10 s: 0.07 dB for the ratio.
        result = _unchanged(seconds_now, seconds_then)
        row = only_row(result)
        assert result.compared_duration_s == 2.0
        std_db = ratio_std_db(
            T1_SIGMA, 0.3, int(FS * seconds_now), 0.3, int(FS * seconds_then)
        )
        assert std_db == pytest.approx(0.0687, abs=0.0005)
        assert abs(row.ratio_db) <= 1.0
        assert abs(row.ratio_db) <= 5 * std_db
        assert row.amplitude_now == pytest.approx(0.3, rel=0.03)
        assert row.amplitude_in_baseline == pytest.approx(0.3, rel=0.03)

    @pytest.mark.parametrize("seconds_now, seconds_then", T1_LENGTHS)
    def test_the_raw_envelope_magnitude_would_show_the_record_length(
        self, monkeypatch, whole_records, seconds_now, seconds_then
    ):
        # The removal check, on whole records. With the magnitude of the
        # envelope spectrum in place of the amplitude, the same two records
        # differ by the ratio of their sample counts, 20 log10(5) = 13.98 dB:
        # a magnitude of that spectrum grows in proportion to the number of
        # samples.
        monkeypatch.setattr(baseline_lines, "estimate_lines", raw_magnitude)
        row = only_row(_unchanged(seconds_now, seconds_then))
        length_db = 20.0 * math.log10(seconds_now / seconds_then)
        assert abs(length_db) == pytest.approx(13.98, abs=0.005)
        # Off by the length, less the 1.2 dB a line between two bins loses in
        # its largest bin on one record and not on the other.
        assert row.ratio_db == pytest.approx(length_db, abs=1.5)
        assert abs(row.ratio_db) > 12.0


# --- T9: a line that is not coherent over the record --------------------------

#: The slip model of tests/_bearing_scenarios.py (``defect``, after McFadden
#: and Smith 1984): impacts at BPFO with 1 % random slip between them, a 3 kHz
#: resonance, white noise at 0 dB and two shaft lines; a 6205 at 1797 rpm,
#: sampled at 12 kHz. The slip makes the line lose its phase within a few
#: seconds, so its peak reads lower the longer the record.
SLIP_SEEDS = 20
SLIP_LENGTHS = [(10.0, 2.0), (60.0, 10.0)]


def _slip_record(seconds: float, seed: int) -> Recording:
    samples = defect(
        "outer",
        np.random.default_rng(SEED + seed),
        BEARING_FS,
        seconds,
        FREQUENCIES_6205,
        RPM_6205 / 60.0,
        0.0,
    )
    return record(samples, sampling_rate=BEARING_FS, rpm=RPM_6205)


@pytest.fixture(scope="module")
def slip_pairs() -> dict[tuple[float, float], list[tuple[Recording, Recording]]]:
    """Per pair of lengths, twenty (long record, short record) of one
    unchanged machine, each record with its own seed."""
    return {
        (long, short): [
            (_slip_record(long, 200 + k), _slip_record(short, 300 + k))
            for k in range(SLIP_SEEDS)
        ]
        for long, short in SLIP_LENGTHS
    }


def _slip_ratios(pairs, long_is_now: bool) -> list[float]:
    """The BPFO ratio of every pair that has one."""
    ratios = []
    for long, short in pairs:
        now, then = (long, short) if long_is_now else (short, long)
        result = compare_with_baseline(now, then, bearing_id="6205")
        row = result.lines[0]
        assert (result.status, row.label, row.status) == (
            "compared",
            "BPFO",
            "line_in_both",
        )
        if row.ratio_db is not None:
            ratios.append(row.ratio_db)
    return ratios


class TestALineThatIsNotCoherent:
    # No bound is derived for these ratios: what moves the amplitude of a
    # slipping line over a few seconds is its own random phase, not additive
    # noise, and its distribution was not worked out. The spread over twenty
    # seeds is used: the median must lie within 0.5 dB of 0. Measured with
    # the equal-duration step: median -0.03 dB (10 s and 2 s, single ratios
    # from -0.35 to +0.68 dB) and -0.05 dB (60 s and 10 s, single ratios from
    # -1.49 to +1.08 dB); the other direction mirrors them.
    @pytest.mark.parametrize(
        "long_is_now", [True, False], ids=["long_now", "short_now"]
    )
    @pytest.mark.parametrize("lengths", SLIP_LENGTHS, ids=["10s_2s", "60s_10s"])
    def test_an_unchanged_machine_compares_to_zero_db_over_equal_durations(
        self, slip_pairs, lengths, long_is_now
    ):
        ratios = _slip_ratios(slip_pairs[lengths], long_is_now)
        # Most pairs give a ratio (a line the estimator cannot interpolate
        # gives none).
        assert len(ratios) >= 0.7 * SLIP_SEEDS
        assert abs(float(np.median(ratios))) <= 0.5
        # A single comparison of an unchanged machine still moves: this is
        # what the fixed sentence of the block is about.
        assert max(abs(ratio) for ratio in ratios) <= 2.0

    def test_whole_records_of_60_s_and_10_s_would_not_compare_to_zero_db(
        self, slip_pairs, whole_records
    ):
        # The removal check: without the equal-duration step the 60 s record
        # reads lower than the 10 s record of the same machine (median
        # -1.77 dB over the seeds, single ratios down to -5.35 dB).
        ratios = _slip_ratios(slip_pairs[(60.0, 10.0)], True)
        assert len(ratios) >= 0.5 * SLIP_SEEDS
        assert float(np.median(ratios)) < -1.0

    def test_each_record_is_read_over_the_duration_of_the_shorter_one(self, slip_pairs):
        long, short = slip_pairs[(60.0, 10.0)][0]
        result = compare_with_baseline(long, short, bearing_id="6205")
        assert (result.length_now_s, result.length_in_baseline_s) == (60.0, 10.0)
        assert result.compared_duration_s == 10.0
        assert result.compared_duration_statement == (
            "Both records were read over their first 10 s, the length of the "
            "shorter one: the current record (60 s) was shortened to it, the "
            "baseline (10 s) was read whole."
        )
        # The other way round the baseline is the record that is shortened.
        mirrored = compare_with_baseline(short, long, bearing_id="6205")
        assert mirrored.compared_duration_s == 10.0
        assert mirrored.compared_duration_statement == (
            "Both records were read over their first 10 s, the length of the "
            "shorter one: the baseline (60 s) was shortened to it, the current "
            "record (10 s) was read whole."
        )
        # The part read is fixed: a second call gives the same block, byte
        # for byte.
        again = compare_with_baseline(long, short, bearing_id="6205")
        assert serialized(again) == serialized(result)
        assert serialized(
            compare_with_baseline(short, long, bearing_id="6205")
        ) == serialized(mirrored)
        # The same numbers as the first 10 s of the long record, given alone.
        leading = dataclasses.replace(
            long, samples=long.samples[: int(10 * BEARING_FS)]
        )
        alone = compare_with_baseline(leading, short, bearing_id="6205")
        assert alone.compared_duration_statement is None
        assert result.lines == alone.lines


# --- T10: the compared part and the whole record ------------------------------


@pytest.fixture(scope="module")
def late_line() -> np.ndarray:
    """Ten seconds whose line starts after the first two: 2 s of the machine
    without the line, then 8 s with it."""
    quiet = machine(2.0, 60, {})
    with_line = machine(8.0, 61, {"BPFO": SUPPORTED})
    return np.concatenate([quiet, with_line])


class TestComparedPart:
    def test_the_block_states_the_compared_part_the_check_the_whole_record(
        self, late_line
    ):
        frequencies = frequencies_at(RPM, "BPFO")
        baseline = machine(2.0, 62, {"BPFO": SUPPORTED})
        # The check of the whole record: the line is there for 8 of its 10 s.
        summary = check_frequency_set(late_line, FS, frequencies, RPM)
        assert summary["fault_checks"][0]["state"] == "supported"
        # The comparison reads the first 2 s, which hold no line; the summary
        # of the whole record is handed in and is not used for that part.
        result = compare_with_baseline(
            record(late_line),
            record(baseline),
            frequencies=frequencies,
            current_summary=summary,
        )
        row = only_row(result)
        assert result.compared_duration_s == 2.0
        assert row.compared_state_now == "absent"
        assert row.compared_state_in_baseline == "supported"
        assert row.status == "line_only_in_baseline"
        assert row.amplitude_now is None
        assert row.amplitude_in_baseline == pytest.approx(0.3, rel=0.01)
        assert row.ratio_db is None

    @pytest.mark.asyncio
    async def test_the_tool_shows_both_states(self, store, late_line):
        store("now", late_line)
        store("then", machine(2.0, 62, {"BPFO": SUPPORTED}))
        arguments = {
            "signal_id": "now",
            "rpm": RPM,
            "frequencies": frequencies_at(RPM, "BPFO"),
        }
        without = await _tool(**arguments)
        result = await _tool(**arguments, baseline_signal_id="then")
        # The main result describes the whole record, with or without a
        # baseline: its row is supported.
        assert _dump_without_block(result) == _dump_without_block(without)
        assert result.fault_checks[0].state == "supported"
        # The block describes the compared part: its first 2 s.
        block = result.baseline_comparison
        (row,) = block.lines
        assert (block.length_now_s, block.compared_duration_s) == (10.0, 2.0)
        assert row.compared_state_now == "absent"
        assert row.status == "line_only_in_baseline"
        assert block.compared_duration_statement == (
            "Both records were read over their first 2 s, the length of the "
            "shorter one: the current record (10 s) was shortened to it, the "
            "baseline (2 s) was read whole."
        )
        # A second call gives the same block, byte for byte.
        again = await _tool(**arguments, baseline_signal_id="then")
        assert again.baseline_comparison.model_dump_json() == block.model_dump_json()
        assert again.model_dump_json() == result.model_dump_json()

    def test_a_shorter_current_record_keeps_the_state_of_its_check(self, late_line):
        # The other way round the current record is compared whole, so its
        # state in the block is the state of its own check.
        frequencies = frequencies_at(RPM, "BPFO")
        current = machine(2.0, 62, {"BPFO": SUPPORTED})
        summary = check_frequency_set(current, FS, frequencies, RPM)
        result = compare_with_baseline(
            record(current),
            record(late_line),
            frequencies=frequencies,
            current_summary=summary,
        )
        row = only_row(result)
        assert row.compared_state_now == summary["fault_checks"][0]["state"]
        assert row.compared_state_in_baseline == "absent"
        assert row.status == "line_only_now"


# --- T11: a compared duration too short for the check -------------------------


class TestTooShort:
    # Half a second gives 2 Hz bins: the search window of a 10 Hz line, 0.5 Hz
    # each side, holds one bin, and the check tests a line only in a window of
    # three bins or more (its state is then not_testable, for the reason
    # search_window_too_narrow). That is the check's own rule; no other limit
    # is applied.
    LOW = {"X": (0.3, 0.15)}

    def _records(self, seconds_now: float, seconds_then: float):
        return (
            record(machine(seconds_now, 70, self.LOW, hz={"X": 10.0})),
            record(machine(seconds_then, 71, self.LOW, hz={"X": 10.0})),
        )

    @pytest.mark.parametrize(
        "seconds_now, seconds_then", [(10.0, 0.5), (0.5, 10.0), (0.5, 0.5)]
    )
    def test_a_duration_the_check_cannot_test_stops_the_comparison(
        self, seconds_now, seconds_then
    ):
        current, baseline = self._records(seconds_now, seconds_then)
        result = compare_with_baseline(current, baseline, frequencies={"X": 10.0})
        assert_nothing_compared(result)
        assert result.compared_duration_s == 0.5
        detail = (
            "Over the 0.5 s compared, the bearing check can test none of the "
            "frequencies on this record: that is too short for its line tests."
        )
        assert result.reasons == (
            ComparabilityReason("current", CODE_TOO_SHORT, detail),
            ComparabilityReason("baseline", CODE_TOO_SHORT, detail),
        )
        assert CODE_TOO_SHORT == "compared_duration_too_short"

    def test_the_whole_long_record_could_be_tested(self):
        # It is the compared duration that is too short, not the record: the
        # check of the 10 s record tests the line.
        current, _ = self._records(10.0, 0.5)
        summary = check_frequency_set(current.samples, FS, {"X": 10.0}, RPM)
        assert summary["fault_checks"][0]["state"] != "not_testable"

    def test_the_rule_is_the_checks_own(self):
        current, _ = self._records(0.5, 0.5)
        check = check_frequency_set(current.samples, FS, {"X": 10.0}, RPM)[
            "fault_checks"
        ][0]
        assert (check["state"], check["state_reason"]) == (
            "not_testable",
            "search_window_too_narrow",
        )
        assert check["state_reason"] in baseline_lines._TOO_SHORT_STATE_REASONS

    def test_one_frequency_the_record_can_test_is_enough_to_compare(self):
        # The same half second with a second frequency the check can test:
        # the records are compared, and the row of the 10 Hz line keeps the
        # state of the check, which its sentence says in words.
        both = {"X": (0.2, 0.1), "BPFO": (0.3, 0.15)}
        hz = {"X": 10.0, "BPFO": ON_BIN_HZ}
        result = compare_with_baseline(
            record(machine(0.5, 72, both, hz=hz)),
            record(machine(0.5, 73, both, hz=hz)),
            frequencies=hz,
        )
        assert result.status == "compared"
        low, high = result.lines
        assert (low.compared_state_now, low.compared_state_in_baseline) == (
            "not_testable",
            "not_testable",
        )
        assert low.status == "no_line_in_either"
        assert low.statement == (
            "X: tested at 10 Hz now and at 10 Hz in the baseline. No line in either "
            "record: the state of the check is not tested now and not tested in "
            "the baseline. No ratio."
        )
        assert high.compared_state_now != "not_testable"


# --- T2: an unchanged machine, another speed ----------------------------------


def _another_speed(rpm_now: float, rpm_then: float) -> BaselineComparison:
    lines = {"BPFO": SUPPORTED}
    return compare_with_baseline(
        record(machine(10.0, 3, lines, rpm=rpm_now), rpm=rpm_now),
        record(machine(10.0, 4, lines, rpm=rpm_then), rpm=rpm_then),
        frequencies=frequencies_at(rpm_now, "BPFO"),
    )


def assert_nothing_compared(result: BaselineComparison) -> None:
    """A result that is not comparable holds no row, amplitude, ratio or dB."""
    assert result.status == "not_comparable"
    assert result.lines == ()
    assert result.amplitude_conversion_factor is None
    assert result.limitation == LIMITATION
    plain = result.to_dict()
    # Its only numbers are the two speeds and the two record lengths.
    numbers = {key for key, value in plain.items() if isinstance(value, (int, float))}
    assert numbers <= {
        "rpm_now",
        "rpm_in_baseline",
        "length_now_s",
        "length_in_baseline_s",
        "compared_duration_s",
    }
    assert plain["lines"] == []
    assert not [
        key for key in plain if re.search(r"(^|_)ratio", key) or key.endswith("_db")
    ]
    # No ratio and no dB as a word of any text or key ("duration", and
    # "calibration" and "declaration" in the rules' own reasons, are other
    # words).
    text = serialized(result)
    assert not re.search(r"\bratio", text, flags=re.I), text
    assert not re.search(r"\bdb\b|_db\b", text, flags=re.I), text
    assert "amplitude_now" not in text and "amplitude_in_baseline" not in text


class TestAnotherSpeed:
    @pytest.mark.parametrize("rpm_now, rpm_then", [(1800.0, 1500.0), (1500.0, 1800.0)])
    def test_an_unchanged_machine_at_another_speed_is_not_compared(
        self, rpm_now, rpm_then
    ):
        result = _another_speed(rpm_now, rpm_then)
        assert_nothing_compared(result)
        (reason,) = result.reasons
        assert (reason.record, reason.code) == ("current", "rpm_deviation_excluded")
        deviation = {1800.0: "+20%", 1500.0: "-16.7%"}[rpm_now]
        assert reason.detail == (
            f"{rpm_now:g} vs {rpm_then:g} rpm, {deviation}, tolerance \u00b110% "
            f"(anchor: median of the reference measurements)"
        )
        assert "rpm" in reason.detail
        assert (result.rpm_now, result.rpm_in_baseline) == (rpm_now, rpm_then)

    def test_the_bearing_check_is_not_run_on_records_that_are_not_comparable(
        self, monkeypatch
    ):
        def refuse(*args, **kwargs):
            raise AssertionError("a record that is not comparable was analyzed")

        for name in (
            "check_frequency_set",
            "check_all_bearing_faults",
            "check_bearing_faults_from_geometry",
            "envelope_spectrum_arrays",
            "estimate_lines",
        ):
            monkeypatch.setattr(baseline_lines, name, refuse)
        assert_nothing_compared(_another_speed(1800.0, 1500.0))

    def test_with_the_gate_bypassed_the_same_records_would_be_compared(
        self, monkeypatch
    ):
        # The removal check: the rules are what withholds the numbers. With
        # every grading replaced by "comparable", the two speeds get a row and
        # a ratio, which the test above forbids.
        monkeypatch.setattr(
            baseline_lines,
            "assess_measurement_comparability",
            lambda *args, **kwargs: {
                "grade": "comparable",
                "qualifications": [],
                "conversion": None,
                "excluded_from_amplitude_trend": False,
            },
        )
        result = _another_speed(1800.0, 1500.0)
        assert result.status == "compared"
        assert only_row(result).ratio_db is not None
        with pytest.raises(AssertionError):
            assert_nothing_compared(result)

    def test_a_speed_within_the_tolerance_of_the_rules_is_read_at_its_own_frequency(
        self,
    ):
        # 2 % apart: comparable by the speed rule (5 %). The line follows the
        # speed, so in the baseline it lies 2 % higher, and it is read there.
        lines = {"BPFO": SUPPORTED}
        result = compare_with_baseline(
            record(machine(10.0, 5, lines)),
            record(machine(10.0, 6, lines, rpm=1530.0), rpm=1530.0),
            frequencies=frequencies_at(RPM, "BPFO"),
        )
        row = only_row(result)
        assert result.status == "compared"
        assert row.line_frequency_now_hz == 107.73
        assert row.line_frequency_in_baseline_hz == round(107.73 * 1.02, 3)
        assert row.status == "line_in_both"
        assert row.ratio_db == pytest.approx(0.0, abs=0.2)


# --- T3: the four statuses ----------------------------------------------------


@pytest.fixture(scope="module")
def result() -> BaselineComparison:
    """BPFO in both records at the same level, BPFI now only, X in the
    baseline only, Y in neither."""
    now = {"BPFO": (0.2, 0.1), "BPFI": (0.15, 0.08)}
    then = {"BPFO": (0.2, 0.1), "X": (0.15, 0.08)}
    return compare_with_baseline(
        record(machine(10.0, 10, now)),
        record(machine(10.0, 11, then)),
        frequencies=frequencies_at(RPM),
    )


class TestStatuses:
    def test_one_row_per_tested_frequency_in_the_order_of_the_check(self, result):
        assert result.status == "compared"
        assert [row.label for row in result.lines] == list(LINE_HZ)
        assert {row.status for row in result.lines} == set(LINE_STATUSES)

    def test_a_line_in_both_at_the_same_level(self, result):
        row = result.lines[0]
        assert row.status == "line_in_both"
        assert (row.compared_state_now, row.compared_state_in_baseline) == (
            "supported",
            "supported",
        )
        assert row.amplitude_now == pytest.approx(0.2, rel=0.01)
        assert row.amplitude_in_baseline == pytest.approx(0.2, rel=0.01)
        assert row.ratio_db == pytest.approx(0.0, abs=0.1)
        assert row.statement == (
            "BPFO: tested at 107.73 Hz now and at 107.73 Hz in the baseline. A line "
            f"in both records: {row.amplitude_now:.4g} g now and "
            f"{row.amplitude_in_baseline:.4g} g in the baseline, ratio "
            f"{printed_ratio(row)}."
        )

    def test_a_line_now_only_has_no_ratio(self, result):
        row = result.lines[1]
        assert row.status == "line_only_now"
        assert (row.compared_state_now, row.compared_state_in_baseline) == (
            "supported",
            "absent",
        )
        assert row.amplitude_now == pytest.approx(0.15, rel=0.01)
        assert row.amplitude_in_baseline is None
        assert row.reading_in_baseline is None
        assert row.ratio_db is None
        assert row.statement == (
            "BPFI: tested at 141.3 Hz now and at 141.3 Hz in the baseline. A line "
            f"now only: {row.amplitude_now:.4g} g. In the baseline the state of "
            "the check is absent. No ratio."
        )

    def test_a_line_in_the_baseline_only_has_no_ratio(self, result):
        row = result.lines[2]
        assert row.status == "line_only_in_baseline"
        assert (row.compared_state_now, row.compared_state_in_baseline) == (
            "absent",
            "supported",
        )
        assert row.amplitude_now is None
        assert row.reading_now is None
        assert row.amplitude_in_baseline == pytest.approx(0.15, rel=0.01)
        assert row.ratio_db is None
        assert row.statement == (
            "X: tested at 181.9 Hz now and at 181.9 Hz in the baseline. A line in "
            f"the baseline only: {row.amplitude_in_baseline:.4g} g. Now the state "
            "of the check is absent. No ratio."
        )

    def test_no_line_in_either_has_no_amplitude(self, result):
        row = result.lines[3]
        assert row.status == "no_line_in_either"
        assert (row.compared_state_now, row.compared_state_in_baseline) == (
            "absent",
            "absent",
        )
        assert row.amplitude_now is None and row.amplitude_in_baseline is None
        assert row.ratio_db is None
        assert row.statement == (
            "Y: tested at 233.3 Hz now and at 233.3 Hz in the baseline. No line in "
            "either record: the state of the check is absent now and absent in "
            "the baseline. No ratio."
        )

    def test_a_ratio_exists_only_for_a_line_in_both(self, result):
        for row in result.lines:
            assert (row.ratio_db is not None) == (row.status == "line_in_both")

    def test_a_line_without_a_further_line_is_not_a_line_here(self):
        # One line and nothing else of its family: the bearing check finds
        # it significant (detected) but cannot corroborate it, so its state
        # is unconfirmed, and unconfirmed is not a line in this comparison.
        lone = {"BPFO": (0.3, 0.0)}
        current = record(machine(10.0, 12, lone))
        result = compare_with_baseline(
            current,
            record(machine(10.0, 13, lone)),
            frequencies=frequencies_at(RPM, "BPFO"),
        )
        check = check_frequency_set(
            current.samples, FS, frequencies_at(RPM, "BPFO"), RPM
        )["fault_checks"][0]
        assert check["detected"] is True
        assert check["state"] == "unconfirmed"
        row = only_row(result)
        assert row.status == "no_line_in_either"
        assert (row.compared_state_now, row.compared_state_in_baseline) == (
            "unconfirmed",
            "unconfirmed",
        )
        assert row.amplitude_now is None and row.amplitude_in_baseline is None
        assert row.ratio_db is None
        assert "unconfirmed now and unconfirmed in the baseline" in row.statement

    def test_a_line_that_cannot_be_interpolated_has_no_ratio(self):
        # Two envelope lines two bins apart, the second in antiphase: in the
        # bin between them their window skirts cancel (0.05 of the peak),
        # while the bin after it holds the second line (0.9 of the peak). The
        # bins beside the peak do not fall away as those of one line do, so
        # the estimator keeps the largest bin as a lower bound.
        two_lines = machine(
            10.0,
            14,
            {"BPFO": (0.2, 0.1)},
            hz={"BPFO": ON_BIN_HZ},
            extra=((ON_BIN_HZ + 0.2, 0.18, math.pi),),
        )
        one_line = machine(10.0, 15, {"BPFO": (0.2, 0.1)}, hz={"BPFO": ON_BIN_HZ})
        result = compare_with_baseline(
            record(two_lines), record(one_line), frequencies={"BPFO": ON_BIN_HZ}
        )
        row = only_row(result)
        assert row.status == "line_in_both"
        assert (row.reading_now, row.reading_in_baseline) == (
            LINE_LOWER_BOUND,
            LINE_INTERPOLATED,
        )
        assert row.amplitude_now == pytest.approx(0.2, rel=0.02)
        assert row.amplitude_in_baseline == pytest.approx(0.2, rel=0.01)
        assert row.ratio_db is None
        assert row.statement.endswith(
            "No ratio: the amplitude now could not be interpolated between "
            "frequency bins and is a lower bound."
        )
        assert "dB" not in row.statement


# --- T4: a line twice as large ------------------------------------------------


class TestTwiceAsLarge:
    @pytest.mark.parametrize("hz", [ON_BIN_HZ, OFF_BIN_HZ], ids=["on_bin", "off_bin"])
    @pytest.mark.parametrize(
        "seconds_now, seconds_then",
        [(2.0, 2.0), (10.0, 10.0), (10.0, 2.0), (2.0, 10.0)],
    )
    def test_a_line_twice_as_large_reads_six_db(self, hz, seconds_now, seconds_then):
        result = compare_with_baseline(
            record(machine(seconds_now, 20, {"BPFO": (0.30, 0.15)}, hz={"BPFO": hz})),
            record(machine(seconds_then, 21, {"BPFO": (0.15, 0.075)}, hz={"BPFO": hz})),
            frequencies={"BPFO": hz},
        )
        row = only_row(result)
        assert row.status == "line_in_both"
        assert row.amplitude_now == pytest.approx(0.30, rel=0.01)
        assert row.amplitude_in_baseline == pytest.approx(0.15, rel=0.01)
        # 20 log10(2) = 6.02 dB. The tolerance is 0.2 dB: five standard
        # deviations of the ratio of the two shortest records in this noise
        # (0.035 dB each time), with the estimator's own error far below it.
        worst = ratio_std_db(QUIET, 0.30, int(FS * 2), 0.15, int(FS * 2))
        assert 5 * worst < 0.2
        assert row.ratio_db == pytest.approx(20.0 * math.log10(2.0), abs=0.2)
        assert row.statement.endswith(f"ratio {printed_ratio(row)}.")
        assert printed_ratio(row) in ("+5.9 dB", "+6.0 dB", "+6.1 dB")

    def test_the_ratio_is_taken_in_one_unit(self):
        # The same machine, the current record in m/s2 and the baseline in g:
        # one unit family, so the rules convert and the ratio is 0 dB.
        g = 9.80665
        lines = {"BPFO": SUPPORTED}
        result = compare_with_baseline(
            record(g * machine(10.0, 22, lines), signal_unit="m/s2"),
            record(machine(10.0, 23, lines)),
            frequencies=frequencies_at(RPM, "BPFO"),
        )
        row = only_row(result)
        assert result.status == "compared"
        assert (result.unit_now, result.unit_in_baseline) == ("m/s2", "g")
        assert result.amplitude_conversion_factor == pytest.approx(1 / g)
        assert row.amplitude_now == pytest.approx(0.3 * g, rel=0.01)
        assert row.amplitude_in_baseline == pytest.approx(0.3, rel=0.01)
        assert row.ratio_db == pytest.approx(0.0, abs=0.1)
        assert "m/s2 now and" in row.statement
        assert "g now, in the unit of the baseline), ratio" in row.statement


# --- T5: every comparability rule, and what is missing ------------------------

#: name -> (what the current record declares, what the baseline declares,
#: the record the reason is found on, its code, the rules' own text).
NOT_COMPARABLE: dict[str, tuple[dict, dict, str, str, str]] = {
    "unit": (
        {"signal_unit": "g"},
        {"signal_unit": "mm/s"},
        "current",
        "unit_incompatible",
        "g vs mm/s (acceleration vs velocity, majority of the reference "
        "measurements): amplitudes in different unit families are not comparable",
    ),
    "direction": (
        {"direction": "horizontal"},
        {"direction": "vertical"},
        "current",
        "direction_differs_from_reference",
        "horizontal vs vertical (majority of the reference measurements): the "
        "point declares no expected_direction, so the direction of the reference "
        "measurements is the anchor",
    ),
    "sensor": (
        {"sensor_id": "acc-2"},
        {"sensor_id": "acc-1"},
        "current",
        "sensor_changed",
        "acc-2 vs acc-1 (majority of the reference measurements): no calibration "
        "model relates the two sensors, amplitude offsets between them are not "
        "corrected",
    ),
    "sampling_rate": (
        {"sampling_rate": 25_600.0},
        {"sampling_rate": 12_800.0},
        "current",
        "acquisition_setup_differs",
        "sampling_rate 25600 vs 12800 Hz (median of the reference measurements, "
        "tolerance \u00b11%): acquisition setup differs from the reference",
    ),
    "load": (
        {"load": 100.0},
        {"load": 50.0},
        "current",
        "operating_condition_differs",
        "load 100 vs 50 (median of the reference measurements, tolerance \u00b15%)",
    ),
    "operating_state": (
        {"operating_state": "run_up"},
        {"operating_state": "steady"},
        "current",
        "operating_condition_differs",
        "operating_state 'run_up' vs 'steady' (majority of the reference "
        "measurements)",
    ),
    "speed_excluded": (
        {"rpm": 1800.0},
        {"rpm": 1500.0},
        "current",
        "rpm_deviation_excluded",
        "1800 vs 1500 rpm, +20%, tolerance \u00b110% (anchor: median of the "
        "reference measurements)",
    ),
    "speed_qualified": (
        {"rpm": 1600.0},
        {"rpm": 1500.0},
        "current",
        "rpm_deviation_qualified",
        "1600 vs 1500 rpm, +6.7%, tolerance \u00b15% (anchor: median of the "
        "reference measurements; excluded beyond \u00b110%)",
    ),
    "scale_factor": (
        {"raw_format": {"sample_format": "int16", "scale_factor": 0.001}},
        {"raw_format": {"sample_format": "int16", "scale_factor": 0.002}},
        "current",
        "acquisition_setup_differs",
        "scale_factor 0.001 vs 0.002 (majority of the reference measurements): "
        "acquisition setup differs from the reference",
    ),
    "current_unit_missing": (
        {"signal_unit": None},
        {},
        "current",
        "unit_not_declared",
        "signal_unit not declared: re-load with signal_unit=g (a new declaration "
        "supersedes the previous one); amplitude indicators need a declared unit",
    ),
    "baseline_unit_missing": (
        {},
        {"signal_unit": None},
        "baseline",
        "unit_not_declared",
        "signal_unit not declared: re-load with signal_unit=g|m/s2|mm/s|m/s (a new "
        "declaration supersedes the previous one); amplitude indicators need a "
        "declared unit",
    ),
    "current_direction_missing": (
        {"direction": None},
        {},
        "current",
        "direction_not_declared",
        "direction not declared: the measurement cannot be told from other axes of "
        "the same point; declare direction in the companion",
    ),
    "baseline_direction_missing": (
        {},
        {"direction": None},
        "baseline",
        "direction_not_declared",
        "direction not declared: the measurement cannot be told from other axes of "
        "the same point; declare direction in the companion",
    ),
    "baseline_speed_missing": (
        {},
        {"rpm": None},
        "current",
        "no_rpm_anchor",
        "rpm 1500 declared but no rpm anchor: the point declares no nominal_rpm and "
        "the reference measurements declare no rpm",
    ),
    "current_not_physical": (
        {"location": "now.wav"},
        {},
        "current",
        "amplitude_not_physical",
        "WAV file: integer samples are normalised to [-1, 1] by the loader, so "
        "amplitudes are not physical; export the capture as CSV or raw float32 "
        "with a declared signal_unit",
    ),
    "baseline_not_physical": (
        {},
        {"raw_format": {"sample_format": "int16", "scale_factor": None}},
        "baseline",
        "amplitude_not_physical",
        "raw int16 samples without scale_factor: ADC counts, not physical units; "
        "re-load with scale_factor=<physical units per count> (a new declaration "
        "supersedes the previous one)",
    ),
}

#: The six rules the comparison is asked to honour, and the cases of each.
RULES = {
    "unit": {"unit", "current_unit_missing", "baseline_unit_missing"},
    "direction": {
        "direction",
        "current_direction_missing",
        "baseline_direction_missing",
    },
    "sensor": {"sensor"},
    "sampling rate": {"sampling_rate"},
    "load": {"load"},
    "speed": {"speed_excluded", "speed_qualified", "baseline_speed_missing"},
}


@pytest.fixture(scope="module")
def two_records() -> tuple[np.ndarray, np.ndarray]:
    """Two records of the unchanged machine; only their declarations vary."""
    lines = {"BPFO": SUPPORTED}
    return machine(2.0, 30, lines), machine(2.0, 31, lines)


def _declared(two_records, now: dict, then: dict) -> BaselineComparison:
    samples_now, samples_then = two_records
    return compare_with_baseline(
        record(samples_now, **now),
        record(samples_then, **then),
        frequencies=frequencies_at(RPM, "BPFO"),
    )


class TestEveryRule:
    def test_the_two_records_are_compared_when_nothing_differs(self, two_records):
        result = _declared(two_records, {}, {})
        assert result.status == "compared"
        assert result.reasons == ()
        assert only_row(result).ratio_db == pytest.approx(0.0, abs=0.2)

    def test_every_rule_asked_for_has_a_case(self):
        assert set().union(*RULES.values()) <= set(NOT_COMPARABLE)

    @pytest.mark.parametrize("name", sorted(NOT_COMPARABLE))
    def test_the_rule_stops_the_comparison_with_its_own_reason(self, two_records, name):
        now, then, found_on, code, detail = NOT_COMPARABLE[name]
        result = _declared(two_records, now, then)
        assert_nothing_compared(result)
        assert result.reasons == (ComparabilityReason(found_on, code, detail),)

    @pytest.mark.parametrize("name", sorted(NOT_COMPARABLE))
    def test_the_reason_is_what_the_rules_themselves_give(self, two_records, name):
        # The same declarations, given to the rules of the asset history
        # directly: the comparison adds no reason and no wording of its own.
        now, then, found_on, code, detail = NOT_COMPARABLE[name]
        samples_now, samples_then = two_records
        declared_now = baseline_lines._declaration(record(samples_now, **now))
        declared_then = baseline_lines._declaration(record(samples_then, **then))
        graded = (
            comparability.assess_measurement_comparability(
                declared_now,
                None,
                comparability.build_reference_context([declared_then]),
            )
            if found_on == "current"
            else comparability.assess_measurement_comparability(declared_then)
        )
        assert {"code": code, "detail": detail} in graded["qualifications"]
        assert graded["grade"] != "comparable"

    @pytest.mark.parametrize(
        "name, grade",
        [
            ("sensor", "qualified"),
            ("load", "qualified"),
            ("sampling_rate", "qualified"),
            ("speed_qualified", "qualified"),
            ("speed_excluded", "non_comparable"),
            ("direction", "non_comparable"),
            ("unit", "non_comparable"),
        ],
    )
    def test_a_qualified_grade_stops_the_comparison_as_an_excluded_one_does(
        self, two_records, name, grade
    ):
        now, then, _, code, _ = NOT_COMPARABLE[name]
        assert comparability.grade_of([{"code": code, "detail": ""}]) == grade
        assert _declared(two_records, now, then).status == "not_comparable"

    def test_a_baseline_without_a_speed_is_reported_once(self, two_records):
        # The rules give two codes for the one missing value: no_rpm_anchor
        # when the current record is graded against the baseline, and
        # rpm_not_declared when the baseline is graded alone. One is kept.
        result = _declared(two_records, {}, {"rpm": None})
        assert [reason.code for reason in result.reasons] == ["no_rpm_anchor"]
        assert result.rpm_in_baseline is None
        assert result.rpm_now == RPM

    def test_several_reasons_are_all_named(self, two_records):
        result = _declared(
            two_records,
            {"sensor_id": "acc-2", "rpm": 1800.0},
            {"sensor_id": "acc-1", "signal_unit": None, "direction": None},
        )
        assert_nothing_compared(result)
        assert [(reason.record, reason.code) for reason in result.reasons] == [
            ("current", "sensor_changed"),
            ("current", "rpm_deviation_excluded"),
            ("baseline", "unit_not_declared"),
            ("baseline", "direction_not_declared"),
        ]

    def test_what_one_record_does_not_declare_is_listed_as_not_compared(
        self, two_records
    ):
        # The rules grade a sensor, an operating state and a load only when
        # both records declare them; the result says which they could not.
        # Both records state one machine and one point here; TestSameMachine
        # has the two identifiers.
        nothing = _declared(two_records, ONE_POINT, ONE_POINT)
        assert nothing.not_compared == ("sensor_id", "operating_state", "load")
        everything = {
            **ONE_POINT,
            "sensor_id": "acc-1",
            "operating_state": "steady",
            "load": 80.0,
        }
        assert _declared(two_records, everything, everything).not_compared == ()
        one_side = _declared(
            two_records, everything, {**ONE_POINT, "sensor_id": "acc-1"}
        )
        assert one_side.status == "compared"
        assert one_side.not_compared == ("operating_state", "load")

    def test_the_rules_are_the_ledgers_own_functions(self):
        assert baseline_lines.assess_measurement_comparability is (
            comparability.assess_measurement_comparability
        )
        assert baseline_lines.build_reference_context is (
            comparability.build_reference_context
        )
        assert baseline_lines.grade_of is comparability.grade_of

    def test_the_rules_are_called_with_the_two_declarations(
        self, two_records, monkeypatch
    ):
        calls: list[tuple] = []
        real = comparability.assess_measurement_comparability

        def recorded(measurement, point=None, reference_context=None, **kwargs):
            calls.append((measurement, point, reference_context, kwargs))
            return real(measurement, point, reference_context, **kwargs)

        monkeypatch.setattr(
            baseline_lines, "assess_measurement_comparability", recorded
        )
        _declared(two_records, {"sensor_id": "acc-2"}, {"rpm": 1510.0, "load": 80.0})
        first, second = calls
        # The current record against the baseline as its one reference.
        assert first[0]["rpm"] == RPM and first[0]["sensor_id"] == "acc-2"
        assert first[1] is None
        assert first[2]["reference_count"] == 1
        assert first[2]["rpm_anchor"] == 1510.0
        assert first[2]["load"] == 80.0
        assert first[2]["sampling_rate"] == FS
        # The baseline alone: no point, no reference.
        assert second[0]["rpm"] == 1510.0
        assert second[1] is None and second[2] is None
        # Neither declaration carries a timestamp.
        for declared in (first[0], second[0]):
            assert set(declared) == {
                "signal_unit",
                "direction",
                "sensor_id",
                "rpm",
                "operating_state",
                "load",
                "sampling_rate",
                "raw_format",
                "location",
            }


# --- T5b: the same machine, the same measurement point ------------------------

#: name -> (what the current record states, what the baseline states, the
#: reasons that follow). Both records state both identifiers.
ANOTHER: dict[str, tuple[dict, dict, tuple[ComparabilityReason, ...]]] = {
    "asset": (
        {"asset_id": "P-101", "measurement_point_id": "motor_de_h"},
        {"asset_id": "P-102", "measurement_point_id": "motor_de_h"},
        (
            ComparabilityReason(
                "current",
                "asset_id_differs",
                "asset_id 'P-101' now and 'P-102' in the baseline: the two records "
                "state different machines.",
            ),
        ),
    ),
    "point": (
        {"asset_id": "P-101", "measurement_point_id": "motor_de_h"},
        {"asset_id": "P-101", "measurement_point_id": "motor_nde_h"},
        (
            ComparabilityReason(
                "current",
                "measurement_point_id_differs",
                "measurement_point_id 'motor_de_h' now and 'motor_nde_h' in the "
                "baseline: the two records state different measurement points.",
            ),
        ),
    ),
    "both": (
        {"asset_id": "P-101", "measurement_point_id": "motor_de_h"},
        {"asset_id": "P-102", "measurement_point_id": "fan_nde_v"},
        (
            ComparabilityReason(
                "current",
                "asset_id_differs",
                "asset_id 'P-101' now and 'P-102' in the baseline: the two records "
                "state different machines.",
            ),
            ComparabilityReason(
                "current",
                "measurement_point_id_differs",
                "measurement_point_id 'motor_de_h' now and 'fan_nde_v' in the "
                "baseline: the two records state different measurement points.",
            ),
        ),
    ),
}

#: name -> (what the current record states, what the baseline states, the
#: identifiers the result then lists as not compared). One record or both do
#: not state an identifier; where the other record states it, the value is
#: sometimes another one, which nothing can be compared with.
NOT_STATED: dict[str, tuple[dict, dict, tuple[str, ...]]] = {
    "asset_missing_now": (
        {"measurement_point_id": "motor_de_h"},
        {"asset_id": "P-102", "measurement_point_id": "motor_de_h"},
        ("asset_id",),
    ),
    "asset_missing_in_baseline": (
        {"asset_id": "P-101", "measurement_point_id": "motor_de_h"},
        {"measurement_point_id": "motor_de_h"},
        ("asset_id",),
    ),
    "asset_missing_in_both": (
        {"measurement_point_id": "motor_de_h"},
        {"measurement_point_id": "motor_de_h"},
        ("asset_id",),
    ),
    "point_missing_now": (
        {"asset_id": "P-101"},
        {"asset_id": "P-101", "measurement_point_id": "motor_nde_h"},
        ("measurement_point_id",),
    ),
    "point_missing_in_baseline": (
        {"asset_id": "P-101", "measurement_point_id": "motor_de_h"},
        {"asset_id": "P-101"},
        ("measurement_point_id",),
    ),
    "point_missing_in_both": (
        {"asset_id": "P-101"},
        {"asset_id": "P-101"},
        ("measurement_point_id",),
    ),
    "nothing_stated_now": (
        {},
        {"asset_id": "P-102", "measurement_point_id": "motor_nde_h"},
        ("asset_id", "measurement_point_id"),
    ),
    "nothing_stated_in_baseline": (
        {"asset_id": "P-101", "measurement_point_id": "motor_de_h"},
        {},
        ("asset_id", "measurement_point_id"),
    ),
    "nothing_stated": ({}, {}, ("asset_id", "measurement_point_id")),
}

#: What the rules could not compare on the records of ``record``, which state
#: no sensor, no operating state and no load: listed after the identifiers.
RULES_NOT_COMPARED = ("sensor_id", "operating_state", "load")


class TestSameMachine:
    @pytest.mark.parametrize("name", sorted(ANOTHER))
    def test_records_that_state_different_identifiers_are_not_compared(
        self, two_records, name
    ):
        # The samples are those of the unchanged machine: only what the two
        # records state differs.
        now, then, reasons = ANOTHER[name]
        result = _declared(two_records, now, then)
        assert_nothing_compared(result)
        assert result.reasons == reasons
        assert result.compared_duration_s is None
        assert result.compared_duration_statement is None
        # Both records state both identifiers: none is listed.
        assert result.not_compared == RULES_NOT_COMPARED

    def test_the_same_records_are_compared_when_they_state_one_point(self, two_records):
        # What the cases above withhold. Equal identifiers change nothing
        # else: the result is that of two records that state none, but for
        # the list of what was not compared.
        stated = _declared(two_records, ONE_POINT, ONE_POINT)
        assert stated.status == "compared"
        assert stated.reasons == ()
        assert only_row(stated).ratio_db == pytest.approx(0.0, abs=0.2)
        with_identifiers, without = (
            stated.to_dict(),
            _declared(two_records, {}, {}).to_dict(),
        )
        assert with_identifiers.pop("not_compared") == list(RULES_NOT_COMPARED)
        assert without.pop("not_compared") == [
            "asset_id",
            "measurement_point_id",
            *RULES_NOT_COMPARED,
        ]
        assert with_identifiers == without

    @pytest.mark.parametrize(
        "now, then, detail",
        [
            (
                "P-101",
                "p-101",
                "asset_id 'P-101' now and 'p-101' in the baseline: the two records "
                "state different machines.",
            ),
            (
                "P-101",
                "P-101 ",
                "asset_id 'P-101' now and 'P-101 ' in the baseline: the two records "
                "state different machines.",
            ),
            (
                " P-101",
                "P-101",
                "asset_id ' P-101' now and 'P-101' in the baseline: the two records "
                "state different machines.",
            ),
            (
                "P-101",
                "P_101",
                "asset_id 'P-101' now and 'P_101' in the baseline: the two records "
                "state different machines.",
            ),
        ],
        ids=["letter_case", "trailing_space", "leading_space", "separator"],
    )
    def test_the_identifiers_are_compared_as_the_exact_strings_stored(
        self, two_records, now, then, detail
    ):
        result = _declared(
            two_records,
            {**ONE_POINT, "asset_id": now},
            {**ONE_POINT, "asset_id": then},
        )
        assert_nothing_compared(result)
        assert result.reasons == (
            ComparabilityReason("current", "asset_id_differs", detail),
        )

    def test_the_bearing_check_is_not_run_on_records_of_different_machines(
        self, two_records, monkeypatch
    ):
        def refuse(*args, **kwargs):
            raise AssertionError("records of different machines were analyzed")

        for name in (
            "check_frequency_set",
            "check_all_bearing_faults",
            "check_bearing_faults_from_geometry",
            "envelope_spectrum_arrays",
            "estimate_lines",
        ):
            monkeypatch.setattr(baseline_lines, name, refuse)
        now, then, _ = ANOTHER["asset"]
        assert_nothing_compared(_declared(two_records, now, then))

    def test_a_different_identifier_is_named_before_the_reasons_of_the_rules(
        self, two_records
    ):
        now, then, _ = ANOTHER["both"]
        result = _declared(
            two_records, {**now, "rpm": 1800.0}, {**then, "signal_unit": None}
        )
        assert_nothing_compared(result)
        assert [(reason.record, reason.code) for reason in result.reasons] == [
            ("current", "asset_id_differs"),
            ("current", "measurement_point_id_differs"),
            ("current", "rpm_deviation_excluded"),
            ("baseline", "unit_not_declared"),
        ]

    def test_a_different_point_stops_the_comparison_without_a_stated_machine(
        self, two_records
    ):
        # The point is stated on both records and differs; the machine is
        # stated on neither, so it is listed and gives no reason.
        result = _declared(
            two_records,
            {"measurement_point_id": "motor_de_h"},
            {"measurement_point_id": "motor_nde_h"},
        )
        assert_nothing_compared(result)
        assert result.reasons == ANOTHER["point"][2]
        assert result.not_compared == ("asset_id", *RULES_NOT_COMPARED)

    @pytest.mark.parametrize("name", sorted(NOT_STATED))
    def test_an_identifier_one_record_does_not_state_is_listed_as_not_compared(
        self, two_records, name
    ):
        now, then, listed = NOT_STATED[name]
        result = _declared(two_records, now, then)
        # Nothing could be checked, so the comparison goes on as it does for
        # two records that state one point.
        assert result.status == "compared"
        assert result.reasons == ()
        assert only_row(result).ratio_db == pytest.approx(0.0, abs=0.2)
        assert result.not_compared == (*listed, *RULES_NOT_COMPARED)

    @pytest.mark.parametrize(
        "value",
        [None, "", 7, 7.5, True, ["P-101"], b"P-101"],
        ids=["none", "empty", "integer", "number", "boolean", "list", "bytes"],
    )
    @pytest.mark.parametrize("on_the_baseline", [False, True])
    def test_a_value_that_is_no_non_empty_string_states_nothing(
        self, two_records, value, on_the_baseline
    ):
        # The other record states another machine and another point: were
        # the value read as an identifier, the two records would differ.
        nothing = {"asset_id": value, "measurement_point_id": value}
        other = {"asset_id": "P-102", "measurement_point_id": "motor_nde_h"}
        now, then = (other, nothing) if on_the_baseline else (nothing, other)
        result = _declared(two_records, now, then)
        assert result.status == "compared"
        assert result.reasons == ()
        assert result.not_compared == (
            "asset_id",
            "measurement_point_id",
            *RULES_NOT_COMPARED,
        )

    def test_the_identifiers_are_not_handed_to_the_rules(self, two_records):
        # The rules of the asset history hold no rule on them: the comparison
        # compares them itself, and the declaration the rules read has neither.
        samples_now, _ = two_records
        declared = baseline_lines._declaration(record(samples_now, **ONE_POINT))
        assert "asset_id" not in declared
        assert "measurement_point_id" not in declared


# --- The engine's own contract ------------------------------------------------


class TestEngine:
    def test_the_summary_of_the_check_can_be_handed_in(self, two_records):
        samples_now, samples_then = two_records
        frequencies = frequencies_at(RPM, "BPFO")
        summary = check_frequency_set(samples_now, FS, frequencies, RPM)
        before = copy.deepcopy(summary)
        handed_in = compare_with_baseline(
            record(samples_now),
            record(samples_then),
            frequencies=frequencies,
            current_summary=summary,
        )
        assert summary == before
        assert handed_in == _declared(two_records, {}, {})

    def test_the_records_are_not_modified(self, two_records):
        frozen = [samples.copy() for samples in two_records]
        for samples in frozen:
            samples.setflags(write=False)
        compare_with_baseline(
            record(frozen[0]),
            record(frozen[1]),
            frequencies=frequencies_at(RPM, "BPFO"),
        )
        assert np.array_equal(frozen[0], two_records[0])
        assert np.array_equal(frozen[1], two_records[1])

    @pytest.mark.parametrize(
        "route",
        [
            {},
            {"bearing_id": "6205", "frequencies": {"BPFO": 100.0}},
            {"num_balls": 9},
            {"bearing_id": "6205", **GEOMETRY_6205},
        ],
        ids=["none", "two", "partial_geometry", "designation_and_geometry"],
    )
    def test_exactly_one_route_is_needed(self, two_records, route):
        samples_now, samples_then = two_records
        with pytest.raises(ValueError) as refusal:
            compare_with_baseline(record(samples_now), record(samples_then), **route)
        assert str(refusal.value) == (
            "compare_with_baseline needs exactly one route to the expected "
            "frequencies: bearing_id, frequencies, or num_balls with "
            "ball_diameter_mm and pitch_diameter_mm."
        )

    def test_the_current_record_needs_a_speed(self, two_records):
        samples_now, samples_then = two_records
        with pytest.raises(ValueError) as refusal:
            compare_with_baseline(
                record(samples_now, rpm=None),
                record(samples_then),
                frequencies=frequencies_at(RPM, "BPFO"),
            )
        assert str(refusal.value) == (
            "compare_with_baseline needs the speed of the current record "
            "(current.rpm): it is the speed the bearing check uses."
        )

    def test_a_line_that_is_not_the_one_the_check_reports_is_refused(self, two_records):
        # A summary of another record handed in as the current one: the line
        # the check reports is not the strongest bin of this record's window.
        samples_now, samples_then = two_records
        frequencies = frequencies_at(RPM, "BPFO")
        other = machine(2.0, 32, {"BPFO": SUPPORTED}, hz={"BPFO": 110.0})
        summary = check_frequency_set(other, FS, frequencies, RPM)
        assert summary["fault_checks"][0]["state"] == "supported"
        with pytest.raises(RuntimeError) as refusal:
            compare_with_baseline(
                record(samples_now),
                record(samples_then),
                frequencies=frequencies,
                current_summary=summary,
            )
        assert str(refusal.value) == (
            "The envelope line read for BPFO lies at 107.500 Hz, the bearing check "
            "reports it at 110.0 Hz: the comparison and the check no longer read "
            "the same spectrum."
        )

    def test_the_module_imports_no_mcp_and_no_store(self):
        source = Path(baseline_lines.__file__).read_text(encoding="utf-8")
        imports = [
            line
            for line in source.splitlines()
            if line.startswith(("import ", "from "))
        ]
        assert not [line for line in imports if "mcp" in line]
        assert [line for line in imports if "asset_ledger" in line] == [
            "from ..asset_ledger.comparability import ("
        ]
        for name in ("LedgerStore", "service", "store", "snapshot"):
            assert not hasattr(baseline_lines, name)

    def test_a_fresh_interpreter_imports_the_module(self):
        # The comparability rules live in the asset history package, which
        # itself imports the bearing check: the import must not go round.
        import subprocess
        import sys

        root = Path(__file__).resolve().parent.parent
        code = (
            "import tests.conftest\n"
            "import predictive_maintenance_mcp.diagnostics.baseline_lines as m\n"
            "print(m.LINE_STATE)\n"
        )
        done = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-2000:]
        assert done.stdout.strip().splitlines()[-1] == LINE_STATE == "supported"


# --- Through the tool ---------------------------------------------------------


def _tool(**arguments):
    """One call of check_bearing_faults (a coroutine), with a mock context."""
    return diagnostics_tools.check_bearing_faults(ctx=AsyncMock(), **arguments)


_ABSENT: Any = object()


def _info(
    signal_id: str,
    samples: int,
    *,
    fs: float = FS,
    unit: Optional[str] = "g",
    rpm: Any = RPM,
    direction: Optional[str] = "horizontal",
    measurement: Any = _ABSENT,
    **overrides: Any,
) -> StoredSignalInfo:
    """The stored metadata of a signal whose companion declares a measurement
    with *rpm* and *direction*; ``measurement=None`` declares none."""
    if measurement is _ABSENT:
        measurement = {
            "asset_id": "P-101",
            "measurement_point_id": "motor_de_h",
            "acquired_at": "2026-08-20T11:42:00+00:00",
            "timezone_declared": True,
            "timestamp_suspect": False,
            "rpm": rpm,
            "load": None,
            "operating_state": None,
            "sensor_id": None,
            "direction": direction,
            "declared_by": "test",
        }
    fields: dict[str, Any] = {
        "signal_id": signal_id,
        "filepath": f"{signal_id}.csv",
        "load_timestamp": "2026-01-01T00:00:00+00:00",
        "shape": [samples],
        "num_samples": samples,
        "sampling_rate": fs,
        "duration_s": samples / fs,
        "size_bytes": 8 * samples,
        "signal_unit": unit,
        "measurement": measurement,
    }
    return StoredSignalInfo(**{**fields, **overrides})


@pytest.fixture
def store(monkeypatch) -> Callable[..., None]:
    """Serve records with chosen metadata as stored signals; the arrays are
    read-only, as the signal store's are."""
    held: dict[str, tuple[np.ndarray, StoredSignalInfo]] = {}

    def put(signal_id: str, samples: np.ndarray, **info: Any) -> None:
        frozen = np.array(samples, dtype=float)
        frozen.setflags(write=False)
        held[signal_id] = (frozen, _info(signal_id, frozen.size, **info))

    def resolve(signal_id: str) -> tuple[np.ndarray, StoredSignalInfo]:
        if signal_id not in held:
            raise ValueError(f"no stored signal {signal_id!r}")
        return held[signal_id]

    monkeypatch.setattr(diagnostics_tools, "resolve_signal", resolve)
    return put


def _dump_without_block(result: BearingFaultsSummary) -> str:
    dump = result.model_dump()
    assert "baseline_comparison" in dump
    del dump["baseline_comparison"]
    return _canonical(dump)


class TestThroughTheTool:
    @pytest.mark.asyncio
    async def test_without_the_parameter_there_is_no_block(self, store):
        store("now", machine(2.0, 40, {"BPFO": SUPPORTED}))
        result = await _tool(
            signal_id="now", rpm=RPM, frequencies=frequencies_at(RPM, "BPFO")
        )
        assert result.baseline_comparison is None

    @pytest.mark.asyncio
    async def test_without_the_parameter_nothing_of_the_comparison_runs(
        self, store, monkeypatch
    ):
        def refuse(*args, **kwargs):
            raise AssertionError("the comparison ran without a baseline")

        for name in (
            "_resolve_baseline",
            "_baseline_comparison",
            "_stored_recording",
            "_compare_with_baseline",
            "stored_rpm",
        ):
            monkeypatch.setattr(diagnostics_tools, name, refuse)
        store("now", machine(2.0, 40, {"BPFO": SUPPORTED}))
        result = await _tool(
            signal_id="now", rpm=RPM, frequencies=frequencies_at(RPM, "BPFO")
        )
        assert result.baseline_comparison is None

    @pytest.mark.asyncio
    async def test_the_typed_block_is_the_comparison_of_the_two_stored_signals(
        self, store
    ):
        now = machine(10.0, 41, {"BPFO": (0.30, 0.15)})
        then = machine(2.0, 42, {"BPFO": (0.15, 0.075)})
        store("now", now)
        store("then", then)
        frequencies = frequencies_at(RPM, "BPFO")
        result = await _tool(
            signal_id="now", rpm=RPM, frequencies=frequencies, baseline_signal_id="then"
        )
        block = result.baseline_comparison
        assert isinstance(block, BearingBaselineComparison)
        assert block.baseline_signal_id == "then"
        # Both stored signals state the machine and the point of _info.
        engine = compare_with_baseline(
            record(now, location="now.csv", **ONE_POINT),
            record(then, location="then.csv", **ONE_POINT),
            frequencies=frequencies,
        )
        assert block.model_dump() == {"baseline_signal_id": "then", **engine.to_dict()}
        assert block.not_compared == ["sensor_id", "operating_state", "load"]
        (row,) = block.lines
        assert block.status == "compared"
        assert (block.length_now_s, block.length_in_baseline_s) == (10.0, 2.0)
        assert block.compared_duration_s == 2.0
        assert row.status == "line_in_both"
        assert row.ratio_db == pytest.approx(6.02, abs=0.2)
        assert block.limitation == (
            "One baseline recording does not show how much this machine varies "
            "when nothing has changed."
        )

    @pytest.mark.asyncio
    async def test_the_baseline_is_read_at_the_speed_it_stores(self, store):
        lines = {"BPFO": SUPPORTED}
        store("now", machine(10.0, 43, lines))
        store("then", machine(10.0, 44, lines, rpm=1530.0), rpm=1530.0)
        result = await _tool(
            signal_id="now",
            rpm=RPM,
            frequencies=frequencies_at(RPM, "BPFO"),
            baseline_signal_id="then",
        )
        block = result.baseline_comparison
        (row,) = block.lines
        assert (block.rpm_now, block.rpm_in_baseline) == (RPM, 1530.0)
        assert row.line_frequency_in_baseline_hz == round(107.73 * 1.02, 3)
        assert row.status == "line_in_both"
        assert row.ratio_db == pytest.approx(0.0, abs=0.2)

    @pytest.mark.asyncio
    async def test_another_speed_is_not_compared(self, store):
        lines = {"BPFO": SUPPORTED}
        store("now", machine(10.0, 45, lines, rpm=1800.0), rpm=1800.0)
        store("then", machine(10.0, 46, lines))
        result = await _tool(
            signal_id="now",
            rpm=1800.0,
            frequencies=frequencies_at(1800.0, "BPFO"),
            baseline_signal_id="then",
        )
        block = result.baseline_comparison
        assert block.status == "not_comparable"
        assert block.lines == []
        assert [(r.record, r.code) for r in block.reasons] == [
            ("current", "rpm_deviation_excluded")
        ]
        assert "1800 vs 1500 rpm, +20%" in block.reasons[0].detail
        text = block.model_dump_json()
        assert not re.search(r"\bratio|\bdb\b|_db\b", text, flags=re.I)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stored",
        [
            {"measurement": None},
            {"rpm": None},
            {"measurement": None, "import_provenance": {"import_id": "i"}},
        ],
        ids=["no_measurement", "measurement_without_rpm", "import_without_speed"],
    )
    async def test_a_baseline_without_a_stored_speed_is_not_comparable(
        self, store, stored
    ):
        lines = {"BPFO": SUPPORTED}
        store("now", machine(2.0, 47, lines))
        store("then", machine(2.0, 48, lines), **stored)
        result = await _tool(
            signal_id="now",
            rpm=RPM,
            frequencies=frequencies_at(RPM, "BPFO"),
            baseline_signal_id="then",
        )
        block = result.baseline_comparison
        assert block.status == "not_comparable"
        assert block.lines == []
        # The speed of the check is not used for the baseline.
        assert block.rpm_now == RPM
        assert block.rpm_in_baseline is None
        assert block.reasons[0].model_dump() == {
            "record": "current",
            "code": "no_rpm_anchor",
            "detail": (
                "rpm 1500 declared but no rpm anchor: the point declares no "
                "nominal_rpm and the reference measurements declare no rpm"
            ),
        }

    @pytest.mark.asyncio
    async def test_the_speed_an_imported_baseline_states_is_used(self, store):
        lines = {"BPFO": SUPPORTED}
        store("now", machine(2.0, 49, lines))
        store(
            "then",
            machine(2.0, 50, lines),
            rpm=None,
            import_provenance={"speed_reference": {"rpm": 1500.0, "source": "nominal"}},
        )
        result = await _tool(
            signal_id="now",
            rpm=RPM,
            frequencies=frequencies_at(RPM, "BPFO"),
            baseline_signal_id="then",
        )
        block = result.baseline_comparison
        assert block.status == "compared"
        assert block.rpm_in_baseline == 1500.0

    @pytest.mark.asyncio
    async def test_the_same_signal_is_refused_before_anything_is_computed(
        self, store, monkeypatch
    ):
        store("now", machine(2.0, 51, {"BPFO": SUPPORTED}))
        monkeypatch.setattr(
            diagnostics_tools,
            "_check_frequency_set",
            lambda **kwargs: pytest.fail("the check ran"),
        )
        with pytest.raises(ValueError) as refusal:
            await _tool(
                signal_id="now",
                rpm=RPM,
                frequencies=frequencies_at(RPM, "BPFO"),
                baseline_signal_id="now",
            )
        assert str(refusal.value) == (
            "baseline_signal_id is the signal being checked ('now'). Pass the id of "
            "another stored recording of the same machine, or leave "
            "baseline_signal_id out to run the check without a baseline."
        )

    @pytest.mark.asyncio
    async def test_an_unknown_baseline_is_refused_as_any_unknown_signal_is(self):
        # The real signal store, with one signal in it.
        repo = get_repository()
        repo.clear_all()
        try:
            repo.insert_decoded(
                [
                    DecodedChannel(
                        signal_id="now",
                        filepath=Path("now.csv"),
                        samples=machine(2.0, 52, {"BPFO": SUPPORTED}),
                        sampling_rate=FS,
                        signal_unit="g",
                        measurement=None,
                        import_provenance={},
                    )
                ]
            )
            arguments = {
                "rpm": RPM,
                "frequencies": frequencies_at(RPM, "BPFO"),
            }
            with pytest.raises(ValueError) as unknown_signal:
                await _tool(signal_id="missing", **arguments)
            with pytest.raises(ValueError) as unknown_baseline:
                await _tool(signal_id="now", baseline_signal_id="missing", **arguments)
            assert str(unknown_baseline.value) == str(unknown_signal.value)
            assert str(unknown_baseline.value).startswith(
                "Signal 'missing' is not in the in-memory repository"
            )
            assert "Currently loaded: ['now']" in str(unknown_baseline.value)
        finally:
            repo.clear_all()

    @pytest.mark.asyncio
    async def test_two_signals_of_the_real_store_are_compared(self):
        # Through the real signal store: unit and sampling rate from the
        # stored signal, speed and direction from its measurement.
        def identity(rpm: float) -> dict[str, Any]:
            return dict(_info("x", 1, rpm=rpm).measurement)

        lines = {"BPFO": SUPPORTED}
        repo = get_repository()
        repo.clear_all()
        try:
            repo.insert_decoded(
                [
                    DecodedChannel(
                        signal_id=signal_id,
                        filepath=Path(f"{signal_id}.csv"),
                        samples=machine(seconds, seed, lines),
                        sampling_rate=FS,
                        signal_unit="g",
                        measurement=identity(RPM),
                        import_provenance={},
                    )
                    for signal_id, seconds, seed in (
                        ("now", 10.0, 53),
                        ("then", 2.0, 54),
                    )
                ]
            )
            result = await _tool(
                signal_id="now",
                rpm=RPM,
                frequencies=frequencies_at(RPM, "BPFO"),
                baseline_signal_id="then",
            )
        finally:
            repo.clear_all()
        block = result.baseline_comparison
        assert block.status == "compared"
        assert (block.unit_now, block.unit_in_baseline) == ("g", "g")
        assert block.lines[0].status == "line_in_both"
        assert block.lines[0].ratio_db == pytest.approx(0.0, abs=0.2)

    @pytest.mark.asyncio
    async def test_a_baseline_the_check_refuses_is_named(self, store, monkeypatch):
        lines = {"BPFO": SUPPORTED}
        store("now", machine(2.0, 55, lines))
        store("then", machine(2.0, 56, lines))

        def refuse(*args, **kwargs):
            raise ValueError("the record is unusable")

        monkeypatch.setattr(baseline_lines, "check_frequency_set", refuse)
        with pytest.raises(ValueError) as refusal:
            await _tool(
                signal_id="now",
                rpm=RPM,
                frequencies=frequencies_at(RPM, "BPFO"),
                baseline_signal_id="then",
            )
        assert str(refusal.value) == (
            "The baseline signal 'then' could not be checked: the record is unusable"
        )

    @pytest.mark.asyncio
    async def test_the_asset_ledger_is_not_read(self, store, monkeypatch):
        def refuse(*args, **kwargs):
            raise AssertionError("the asset ledger was read")

        monkeypatch.setattr(diagnostics_tools, "LedgerStore", refuse)
        monkeypatch.setattr(diagnostics_tools, "resolve_point_context", refuse)
        monkeypatch.setattr(diagnostics_tools, "get_ledger_dir", refuse)
        lines = {"BPFO": SUPPORTED}
        store("now", machine(2.0, 57, lines))
        store("then", machine(2.0, 58, lines))
        result = await _tool(
            signal_id="now",
            rpm=RPM,
            frequencies=frequencies_at(RPM, "BPFO"),
            baseline_signal_id="then",
        )
        assert result.baseline_comparison.status == "compared"


def _measurement(stated: dict[str, Any]) -> dict[str, Any]:
    """The "measurement" object of ``_info`` with the identifiers of *stated*
    only: an identifier *stated* does not hold is left out of the object."""
    identity = dict(_info("x", 1).measurement)
    del identity["asset_id"], identity["measurement_point_id"]
    return {**stated, **identity}


async def _stored_pair(
    store, now: dict[str, Any], then: dict[str, Any], **baseline: Any
) -> BearingFaultsSummary:
    """The check of a stored record of the unchanged machine against a stored
    baseline of it; their "measurement" objects state *now* and *then*."""
    lines = {"BPFO": SUPPORTED}
    store("now", machine(2.0, 80, lines), measurement=_measurement(now))
    stored = {"measurement": _measurement(then), **baseline}
    store("then", machine(2.0, 81, lines), **stored)
    return await _tool(
        signal_id="now",
        rpm=RPM,
        frequencies=frequencies_at(RPM, "BPFO"),
        baseline_signal_id="then",
    )


class TestSameMachineThroughTheTool:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", sorted(ANOTHER))
    async def test_stored_signals_that_state_different_identifiers_are_not_compared(
        self, store, name
    ):
        now, then, reasons = ANOTHER[name]
        result = await _stored_pair(store, now, then)
        block = result.baseline_comparison
        assert block.status == "not_comparable"
        assert block.lines == []
        assert [reason.model_dump() for reason in block.reasons] == [
            dataclasses.asdict(reason) for reason in reasons
        ]
        assert block.compared_duration_s is None
        assert block.amplitude_conversion_factor is None
        assert block.not_compared == list(RULES_NOT_COMPARED)
        text = block.model_dump_json()
        assert not re.search(r"\bratio|\bdb\b|_db\b", text, flags=re.I)
        # The check itself is what it is without a baseline.
        without = await _tool(
            signal_id="now", rpm=RPM, frequencies=frequencies_at(RPM, "BPFO")
        )
        assert _dump_without_block(result) == _dump_without_block(without)

    @pytest.mark.asyncio
    async def test_stored_signals_that_state_one_point_are_compared(self, store):
        block = (await _stored_pair(store, ONE_POINT, ONE_POINT)).baseline_comparison
        assert block.status == "compared"
        assert block.reasons == []
        assert block.lines[0].ratio_db == pytest.approx(0.0, abs=0.2)
        assert block.not_compared == list(RULES_NOT_COMPARED)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", sorted(NOT_STATED))
    async def test_an_identifier_a_stored_signal_does_not_state_is_listed(
        self, store, name
    ):
        now, then, listed = NOT_STATED[name]
        block = (await _stored_pair(store, now, then)).baseline_comparison
        assert block.status == "compared"
        assert block.reasons == []
        assert block.lines[0].ratio_db == pytest.approx(0.0, abs=0.2)
        assert block.not_compared == [*listed, *RULES_NOT_COMPARED]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", [None, "", 7], ids=["null", "empty", "number"])
    async def test_a_stored_value_that_is_no_non_empty_string_states_nothing(
        self, store, value
    ):
        nothing = {"asset_id": value, "measurement_point_id": value}
        other = {"asset_id": "P-102", "measurement_point_id": "motor_nde_h"}
        block = (await _stored_pair(store, other, nothing)).baseline_comparison
        assert block.status == "compared"
        assert block.not_compared == [
            "asset_id",
            "measurement_point_id",
            *RULES_NOT_COMPARED,
        ]

    @pytest.mark.asyncio
    async def test_a_baseline_without_a_measurement_object_states_no_identifier(
        self, store
    ):
        # A channel an import did not bind: no "measurement" object, and the
        # speed in the import's speed_reference. What an import records about
        # itself (import_provenance) states no machine and no point.
        result = await _stored_pair(
            store,
            ONE_POINT,
            {},
            measurement=None,
            import_provenance={
                "import_id": "i",
                "column": 1,
                "speed_reference": {"rpm": "1500", "source": "nominal"},
            },
        )
        block = result.baseline_comparison
        assert block.rpm_in_baseline == 1500.0
        # Without the object the baseline states no direction either, which
        # the rules name; the identifiers give no reason and are listed.
        assert block.status == "not_comparable"
        assert [(reason.record, reason.code) for reason in block.reasons] == [
            ("baseline", "direction_not_declared")
        ]
        assert block.not_compared == [
            "asset_id",
            "measurement_point_id",
            *RULES_NOT_COMPARED,
        ]

    @pytest.mark.asyncio
    async def test_two_signals_of_the_real_store_that_state_different_machines(self):
        # Through the real signal store, as an import stores a bound channel:
        # the identity block of the channel is its "measurement" object.
        def identity(asset: str) -> dict[str, Any]:
            return {**_info("x", 1).measurement, "asset_id": asset}

        lines = {"BPFO": SUPPORTED}
        repo = get_repository()
        repo.clear_all()
        try:
            repo.insert_decoded(
                [
                    DecodedChannel(
                        signal_id=signal_id,
                        filepath=Path(f"{signal_id}.csv"),
                        samples=machine(2.0, seed, lines),
                        sampling_rate=FS,
                        signal_unit="g",
                        measurement=identity(asset),
                        import_provenance={"import_id": "i", "column": seed},
                    )
                    for signal_id, seed, asset in (
                        ("now", 82, "P-101"),
                        ("then", 83, "P-102"),
                    )
                ]
            )
            result = await _tool(
                signal_id="now",
                rpm=RPM,
                frequencies=frequencies_at(RPM, "BPFO"),
                baseline_signal_id="then",
            )
        finally:
            repo.clear_all()
        block = result.baseline_comparison
        assert block.status == "not_comparable"
        assert block.lines == []
        assert [reason.model_dump() for reason in block.reasons] == [
            {
                "record": "current",
                "code": "asset_id_differs",
                "detail": (
                    "asset_id 'P-101' now and 'P-102' in the baseline: the two "
                    "records state different machines."
                ),
            }
        ]


class TestStoredSpeed:
    def test_the_speed_of_the_measurement_comes_first(self):
        info = _info(
            "s",
            1,
            rpm=1480.0,
            import_provenance={"speed_reference": {"rpm": 1500.0, "source": "nominal"}},
        )
        assert stored_rpm(info) == 1480.0

    def test_then_the_speed_an_imported_signal_states(self):
        info = _info(
            "s",
            1,
            measurement=None,
            import_provenance={"speed_reference": {"rpm": 1500, "source": "nominal"}},
        )
        assert stored_rpm(info) == 1500.0
        assert isinstance(stored_rpm(info), float)

    @pytest.mark.parametrize(
        "info",
        [
            _info("s", 1, measurement=None),
            _info("s", 1, rpm=None),
            _info("s", 1, measurement=None, import_provenance={"import_id": "i"}),
            _info(
                "s",
                1,
                measurement=None,
                import_provenance={"speed_reference": "nominal"},
            ),
            _info(
                "s",
                1,
                measurement=None,
                import_provenance={"speed_reference": {"source": "measured"}},
            ),
        ],
        ids=["nothing", "no_rpm", "no_block", "block_is_text", "block_without_rpm"],
    )
    def test_a_signal_that_states_no_speed_has_none(self, info):
        assert stored_rpm(info) is None

    @pytest.mark.parametrize("text", ["1500", "1500.0", "1.5E+3"])
    def test_the_decimal_text_an_import_records_is_a_speed(self, text):
        provenance = {"speed_reference": {"rpm": text, "source": "measured"}}
        info = _info("s", 1, measurement=None, import_provenance=provenance)
        assert stored_rpm(info) == 1500.0
        assert isinstance(stored_rpm(info), float)

    def test_a_text_speed_of_the_measurement_is_not_read(self):
        # Only an import records its speed as text; a companion states a number.
        info = _info("s", 1, rpm="1500")
        assert stored_rpm(info) is None

    @pytest.mark.parametrize(
        "value",
        [
            "fast",
            "",
            "nan",
            "-1500",
            "0",
            True,
            float("nan"),
            float("inf"),
            0.0,
            -1500.0,
        ],
    )
    def test_a_value_that_is_not_a_speed_states_none(self, value):
        provenance = {"speed_reference": {"rpm": value, "source": "nominal"}}
        info = _info("s", 1, measurement=None, import_provenance=provenance)
        assert stored_rpm(info) is None


# --- T6: nothing else changes -------------------------------------------------

#: The three routes of the tool, for a 6205 at the speed of the call.
TOOL_ROUTES: dict[str, Callable[[float], dict[str, Any]]] = {
    "catalog": lambda rpm: {"bearing_id": "6205"},
    "frequencies": lambda rpm: {
        "frequencies": {k: v * rpm / RPM_6205 for k, v in FREQUENCIES_6205.items()}
    },
    "geometry": lambda rpm: dict(GEOMETRY_6205),
}

#: The baseline of every 12 kHz case: an outer-race record of the same
#: machine at the nominal speed. The 2 kHz records are compared with
#: themselves, stored under another id.
_BASELINE_12K = _defect("outer", 0.0, 1)


@pytest.fixture(scope="module")
def case_records() -> dict[str, np.ndarray]:
    return {name: build() for name, (build, _, _) in NO_CHANGE_CASES.items()}


@pytest.fixture(scope="module")
def baseline_12k() -> np.ndarray:
    return _BASELINE_12K()


@pytest.fixture(scope="module")
def seen() -> dict[str, set]:
    """What the no-change cases covered, checked after they ran."""
    return {"outcomes": set(), "statuses": set(), "cases": set(), "too_short": set()}


class TestNothingElseChanges:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", sorted(TOOL_ROUTES))
    @pytest.mark.parametrize("name", sorted(NO_CHANGE_CASES))
    async def test_a_result_is_the_same_with_and_without_a_baseline(
        self, store, case_records, baseline_12k, seen, name, route
    ):
        _, fs, rpm = NO_CHANGE_CASES[name]
        now = case_records[name]
        then, rpm_then = (baseline_12k, RPM_6205) if fs == BEARING_FS else (now, rpm)
        store("now", now, fs=fs, rpm=rpm)
        store("then", then, fs=fs, rpm=rpm_then)
        arguments = {"signal_id": "now", "rpm": rpm, **TOOL_ROUTES[route](rpm)}

        without = await _tool(**arguments)
        with_baseline = await _tool(**arguments, baseline_signal_id="then")

        assert without.baseline_comparison is None
        block = with_baseline.baseline_comparison
        assert block is not None
        # Every other field, value for value.
        assert _dump_without_block(with_baseline) == _dump_without_block(without)
        seen["cases"].add((name, route))
        seen["outcomes"].add((route, without.outcome))
        if block.status == "not_comparable":
            # A record too short for the check to test any frequency.
            assert {reason.code for reason in block.reasons} == {CODE_TOO_SHORT}
            assert {check.state for check in without.fault_checks} == {"not_testable"}
            seen["too_short"].add(name)
            return
        # The two records have one length: each is compared whole.
        assert block.compared_duration_s == block.length_now_s
        assert block.compared_duration_statement is None

        # The block agrees with the check, row for row: the same labels, the
        # same line tested, the state of the check on this record, and a line
        # exactly where that state is supported.
        assert [row.label for row in block.lines] == [
            check.fault_type for check in without.fault_checks
        ]
        for row, check in zip(block.lines, without.fault_checks):
            assert row.compared_state_now == check.state
            assert row.line_frequency_now_hz == check.line_frequency_hz
            assert (row.amplitude_now is not None) == (check.state == LINE_STATE)
            assert (row.amplitude_in_baseline is not None) == (
                row.compared_state_in_baseline == LINE_STATE
            )
        # And with the check of the baseline itself, at its own speed.
        alone = await _tool(
            signal_id="then", rpm=rpm_then, **TOOL_ROUTES[route](rpm_then)
        )
        assert [row.compared_state_in_baseline for row in block.lines] == [
            check.state for check in alone.fault_checks
        ]
        assert [row.line_frequency_in_baseline_hz for row in block.lines] == [
            check.line_frequency_hz for check in alone.fault_checks
        ]

        seen["statuses"].update(row.status for row in block.lines)

    def test_the_cases_cover_every_outcome_and_every_status(self, seen):
        # Runs after the cases above (same class, later in the file).
        if len(seen["cases"]) < len(NO_CHANGE_CASES) * len(TOOL_ROUTES):
            pytest.skip("the no-change cases were not all selected")
        for route in TOOL_ROUTES:
            assert {
                outcome
                for seen_route, outcome in seen["outcomes"]
                if seen_route == route
            } == BEARING_OUTCOMES
        assert seen["statuses"] == set(LINE_STATUSES)
        # Only the one-second record of the speed check is too short.
        assert seen["too_short"] <= {"speed_too_short"}

    def test_a_catalog_check_and_its_comparison_read_the_same_states(
        self, case_records, baseline_12k
    ):
        # Engine to engine, without the tool: the comparison runs the check
        # it is given no summary of, and reads the states that check reads.
        now = case_records["combined_snr+0_seed0"]
        declared = {"sampling_rate": BEARING_FS, "rpm": RPM_6205}
        result = compare_with_baseline(
            record(now, **declared), record(baseline_12k, **declared), bearing_id="6205"
        )
        for samples, states in (
            (now, [row.compared_state_now for row in result.lines]),
            (baseline_12k, [row.compared_state_in_baseline for row in result.lines]),
        ):
            summary = check_all_bearing_faults(samples, BEARING_FS, "6205", RPM_6205)
            assert states == [check["state"] for check in summary["fault_checks"]]


# --- The typed model and the wording ------------------------------------------

#: Words no text of the block may hold, and close relatives. "worse" also
#: covers "worsening".
FORBIDDEN_WORDS = (
    "increase",
    "decrease",
    "worse",
    "worsening",
    "better",
    "trend",
    "stable",
    "degrad",
    "deteriorat",
    "damage",
    "fault",
    "defect",
    "alarm",
    "healthy",
    "health",
    "sever",
    "warning",
    "critical",
)


#: The one state of the bearing check whose own name holds such a word as a
#: part of another ("not_te-stable"). A row carries it as the value of
#: compared_state_now and compared_state_in_baseline, where it is the check's
#: vocabulary; no sentence and no description spells it.
STATE_NAME = "not_testable"


def _forbidden_in(text: str) -> list[str]:
    lowered = text.lower()
    return [word for word in FORBIDDEN_WORDS if word in lowered]


def _descriptions(model) -> dict[str, str]:
    return {name: field.description for name, field in model.model_fields.items()}


class TestModelAndWording:
    def test_the_models_carry_the_modules_fields_and_descriptions(self):
        block = _descriptions(BearingBaselineComparison)
        assert block.pop("baseline_signal_id") == (
            "The stored signal the current record was compared with."
        )
        assert block == FIELD_DESCRIPTIONS
        assert _descriptions(BearingBaselineLine) == LINE_FIELD_DESCRIPTIONS
        assert _descriptions(BearingBaselineReason) == REASON_FIELD_DESCRIPTIONS
        for result_type, described in (
            (BaselineComparison, FIELD_DESCRIPTIONS),
            (BaselineLine, LINE_FIELD_DESCRIPTIONS),
            (ComparabilityReason, REASON_FIELD_DESCRIPTIONS),
        ):
            assert [f.name for f in dataclasses.fields(result_type)] == list(described)

    def test_the_statuses_of_the_model_are_the_modules(self):
        fields = BearingBaselineComparison.model_fields
        assert set(fields["status"].annotation.__args__) == set(BLOCK_STATUSES)
        row_fields = BearingBaselineLine.model_fields
        assert set(row_fields["status"].annotation.__args__) == set(LINE_STATUSES)
        assert BLOCK_STATUSES == ("compared", "not_comparable")
        assert LINE_STATUSES == (
            "line_in_both",
            "line_only_now",
            "line_only_in_baseline",
            "no_line_in_either",
        )

    def test_the_field_of_the_summary_is_optional_and_absent_by_default(self):
        field = BearingFaultsSummary.model_fields["baseline_comparison"]
        assert field.default is None
        assert not field.is_required()
        assert "threshold" in field.description

    def test_the_fixed_sentence(self):
        assert LIMITATION == (
            "One baseline recording does not show how much this machine varies "
            "when nothing has changed."
        )

    def test_the_descriptions_name_the_codes_and_what_the_list_can_hold(self):
        assert (CODE_ASSET_DIFFERS, CODE_POINT_DIFFERS, CODE_TOO_SHORT) == (
            "asset_id_differs",
            "measurement_point_id_differs",
            "compared_duration_too_short",
        )
        for code in (CODE_ASSET_DIFFERS, CODE_POINT_DIFFERS, CODE_TOO_SHORT):
            assert f"`{code}`" in REASON_FIELD_DESCRIPTIONS["code"]
            assert f"`{code}`" in REASON_FIELD_DESCRIPTIONS["detail"]
        assert FIELD_DESCRIPTIONS["not_compared"] == (
            "Declarations that were not compared because one record or both do not "
            "state them (asset_id, measurement_point_id, sensor_id, operating_state, "
            "load). That is not counted as a difference, and nothing here checked "
            "it. With asset_id or measurement_point_id in the list, that both "
            "records come from the same machine, or from the same measurement point, "
            "is the caller's statement only."
        )

    def test_no_description_holds_a_word_about_the_machine(self):
        texts = [
            *FIELD_DESCRIPTIONS.values(),
            *LINE_FIELD_DESCRIPTIONS.values(),
            *REASON_FIELD_DESCRIPTIONS.values(),
            *_descriptions(BearingBaselineComparison).values(),
            *_descriptions(BearingBaselineLine).values(),
            *_descriptions(BearingBaselineReason).values(),
            BearingFaultsSummary.model_fields["baseline_comparison"].description,
            LIMITATION,
        ]
        for text in texts:
            assert _forbidden_in(text) == [], text
            assert text.isascii(), text
            assert "\u2014" not in text and "\u2013" not in text

    def test_no_field_name_holds_such_a_word(self):
        for model in (
            BearingBaselineComparison,
            BearingBaselineLine,
            BearingBaselineReason,
        ):
            for name in model.model_fields:
                assert _forbidden_in(name) == [], name

    def test_no_serialized_block_holds_such_a_word(self, two_records):
        mixed = {"X": (0.2, 0.1), "BPFO": (0.3, 0.15)}
        mixed_hz = {"X": 10.0, "BPFO": ON_BIN_HZ}
        blocks = [
            # The four statuses, a lower bound, a unit conversion.
            compare_with_baseline(
                record(machine(10.0, 10, {"BPFO": (0.2, 0.1), "BPFI": (0.15, 0.08)})),
                record(machine(10.0, 11, {"BPFO": (0.2, 0.1), "X": (0.15, 0.08)})),
                frequencies=frequencies_at(RPM),
            ),
            compare_with_baseline(
                record(
                    machine(
                        10.0,
                        14,
                        {"BPFO": (0.2, 0.1)},
                        hz={"BPFO": ON_BIN_HZ},
                        extra=((ON_BIN_HZ + 0.2, 0.18, math.pi),),
                    )
                ),
                record(machine(10.0, 15, {"BPFO": (0.2, 0.1)}, hz={"BPFO": ON_BIN_HZ})),
                frequencies={"BPFO": ON_BIN_HZ},
            ),
            _declared(two_records, {"signal_unit": "m/s2"}, {}),
            # A frequency the record cannot test beside one it can, then a
            # compared duration too short for the check, with two lengths.
            compare_with_baseline(
                record(machine(0.5, 72, mixed, hz=mixed_hz)),
                record(machine(0.5, 73, mixed, hz=mixed_hz)),
                frequencies=mixed_hz,
            ),
            compare_with_baseline(
                record(machine(10.0, 70, {"X": (0.3, 0.15)}, hz={"X": 10.0})),
                record(machine(0.5, 71, {"X": (0.3, 0.15)}, hz={"X": 10.0})),
                frequencies={"X": 10.0},
            ),
            # Two lengths, compared.
            _unchanged(10.0, 2.0),
            # Every case that is not comparable.
            *(
                _declared(two_records, now, then)
                for now, then, _, _, _ in NOT_COMPARABLE.values()
            ),
            # Another machine, another measurement point, both; and every
            # case of an identifier that is not stated.
            *(_declared(two_records, now, then) for now, then, _ in ANOTHER.values()),
            *(
                _declared(two_records, now, then)
                for now, then, _ in NOT_STATED.values()
            ),
        ]
        statuses = {row.status for block in blocks for row in block.lines}
        assert statuses == set(LINE_STATUSES)
        states = {row.compared_state_now for block in blocks for row in block.lines}
        assert STATE_NAME in states
        codes = {r.code for block in blocks for r in block.reasons}
        assert {CODE_ASSET_DIFFERS, CODE_POINT_DIFFERS, CODE_TOO_SHORT} <= codes
        assert any(block.compared_duration_statement for block in blocks)
        for block in blocks:
            for reason in block.reasons:
                if reason.code in (CODE_ASSET_DIFFERS, CODE_POINT_DIFFERS):
                    assert reason.detail.isascii(), reason.detail
                    assert _forbidden_in(reason.detail) == [], reason.detail
                    assert "\u2014" not in reason.detail
                    assert "\u2013" not in reason.detail
        for block in blocks:
            plain = block.to_dict()
            for row in plain["lines"]:
                # The state of the check, in the check's own vocabulary.
                for key in ("compared_state_now", "compared_state_in_baseline"):
                    assert _forbidden_in(row.pop(key)) in ([], ["stable"])
            text = serialized(plain)
            assert _forbidden_in(text) == [], text
            for row in block.lines:
                assert row.statement.isascii()
                assert _forbidden_in(row.statement) == []
            assert block.limitation == LIMITATION

    def test_the_rules_own_text_for_a_missing_speed_is_the_one_left_out(self):
        # The one text of the rules that holds such a word is the second code
        # for a baseline without a speed, which the comparison does not keep
        # (the first code names the same missing value).
        alone = comparability.assess_measurement_comparability(
            baseline_lines._declaration(record(np.zeros(8), rpm=None))
        )
        (entry,) = [
            q for q in alone["qualifications"] if q["code"] == "rpm_not_declared"
        ]
        assert _forbidden_in(entry["detail"]) == ["trend"]
        assert baseline_lines._REPORTED_BY_FIRST_GRADING == "rpm_not_declared"

    def test_the_tool_text_stays_within_its_budget(self):
        doc = inspect.getdoc(diagnostics_tools.check_bearing_faults)
        (entry,) = re.findall(
            r"^    baseline_signal_id: .*?(?=\n\n)", doc, flags=re.M | re.S
        )
        added = " ".join(entry.split())
        assert added == (
            "baseline_signal_id: Stored baseline record of the same machine; adds "
            "baseline_comparison."
        )
        assert len(added) <= 120
        # Nothing else in the description names the baseline.
        assert doc.count("baseline") == entry.count("baseline") == 3
        assert _forbidden_in(added) == []
        parameter = inspect.signature(
            diagnostics_tools.check_bearing_faults
        ).parameters["baseline_signal_id"]
        assert parameter.default is None

    def test_diagnose_vibration_is_untouched(self):
        tool = diagnostics_tools.diagnose_vibration
        assert "baseline_signal_id" not in inspect.signature(tool).parameters
        assert "baseline_signal_id" not in inspect.getdoc(tool)
        assert "baseline_comparison" not in inspect.getdoc(tool)
