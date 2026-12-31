"""Known defects of the signal chain, held as strict tripwires.

Three properties of the chain the diagnostic tools share that the shipped
engine violates, each on a signal whose content is known by construction
(the signals of ``tests/test_signal_chain_known_answers.py``). On the
constructions below:

- a recording with no bearing defect, whose source strikes three times per
  shaft turn, leaves every bearing line unsupported when the declared shaft
  speed is 2 % off;
- the envelope line of one modulation reads the same amplitude on a 1 s and
  on a 10 s record;
- a velocity sine at either end of the ISO 20816-3 evaluation band loses no
  more than the ISO 2954 band limit allows.

Rules this module follows:

- Every expectation comes from how the signal was built or from a closed form
  stated beside it, never from what the engine returns, and every random
  source is seeded (the seed range of the known-answer module, 84000 to
  84999, used by no other test).
- Each property is a ``pytest.mark.xfail(strict=True, raises=AssertionError)``
  tripwire whose reason starts with ``audit-known-defect:``, so the weekly
  audit lists it. When the defect is fixed the tripwire XPASSes, which fails
  the strict run. The tripwire is then converted into a normal test that
  asserts the correct behaviour positively: what the fixed engine must
  report on the same signal, stated as a value or a state the construction
  fixes. Removing the marker and leaving the body unchanged is not enough:
  each body only says that the wrong reading is gone, and a result that is
  wrong in another way would pass it. The docstring of a tripwire names what
  its converted test asserts.
- Beside each tripwire, unmarked controls show that its precondition holds
  today and that its predicate can be satisfied, so the tripwire fails for
  the stated reason and not for a broken setup. The controls must keep
  passing, also once the defect is fixed, except the one test named
  ``today``, which states the scaling the envelope defect consists of and is
  removed when that tripwire is converted.
- A precondition checked inside a tripwire goes through :func:`require`,
  which a ``raises=AssertionError`` tripwire cannot absorb as its expected
  failure.
"""

import numpy as np
import pytest

from test_signal_chain_known_answers import (
    BD_6203,
    BEARING_FS,
    BEARING_SEEDS,
    DECLARED_RPM,
    MODULATION_HZ,
    OUTER_RACE_SEEDS,
    PD_6203,
    TRUE_SPEED_SEED_OFFSET,
    Z_6203,
    check_6203,
    envelope_line,
    outer_race_impact_records,
    severity_reading,
    states_outside_the_known_set,
    supported_by_record,
    three_per_turn_records,
)
from tools.audit.report import KNOWN_DEFECT_PREFIX


def known_defect(short_id: str, text: str) -> str:
    """The xfail reason the weekly audit lists: ``audit-known-defect: <id>: <text>``."""
    return f"{KNOWN_DEFECT_PREFIX} {short_id}: {text}"


def require(condition: bool, message: str) -> None:
    """A precondition of a test, reported as a failure even inside a tripwire.

    ``pytest.fail`` raises ``Failed``, not ``AssertionError``, so a strict
    tripwire marked ``raises=AssertionError`` cannot absorb a broken setup as
    its expected failure.
    """
    if not condition:
        pytest.fail(message, pytrace=False)


DECLARED_SPEED_DEFECT = known_defect(
    "bearing-check-trusts-declared-speed",
    "when the declared shaft speed is 2 % below the true one, the bearing check no "
    "longer recognizes a source that strikes three times per shaft turn as a shaft "
    "order and reports the line at the outer-race characteristic frequency as "
    "supported, on a recording with no bearing defect",
)
ENVELOPE_LENGTH_DEFECT = known_defect(
    "envelope-amplitude-scales-with-record-length",
    "the envelope spectrum reports the line of one and the same modulation ten times "
    "larger on a 10 s record than on a 1 s record, so envelope amplitudes of records "
    "of different length cannot be compared",
)
BAND_EDGE_DEFECT = known_defect(
    "iso-band-edge-gain",
    "a velocity component at 10 Hz or at 1000 Hz, the two ends of the ISO 20816-3 "
    "evaluation band, is read 6 dB down, at about half its RMS; the band limit of "
    "ISO 2954 is 3 dB down at those points with a tolerance of 2 dB",
)


# ---------------------------------------------------------------------------
# Bearing check with a slightly wrong declared speed
# ---------------------------------------------------------------------------

#: True shaft speed of the misdeclared sweep: 2 % above the declared speed,
#: an error of the size a nameplate speed carries when the load is not the
#: rated one.
TRUE_RPM_WHEN_MISDECLARED = 1.02 * DECLARED_RPM

#: Seed offset of the misdeclared sweep (the true-speed sweep uses 0 to 9).
MISDECLARED_SEED_OFFSET = 100

#: Seed offset of the outer-race sweep on the 6203 (the outer-race sweep of
#: the known-answer module uses 200 to 204).
OUTER_RACE_SEED_OFFSET = 300

#: Half-width, as a fraction of the declared shaft frequency, of the window
#: in which the record's own shaft line is looked for.
SHAFT_LINE_SEARCH_FRACTION = 0.03


def strongest_bin_near(
    signal: np.ndarray, fs: float, centre_hz: float, fraction: float
) -> float:
    """Frequency (Hz) of the strongest raw-spectrum bin near ``centre_hz``.

    Plain ``numpy.fft`` on the unwindowed record, within ``fraction`` of
    ``centre_hz``: independent of the engine under test.
    """
    freqs = np.fft.rfftfreq(len(signal), 1.0 / fs)
    spectrum = np.abs(np.fft.rfft(signal))
    near = np.abs(freqs - centre_hz) <= fraction * centre_hz
    return float(freqs[near][np.argmax(spectrum[near])])


def shaft_lines_off_true_speed(records: list[np.ndarray]) -> dict[int, float]:
    """Records whose shaft line is not within one bin of the true shaft speed.

    By index of the record, with the frequency found. The line is looked for
    around the DECLARED shaft frequency, as someone holding only the record
    and the declared speed would.
    """
    true_shaft_hz = TRUE_RPM_WHEN_MISDECLARED / 60.0
    off = {}
    for i, signal in enumerate(records):
        bin_hz = BEARING_FS / len(signal)
        found = strongest_bin_near(
            signal, BEARING_FS, DECLARED_RPM / 60.0, SHAFT_LINE_SEARCH_FRACTION
        )
        if abs(found - true_shaft_hz) > bin_hz:
            off[i] = found
    return off


@pytest.fixture(scope="module")
def true_speed_checks() -> list[dict]:
    """The 6203 check of ten records whose true speed is the declared one."""
    return [
        check_6203(signal)
        for signal in three_per_turn_records(TRUE_SPEED_SEED_OFFSET, DECLARED_RPM)
    ]


@pytest.fixture(scope="module")
def outer_race_checks() -> list[dict]:
    """The 6203 check of five outer-race impact records at the true speed.

    The tripwire's own construction with a bearing line in it: the same
    generator, bearing, sampling rate, record length, noise and declared
    speed, with the true speed equal to the declared one and the impacts at
    the 6203's outer-race rate, 3.053 per shaft turn, in place of 3.
    """
    return [
        check_6203(signal)
        for signal in outer_race_impact_records(
            Z_6203, BD_6203, PD_6203, OUTER_RACE_SEED_OFFSET
        )
    ]


@pytest.fixture(scope="module")
def misdeclared_records() -> list[np.ndarray]:
    """Ten records whose true shaft speed is 2 % above the declared one."""
    return three_per_turn_records(MISDECLARED_SEED_OFFSET, TRUE_RPM_WHEN_MISDECLARED)


@pytest.fixture(scope="module")
def misdeclared_checks(misdeclared_records) -> list[dict]:
    """The 6203 check of the misdeclared records at the declared speed."""
    return [check_6203(signal) for signal in misdeclared_records]


def outer_race_line_alone_is_supported(checks: list[dict]) -> bool:
    """True when the outer-race line, and no other, is supported on each of
    the ``OUTER_RACE_SEEDS`` records of the outer-race sweep."""
    return supported_by_record(checks) == {i: ["BPFO"] for i in range(OUTER_RACE_SEEDS)}


class TestBearingCheckWithAMisdeclaredSpeed:
    """A source striking three times per shaft turn is a shaft order at any
    speed. With the true speed 2 % above the declared 1500 rpm its line
    lies at 76.5 Hz, 0.2 % from the 6203's outer-race frequency at the
    declared speed (76.3 Hz) and 2 % from the third declared shaft order
    (75 Hz)."""

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=DECLARED_SPEED_DEFECT)
    def test_no_bearing_line_is_supported_when_the_declared_speed_is_slightly_off(
        self,
        true_speed_checks,
        outer_race_checks,
        misdeclared_records,
        misdeclared_checks,
    ):
        """On a recording that contains no bearing defect, no line at a
        bearing characteristic frequency may be reported as supported
        because the declared speed is slightly off. The property is read on
        the per-check ``state`` that ``check_all_bearing_faults`` returns,
        the field every surface built on the check repeats: a result that
        still carries a ``supported`` check does not meet it, whatever the
        claim around it says.

        The preconditions leave the declared speed as the only cause. At
        the true speed the same check, on the same construction, reports
        the outer-race line of an outer-race impact train as supported and
        no line of the three-per-turn source, and it returns no state
        outside the known ones. A check that no longer reported
        ``supported`` at all, or reported it under another name, fails them
        and cannot pass here.

        When the defect is fixed, the converted test asserts positively the
        state and the reason the fixed check gives the line at 76.5 Hz on
        each of the ten records (at the true speed a line at a shaft order
        reads ``unconfirmed``, ``line_at_shaft_order``), not only that no
        line is ``supported``, and keeps the preconditions."""
        at_true_speed = supported_by_record(true_speed_checks)
        require(
            not at_true_speed,
            f"a bearing line is supported at the true speed: {at_true_speed}",
        )
        require(
            outer_race_line_alone_is_supported(outer_race_checks),
            "at the true speed the outer-race line of an outer-race impact train "
            "is not the one supported line of every record: "
            f"{supported_by_record(outer_race_checks)}",
        )
        unknown = states_outside_the_known_set(
            true_speed_checks + outer_race_checks + misdeclared_checks
        )
        require(not unknown, f"states outside the known set: {unknown}")
        off = shaft_lines_off_true_speed(misdeclared_records)
        require(not off, f"the shaft line is not at the true speed: {off}")

        supported = supported_by_record(misdeclared_checks)

        assert not supported, (
            f"a bearing line is supported on {len(supported)} of {BEARING_SEEDS} "
            f"records with no bearing defect: {supported}"
        )

    def test_control_no_bearing_line_is_supported_at_the_true_speed(
        self, true_speed_checks
    ):
        """The tripwire's predicate holds on the same source when the
        declared speed is the true one."""
        assert not supported_by_record(true_speed_checks)

    def test_control_an_outer_race_line_is_supported_at_the_true_speed(
        self, outer_race_checks
    ):
        """The check reports ``supported`` on the tripwire's own
        construction when the record holds a bearing line: impacts at the
        6203's outer-race rate, Z/2 (1 - Bd/Pd) = 3.053 per shaft turn, at
        the declared speed give a line at 76.3 Hz, 1.3 Hz above the third
        shaft order, and its harmonics, none of them in the window of
        another bearing line (inner race 117.5 to 129.9 Hz, rolling element
        94.7 to 104.7 Hz, cage 9.1 to 10.0 Hz). ``supported`` describes that
        line, not the condition of a bearing. A fix of the defect that gave
        this up, for example by treating every line within 2 % of a shaft
        order as one, fails here and in the tripwire's precondition and
        does not pass the tripwire."""
        assert outer_race_line_alone_is_supported(
            outer_race_checks
        ), supported_by_record(outer_race_checks)

    def test_control_every_state_is_one_of_the_known_states(
        self, true_speed_checks, outer_race_checks, misdeclared_checks
    ):
        """The tripwire compares each state with ``supported``, so a state
        it does not know would be read as not supported."""
        assert not states_outside_the_known_set(
            true_speed_checks + outer_race_checks + misdeclared_checks
        )

    def test_control_the_shaft_line_of_each_record_lies_at_the_true_speed(
        self, misdeclared_records
    ):
        """Each record carries its true shaft speed: the strongest raw
        spectrum bin within 3 % of the declared shaft frequency lies within
        one bin of the true one, 2 % away from the declared."""
        assert not shaft_lines_off_true_speed(misdeclared_records)

    def test_control_only_the_outer_race_can_be_supported(self, misdeclared_checks):
        """Of the four fault frequencies of the 6203 only the outer race's
        has the source's line in its window, so no other bearing line is
        supported on any of the ten records. Still true once the defect is
        fixed."""
        others = {
            i: [
                c["fault_type"]
                for c in result["fault_checks"]
                if c["fault_type"] != "BPFO" and c["state"] == "supported"
            ]
            for i, result in enumerate(misdeclared_checks)
        }

        assert len(misdeclared_checks) == BEARING_SEEDS
        assert not any(others.values()), others


# ---------------------------------------------------------------------------
# Envelope amplitude across record lengths
# ---------------------------------------------------------------------------

#: Modulation depth of the carrier, and the two record lengths compared (s).
DEPTH = 0.5
RECORD_SECONDS = (1.0, 10.0)

#: Relative difference tolerated between two readings of the same amplitude.
SAME_AMPLITUDE_REL = 0.05


def same_amplitude(first: float, second: float) -> bool:
    """True when two readings of one amplitude agree within 5 %."""
    return abs(first - second) <= SAME_AMPLITUDE_REL * max(first, second)


class TestEnvelopeAmplitudeAcrossRecordLengths:
    """The same carrier with the same 100 Hz modulation of depth 0.5,
    recorded for 1 s and for 10 s."""

    @pytest.mark.xfail(
        strict=True, raises=AssertionError, reason=ENVELOPE_LENGTH_DEFECT
    )
    def test_the_same_modulation_reads_the_same_amplitude_at_both_lengths(self):
        """The modulation is the same, so its reported amplitude should not
        depend on how long the record is. Read on the spectrum that
        ``envelope_analysis_arrays`` returns, the one the bearing check and
        the envelope tools report their line amplitudes from.

        When the defect is fixed, the converted test must assert the
        absolute amplitude of the line at both lengths: the modulation
        depth times the carrier amplitude, 0.5 x 1 = 0.5 here, in the unit
        of the signal. Agreement between the two lengths alone would also
        hold for a spectrum that is wrong by one constant factor."""
        short, long = (envelope_line(DEPTH, seconds) for seconds in RECORD_SECONDS)
        for line in (short, long):
            require(
                abs(line.frequency_hz - MODULATION_HZ) <= line.bin_hz,
                f"the envelope line was found at {line.frequency_hz} Hz, not at "
                f"{MODULATION_HZ} Hz, on the record of {line.samples} samples",
            )

        assert same_amplitude(short.amplitude, long.amplitude), (
            f"envelope line at {MODULATION_HZ:g} Hz: {short.amplitude:.1f} on the "
            f"1 s record, {long.amplitude:.1f} on the 10 s record, ratio "
            f"{long.amplitude / short.amplitude:.2f}"
        )

    @pytest.mark.parametrize("seconds", RECORD_SECONDS)
    def test_control_the_line_is_found_at_the_modulation_frequency(self, seconds):
        line = envelope_line(DEPTH, seconds)

        assert abs(line.frequency_hz - MODULATION_HZ) <= line.bin_hz

    def test_today_the_line_grows_with_the_sample_count(self):
        """Why the tripwire fails today, and that its predicate can hold. The
        Hann-windowed spectrum of ``depth x sin`` over N samples holds a line
        of ``depth x N / 4`` (window mean 1/2, half of the sine on the
        positive frequencies), so four times the line over N is the depth at
        any record length. Removed when the tripwire is converted, once the
        reported amplitude no longer depends on N."""
        short, long = (
            4.0 * line.amplitude / line.samples
            for line in (envelope_line(DEPTH, seconds) for seconds in RECORD_SECONDS)
        )

        assert same_amplitude(short, long)
        assert short == pytest.approx(DEPTH, rel=0.02)
        assert long == pytest.approx(DEPTH, rel=0.02)


# ---------------------------------------------------------------------------
# ISO 20816-3 band ends
# ---------------------------------------------------------------------------

#: The two ends of the band ISO 20816-3 names for broad-band severity (Hz).
BAND_ENDS_HZ = (10.0, 1000.0)

#: Lowest reading (mm/s) accepted for a 1 mm/s sine at a band end. ISO 2954
#: gives the band limit of a 10 to 1000 Hz severity instrument as 3 dB down
#: at 10 Hz and at 1000 Hz, with a tolerance of 2 dB there, so a conforming
#: reading is at most 5 dB down: 10^(-5/20) = 0.562. A response that is flat
#: over the band, as ISO 20816-3 asks, reads higher and meets the bar too.
BAND_END_FLOOR_MM_S = 0.562

#: A frequency in the middle of the band, on a logarithmic scale (Hz).
MID_BAND_HZ = 100.0


class TestSeverityBandEnds:
    """A velocity sine of 1.000 mm/s RMS at each end of the evaluation band.
    The band includes its ends, so a component there counts towards the
    severity value."""

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=BAND_EDGE_DEFECT)
    def test_a_sine_at_a_band_end_loses_no_more_than_5_db(self):
        """When the defect is fixed, the converted test asserts the reading
        at each band end against the gain the adopted response has there
        (0.708 for a band limit 3 dB down at the band ends, 1.000 for a
        response flat over the whole band), within a stated tolerance, not
        only that it is above the floor."""
        mid_band = severity_reading(MID_BAND_HZ)
        require(
            abs(mid_band - 1.0) <= 0.01,
            f"a 1 mm/s sine at {MID_BAND_HZ:g} Hz reads {mid_band} mm/s",
        )

        readings = {freq_hz: severity_reading(freq_hz) for freq_hz in BAND_ENDS_HZ}
        low = {f: r for f, r in readings.items() if r < BAND_END_FLOOR_MM_S}

        assert not low, (
            f"a 1 mm/s sine reads below {BAND_END_FLOOR_MM_S} mm/s at a band end "
            f"(Hz: mm/s): {low}"
        )

    def test_control_a_sine_at_mid_band_is_read_at_its_rms(self):
        """The same sine at 100 Hz reads 1.000 mm/s within 1 %, which meets
        the tripwire's bar."""
        reading = severity_reading(MID_BAND_HZ)

        assert reading == pytest.approx(1.0, rel=0.01)
        assert reading >= BAND_END_FLOOR_MM_S

    @pytest.mark.parametrize("freq_hz", BAND_ENDS_HZ)
    def test_control_a_sine_at_a_band_end_is_read_no_higher_than_its_rms(self, freq_hz):
        """A band-limited reading of one component never exceeds the
        component, so the tripwire can fail only through a loss at the band
        end. Still true once the defect is fixed."""
        assert 0.0 < severity_reading(freq_hz) <= 1.01
