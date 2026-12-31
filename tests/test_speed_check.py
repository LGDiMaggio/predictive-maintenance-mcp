"""The declared-speed check on records whose content is known by construction.

Every record is built here from stated components: sinusoids at stated
frequencies plus seeded white noise. What a test expects follows from how the
record was built (which lines it holds and where), never from what the check
returns. The default record is 10 s at 2 kHz, so one frequency bin is 0.1 Hz,
and the default declared speed is 1500 rpm, a shaft frequency of 25 Hz: one
bin is 0.4 % of the shaft frequency and the default 5 % search covers 23.75 to
26.25 Hz.
"""

from pathlib import Path

import numpy as np
import pytest

from predictive_maintenance_mcp.diagnostics import speed_check
from predictive_maintenance_mcp.diagnostics.speed_check import (
    DECLARED_SOURCES,
    FIELD_DESCRIPTIONS,
    STATUSES,
    check_declared_speed,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

FS = 2000.0
DECLARED_RPM = 1500.0
DECLARED_HZ = DECLARED_RPM / 60.0
DURATION_S = 10.0
BIN_HZ = 1.0 / DURATION_S
#: A seed range no other test uses.
SEED = 77_000

DOCUMENTED_FIELDS = {
    "status",
    "declared_rpm",
    "declared_source",
    "estimated_rpm",
    "deviation_pct",
    "resolution_pct",
    "search_tolerance_pct",
    "confirming_harmonics",
    "statement",
}


def _record(components, duration_s=DURATION_S, noise=0.05, seed=SEED):
    """Sum of sinusoids [(amplitude, frequency_hz)] plus seeded white noise."""
    t = np.arange(int(round(duration_s * FS))) / FS
    x = np.zeros_like(t)
    for amplitude, frequency in components:
        x += amplitude * np.sin(2 * np.pi * frequency * t)
    return x + noise * np.random.default_rng(seed).standard_normal(t.size)


#: One record per status: (components, duration_s, declared_rpm).
SCENARIOS = {
    # A shaft line at the declared 25 Hz and its second harmonic.
    "consistent": ([(1.0, 25.0), (0.3, 50.0)], DURATION_S, DECLARED_RPM),
    # The same pattern 2 % above the declared speed: five bins away.
    "deviates": ([(1.0, 25.5), (0.3, 51.0)], DURATION_S, DECLARED_RPM),
    # A lone line two bins above the declared shaft frequency: no harmonics.
    "unconfirmed": ([(1.0, 25.2)], DURATION_S, DECLARED_RPM),
    # Two lines ten bins apart, both inside the search window.
    "ambiguous": ([(1.0, 24.6), (0.8, 25.6)], DURATION_S, DECLARED_RPM),
    # Noise only.
    "not_observed": ([], DURATION_S, DECLARED_RPM),
}


def _check_scenario(name, **kwargs):
    components, duration_s, declared_rpm = SCENARIOS[name]
    return check_declared_speed(
        _record(components, duration_s), FS, declared_rpm, **kwargs
    )


def test_the_module_under_test_is_the_one_in_this_checkout():
    expected = REPO_ROOT / "src" / "diagnostics" / "speed_check.py"
    assert Path(speed_check.__file__).resolve() == expected.resolve()


class TestStatuses:
    def test_a_shaft_line_with_a_second_harmonic_at_the_declared_speed(self):
        r = _check_scenario("consistent")
        assert r["status"] == "consistent"
        assert r["estimated_rpm"] == pytest.approx(DECLARED_RPM, abs=60 * BIN_HZ)
        assert abs(r["deviation_pct"]) <= r["resolution_pct"]
        assert r["confirming_harmonics"] == [2]

    def test_a_shaft_line_two_percent_above_the_declared_speed_deviates(self):
        r = _check_scenario("deviates")
        assert r["status"] == "deviates"
        assert r["deviation_pct"] == pytest.approx(2.0, abs=0.05)
        assert r["confirming_harmonics"] == [2]

    @pytest.mark.parametrize("true_hz", [25.5, 25.53, 25.55, 24.5, 24.47])
    def test_the_estimate_is_within_one_bin_of_the_true_speed(self, true_hz):
        # On the bin grid, between bins and half a bin off it, above and below.
        x = _record([(1.0, true_hz), (0.3, 2 * true_hz)])
        r = check_declared_speed(x, FS, DECLARED_RPM)
        assert r["status"] == "deviates"
        assert abs(r["estimated_rpm"] - 60 * true_hz) <= 60 * BIN_HZ
        true_deviation = 100 * (true_hz - DECLARED_HZ) / DECLARED_HZ
        assert r["deviation_pct"] == pytest.approx(true_deviation, abs=0.4)
        assert (r["deviation_pct"] > 0) == (true_hz > DECLARED_HZ)

    def test_a_lone_line_without_harmonics_is_unconfirmed_and_gives_no_estimate(self):
        r = _check_scenario("unconfirmed")
        assert r["status"] == "unconfirmed"
        assert r["estimated_rpm"] is None
        assert r["deviation_pct"] is None
        assert r["confirming_harmonics"] == []

    def test_two_lines_in_the_search_window_are_ambiguous(self):
        r = _check_scenario("ambiguous")
        assert r["status"] == "ambiguous"
        assert r["estimated_rpm"] is None
        assert r["deviation_pct"] is None

    def test_two_lines_stay_ambiguous_when_one_of_them_has_a_harmonic(self):
        x = _record([(1.0, 24.6), (0.8, 25.6), (0.3, 49.2)])
        assert check_declared_speed(x, FS, DECLARED_RPM)["status"] == "ambiguous"

    def test_noise_alone_is_not_observed(self):
        r = _check_scenario("not_observed")
        assert r["status"] == "not_observed"
        assert r["estimated_rpm"] is None
        assert r["deviation_pct"] is None
        assert r["confirming_harmonics"] == []

    def test_a_shaft_line_outside_the_search_window_is_not_observed(self):
        # 27 Hz is 8 % above the declared 25 Hz: outside 5 %, inside 10 %.
        x = _record([(1.0, 27.0), (0.3, 54.0)])
        assert check_declared_speed(x, FS, DECLARED_RPM)["status"] == "not_observed"
        wide = check_declared_speed(x, FS, DECLARED_RPM, search_tolerance_pct=10.0)
        assert wide["status"] == "deviates"
        assert wide["estimated_rpm"] == pytest.approx(1620.0, abs=60 * BIN_HZ)

    def test_a_one_second_record_is_too_short_to_check_the_speed(self):
        # One second gives 1 Hz bins. Within 5 % of the declared 24.5 Hz
        # (23.275 to 25.725 Hz) lie two bins, 24 and 25 Hz: fewer than three.
        components = [(1.0, 24.5), (0.3, 49.0)]
        bins_hz = np.fft.rfftfreq(int(FS), 1 / FS)
        assert np.count_nonzero(np.abs(bins_hz - 24.5) <= 0.05 * 24.5) == 2

        short = check_declared_speed(_record(components, 1.0), FS, 1470.0)
        assert short["status"] == "not_observed"
        assert short["statement"].startswith("This record is too short")
        # The same lines on a 10 s record are found: the length decides.
        long = check_declared_speed(_record(components, 10.0), FS, 1470.0)
        assert long["status"] == "consistent"


class TestConsistentVersusDeviates:
    def test_half_a_bin_away_is_consistent_and_two_bins_away_deviates(self):
        half_a_bin = _record([(1.0, 25.05), (0.3, 50.1)])
        two_bins = _record([(1.0, 25.2), (0.3, 50.4)])
        assert check_declared_speed(half_a_bin, FS, DECLARED_RPM)["status"] == (
            "consistent"
        )
        assert check_declared_speed(two_bins, FS, DECLARED_RPM)["status"] == "deviates"

    def test_the_threshold_is_one_bin_of_the_record_not_a_fixed_percentage(self):
        # The same line, 0.8 % above the declared speed, is two bins away on a
        # 10 s record (0.1 Hz bins) and half a bin away on a 2.5 s record
        # (0.4 Hz bins).
        components = [(1.0, 25.2), (0.3, 50.4)]
        long = check_declared_speed(_record(components, 10.0), FS, DECLARED_RPM)
        short = check_declared_speed(_record(components, 2.5), FS, DECLARED_RPM)
        assert long["status"] == "deviates"
        assert short["status"] == "consistent"
        assert long["deviation_pct"] == pytest.approx(0.8, abs=0.1)
        assert short["deviation_pct"] == pytest.approx(0.8, abs=0.1)
        assert long["resolution_pct"] == pytest.approx(100 * 0.1 / 25.2, rel=1e-3)
        assert short["resolution_pct"] == pytest.approx(100 * 0.4 / 25.2, rel=1e-2)

    @pytest.mark.parametrize("line_hz", [25.0, 25.05, 24.95, 25.2, 25.5, 24.8])
    def test_the_status_can_be_read_from_the_deviation_and_the_resolution(
        self, line_hz
    ):
        # Lines at most half a bin, or at least two bins, from the declared
        # shaft frequency: clear of the one-bin boundary itself.
        x = _record([(1.0, line_hz), (0.3, 2 * line_hz)])
        r = check_declared_speed(x, FS, DECLARED_RPM)
        within_one_bin = abs(line_hz - DECLARED_HZ) <= BIN_HZ
        assert r["status"] == ("consistent" if within_one_bin else "deviates")
        assert (abs(r["deviation_pct"]) <= r["resolution_pct"]) == within_one_bin


class TestHarmonicConfirmation:
    @pytest.mark.parametrize(
        "harmonics, expected",
        [((2,), [2]), ((3,), [3]), ((2, 3), [2, 3])],
    )
    def test_the_confirming_harmonics_are_the_ones_the_record_holds(
        self, harmonics, expected
    ):
        components = [(1.0, 25.5)] + [(0.3, k * 25.5) for k in harmonics]
        r = check_declared_speed(_record(components), FS, DECLARED_RPM)
        assert r["status"] == "deviates"
        assert r["confirming_harmonics"] == expected

    def test_the_second_harmonic_alone_turns_an_unconfirmed_line_into_an_estimate(
        self,
    ):
        # Same line, same noise: the only difference is the line at 2x.
        lone = check_declared_speed(_record([(1.0, 25.2)]), FS, DECLARED_RPM)
        with_harmonic = check_declared_speed(
            _record([(1.0, 25.2), (0.3, 50.4)]), FS, DECLARED_RPM
        )
        assert lone["status"] == "unconfirmed"
        assert lone["estimated_rpm"] is None
        assert with_harmonic["status"] == "deviates"
        assert with_harmonic["estimated_rpm"] == pytest.approx(1512.0, abs=6.0)

    @pytest.mark.parametrize("seed", range(SEED, SEED + 10))
    def test_a_lone_line_is_unconfirmed_whatever_the_noise(self, seed):
        x = _record([(1.0, 25.2)], seed=seed)
        r = check_declared_speed(x, FS, DECLARED_RPM)
        assert r["status"] == "unconfirmed"
        assert r["estimated_rpm"] is None

    def test_a_harmonic_of_the_declared_speed_does_not_confirm_another_line(self):
        # The line lies at 25.5 Hz; 50 Hz is twice the declared 25 Hz, not
        # twice the line (51 Hz), and 75 Hz is three times the declared.
        x = _record([(1.0, 25.5), (0.3, 50.0), (0.3, 75.0)])
        r = check_declared_speed(x, FS, DECLARED_RPM)
        assert r["status"] == "unconfirmed"
        assert r["confirming_harmonics"] == []


class TestStatements:
    def test_consistent(self):
        assert _check_scenario("consistent")["statement"] == (
            "A shaft line estimated from this recording lies at 1500.0 rpm, within "
            "the frequency resolution of the declared 1500.0 rpm."
        )

    def test_deviates_above_with_the_second_harmonic(self):
        assert _check_scenario("deviates")["statement"] == (
            "A shaft line estimated from this recording lies at 1530.0 rpm, 2.00 % "
            "above the declared 1500.0 rpm. The estimate rests on a line near the "
            "declared shaft frequency and a line at two times its frequency; it is "
            "not a measured speed. Every frequency in this result was computed for "
            "the declared speed."
        )

    def test_deviates_below_with_both_harmonics(self):
        x = _record([(1.0, 24.5), (0.3, 49.0), (0.2, 73.5)])
        assert check_declared_speed(x, FS, DECLARED_RPM)["statement"] == (
            "A shaft line estimated from this recording lies at 1470.0 rpm, 2.00 % "
            "below the declared 1500.0 rpm. The estimate rests on a line near the "
            "declared shaft frequency and a line at two and three times its "
            "frequency; it is not a measured speed. Every frequency in this result "
            "was computed for the declared speed."
        )

    def test_deviates_with_the_third_harmonic_only(self):
        x = _record([(1.0, 25.5), (0.2, 76.5)])
        statement = check_declared_speed(x, FS, DECLARED_RPM)["statement"]
        assert "and a line at three times its frequency; it is not" in statement

    def test_deviates_from_a_speed_stated_as_measured(self):
        plain = _check_scenario("deviates")
        measured = _check_scenario("deviates", declared_source="measured")
        assert measured["statement"] == (
            "A shaft line estimated from this recording lies at 1530.0 rpm, 2.00 % "
            "above the declared 1500.0 rpm. The estimate rests on a line near the "
            "declared shaft frequency and a line at two times its frequency; it is "
            "not a measured speed. Every frequency in this result was computed for "
            "the declared speed. The declared speed is stated as measured and was "
            "kept."
        )
        # The declared speed is kept, and nothing else changes.
        assert measured["declared_rpm"] == DECLARED_RPM
        assert measured["declared_source"] == "measured"
        differing = {k for k in plain if plain[k] != measured[k]}
        assert differing == {"declared_source", "statement"}

    @pytest.mark.parametrize("source", ["nominal", "estimated", "not_stated"])
    def test_only_a_measured_speed_gets_the_kept_sentence(self, source):
        statement = _check_scenario("deviates", declared_source=source)["statement"]
        assert "stated as measured" not in statement
        assert statement.endswith("was computed for the declared speed.")

    def test_a_consistent_measured_speed_gets_no_extra_sentence(self):
        r = _check_scenario("consistent", declared_source="measured")
        assert r["statement"] == _check_scenario("consistent")["statement"]

    def test_not_observed(self):
        assert _check_scenario("not_observed")["statement"] == (
            "No shaft line was found within 5.00 % of the declared speed, so this "
            "recording does not check the declared speed."
        )

    def test_not_observed_names_the_tolerance_that_was_searched(self):
        r = _check_scenario("not_observed", search_tolerance_pct=2.5)
        assert r["search_tolerance_pct"] == 2.5
        assert r["statement"].startswith("No shaft line was found within 2.50 % of")

    def test_too_short(self):
        x = _record([(1.0, 24.5), (0.3, 49.0)], 1.0)
        assert check_declared_speed(x, FS, 1470.0)["statement"] == (
            "This record is too short to check the declared speed: too few "
            "frequency bins lie around the shaft frequency to test for a line."
        )

    def test_ambiguous(self):
        assert _check_scenario("ambiguous")["statement"] == (
            "More than one line lies within 5.00 % of the declared shaft frequency, "
            "so this recording does not check the declared speed."
        )

    def test_unconfirmed_gives_the_position_of_the_line_in_words_only(self):
        r = _check_scenario("unconfirmed")
        assert r["statement"] == (
            "A line at 1512.0 rpm lies near the declared speed, but no line was "
            "found at two or three times its frequency, so it was not taken as a "
            "shaft line."
        )
        assert r["estimated_rpm"] is None


class TestInputs:
    @pytest.mark.parametrize("rpm", [0.0, -1500.0, float("nan"), float("inf")])
    def test_a_non_positive_or_non_finite_declared_speed_is_refused(self, rpm):
        with pytest.raises(ValueError, match="declared_rpm"):
            check_declared_speed(_record([]), FS, rpm)

    @pytest.mark.parametrize("fs", [0.0, -2000.0, float("nan"), float("inf")])
    def test_a_non_positive_or_non_finite_sampling_rate_is_refused(self, fs):
        with pytest.raises(ValueError, match="fs must be positive"):
            check_declared_speed(_record([]), fs, DECLARED_RPM)

    @pytest.mark.parametrize(
        "signal",
        [np.array([]), np.array([0.1, -0.2]), np.zeros((2, 100))],
        ids=["empty", "two_samples", "two_dimensional"],
    )
    def test_an_empty_or_misshapen_signal_is_refused(self, signal):
        with pytest.raises(ValueError, match="1-D signal of at least 3 samples"):
            check_declared_speed(signal, FS, DECLARED_RPM)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_a_non_finite_sample_is_refused(self, bad):
        x = _record([(1.0, 25.0)])
        x[1234] = bad
        with pytest.raises(ValueError, match="non-finite"):
            check_declared_speed(x, FS, DECLARED_RPM)

    @pytest.mark.parametrize("source", ["tachometer", "Measured", "", None])
    def test_an_unknown_declared_source_is_refused(self, source):
        with pytest.raises(ValueError, match="declared_source must be one of"):
            check_declared_speed(_record([]), FS, DECLARED_RPM, source)

    @pytest.mark.parametrize("tolerance", [0.0, -5.0, float("nan"), 20.0])
    def test_a_search_tolerance_outside_its_bounds_is_refused(self, tolerance):
        with pytest.raises(ValueError, match="search_tolerance_pct"):
            check_declared_speed(
                _record([]), FS, DECLARED_RPM, search_tolerance_pct=tolerance
            )

    @pytest.mark.parametrize("source", DECLARED_SOURCES)
    def test_each_declared_source_is_accepted_and_returned_as_given(self, source):
        r = _check_scenario("consistent", declared_source=source)
        assert r["declared_source"] == source
        assert r["status"] == "consistent"

    def test_the_declared_source_defaults_to_not_stated(self):
        assert DECLARED_SOURCES == ("measured", "nominal", "estimated", "not_stated")
        assert _check_scenario("consistent")["declared_source"] == "not_stated"

    def test_a_sequence_of_samples_gives_the_same_result_as_an_array(self):
        x = _record(*SCENARIOS["deviates"][:2])
        assert check_declared_speed(list(x), FS, DECLARED_RPM) == (
            check_declared_speed(x, FS, DECLARED_RPM)
        )


class TestResultContract:
    def test_the_five_statuses(self):
        assert set(STATUSES) == set(SCENARIOS)
        assert len(STATUSES) == 5

    @pytest.mark.parametrize("name", sorted(SCENARIOS))
    def test_each_scenario_gives_its_status_and_exactly_the_documented_fields(
        self, name
    ):
        r = _check_scenario(name)
        assert r["status"] == name
        assert set(r) == DOCUMENTED_FIELDS
        assert set(FIELD_DESCRIPTIONS) == DOCUMENTED_FIELDS
        assert isinstance(r["statement"], str) and r["statement"].endswith(".")

    def test_every_field_has_a_description(self):
        assert all(
            isinstance(text, str) and text for text in FIELD_DESCRIPTIONS.values()
        )
        assert FIELD_DESCRIPTIONS["statement"] == (
            "One sentence that says the above in words."
        )

    @pytest.mark.parametrize("name", sorted(SCENARIOS))
    def test_the_declared_speed_is_returned_as_given(self, name):
        components, duration_s, _ = SCENARIOS[name]
        x = _record(components, duration_s)
        for declared in (1500.0, 1497.3):
            assert check_declared_speed(x, FS, declared)["declared_rpm"] == declared

    @pytest.mark.parametrize("name", sorted(SCENARIOS))
    def test_resolution_and_tolerance_are_always_set(self, name):
        r = _check_scenario(name)
        assert r["search_tolerance_pct"] == 5.0
        if r["estimated_rpm"] is None:
            shaft_hz = DECLARED_HZ
        else:
            shaft_hz = r["estimated_rpm"] / 60.0
        assert r["resolution_pct"] == pytest.approx(100 * BIN_HZ / shaft_hz)

    @pytest.mark.parametrize("name", sorted(SCENARIOS))
    def test_the_same_input_gives_the_same_output(self, name):
        assert _check_scenario(name) == _check_scenario(name)

    @pytest.mark.parametrize("name", sorted(SCENARIOS))
    def test_the_input_array_is_not_modified(self, name):
        components, duration_s, declared_rpm = SCENARIOS[name]
        x = _record(components, duration_s)
        before = x.copy()
        # A write into a read-only array raises, so an in-place change fails
        # here even if it were undone before the function returned.
        x.setflags(write=False)
        check_declared_speed(x, FS, declared_rpm)
        assert np.array_equal(x, before)

    def test_a_record_beyond_the_analysis_limit_is_checked_on_its_leading_samples(
        self, monkeypatch
    ):
        # With the limit set to 10 s of samples, a 20 s record whose second
        # half holds a different line is read as its first 10 s.
        monkeypatch.setattr(speed_check, "MAX_ANALYSIS_SAMPLES", int(10 * FS))
        first = _record([(1.0, 25.0), (0.3, 50.0)])
        second = _record([(1.0, 25.6), (0.3, 51.2)], seed=SEED + 1)
        r = check_declared_speed(np.concatenate([first, second]), FS, DECLARED_RPM)
        assert r == check_declared_speed(first, FS, DECLARED_RPM)
        assert r["status"] == "consistent"

    def test_no_text_holds_an_em_dash_or_an_en_dash(self):
        texts = list(FIELD_DESCRIPTIONS.values())
        texts += [_check_scenario(name)["statement"] for name in SCENARIOS]
        assert not any("\u2014" in text or "\u2013" in text for text in texts)
