"""Tests for a shaft-speed (1x) amplitude that could not be read.

ISO 13374 Block 3 (state detection): the derived health snapshot and the
assessment of change that reads it.

The snapshot reads the 1x amplitude from the bins of a spectrum of at most one
second, within 5 % of the shaft frequency. When no bin lies in that window,
nothing was read: the value is unavailable, which is not an amplitude of zero.

Pinned here:

- which records give a 1x amplitude: it depends on the bins of the spectrum,
  never on the speed alone (slow shafts that are read, a fast one that is not);
- an unread 1x is an absent block with its reason, and a measured zero stays a
  number;
- an assessment leaves an unread 1x out, in the form recorded now and in the
  form recorded before (amplitude 0.0 with ``bins_searched`` 0), and still
  compares measured zeros;
- the route of the tools: the same vibration at 440 and then 450 rpm is not a
  change, also for a history recorded before.
"""

import asyncio
import json
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence
from unittest.mock import AsyncMock

import numpy as np
import pytest

from predictive_maintenance_mcp.asset_ledger import service
from predictive_maintenance_mcp.asset_ledger.snapshot import compute_health_snapshot
from predictive_maintenance_mcp.asset_ledger.store import (
    EVENT_HEALTH_SNAPSHOT_COMPUTED,
    LedgerStore,
    make_event,
)
from predictive_maintenance_mcp.config import get_ledger_dir
from predictive_maintenance_mcp.mcp_tools import acquisition_tools, asset_tools
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository

from test_asset_ledger_assessment import (
    ASSET,
    POINT,
    STABLE,
    acquired,
    assess,
    mid,
    series_events,
    view_of,
)

FS = 10000.0

#: The remedy of an unread 1x, in the snapshot's ``missing`` entry.
REMEDY = (
    "check the declared shaft speed and the sampling rate, which must be above "
    "twice the shaft frequency; if both are right, analyze_fft with a longer "
    "segment_duration can read the line when the recording is longer than one "
    "second, but the asset history does not store that value: re-loading or "
    "re-processing does not add it"
)


def reason(shaft_hz: str) -> str:
    """The reason of an unread 1x at *shaft_hz*."""
    return (
        f"1x amplitude not read: no bin of the spectrum lies within 5% of the "
        f"shaft frequency ({shaft_hz} Hz)"
    )


def snapshot_at(
    rpm: float,
    *,
    seconds: float = 2.0,
    fs: float = FS,
    amplitude: float = 2.0,
) -> dict[str, Any]:
    """The snapshot of a sinusoid at the shaft frequency of *rpm*."""
    t = np.arange(int(round(seconds * fs))) / fs
    return compute_health_snapshot(
        amplitude * np.sin(2 * np.pi * rpm / 60.0 * t),
        fs,
        declaration={"rpm": rpm, "signal_unit": "mm/s", "sampling_rate": fs},
    )


# ---------------------------------------------------------------------------
# The snapshot
# ---------------------------------------------------------------------------


class TestSnapshot:
    @pytest.mark.parametrize(
        "rpm, seconds, bins",
        [
            # 1 Hz between bins: the bins inside shaft +/- 5 %, by hand.
            (120.0, 2.0, 1),  # 1.90 to 2.10 Hz: 2
            (300.0, 2.0, 1),  # 4.75 to 5.25 Hz: 5
            (440.0, 2.0, 1),  # 6.97 to 7.70 Hz: 7
            (600.0, 2.0, 1),  # 9.50 to 10.50 Hz: 10
            (630.0, 2.0, 2),  # 9.98 to 11.03 Hz: 10 and 11
            (1800.0, 2.0, 3),  # 28.5 to 31.5 Hz: 29, 30 and 31
        ],
    )
    def test_a_shaft_line_with_a_bin_is_read_also_on_a_slow_machine(
        self, rpm, seconds, bins
    ):
        one = snapshot_at(rpm, seconds=seconds)
        assert one["one_x"]["bins_searched"] == bins
        assert one["one_x"]["amplitude"] > 0.5
        assert "one_x" not in one["missing"]

    @pytest.mark.parametrize(
        "rpm, seconds, fs, shaft_hz",
        [
            # 1 Hz between bins, no whole number inside shaft +/- 5 %.
            (150.0, 2.0, FS, "2.5"),  # 2.38 to 2.63 Hz
            (450.0, 2.0, FS, "7.5"),  # 7.13 to 7.88 Hz
            (570.0, 2.0, FS, "9.5"),  # 9.03 to 9.98 Hz
            # A quarter of a second: 4 Hz between bins, 14.25 to 15.75 Hz.
            (900.0, 0.25, FS, "15"),
            # Beyond the spectrum: 30 Hz at 50 samples per second.
            (1800.0, 2.0, 50.0, "30"),
        ],
    )
    def test_no_bin_in_the_window_is_an_absent_block_at_any_speed(
        self, rpm, seconds, fs, shaft_hz
    ):
        one = snapshot_at(rpm, seconds=seconds, fs=fs)
        assert one["one_x"] is None
        assert one["missing"]["one_x"] == {
            "reason": reason(shaft_hz),
            "remedy": REMEDY,
        }
        assert one["indicators"]["rms"] == pytest.approx(2.0 / np.sqrt(2), rel=0.02)

    def test_a_measured_zero_stays_a_number(self):
        """No vibration at all: three bins were searched and each reads 0."""
        one = snapshot_at(1800.0, amplitude=0.0)
        assert (one["one_x"]["amplitude"], one["one_x"]["bins_searched"]) == (0.0, 3)
        assert "one_x" not in one["missing"]


# ---------------------------------------------------------------------------
# The assessment
# ---------------------------------------------------------------------------


def one_x_block(amplitude: float, bins: int) -> dict[str, Any]:
    return {
        "target_hz": 7.5,
        "amplitude": amplitude,
        "frequency_hz": 7.5 if bins else None,
        "tolerance_pct": 5.0,
        "bins_searched": bins,
        "unit": "g",
    }


#: An unread 1x as a snapshot recorded before holds it, and as one holds it now.
RECORDED_BEFORE = (one_x_block(0.0, 0), {})
RECORDED_NOW = (None, {"one_x": {"reason": reason("7.5"), "remedy": REMEDY}})

UNREAD = pytest.mark.parametrize(
    "unread", [RECORDED_BEFORE, RECORDED_NOW], ids=["recorded_before", "recorded_now"]
)


def read(amplitude: float) -> tuple[Optional[dict[str, Any]], dict[str, Any]]:
    """A 1x read from one bin."""
    return one_x_block(amplitude, 1), {}


def history(
    one_x: Sequence[tuple[Optional[dict[str, Any]], dict[str, Any]]],
    values: Optional[Sequence[float]] = None,
) -> dict[str, Any]:
    """One acquisition per entry of *one_x*, on a steady machine unless
    *values* gives the levels of the other indicators."""
    levels = [STABLE[i % 10] for i in range(len(one_x))] if values is None else values
    blocks = {mid(i): entry for i, entry in enumerate(one_x, start=1)}
    events = []
    for event in series_events(levels):
        if event["event_type"] == EVENT_HEALTH_SNAPSHOT_COMPUTED:
            block, missing = blocks[event["payload"]["measurement_id"]]
            payload = {**event["payload"], "one_x": block, "missing": missing}
            event = make_event(EVENT_HEALTH_SNAPSHOT_COMPUTED, ASSET, payload)
        events.append(event)
    return view_of(events)


def assert_one_x_left_out(result: dict[str, Any], missing_in: int, of: int) -> None:
    """The 1x is named as unavailable with its reason and compared nowhere."""
    assert result["observed"]["indicators_unavailable"]["one_x"] == {
        "missing_in": missing_in,
        "of": of,
        "reason": reason("7.5"),
    }
    for block in (
        result["observed"]["reference_statistics"],
        result["observed"]["latest"],
        result["derived"]["per_indicator"],
        result["derived"]["deltas"],
    ):
        assert "one_x" not in block
        assert "rms" in block


class TestAssessment:
    @UNREAD
    def test_unread_after_the_reference_is_not_a_decrease(self, unread):
        result = assess(history([read(1.0)] * 10 + [unread] * 5))
        assert result["assessed"]["classification"] == "no_change"
        assert result["assessed"]["criterion"].endswith(
            "amplitude indicator one_x unavailable (see "
            "observed.indicators_unavailable)"
        )
        assert_one_x_left_out(result, 5, 15)

    @UNREAD
    def test_unread_in_the_reference_is_not_an_increase(self, unread):
        result = assess(history([unread] * 10 + [read(1.0)] * 5))
        assert result["assessed"]["classification"] == "no_change"
        assert_one_x_left_out(result, 10, 15)

    def test_both_recorded_forms_in_one_history_are_left_out(self):
        result = assess(
            history([read(1.0)] * 10 + [RECORDED_BEFORE] * 2 + [RECORDED_NOW] * 3)
        )
        assert result["assessed"]["classification"] == "no_change"
        assert_one_x_left_out(result, 5, 15)

    @UNREAD
    def test_never_read_is_not_a_steady_zero(self, unread):
        result = assess(history([unread] * 15))
        assert result["assessed"]["classification"] == "no_change"
        assert_one_x_left_out(result, 15, 15)

    @UNREAD
    def test_one_unread_acquisition_leaves_the_1x_out_and_says_so(self, unread):
        """The rule of every indicator: compared when each evaluated acquisition
        holds a value. A rise of the 1x alone is then not assessed, and the
        criterion names the 1x as unavailable."""
        one_x = [read(1.0)] * 10 + [read(5.0)] * 5
        result = assess(history(one_x))
        assert result["assessed"]["classification"] == "persistent_change"
        assert result["assessed"]["indicators_driving"] == ["one_x"]

        result = assess(history(one_x[:4] + [unread] + one_x[5:]))
        assert result["assessed"]["classification"] == "no_change"
        assert "amplitude indicator one_x unavailable" in (
            result["assessed"]["criterion"]
        )
        assert_one_x_left_out(result, 1, 15)

    def test_a_stored_block_that_is_no_mapping_is_no_value(self):
        damaged: Any = []
        result = assess(history([read(1.0)] * 10 + [(damaged, {})] * 5))
        assert result["observed"]["indicators_unavailable"]["one_x"] == {
            "missing_in": 5,
            "of": 15,
            "reason": None,
        }

    @UNREAD
    def test_a_change_of_the_other_indicators_is_still_found(self, unread):
        result = assess(history([read(1.0)] * 10 + [unread] * 5, STABLE + [1.8] * 5))
        assert result["assessed"]["classification"] == "persistent_change"
        assert result["assessed"]["direction"] == "increase"
        assert result["assessed"]["indicators_driving"] == [
            "rms",
            "peak",
            "iso_velocity",
        ]
        assert_one_x_left_out(result, 5, 15)

    def test_measured_zeros_are_compared(self):
        """The line was searched and read 0.0: a decrease, as measured."""
        result = assess(history([read(1.0)] * 10 + [read(0.0)] * 5))
        assert "one_x" not in result["observed"]["indicators_unavailable"]
        assert result["observed"]["latest"]["one_x"] == 0.0
        assert result["assessed"]["classification"] == "persistent_change"
        assert result["assessed"]["direction"] == "decrease"
        assert result["assessed"]["indicators_driving"] == ["one_x"]

    def test_measured_zeros_of_the_reference_are_a_reference(self):
        result = assess(history([read(0.0)] * 15))
        assert "one_x" not in result["observed"]["indicators_unavailable"]
        assert result["observed"]["reference_statistics"]["one_x"]["mean"] == 0.0
        assert result["assessed"]["classification"] == "no_change"


# ---------------------------------------------------------------------------
# Through the tools
# ---------------------------------------------------------------------------

SLOW_FS = 1000.0
REFERENCE = 10
LATER = 5


def call(tool: Callable[..., Any], **arguments: Any) -> Any:
    return asyncio.run(tool(AsyncMock(), **arguments))


@pytest.fixture
def load(sandbox_data_dir: Path) -> Iterator[Callable[[int, float], None]]:
    """A function that writes acquisition *index*, 10 s of a shaft line of
    amplitude 2 mm/s at *rpm* with a little noise of its own, and loads it."""
    loaded: list[str] = []

    def load_one(index: int, rpm: float) -> None:
        t = np.arange(int(10 * SLOW_FS)) / SLOW_FS
        noise = 0.05 * np.random.default_rng(index).standard_normal(t.size)
        name = f"slow_shaft_{index}"
        np.savetxt(
            sandbox_data_dir / f"{name}.csv",
            2.0 * np.sin(2 * np.pi * rpm / 60.0 * t) + noise,
        )
        companion = {
            "sampling_rate": SLOW_FS,
            "signal_unit": "mm/s",
            "measurement": {
                "asset_id": ASSET,
                "measurement_point_id": POINT,
                "acquired_at": acquired(index),
                "rpm": rpm,
                "direction": "horizontal",
                "sensor_id": "ACC01",
            },
        }
        (sandbox_data_dir / f"{name}_metadata.json").write_text(
            json.dumps(companion), encoding="utf-8"
        )
        info = call(
            acquisition_tools.load_signal, filepath=f"{name}.csv", overwrite=True
        )
        loaded.append(info.signal_id)
        assert info.measurement["ledger_status"] in ("recorded", "already_recorded")

    yield load_one
    for signal_id in set(loaded):
        get_repository().clear_signal(signal_id)


def stored_one_x() -> list[Any]:
    """The 1x block of every recorded snapshot, in the order recorded."""
    return [
        event["payload"]["one_x"]
        for event in LedgerStore(get_ledger_dir()).read(ASSET).events
        if event["event_type"] == EVENT_HEALTH_SNAPSHOT_COMPUTED
    ]


def as_recorded_before(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """The snapshot with an unread 1x in the form recorded before."""
    snapshot = compute_health_snapshot(*args, **kwargs)
    if "one_x" in snapshot["missing"]:
        missing = {k: v for k, v in snapshot["missing"].items() if k != "one_x"}
        block = {**one_x_block(0.0, 0), "unit": "mm/s"}
        snapshot = {**snapshot, "one_x": block, "missing": missing}
    return snapshot


class TestThroughTheTools:
    """The reported case: identical vibration, 440 rpm for the reference and
    450 rpm after it. A bin lies within 5 % of 7.33 Hz and none within 5 % of
    7.5 Hz."""

    def assess_change(self) -> Any:
        return call(
            asset_tools.assess_asset_change, asset_id=ASSET, measurement_point_id=POINT
        )

    def load_history(self, load: Callable[[int, float], None]) -> None:
        for index in range(1, REFERENCE + LATER + 1):
            load(index, 440.0 if index <= REFERENCE else 450.0)

    def assert_no_change(self) -> None:
        result = self.assess_change()
        assert result.assessed["classification"] == "no_change"
        assert result.observed["indicators_unavailable"]["one_x"] == {
            "missing_in": LATER,
            "of": REFERENCE + LATER,
            "reason": reason("7.5"),
        }
        assert {"rms", "peak"} <= set(result.derived["per_indicator"])

    def test_the_same_vibration_at_another_speed_is_not_a_change(self, load):
        self.load_history(load)
        stored = stored_one_x()
        assert all(block["amplitude"] > 0.5 for block in stored[:REFERENCE])
        assert stored[REFERENCE:] == [None] * LATER
        self.assert_no_change()

    def test_a_history_recorded_before_is_read_the_same_and_not_rewritten(
        self, load, monkeypatch
    ):
        with monkeypatch.context() as before:
            before.setattr(service, "compute_health_snapshot", as_recorded_before)
            self.load_history(load)
        stored = stored_one_x()
        assert [block["amplitude"] for block in stored[REFERENCE:]] == [0.0] * LATER
        self.assert_no_change()
        # Loading a recorded file again adds no snapshot and changes none.
        load(REFERENCE + LATER, 450.0)
        assert stored_one_x() == stored
        self.assert_no_change()
