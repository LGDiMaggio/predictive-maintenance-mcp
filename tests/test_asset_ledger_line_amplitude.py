"""Tests for the envelope line amplitude of the asset ledger.

ISO 13374 Block 3 (state detection): the derived health snapshot and the
assessment of change that reads it.

Beside ``envelope_amplitude`` (the largest bin of the windowed envelope
spectrum in the tested window, a value that grows with the number of samples
and reads up to 15 % low for a line between two bins), a snapshot stores for
every bearing label ``envelope_line_amplitude``, the amplitude of the envelope
oscillation at that bin in the unit of the signal, interpolated between
frequency bins when the estimator can and otherwise the bin amplitude in that
unit (a lower bound), and ``envelope_line_reading``, the estimator's word for
how it was read. No stored number changes and the algorithm version stays: a
snapshot recorded before simply holds neither key.

Pinned here:

- the stored line amplitude against the amplitude derived for an
  amplitude-modulated carrier, on a 10 s and on a 60 s record, next to
  ``envelope_amplitude``, which keeps its value;
- ``envelope_line_reading`` for every label, in the estimator's own words;
- what a snapshot gains against the snapshot recorded before for the same
  record: the two keys of each label, nothing else;
- which of the two quantities an assessment reads: the line amplitude when
  every evaluated slot holds one for the labels it carries, the spectrum bin
  for every slot otherwise, never both in one series; the result names the
  quantity and counts the slots;
- a history recorded before, assessed as before, also once a new acquisition
  joins it, and moved to the line amplitude by a baseline declared over
  acquisitions that hold it;
- the same history once its point declares another context: re-processing
  writes a further snapshot per measurement, which holds the two keys, and
  the history moves to the line amplitude when every evaluated slot is read
  from one, not before;
- the route of the tools, from ``load_signal`` on a point that declares a
  catalog bearing to the assessment and its re-processing.

The snapshots recorded before are the golden snapshots as they were then,
kept in ``tests/fixtures/asset_snapshot_before_line_amplitude.json``.
"""

import asyncio
import copy
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Collection, Iterator, Optional, Sequence
from unittest.mock import AsyncMock

import numpy as np
import pytest

from predictive_maintenance_mcp.asset_ledger import assessment, service
from predictive_maintenance_mcp.asset_ledger import snapshot as s
from predictive_maintenance_mcp.asset_ledger.comparability import (
    unit_conversion_factor,
)
from predictive_maintenance_mcp.asset_ledger.snapshot import (
    compute_health_snapshot,
    processing_id,
    snapshot_id,
)
from predictive_maintenance_mcp.asset_ledger.store import (
    EVENT_HEALTH_SNAPSHOT_COMPUTED,
    LedgerStore,
    canonical_json,
    make_event,
)
from predictive_maintenance_mcp.config import get_ledger_dir
from predictive_maintenance_mcp.mcp_tools import acquisition_tools, asset_tools
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository
from predictive_maintenance_mcp.signal_processing.spectral import (
    LINE_INTERPOLATED,
    LINE_LOWER_BOUND,
    LINE_SIDELOBE,
    LINE_UNRESOLVED,
    amplitude_near_frequency,
    envelope_spectrum_arrays,
)

from _golden_signals import golden_signals
from test_asset_ledger_assessment import (
    ASSET,
    POINT,
    REPROCESS_CALL,
    acquired,
    assess,
    baseline_event,
    digest_of,
    measurement_event,
    mid,
    point_event,
    view_of,
)

FIXTURES = Path(__file__).parent / "fixtures"

#: The golden snapshots as recorded before the line amplitude was stored.
RECORDED_BEFORE = json.loads(
    (FIXTURES / "asset_snapshot_before_line_amplitude.json").read_text(encoding="utf-8")
)["2"]

#: The two keys a label gains.
LINE_KEYS = ("envelope_line_amplitude", "envelope_line_reading")

#: The words the line estimator gives a reading (``SpectralLine.status``).
ESTIMATOR_WORDS = {LINE_INTERPOLATED, LINE_LOWER_BOUND, LINE_UNRESOLVED, LINE_SIDELOBE}

#: The envelope band the default policy resolves to at 10 kHz.
BAND_10K = (500.0, 4999.0)

FS = 10000.0
RPM = 1800.0
SHAFT_HZ = RPM / 60.0

#: The modulated carrier of the amplitude tests: carrier amplitude, modulation
#: depth, carrier and modulation frequency. The modulation frequency lies
#: between two bins on both records: 1075.37 bins of 0.1 Hz over 10 s,
#: 6452.22 bins of 1/60 Hz over 60 s.
CARRIER_AMPLITUDE = 1.5
MODULATION_DEPTH = 0.4
CARRIER_HZ = 3000.0
MODULATION_HZ = 107.537

#: Accuracy the stored line amplitude is held to.
ACCURACY = 0.005


def modulated_carrier(seconds: float, scale: float = 1.0) -> np.ndarray:
    """``scale x A (1 + m cos(2 pi fm t)) cos(2 pi fc t)``, no noise."""
    t = np.arange(int(round(seconds * FS))) / FS
    return (
        scale
        * CARRIER_AMPLITUDE
        * (1.0 + MODULATION_DEPTH * np.cos(2 * np.pi * MODULATION_HZ * t))
        * np.cos(2 * np.pi * CARRIER_HZ * t)
    )


def snapshot_of(
    signal: np.ndarray, orders: dict[str, float], unit: str = "g"
) -> dict[str, Any]:
    """The snapshot of *signal* for lines declared as shaft orders."""
    return compute_health_snapshot(
        signal,
        FS,
        declaration={
            "rpm": RPM,
            "direction": "horizontal",
            "signal_unit": unit,
            "sampling_rate": FS,
            "raw_format": None,
        },
        point={"fault_orders": orders},
        provenance_overrides=RECORDED_BEFORE["provenance_overrides"],
    )


def largest_bin(signal: np.ndarray, line_hz: float) -> dict[str, Any]:
    """The largest bin of the envelope spectrum within 5 % of *line_hz*, on
    the scale of that spectrum: what ``envelope_amplitude`` stores."""
    freqs, mags = envelope_spectrum_arrays(signal, FS, BAND_10K)
    return amplitude_near_frequency(freqs, mags, line_hz, 5.0)


@pytest.fixture(scope="module")
def records() -> dict[float, np.ndarray]:
    """The modulated carrier over 10 s and over 60 s."""
    return {seconds: modulated_carrier(seconds) for seconds in (10.0, 60.0)}


@pytest.fixture(scope="module")
def line_blocks(records) -> dict[float, dict[str, Any]]:
    """The label block of the modulation line in the snapshot of each record."""
    orders = {"LINE": MODULATION_HZ / SHAFT_HZ}
    return {
        seconds: snapshot_of(signal, orders)["bearing"]["labels"]["LINE"]
        for seconds, signal in records.items()
    }


# ---------------------------------------------------------------------------
# The stored line amplitude
# ---------------------------------------------------------------------------


class TestStoredLineAmplitude:
    """The record is ``x(t) = A (1 + m cos(2 pi fm t)) cos(2 pi fc t)`` with
    ``A = 1.5``, ``m = 0.4``, ``fc = 3000 Hz`` and ``fm = 107.537 Hz``, sampled
    at 10 kHz. Its three components (3000 Hz and 3000 +/- 107.537 Hz) lie in
    the flat part of the 500-4999 Hz envelope band, so the band-pass filter
    leaves them as they are and the envelope is ``A (1 + m cos(2 pi fm t))``:
    a constant ``A`` plus an oscillation at ``fm`` of amplitude
    ``A m = 0.6``, in the unit of the signal, whatever the record length. That
    oscillation is the envelope line the snapshot reads."""

    EXPECTED = CARRIER_AMPLITUDE * MODULATION_DEPTH

    @pytest.mark.parametrize("seconds", [10.0, 60.0])
    def test_it_is_the_amplitude_of_the_envelope_oscillation(
        self, line_blocks, seconds
    ):
        block = line_blocks[seconds]
        assert block["envelope_line_reading"] == LINE_INTERPOLATED
        assert block["envelope_line_amplitude"] == pytest.approx(
            self.EXPECTED, rel=ACCURACY
        )

    def test_it_does_not_depend_on_the_record_length(self, line_blocks):
        assert line_blocks[10.0]["envelope_line_amplitude"] == pytest.approx(
            line_blocks[60.0]["envelope_line_amplitude"], rel=ACCURACY
        )

    def test_the_envelope_amplitude_beside_it_grows_with_the_record(
        self, records, line_blocks
    ):
        """``envelope_amplitude`` keeps its value, the largest bin as the
        envelope spectrum gives it: about six times larger on the record six
        times longer. Converted to the unit of the signal (times
        ``4 / (n - 1)``, the sum of the Hann window being ``(n - 1) / 2``) it
        falls short of ``A m`` by more than 5 % on the 10 s record, where the
        line lies 0.37 bins from its largest bin."""
        for seconds, block in line_blocks.items():
            hit = largest_bin(records[seconds], MODULATION_HZ)
            assert block["envelope_amplitude"] == hit["amplitude"]
            assert block["envelope_peak_hz"] == hit["frequency_hz"]
        short = line_blocks[10.0]["envelope_amplitude"]
        long = line_blocks[60.0]["envelope_amplitude"]
        assert long / short == pytest.approx(6.0, rel=0.1)
        assert short * 4.0 / (records[10.0].size - 1) < 0.95 * self.EXPECTED

    def test_it_scales_with_the_unit_as_the_assessment_converts_it(self):
        """The same record declared in g and, multiplied by the factor from g
        to m/s2, in m/s2: the line amplitude follows the unit, so the
        assessment's conversion of a g snapshot to m/s2 gives the line
        amplitude of the m/s2 snapshot."""
        factor = unit_conversion_factor("g", "m/s2")
        assert factor is not None and factor != 1.0
        orders = {"LINE": MODULATION_HZ / SHAFT_HZ}
        in_g = snapshot_of(modulated_carrier(10.0), orders, unit="g")
        in_m_s2 = snapshot_of(modulated_carrier(10.0, factor), orders, unit="m/s2")
        converted = assessment._slot_values(
            {"assessment": {"conversion": {"factor": factor}}},
            in_g,
            "envelope_line_amplitude",
        )
        assert converted["envelope_LINE"] == pytest.approx(
            in_m_s2["bearing"]["labels"]["LINE"]["envelope_line_amplitude"], rel=1e-9
        )
        assert converted["envelope_LINE"] == pytest.approx(
            factor * self.EXPECTED, rel=ACCURACY
        )

    def test_two_runs_give_the_same_bytes(self, records):
        orders = {"LINE": MODULATION_HZ / SHAFT_HZ}
        first = snapshot_of(records[10.0], orders)
        second = snapshot_of(records[10.0].copy(), orders)
        assert canonical_json(first) == canonical_json(second)


# ---------------------------------------------------------------------------
# How the line amplitude was read
# ---------------------------------------------------------------------------


def hann_interpolated(left: float, peak: float, right: float) -> float:
    """The interpolated amplitude of one line under a long Hann window, from
    its largest bin and the larger neighbour, in the units of the bins.

    For a line ``d`` bins from its largest bin the larger neighbour reads
    ``r`` times the peak with ``d = (2 r - 1) / (r + 1)``, and the peak reads
    ``sinc(d) / (1 - d^2)`` of the line (Grandke 1983, for many samples).
    """
    ratio = max(left, right) / peak
    offset = (2.0 * ratio - 1.0) / (ratio + 1.0)
    return peak * (1.0 - offset**2) / float(np.sinc(offset))


def computed_now(case: dict[str, Any]) -> dict[str, Any]:
    """The snapshot the code computes now for a golden case."""
    return compute_health_snapshot(
        golden_signals()[case["signal_id"]],
        case["fs"],
        declaration=case["declaration"],
        point=case["point"],
        provenance_overrides=RECORDED_BEFORE["provenance_overrides"],
    )


@pytest.fixture(scope="module")
def cases() -> list[tuple[np.ndarray, dict[str, Any]]]:
    """Every golden case with a bearing block: its record and the label
    blocks of its snapshot, computed now."""
    signals = golden_signals()
    out = [
        (signals[case["signal_id"]], computed_now(case)["bearing"]["labels"])
        for case in RECORDED_BEFORE["cases"].values()
        if case["snapshot"]["bearing"] is not None
    ]
    assert out
    return out


class TestReading:
    def test_every_label_has_a_reading_in_the_estimators_words(self, cases):
        for _, labels in cases:
            for label, block in labels.items():
                assert block["envelope_line_reading"] in ESTIMATOR_WORDS, label
                amplitude = block["envelope_line_amplitude"]
                assert isinstance(amplitude, float) and math.isfinite(amplitude)
                assert amplitude >= 0.0, label

    def test_each_reading_is_derived_from_the_bins_of_the_tested_window(self, cases):
        """Recomputed here from the envelope spectrum alone: a lower bound is
        the largest bin of the window times ``4 / (n - 1)``; an interpolated
        amplitude is the closed form for a long Hann window, which differs
        from the exact one by terms of order ``1 / n``."""
        seen = set()
        for signal, labels in cases:
            freqs, mags = envelope_spectrum_arrays(signal, FS, BAND_10K)
            to_unit = 4.0 / (signal.size - 1)
            for label, block in labels.items():
                line_hz = block["expected_hz"] * (2.0 if label == "BSF" else 1.0)
                hit = amplitude_near_frequency(freqs, mags, line_hz, 5.0)
                peak = int(np.flatnonzero(freqs == hit["frequency_hz"])[0])
                assert block["envelope_amplitude"] == hit["amplitude"], label
                assert block["envelope_peak_hz"] == hit["frequency_hz"], label
                seen.add(block["envelope_line_reading"])
                if block["envelope_line_reading"] == LINE_LOWER_BOUND:
                    assert block["envelope_line_amplitude"] == pytest.approx(
                        hit["amplitude"] * to_unit, rel=1e-12
                    ), label
                else:
                    assert block["envelope_line_reading"] == LINE_INTERPOLATED, label
                    expected = to_unit * hann_interpolated(
                        mags[peak - 1], mags[peak], mags[peak + 1]
                    )
                    assert block["envelope_line_amplitude"] == pytest.approx(
                        expected, rel=1e-3
                    ), label
                    assert (
                        block["envelope_line_amplitude"] >= hit["amplitude"] * to_unit
                    )
        assert LINE_INTERPOLATED in seen

    def test_a_line_at_the_start_of_the_spectrum_keeps_its_bin_amplitude(self):
        """A window that holds the second bin only (0.2 Hz on a 10 s record)
        has no two bins below its peak: the estimator does not interpolate,
        and the value is the bin amplitude in the unit of the signal."""
        signal = modulated_carrier(10.0)
        block = snapshot_of(signal, {"LOW": 0.2 / SHAFT_HZ})["bearing"]["labels"]["LOW"]
        hit = largest_bin(signal, 0.2)
        assert hit["bins_searched"] == 1
        assert block["envelope_line_reading"] == LINE_LOWER_BOUND
        assert block["envelope_line_amplitude"] == pytest.approx(
            hit["amplitude"] * 4.0 / (signal.size - 1), rel=1e-12
        )

    def test_a_window_without_a_bin_stores_zero_and_no_reading(self):
        """0.25 Hz on a 10 s record lies between the bins at 0.2 and 0.3 Hz
        and its window reaches neither: nothing is read, and the line
        amplitude is the zero ``envelope_amplitude`` already stores there."""
        signal = modulated_carrier(10.0)
        block = snapshot_of(signal, {"NONE": 0.25 / SHAFT_HZ})["bearing"]["labels"][
            "NONE"
        ]
        assert largest_bin(signal, 0.25)["bins_searched"] == 0
        assert block["envelope_amplitude"] == 0.0
        assert block["envelope_peak_hz"] is None
        assert block["envelope_line_amplitude"] == 0.0
        assert block["envelope_line_reading"] is None


# ---------------------------------------------------------------------------
# What a snapshot gains
# ---------------------------------------------------------------------------


def differing_paths(old: Any, new: Any, path: str = "") -> set[str]:
    """The key paths at which two JSON trees differ, a bearing label written
    as ``*``; numbers within the tolerance of the golden comparison."""
    if isinstance(old, dict) and isinstance(new, dict):
        paths: set[str] = set()
        for key in set(old) | set(new):
            name = "*" if path.endswith(".labels") else key
            if key not in old or key not in new:
                paths.add(f"{path}.{name}")
            else:
                paths |= differing_paths(old[key], new[key], f"{path}.{name}")
        return paths
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        paths = set()
        for index, (old_item, new_item) in enumerate(zip(old, new)):
            paths |= differing_paths(old_item, new_item, f"{path}[{index}]")
        return paths
    if (
        isinstance(old, float)
        and isinstance(new, float)
        and new == pytest.approx(old, rel=1e-6, abs=1e-6)
    ):
        return set()
    return set() if old == new and type(old) is type(new) else {path}


def without_line_keys(snapshot: dict[str, Any]) -> dict[str, Any]:
    """*snapshot* as it would have been recorded before: a copy whose labels
    hold neither of the two keys."""
    stripped = copy.deepcopy(snapshot)
    if stripped["bearing"] is not None:
        for block in stripped["bearing"]["labels"].values():
            for key in LINE_KEYS:
                del block[key]
    return stripped


class TestWhatASnapshotGains:
    @pytest.mark.parametrize("name", sorted(RECORDED_BEFORE["cases"]))
    def test_only_the_two_keys_of_each_label(self, name):
        case = RECORDED_BEFORE["cases"][name]
        current = json.loads(canonical_json(computed_now(case)))
        expected = (
            set()
            if case["snapshot"]["bearing"] is None
            else {f".bearing.labels.*.{key}" for key in LINE_KEYS}
        )
        assert differing_paths(case["snapshot"], current) == expected
        assert differing_paths(case["snapshot"], without_line_keys(current)) == set()

    def test_the_version_the_lineage_and_the_snapshot_id_stay(self):
        """No stored number changes, so there is no version step: a snapshot
        computed now has the lineage key and, for the same measurement and
        context, the snapshot id of the one recorded before. The ledger never
        writes a snapshot id twice, so the earlier one stays as it is."""
        case = RECORDED_BEFORE["cases"]["catalog_bearing_group2_rigid"]
        before, now = case["snapshot"], computed_now(case)
        assert s.ALGORITHM_VERSION == 2
        assert processing_id() == RECORDED_BEFORE["processing_id"]
        assert now["processing"] == before["processing"]
        assert now["context_digest"] == before["context_digest"]
        ids = {
            snapshot_id(
                mid(1), one["processing"]["processing_id"], one["context_digest"]
            )
            for one in (before, now)
        }
        assert len(ids) == 1


# ---------------------------------------------------------------------------
# Which quantity an assessment reads
# ---------------------------------------------------------------------------

#: The golden case whose resolved context the events below reproduce.
CASE = RECORDED_BEFORE["cases"]["catalog_bearing_group2_rigid"]

#: Its snapshot as recorded before, and as the code computes it now.
BEFORE = CASE["snapshot"]
NOW = json.loads(canonical_json(computed_now(CASE)))

LABELS = ("BPFO", "BPFI", "BSF", "FTF")

#: Slots of every history below: a reference of ten and four to assess.
SLOTS = 14


def crafted(
    snapshot: dict[str, Any],
    *,
    bin_factor: float = 1.0,
    line_factor: float = 1.0,
    readings: Optional[dict[str, Optional[str]]] = None,
    num_samples: Optional[int] = None,
) -> dict[str, Any]:
    """A copy of *snapshot* with the BPFO values scaled, by numbers: the
    spectrum bin by *bin_factor*, the line amplitude (when the snapshot holds
    one) by *line_factor*; the readings of *readings* replaced; the recorded
    number of samples replaced by *num_samples*."""
    out = copy.deepcopy(snapshot)
    bpfo = out["bearing"]["labels"]["BPFO"]
    bpfo["envelope_amplitude"] *= bin_factor
    if "envelope_line_amplitude" in bpfo:
        bpfo["envelope_line_amplitude"] *= line_factor
    for label, reading in (readings or {}).items():
        out["bearing"]["labels"][label]["envelope_line_reading"] = reading
    if num_samples is not None:
        out["processing"]["effective"]["num_samples"] = num_samples
    return out


#: NOW with every label read as interpolated, so that a history counts only
#: the readings a test sets.
KEYED = crafted(NOW, readings={label: LINE_INTERPOLATED for label in LABELS})


def recorded(
    snapshot: dict[str, Any], index: int, point_version: int = 1
) -> dict[str, Any]:
    """The ``health_snapshot_computed`` event of *snapshot* for measurement
    *index*, with the payload keys the ledger service writes; computed under
    version *point_version* of the point declaration."""
    measurement_id = mid(index)
    payload = {
        "snapshot_id": snapshot_id(
            measurement_id,
            snapshot["processing"]["processing_id"],
            snapshot["context_digest"],
        ),
        "measurement_id": measurement_id,
        "measurement_point_id": POINT,
        "processing": snapshot["processing"],
        "context_digest": snapshot["context_digest"],
        "context": snapshot["context"],
        "point_declaration_version": point_version,
        "indicators": snapshot["indicators"],
        "one_x": snapshot["one_x"],
        "bearing": snapshot["bearing"],
        "iso": snapshot["iso"],
        "missing": snapshot["missing"],
    }
    return make_event(EVENT_HEALTH_SNAPSHOT_COMPUTED, ASSET, copy.deepcopy(payload))


def history(
    snapshot_of_slot: Callable[[int], dict[str, Any]],
    baseline: Optional[Sequence[int]] = None,
) -> list[dict[str, Any]]:
    """The point, then per slot one measurement and the snapshot
    ``snapshot_of_slot(index)`` gives it; a declared baseline over the slots
    *baseline* closes the history."""
    events = [point_event()]
    for index in range(1, SLOTS + 1):
        events.append(measurement_event(index))
        events.append(recorded(snapshot_of_slot(index), index))
    if baseline is not None:
        events.append(baseline_event(list(baseline)))
    return events


def quantity(
    used: Optional[str],
    with_line: int,
    not_interpolated: Optional[dict[str, int]] = None,
    *,
    with_labels: int = SLOTS,
    evaluated: int = SLOTS,
) -> dict[str, Any]:
    """The ``observed.envelope_quantity`` block."""
    return {
        "used": used,
        "slots_with_line_amplitude": with_line,
        "slots_with_bearing_labels": with_labels,
        "slots_evaluated": evaluated,
        "slots_not_interpolated": not_interpolated,
    }


NONE_NOT_INTERPOLATED = {label: 0 for label in LABELS}


def envelope_of(snapshot: dict[str, Any], key: str, label: str = "BPFO") -> float:
    return float(snapshot["bearing"]["labels"][label][key])


def assert_current_and_classified(result: dict[str, Any]) -> None:
    """*result* is assessed on the current lineage with its bearing evidence
    classified: nothing was made legacy and nothing asks for re-processing."""
    assert result["status"] == "assessed"
    lineage = result["lineage"]
    assert lineage["processing_id"] == processing_id()
    assert lineage["is_current"] is True
    assert lineage["algorithm_version"] == 2
    assert lineage["missing_for_current"] == 0
    assert lineage["stale_context"] == 0
    assert {e["basis"] for e in result["assessed"]["evidence"].values()} == {
        "reference_relative"
    }
    assert REPROCESS_CALL not in result["message"]
    assert "This assessment uses lineage" not in result["message"]


def differing_result_paths(first: dict[str, Any], second: dict[str, Any]) -> set[str]:
    """The key paths at which two assessment payloads differ, exactly."""
    return differing_paths(
        json.loads(canonical_json(first)), json.loads(canonical_json(second))
    )


class TestQuantityOfAnAssessment:
    def test_the_two_quantities_and_the_keys_they_are_read_from(self):
        assert assessment.ENVELOPE_QUANTITIES == ("line_amplitude", "spectrum_bin")
        assert assessment._ENVELOPE_KEYS == {
            "line_amplitude": "envelope_line_amplitude",
            "spectrum_bin": "envelope_amplitude",
        }

    def test_the_fixture_is_a_recorded_history_of_the_golden_context(self):
        """The events reproduce the resolved context of the golden case, so
        its snapshots are the ones their current declarations produce; the
        two quantities are far enough apart that no band could hold both
        unnoticed."""
        assert digest_of(measurement_event(1), point_event()) == NOW["context_digest"]
        assert differing_paths(BEFORE, without_line_keys(NOW)) == set()
        assert all(key not in BEFORE["bearing"]["labels"]["BPFO"] for key in LINE_KEYS)
        assert NOW["bearing"]["labels"]["BPFO"]["state"] == "supported"
        assert envelope_of(NOW, "envelope_amplitude") > 1000.0 * envelope_of(
            NOW, "envelope_line_amplitude"
        )

    def test_a_history_recorded_before_reads_the_spectrum_bin(self):
        """No slot holds the keys: the spectrum bin for every slot, on the
        current lineage, the bearing evidence classified as it was."""
        view = view_of(history(lambda index: BEFORE))
        recorded_view = canonical_json(view)
        result = assess(view)
        assert canonical_json(view) == recorded_view
        assert_current_and_classified(result)
        assert result["observed"]["envelope_quantity"] == quantity("spectrum_bin", 0)
        for label in LABELS:
            stats = result["observed"]["reference_statistics"][f"envelope_{label}"]
            assert stats["mean"] == pytest.approx(
                envelope_of(BEFORE, "envelope_amplitude", label), rel=1e-12
            )
        assert result["assessed"]["classification"] == "no_change"

    def test_a_new_acquisition_leaves_an_earlier_history_on_the_spectrum_bin(self):
        """Thirteen slots recorded before and a latest one that holds the
        keys, its spectrum bin three times the reference and its line
        amplitude unchanged. The spectrum bin is read for every slot, the
        result says so, and the classification is the one the same history
        gives when the latest snapshot holds no key: nothing differs but the
        count of slots that hold one."""
        latest = crafted(NOW, bin_factor=3.0)

        def mixed(index: int) -> dict[str, Any]:
            return latest if index == SLOTS else BEFORE

        def as_before(index: int) -> dict[str, Any]:
            return without_line_keys(latest) if index == SLOTS else BEFORE

        result = assess(view_of(history(mixed)))
        assert_current_and_classified(result)
        assert result["observed"]["envelope_quantity"] == quantity("spectrum_bin", 1)
        assert result["observed"]["latest"]["envelope_BPFO"] == pytest.approx(
            3.0 * envelope_of(BEFORE, "envelope_amplitude"), rel=1e-12
        )
        evidence = result["assessed"]["evidence"]["BPFO"]
        assert evidence["classification"] == "unconfirmed_single_acquisition"
        assert result["assessed"]["indicators_driving"] == ["evidence_BPFO"]

        twin = assess(view_of(history(as_before)))
        assert twin["observed"]["envelope_quantity"] == quantity("spectrum_bin", 0)
        assert differing_result_paths(result, twin) == {
            ".observed.envelope_quantity.slots_with_line_amplitude"
        }

    @pytest.mark.parametrize("without", [1, 5, 10, 13])
    def test_one_slot_without_the_keys_keeps_every_slot_on_the_spectrum_bin(
        self, without
    ):
        """Whichever slot lacks the keys, in the reference or after it."""
        result = assess(
            view_of(history(lambda index: BEFORE if index == without else KEYED))
        )
        assert_current_and_classified(result)
        assert result["observed"]["envelope_quantity"] == quantity(
            "spectrum_bin", SLOTS - 1
        )
        stats = result["observed"]["reference_statistics"]["envelope_BPFO"]
        assert stats["mean"] == pytest.approx(
            envelope_of(BEFORE, "envelope_amplitude"), rel=1e-12
        )
        assert stats["std"] == pytest.approx(0.0, abs=1e-9)

    def test_a_label_without_a_usable_line_amplitude_counts_as_a_slot_without(self):
        partly = copy.deepcopy(KEYED)
        partly["bearing"]["labels"]["FTF"]["envelope_line_amplitude"] = None
        result = assess(view_of(history(lambda index: partly if index == 3 else KEYED)))
        assert result["observed"]["envelope_quantity"] == quantity(
            "spectrum_bin", SLOTS - 1
        )

    def test_every_slot_with_the_keys_reads_the_line_amplitude(self):
        """Every evaluated slot holds the keys. The band and the series are
        the line amplitudes, in the unit of the point; the spectrum bins,
        three times larger in the last four slots, are not read: on them the
        same history is a persistent change."""

        def bins_rise(index: int) -> dict[str, Any]:
            return crafted(KEYED, bin_factor=3.0) if index > 10 else KEYED

        result = assess(view_of(history(bins_rise)))
        assert_current_and_classified(result)
        assert result["observed"]["envelope_quantity"] == quantity(
            "line_amplitude", SLOTS, NONE_NOT_INTERPOLATED
        )
        for label in LABELS:
            stats = result["observed"]["reference_statistics"][f"envelope_{label}"]
            own = envelope_of(KEYED, "envelope_line_amplitude", label)
            assert stats["mean"] == pytest.approx(own, rel=1e-12), label
            assert stats["unit"] == "g"
            assert result["observed"]["latest"][f"envelope_{label}"] == pytest.approx(
                own, rel=1e-12
            )
        assert result["derived"]["per_indicator"]["envelope_BPFO"][
            "classification"
        ] == ("no_change")
        assert result["assessed"]["evidence"]["BPFO"]["classification"] == "no_change"
        assert result["assessed"]["classification"] == "no_change"

        on_bins = assess(
            view_of(history(lambda index: without_line_keys(bins_rise(index))))
        )
        assert on_bins["observed"]["envelope_quantity"] == quantity("spectrum_bin", 0)
        assert on_bins["assessed"]["evidence"]["BPFO"]["classification"] == (
            "persistent_change"
        )

    def test_a_rise_of_the_line_amplitude_is_classified_on_it(self):
        """The line amplitude doubles in the last four slots while the
        spectrum bin stays: the envelope indicator and the bearing evidence
        of the supported label change, by the rules they already have."""
        result = assess(
            view_of(
                history(
                    lambda index: (
                        crafted(KEYED, line_factor=2.0) if index > 10 else KEYED
                    )
                )
            )
        )
        assert_current_and_classified(result)
        assert result["observed"]["envelope_quantity"]["used"] == "line_amplitude"
        verdict = result["derived"]["per_indicator"]["envelope_BPFO"]
        assert verdict["classification"] == "persistent_change"
        assert result["observed"]["latest"]["envelope_BPFO"] == pytest.approx(
            2.0 * envelope_of(KEYED, "envelope_line_amplitude"), rel=1e-12
        )
        evidence = result["assessed"]["evidence"]["BPFO"]
        assert evidence["classification"] == "persistent_change"
        assert evidence["criterion"] == (
            "supported bearing evidence above the reference band in 4 of the last "
            "4 acquisitions, 4 consecutive"
        )
        assert result["assessed"]["indicators_driving"] == ["evidence_BPFO"]

    def test_a_slot_read_as_a_lower_bound_is_counted_and_changes_nothing(self):
        """One reference slot whose BPFO line could not be interpolated: the
        count says so for that label, and every other value of the result is
        the one the history gives with that line interpolated."""
        lower = crafted(KEYED, readings={"BPFO": LINE_LOWER_BOUND})
        result = assess(view_of(history(lambda index: lower if index == 4 else KEYED)))
        assert result["observed"]["envelope_quantity"] == quantity(
            "line_amplitude", SLOTS, {**NONE_NOT_INTERPOLATED, "BPFO": 1}
        )
        twin = assess(view_of(history(lambda index: KEYED)))
        assert differing_result_paths(result, twin) == {
            ".observed.envelope_quantity.slots_not_interpolated.BPFO"
        }

    def test_a_window_without_a_bin_is_counted_as_not_interpolated(self):
        """A label whose tested window holds no bin stores a line amplitude
        of zero and no reading: the four envelope values set below are read
        from the snapshot of such a window. Zero is a line amplitude, so the
        slot counts among those that hold one and the history is read on the
        line amplitude; its label counts among the readings that were not
        interpolated, beside the slot whose reading is a largest bin."""
        stored = snapshot_of(modulated_carrier(10.0), {"NONE": 0.25 / SHAFT_HZ})
        no_bin = {
            key: stored["bearing"]["labels"]["NONE"][key]
            for key in ("envelope_amplitude", "envelope_peak_hz", *LINE_KEYS)
        }
        assert no_bin == {
            "envelope_amplitude": 0.0,
            "envelope_peak_hz": None,
            "envelope_line_amplitude": 0.0,
            "envelope_line_reading": None,
        }
        empty = copy.deepcopy(KEYED)
        empty["bearing"]["labels"]["FTF"].update(no_bin)
        lower = crafted(KEYED, readings={"FTF": LINE_LOWER_BOUND})

        def slot(index: int) -> dict[str, Any]:
            return {4: empty, 12: lower}.get(index, KEYED)

        result = assess(view_of(history(slot)))
        assert result["status"] == "assessed"
        assert result["observed"]["envelope_quantity"] == quantity(
            "line_amplitude", SLOTS, {**NONE_NOT_INTERPOLATED, "FTF": 2}
        )
        only_lower = assess(
            view_of(history(lambda index: lower if index == 12 else KEYED))
        )
        assert only_lower["observed"]["envelope_quantity"] == quantity(
            "line_amplitude", SLOTS, {**NONE_NOT_INTERPOLATED, "FTF": 1}
        )

    def test_the_readings_of_a_computed_history_are_counted_as_stored(self):
        """With the snapshot as computed, in every slot: each label counts
        the slots whose stored reading is not the interpolated one."""
        result = assess(view_of(history(lambda index: NOW)))
        expected = {
            label: (
                0
                if NOW["bearing"]["labels"][label]["envelope_line_reading"]
                == LINE_INTERPOLATED
                else SLOTS
            )
            for label in LABELS
        }
        assert result["observed"]["envelope_quantity"] == quantity(
            "line_amplitude", SLOTS, expected
        )

    def test_a_slot_without_a_bearing_block_carries_no_label_to_read(self):
        """A slot whose snapshot has no bearing block holds no envelope value
        of either quantity: it does not decide which one the others are read
        in, and it is counted apart."""
        bare = copy.deepcopy(KEYED)
        bare["bearing"] = None
        bare["missing"] = {"bearing": {"reason": "not computed", "remedy": "none"}}
        result = assess(view_of(history(lambda index: bare if index == 12 else KEYED)))
        assert result["status"] == "assessed"
        assert result["observed"]["envelope_quantity"] == quantity(
            "line_amplitude", SLOTS - 1, NONE_NOT_INTERPOLATED, with_labels=SLOTS - 1
        )
        assert "envelope_BPFO" in result["observed"]["indicators_unavailable"]

    def test_the_capture_comparison_still_leaves_out_another_capture(self):
        """The line amplitude changes no rule: a slot six times longer than
        the reference is listed, and the envelope indicators are unavailable
        while it is in the evaluated history."""
        longer = crafted(
            KEYED, num_samples=6 * KEYED["processing"]["effective"]["num_samples"]
        )
        result = assess(
            view_of(history(lambda index: longer if index == 12 else KEYED))
        )
        assert result["observed"]["envelope_quantity"]["used"] == "line_amplitude"
        excluded = result["observed"]["capture_comparison"]["excluded"]
        assert [entry["measurement_id"] for entry in excluded] == [mid(12)]
        assert excluded[0]["reasons"] == ["capture_duration_differs"]
        assert set(result["observed"]["indicators_unavailable"]) == {
            f"envelope_{label}" for label in LABELS
        }

    def test_two_assessments_of_one_view_give_the_same_bytes(self):
        view = view_of(history(lambda index: BEFORE if index <= 7 else KEYED))
        assert canonical_json(assess(view)) == canonical_json(assess(view))


class TestBaselineOverAcquisitionsWithTheKeys:
    """A history that began before: seven slots without the keys, then seven
    with them."""

    @staticmethod
    def began_before(index: int) -> dict[str, Any]:
        return BEFORE if index <= 7 else KEYED

    def test_the_automatic_reference_keeps_it_on_the_spectrum_bin(self):
        result = assess(view_of(history(self.began_before)))
        assert_current_and_classified(result)
        assert result["reference"]["kind"] == "automatic_window"
        assert result["observed"]["envelope_quantity"] == quantity("spectrum_bin", 7)

    def test_a_requested_window_does_not_move_it(self):
        """The automatic reference is always the first slots, whatever the
        window asked for the slots assessed."""
        params = assessment.AssessmentParams(acquired_since=acquired(12))
        result = assess(view_of(history(self.began_before)), params=params)
        assert result["status"] == "assessed"
        assert result["observed"]["slots_assessed"] == 13
        assert result["observed"]["envelope_quantity"] == quantity(
            "spectrum_bin", 6, evaluated=13, with_labels=13
        )

    def test_a_baseline_declared_over_slots_with_the_keys_moves_it(self):
        """Members 8 to 10, all with the keys. The evaluated set is the
        members and the slots after the last one; the seven slots recorded
        before lie before the baseline, are listed as excluded and are not
        evaluated, so every evaluated slot holds the keys and the line
        amplitude is read."""
        result = assess(view_of(history(self.began_before, baseline=range(8, 11))))
        assert_current_and_classified(result)
        reference = result["reference"]
        assert reference["kind"] == "declared_baseline"
        assert reference["measurement_ids"] == [mid(i) for i in (8, 9, 10)]
        assert reference["excluded_inside_span"] == [mid(i) for i in range(1, 8)]
        assert result["observed"]["slots_assessed"] == 7
        assert result["observed"]["acquisitions_assessed"] == 4
        assert result["observed"]["envelope_quantity"] == quantity(
            "line_amplitude", 7, NONE_NOT_INTERPOLATED, with_labels=7, evaluated=7
        )
        stats = result["observed"]["reference_statistics"]["envelope_BPFO"]
        assert stats["n"] == 3
        assert stats["mean"] == pytest.approx(
            envelope_of(KEYED, "envelope_line_amplitude"), rel=1e-12
        )

    def test_a_baseline_with_a_member_recorded_before_does_not(self):
        result = assess(view_of(history(self.began_before, baseline=range(7, 11))))
        assert result["status"] == "assessed"
        assert result["observed"]["envelope_quantity"] == quantity(
            "spectrum_bin", 7, with_labels=8, evaluated=8
        )


# ---------------------------------------------------------------------------
# A history recorded before, re-processed under another context
# ---------------------------------------------------------------------------

#: What the point declares anew in the histories below: another support
#: type, so that every measurement of the point resolves to a context digest
#: no recorded snapshot has.
REDECLARED = {"support_type": "flexible"}

#: The snapshot the code computes now for the golden case under that
#: declaration: what re-processing writes for a measurement of the point.
REPROCESSED = json.loads(
    canonical_json(computed_now({**CASE, "point": {**CASE["point"], **REDECLARED}}))
)


def redeclared_point() -> dict[str, Any]:
    """Version 2 of the point declaration, recorded after every acquisition."""
    return point_event(
        2,
        recorded_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
        changed=sorted(REDECLARED),
        **REDECLARED,
    )


def reprocessed_history(indices: Collection[int]) -> list[dict[str, Any]]:
    """A history recorded before (no snapshot holds the keys), the point
    declared again with another support type, then what re-processing appends
    for the measurements *indices*: one further snapshot each, under the new
    context digest. The snapshots recorded before stay in the history."""
    events = history(lambda index: BEFORE)
    events.append(redeclared_point())
    events.extend(recorded(REPROCESSED, index, 2) for index in sorted(indices))
    return events


class TestReprocessedUnderAnotherContext:
    """A recorded snapshot is never rewritten, but a measurement can get a
    further one: once the point declares another context, the snapshot of
    every measurement of the point is no longer the current one, and
    re-processing writes a new snapshot for each, which holds the two keys.
    The assessment reads, per slot, the snapshot of the current declarations
    when the ledger holds it and the latest one otherwise."""

    def test_the_fixture_is_what_reprocessing_adds_to_a_recorded_history(self):
        """Same lineage, another context digest (the one the declarations
        resolve to), the bearing block of the snapshot recorded before plus
        the two keys; in the view both snapshots of a measurement, the
        earlier one first and as it was."""
        assert REPROCESSED["context_digest"] != BEFORE["context_digest"]
        assert REPROCESSED["context_digest"] == digest_of(
            measurement_event(1), redeclared_point()
        )
        assert REPROCESSED["processing"] == BEFORE["processing"]
        assert differing_paths(BEFORE["bearing"], REPROCESSED["bearing"]) == {
            f".labels.*.{key}" for key in LINE_KEYS
        }
        view = view_of(reprocessed_history(range(1, SLOTS + 1)))
        for index in range(1, SLOTS + 1):
            earlier, later = view["measurements"][mid(index)]["snapshots"]
            assert earlier["context_digest"] == BEFORE["context_digest"]
            assert later["context_digest"] == REPROCESSED["context_digest"]
            for block in earlier["bearing"]["labels"].values():
                assert all(key not in block for key in LINE_KEYS)
            for block in later["bearing"]["labels"].values():
                assert all(key in block for key in LINE_KEYS)

    def test_every_slot_reprocessed_moves_the_history_to_the_line_amplitude(self):
        """Every evaluated slot is read from the snapshot re-processing
        wrote, so every one holds the keys: the line amplitude is read, on
        the same lineage, with no slot left on a previous declaration."""
        result = assess(view_of(reprocessed_history(range(1, SLOTS + 1))))
        assert_current_and_classified(result)
        labels = REPROCESSED["bearing"]["labels"]
        assert result["observed"]["envelope_quantity"] == quantity(
            "line_amplitude",
            SLOTS,
            {
                label: (
                    0
                    if labels[label]["envelope_line_reading"] == LINE_INTERPOLATED
                    else SLOTS
                )
                for label in LABELS
            },
        )
        for label in LABELS:
            own = envelope_of(REPROCESSED, "envelope_line_amplitude", label)
            stats = result["observed"]["reference_statistics"][f"envelope_{label}"]
            assert stats["mean"] == pytest.approx(own, rel=1e-12), label
            assert result["observed"]["latest"][f"envelope_{label}"] == pytest.approx(
                own, rel=1e-12
            )

    @pytest.mark.parametrize(
        "reprocessed",
        [range(0), range(1, 11), range(11, SLOTS + 1), [SLOTS], range(1, SLOTS)],
        ids=["none", "the reference", "after it", "the latest", "all but the latest"],
    )
    def test_a_history_partly_reprocessed_stays_on_the_spectrum_bin(self, reprocessed):
        """While a slot is still read from its snapshot recorded before (it
        stands in, and the slot is counted as scored under a previous
        declaration), every slot is read on the spectrum bin, the
        re-processed ones too: the reference and the latest value are the
        bins, more than a thousand times the line amplitudes beside them."""
        result = assess(view_of(reprocessed_history(reprocessed)))
        assert result["status"] == "assessed"
        assert result["lineage"]["is_current"] is True
        assert result["lineage"]["stale_context"] == SLOTS - len(reprocessed)
        assert result["observed"]["envelope_quantity"] == quantity(
            "spectrum_bin", len(reprocessed)
        )
        for label in LABELS:
            own = envelope_of(BEFORE, "envelope_amplitude", label)
            stats = result["observed"]["reference_statistics"][f"envelope_{label}"]
            assert stats["mean"] == pytest.approx(own, rel=1e-6), label
            assert stats["std"] <= 1e-6 * own, label
            assert result["observed"]["latest"][f"envelope_{label}"] == pytest.approx(
                own, rel=1e-6
            )
        assert result["assessed"]["classification"] == "no_change"


# ---------------------------------------------------------------------------
# Through the tools
# ---------------------------------------------------------------------------

#: Acquisitions of the histories recorded through the tools: a provisional
#: reference of four and one to assess.
LOADED = 5

#: The point as the tools declare it: a catalog bearing whose outer-race
#: frequency at 1800 rpm is the modulation frequency of the carrier.
POINT_DECLARATION = {
    "bearing_id": "6205",
    "machine_group": 2,
    "support_type": "rigid",
    "expected_signal_unit": "g",
    "expected_direction": "horizontal",
    "nominal_rpm": RPM,
    "declared_by": "test",
}


def call(tool: Callable[..., Any], **arguments: Any) -> Any:
    """One direct local call of a tool function."""
    return asyncio.run(tool(AsyncMock(), **arguments))


def declare_point(**changes: Any) -> Any:
    return call(
        asset_tools.declare_measurement_point,
        asset_id=ASSET,
        measurement_point_id=POINT,
        **{**POINT_DECLARATION, **changes},
    )


def assessed(**arguments: Any) -> Any:
    """``assess_asset_change`` of the point, which has to be assessed."""
    result = call(
        asset_tools.assess_asset_change,
        asset_id=ASSET,
        measurement_point_id=POINT,
        **arguments,
    )
    assert result.status == "assessed", result.message
    return result


def stored_snapshots() -> dict[str, list[dict[str, Any]]]:
    """The snapshot payloads of the ledger on disk, per measurement, in the
    order they were written."""
    found: dict[str, list[dict[str, Any]]] = {}
    for event in LedgerStore(get_ledger_dir()).read(ASSET).events:
        if event["event_type"] == EVENT_HEALTH_SNAPSHOT_COMPUTED:
            payload = event["payload"]
            found.setdefault(payload["measurement_id"], []).append(payload)
    return found


def holds_the_keys(snapshot: dict[str, Any]) -> bool:
    """Whether every catalog label of *snapshot* holds the two keys (False
    when none does; a snapshot that holds them for some labels only fails)."""
    labels = snapshot["bearing"]["labels"]
    assert set(labels) == set(LABELS)
    held = {key in block for block in labels.values() for key in LINE_KEYS}
    assert len(held) == 1
    return held.pop()


@pytest.fixture
def load(sandbox_data_dir) -> Iterator[Callable[[int], dict[str, Any]]]:
    """A function that writes acquisition *index* of the point (one second of
    the modulated carrier with a little noise of its own, so that every file
    is another measurement) with its companion, loads it with ``load_signal``
    and returns what the ledger recorded for it."""
    repository = get_repository()
    loaded: list[str] = []

    def load_one(index: int) -> dict[str, Any]:
        carrier = modulated_carrier(1.0)
        noise = np.random.default_rng(index).standard_normal(carrier.size)
        name = f"line_amplitude_{index}"
        np.savetxt(sandbox_data_dir / f"{name}.csv", carrier + 0.01 * noise)
        companion = {
            "sampling_rate": FS,
            "signal_unit": "g",
            "measurement": {
                "asset_id": ASSET,
                "measurement_point_id": POINT,
                "acquired_at": acquired(index),
                "rpm": RPM,
                "direction": "horizontal",
                "sensor_id": "ACC01",
            },
        }
        (sandbox_data_dir / f"{name}_metadata.json").write_text(
            json.dumps(companion), encoding="utf-8"
        )
        info = call(acquisition_tools.load_signal, filepath=f"{name}.csv")
        loaded.append(info.signal_id)
        assert info.measurement["ledger_status"] == "recorded"
        assert info.measurement["snapshot_status"] == "complete"
        return info.measurement

    yield load_one
    for signal_id in loaded:
        repository.clear_signal(signal_id)


class TestThroughTheTools:
    """From ``declare_measurement_point`` and ``load_signal`` to
    ``assess_asset_change``, on a ledger directory of the test: every
    snapshot here is computed and written by the ledger service."""

    def test_a_point_first_recorded_now_is_assessed_on_the_line_amplitude(self, load):
        assert declare_point().bearing_in_catalog is True
        ids = [load(index)["measurement_id"] for index in range(1, LOADED + 1)]

        snapshots = stored_snapshots()
        assert sorted(snapshots) == sorted(ids)
        not_interpolated = {label: 0 for label in LABELS}
        for measurement_id in ids:
            (snapshot,) = snapshots[measurement_id]
            assert holds_the_keys(snapshot)
            for label, block in snapshot["bearing"]["labels"].items():
                amplitude = block["envelope_line_amplitude"]
                assert isinstance(amplitude, float) and math.isfinite(amplitude)
                assert block["envelope_line_reading"] in ESTIMATOR_WORDS, label
                not_interpolated[label] += (
                    block["envelope_line_reading"] != LINE_INTERPOLATED
                )
            bpfo = snapshot["bearing"]["labels"]["BPFO"]
            assert bpfo["envelope_line_reading"] == LINE_INTERPOLATED
            assert bpfo["envelope_line_amplitude"] == pytest.approx(
                CARRIER_AMPLITUDE * MODULATION_DEPTH, rel=0.02
            )

        result = assessed()
        assert result.lineage["processing_id"] == processing_id()
        assert result.lineage["stale_context"] == 0
        assert [
            entry["measurement_id"]
            for entry in result.observed["measurement_ids_assessed"]
        ] == [ids[-1]]
        assert result.observed["envelope_quantity"] == quantity(
            "line_amplitude",
            LOADED,
            not_interpolated,
            with_labels=LOADED,
            evaluated=LOADED,
        )
        latest = snapshots[ids[-1]][0]["bearing"]["labels"]
        for label in LABELS:
            assert result.observed["latest"][f"envelope_{label}"] == pytest.approx(
                latest[label]["envelope_line_amplitude"], rel=1e-12
            ), label

    def test_reprocessing_under_another_context_moves_an_earlier_history(
        self, load, sandbox_data_dir, monkeypatch
    ):
        """The acquisitions are loaded while the service drops the two keys
        from the snapshot it computes, as it recorded them before. The point
        then declares another support type, and re-processing writes a
        further snapshot per measurement: two of the five first, with the
        service function, then the rest with ``reprocess=True``."""

        def as_recorded_before(*args: Any, **kwargs: Any) -> dict[str, Any]:
            return without_line_keys(compute_health_snapshot(*args, **kwargs))

        assert declare_point().bearing_in_catalog is True
        with monkeypatch.context() as before:
            before.setattr(service, "compute_health_snapshot", as_recorded_before)
            ids = [load(index)["measurement_id"] for index in range(1, LOADED + 1)]
        recorded_before = stored_snapshots()
        assert [len(recorded_before[i]) for i in ids] == [1] * LOADED
        assert not any(holds_the_keys(recorded_before[i][0]) for i in ids)

        def envelope_quantity(with_line: int, not_interpolated=None) -> dict[str, Any]:
            return quantity(
                "line_amplitude" if not_interpolated is not None else "spectrum_bin",
                with_line,
                not_interpolated,
                with_labels=LOADED,
                evaluated=LOADED,
            )

        earlier = assessed()
        assert earlier.lineage["stale_context"] == 0
        assert earlier.observed["envelope_quantity"] == envelope_quantity(0)

        redeclared = declare_point(**REDECLARED)
        assert redeclared.changed == sorted(REDECLARED)
        assert redeclared.measurements_with_stale_context == LOADED
        waiting = assessed()
        assert waiting.lineage["stale_context"] == LOADED
        assert waiting.observed["envelope_quantity"] == envelope_quantity(0)
        assert stored_snapshots() == recorded_before

        block = service.reprocess_stale_snapshots(
            ASSET,
            POINT,
            store=LedgerStore(get_ledger_dir()),
            data_dir=sandbox_data_dir,
            limit=2,
        )
        assert (block["reprocessed"], block["remaining"]) == (2, LOADED - 2)
        partly = assessed()
        assert partly.lineage["stale_context"] == LOADED - 2
        assert partly.observed["envelope_quantity"] == envelope_quantity(2)
        bins = recorded_before[ids[-1]][0]["bearing"]["labels"]
        for label in LABELS:
            assert partly.observed["latest"][f"envelope_{label}"] == pytest.approx(
                bins[label]["envelope_amplitude"], rel=1e-12
            ), label
            assert partly.observed["reference_statistics"][f"envelope_{label}"][
                "mean"
            ] == pytest.approx(
                np.mean(
                    [
                        recorded_before[i][0]["bearing"]["labels"][label][
                            "envelope_amplitude"
                        ]
                        for i in ids[:-1]
                    ]
                ),
                rel=1e-9,
            ), label

        moved = assessed(reprocess=True)
        assert moved.reprocess["reprocessed"] == LOADED - 2
        assert moved.reprocess["remaining"] == 0
        assert moved.lineage["stale_context"] == 0
        snapshots = stored_snapshots()
        not_interpolated = {label: 0 for label in LABELS}
        for measurement_id in ids:
            first, second = snapshots[measurement_id]
            assert first == recorded_before[measurement_id][0]
            assert first["snapshot_id"] != second["snapshot_id"]
            assert first["processing"]["processing_id"] == processing_id()
            assert second["processing"]["processing_id"] == processing_id()
            assert first["context"]["support_type"] == "rigid"
            assert second["context"]["support_type"] == "flexible"
            assert holds_the_keys(second)
            for label, entry in second["bearing"]["labels"].items():
                not_interpolated[label] += (
                    entry["envelope_line_reading"] != LINE_INTERPOLATED
                )
        assert moved.observed["envelope_quantity"] == envelope_quantity(
            LOADED, not_interpolated
        )
        latest = snapshots[ids[-1]][1]["bearing"]["labels"]
        for label in LABELS:
            assert moved.observed["latest"][f"envelope_{label}"] == pytest.approx(
                latest[label]["envelope_line_amplitude"], rel=1e-12
            ), label


class TestNoOtherReader:
    def test_the_projection_modules_read_no_ledger_snapshot(self):
        """The indicator series and its forecast take one series the caller
        supplies and names. They import nothing of the asset ledger and read
        no stored envelope value, so they hold no series of their own that
        could join the two quantities; a reader added there has to choose one
        quantity for a whole series as the assessment does."""
        source_dir = Path(s.__file__).resolve().parent.parent / "prognostics"
        modules = sorted(source_dir.glob("*.py"))
        assert {"indicator_series.py", "indicator_forecast.py"} <= {
            module.name for module in modules
        }
        pattern = r"asset_ledger|envelope_amplitude\b|envelope_line_amplitude"
        for module in modules:
            text = module.read_text(encoding="utf-8")
            assert not re.search(pattern, text), module.name
