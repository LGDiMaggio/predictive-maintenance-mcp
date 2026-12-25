"""Tests for asset_ledger.assessment (U6) — ISO 13374 Block 3.

Every scenario is built from NUMBERS, not signals: the fixture helpers
fabricate ``measurement_recorded`` and ``health_snapshot_computed``
payloads with chosen indicator values, wrap them in real envelopes with
``make_event`` and project them with the real ``build_asset_view``, so the
assessment is exercised on exactly the view the store would produce. From
the plan's U6 scenarios:

- AE6 (automatic window wording and the ids of the first 10 slots), AE7
  (a declared baseline citing ``declared_by`` and using only its members),
  AE8 (spike -> unconfirmed, return -> isolated, ramp -> persistent with the
  criterion text and the onset id);
- acquisition slots (one spike exported three times), the k-of-n
  persistence rule and the drift that is reported but persists nothing on
  its own, the same rules on the peak alone, a generic verdict that names
  no bearing fault, a sustained decrease (never "improved"), a reference
  with sigma 0 (the 25% floor), insufficient and provisional histories, the
  requested window (the reference is always used);
- AE3 (undeclared rpm qualifies and participates), AE4 (a velocity
  measurement is excluded and listed), AE5 (lineage counts, the newest
  complete lineage wins, a newest lineage with holes is never used);
- baseline members superseded / non-comparable, too few members (never a
  silent fallback), members without the current lineage;
- the onset coinciding with a sensor change, the bearing evidence
  presence and persistence, the envelope band of an emerging line;
- the error paths (unknown point, unknown asset: closed oracle), the
  parameter validation, determinism, the module purity.
"""

import ast
import copy
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import pytest

from predictive_maintenance_mcp.asset_ledger import assessment, service
from predictive_maintenance_mcp.asset_ledger.assessment import (
    AMPLITUDE_INDICATORS,
    ASSESSMENT_STATUSES,
    CLASSIFICATIONS,
    MIN_USABLE_SLOTS,
    AssessmentParams,
    ReprocessCoupling,
    assess_change,
    collect_point_slots,
    reprocess_call,
)
from predictive_maintenance_mcp.asset_ledger.snapshot import (
    context_digest,
    processing_id,
    resolve_context,
)
from predictive_maintenance_mcp.asset_ledger.store import (
    EVENT_BASELINE_DECLARED,
    EVENT_HEALTH_SNAPSHOT_COMPUTED,
    EVENT_MEASUREMENT_POINT_DECLARED,
    EVENT_MEASUREMENT_RECORDED,
    build_asset_view,
    canonical_json,
    make_event,
    short_id,
)

ASSET = "P-101"
POINT = "motor_de_h"
LINEAGE_A = "health_snapshot/1+aaaaaaaaaaaaaaaa"
LINEAGE_B = "health_snapshot/1+bbbbbbbbbbbbbbbb"
FIRST_ACQUIRED = datetime(2026, 1, 5, 9, 0, tzinfo=timezone(timedelta(hours=1)))
WEEK = timedelta(weeks=1)

#: Ten stable values: mean about 1.0, sigma about 0.012, so the 25% floor
#: sets the band ([0.75, 1.25]).
STABLE = [1.0, 1.01, 0.99, 1.02, 0.98, 1.0, 1.01, 0.99, 1.0, 1.01]
SPIKE = 1.8
RAMP = [1.10 + 0.5 * step / 9 for step in range(10)]  # +10% .. +60%
REPROCESS_CALL = (
    "assess_asset_change(asset_id='P-101', measurement_point_id='motor_de_h', "
    "reprocess=True)"
)


# ---------------------------------------------------------------------------
# Fixture helpers: payloads by numbers, envelopes and views by the real code
# ---------------------------------------------------------------------------


def mid(index: int) -> str:
    return f"{index:016x}"


def acquired(index: int) -> str:
    return (FIRST_ACQUIRED + (index - 1) * WEEK).isoformat()


def point_event(
    version: int = 1, *, recorded_at: Optional[datetime] = None, **overrides: Any
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "measurement_point_id": POINT,
        "declaration_version": version,
        "bearing_id": "6205",
        "fault_orders": None,
        "machine_group": 2,
        "support_type": "rigid",
        "machine_power_kw": None,
        "expected_signal_unit": "g",
        "expected_sensor_id": None,
        "expected_direction": "horizontal",
        "nominal_rpm": 1800.0,
        "declared_by": "test",
        "note": None,
        "changed": [] if version == 1 else ["machine_group"],
    }
    payload.update(overrides)
    return make_event(
        EVENT_MEASUREMENT_POINT_DECLARED, ASSET, payload, recorded_at=recorded_at
    )


def measurement_event(
    index: int,
    *,
    measurement_id: Optional[str] = None,
    acquired_at: Optional[str] = None,
    rpm: Optional[float] = 1800.0,
    direction: Optional[str] = "horizontal",
    sensor_id: Optional[str] = "ACC01",
    unit: Optional[str] = "g",
    version: int = 1,
    point: str = POINT,
    location: Optional[str] = None,
    sampling_rate: float = 10000.0,
) -> dict[str, Any]:
    measurement_id = measurement_id or mid(index)
    location = location or f"seq_m{index:02d}.csv"
    payload = {
        "measurement_id": measurement_id,
        "measurement_point_id": point,
        "declaration_version": version,
        "declaration": {
            "asset_id": ASSET,
            "measurement_point_id": point,
            "acquired_at": acquired_at or acquired(index),
            "timezone_declared": True,
            "timestamp_suspect": False,
            "rpm": rpm,
            "load": None,
            "operating_state": None,
            "sensor_id": sensor_id,
            "direction": direction,
            "declared_by": "synthetic",
            "sampling_rate": sampling_rate,
            "signal_unit": unit,
            "raw_format": None,
            "channel_index": 0,
        },
        "file": {
            "location": location,
            "location_is_relative": True,
            "content_sha256": measurement_id * 4,
            "size_bytes": 10,
        },
        "signal_id": f"sig_{measurement_id}",
        "changed": [] if version == 1 else ["measurement_point_id"],
        "locations": [location],
    }
    return make_event(EVENT_MEASUREMENT_RECORDED, ASSET, payload)


def bearing_block(
    detected: bool = False,
    magnitude: Optional[float] = None,
    envelope: float = 0.5,
    *,
    strength: str = "none",
) -> dict[str, Any]:
    """A bearing block with the four catalog labels; BPFO carries the
    scenario's values, the others stay quiet."""
    quiet = {
        "expected_hz": 0.0,
        "detected": False,
        "evidence_strength": "none",
        "magnitude": None,
        "deviation_pct": None,
        "harmonics_detected": [],
        "envelope_amplitude": 0.4,
        "envelope_peak_hz": None,
    }
    labels = {label: dict(quiet) for label in ("BPFO", "BPFI", "BSF", "FTF")}
    labels["BPFO"] = {
        **quiet,
        "expected_hz": 107.54,
        "detected": detected,
        "evidence_strength": strength,
        "magnitude": magnitude,
        "envelope_amplitude": envelope,
    }
    return {
        "source": "catalog",
        "bearing_id": "6205",
        "shaft_hz": 30.0,
        "catalog_source": "test",
        "labels": labels,
    }


def state_block(**labels: tuple[str, float]) -> dict[str, Any]:
    """A bearing block as algorithm version 2 records it: every catalog label
    absent at the quiet envelope amplitude of :func:`bearing_block`, unless
    *labels* gives its (state, envelope_amplitude). A significant tested line
    (supported, unconfirmed or shared) is detected with a magnitude."""
    block = bearing_block()
    for label, entry in block["labels"].items():
        state, envelope = labels.get(label, ("absent", entry["envelope_amplitude"]))
        significant = state in ("supported", "unconfirmed", "shared")
        entry.update(
            state=state,
            line_frequency_hz=entry["expected_hz"],
            level_db=12.0 if significant else None,
            detected=significant,
            magnitude=120.0 if significant else None,
            evidence_strength="moderate" if state == "supported" else "none",
            envelope_amplitude=envelope,
        )
    return block


def snapshot_event(
    index: int,
    *,
    rms: float,
    measurement_id: Optional[str] = None,
    processing: str = LINEAGE_A,
    unit: Optional[str] = "g",
    one_x: Optional[float] = None,
    iso_velocity: Optional[float] = None,
    bearing: Optional[dict[str, Any]] = None,
    context_digest: str = "ctx",
    point_version: Optional[int] = 1,
    missing: Optional[dict[str, Any]] = None,
    machine_group: int = 2,
    algorithm_version: Optional[int] = 1,
    sampling_rate: float = 10000.0,
    num_samples: Optional[int] = 20000,
    peak: Optional[float] = None,
) -> dict[str, Any]:
    measurement_id = measurement_id or mid(index)
    effective: dict[str, Any] = {"sampling_rate": sampling_rate}
    if num_samples is not None:
        effective["num_samples"] = num_samples
    payload = {
        "snapshot_id": short_id(measurement_id, processing, context_digest),
        "measurement_id": measurement_id,
        "measurement_point_id": POINT,
        "processing": {
            "processing_id": processing,
            "algorithm_version": algorithm_version,
            "params": {"tolerance_pct": 5.0},
            "effective": effective,
            "provenance": {"pipeline_version": "0.0.0"},
        },
        "context_digest": context_digest,
        "context": {"rpm": 1800.0, "signal_unit": unit},
        "point_declaration_version": point_version,
        "indicators": {
            "rms": rms,
            "peak": 2.5 * rms if peak is None else peak,
            "crest_factor": 2.5,
            "kurtosis": -0.2,
            "unit": unit,
        },
        "one_x": (
            None
            if one_x is None
            else {
                "target_hz": 30.0,
                "amplitude": one_x,
                "frequency_hz": 30.0,
                "tolerance_pct": 5.0,
                "bins_searched": 3,
                "unit": unit,
            }
        ),
        "bearing": bearing,
        "iso": (
            None
            if iso_velocity is None
            else {
                "velocity_rms_mm_s": iso_velocity,
                "zone": "A",
                "machine_group": machine_group,
                "support_type": "rigid",
                "direction": "horizontal",
                "operating_speed_rpm": 1800.0,
                "machine_power_kw": None,
                "frequency_range": "10-1000 Hz",
                "boundaries": {"AB": 1.4, "BC": 2.8, "CD": 4.5},
            }
        ),
        "missing": missing or {},
    }
    return make_event(EVENT_HEALTH_SNAPSHOT_COMPUTED, ASSET, payload)


def baseline_event(
    member_indices: Sequence[int],
    *,
    declared_by: str = "L. Rossi",
    declared_at: str = "2026-03-01T00:00:00+00:00",
    note: Optional[str] = None,
    versions: Optional[dict[int, int]] = None,
) -> dict[str, Any]:
    ids = [mid(i) for i in member_indices]
    payload = {
        "baseline_id": short_id(POINT, *sorted(ids), declared_at),
        "measurement_point_id": POINT,
        "measurement_ids": ids,
        "members": [
            {
                "measurement_id": mid(i),
                "declaration_version": (versions or {}).get(i, 1),
                "point_declaration_version": 1,
            }
            for i in member_indices
        ],
        "declared_by": declared_by,
        "note": note,
        "declared_at": declared_at,
    }
    return make_event(EVENT_BASELINE_DECLARED, ASSET, payload)


def view_of(events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return build_asset_view(ASSET, list(events), {})


def digest_of(measurement: dict[str, Any], point: Optional[dict[str, Any]]) -> str:
    """The ``context_digest`` the snapshot code records for a measurement
    event under a point declaration event (None: point never declared)."""
    declaration = measurement["payload"]["declaration"]
    context = resolve_context(declaration, None if point is None else point["payload"])
    return context_digest(context, declaration)


def series_events(
    values: Sequence[float],
    *,
    rpm_missing: Sequence[int] = (),
    processing: str = LINEAGE_A,
    with_point: bool = True,
    with_iso: bool = True,
    with_one_x: bool = True,
    bearing_of: Any = None,
    sensor_of: Any = None,
    unit_of: Any = None,
    start: int = 1,
    placeholder_digests: bool = False,
    algorithm_version: Optional[int] = 1,
    capture_of: Any = None,
    peak_of: Any = None,
) -> list[dict[str, Any]]:
    """Point declaration plus one measurement and one snapshot per value.

    ``rms`` is the value itself; peak, 1x and ISO velocity are proportional
    to it (the peak is ``peak_of(index)`` when given); the bearing block is
    quiet unless ``bearing_of(index)`` says
    otherwise (from algorithm version 2 a :func:`state_block`), so every
    amplitude indicator classifies alike. Every snapshot carries the
    ``context_digest`` the snapshot code computes for its declaration and
    the point, as a recorded snapshot does; with ``placeholder_digests`` it
    carries ``"ctx"`` instead, which never matches the current context, so
    every slot reads as stale. ``capture_of(index)`` gives a snapshot's
    (sampling_rate, num_samples); the default is 2 s at 10 kHz.
    """
    quiet = state_block if algorithm_version and algorithm_version >= 2 else None
    point = point_event() if with_point else None
    events: list[dict[str, Any]] = [point] if point is not None else []
    for offset, value in enumerate(values):
        index = start + offset
        sensor = sensor_of(index) if sensor_of else "ACC01"
        unit = unit_of(index) if unit_of else "g"
        measurement = measurement_event(
            index,
            rpm=None if index in rpm_missing else 1800.0,
            sensor_id=sensor,
            unit=unit,
        )
        events.append(measurement)
        sampling_rate, num_samples = (
            capture_of(index) if capture_of else (10000.0, 20000)
        )
        events.append(
            snapshot_event(
                index,
                rms=value,
                processing=processing,
                unit=unit,
                one_x=0.1 * value if with_one_x else None,
                iso_velocity=0.3 * value if with_iso else None,
                bearing=(
                    bearing_of(index)
                    if bearing_of
                    else (quiet() if quiet else bearing_block())
                ),
                context_digest=(
                    "ctx" if placeholder_digests else digest_of(measurement, point)
                ),
                algorithm_version=algorithm_version,
                sampling_rate=sampling_rate,
                num_samples=num_samples,
                peak=peak_of(index) if peak_of else None,
            )
        )
    return events


def assess(view: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    params = kwargs.pop("params", AssessmentParams())
    return assess_change(view, ASSET, POINT, params=params, **kwargs)


def walk(tree: Any):
    """Yield every dict key in a nested structure."""
    if isinstance(tree, dict):
        for key, value in tree.items():
            yield key
            yield from walk(value)
    elif isinstance(tree, (list, tuple)):
        for item in tree:
            yield from walk(item)


def qualification(result: dict[str, Any], code: str) -> Optional[dict[str, Any]]:
    for entry in result["comparability"]["qualifications"]:
        if entry["code"] == code:
            return entry
    return None


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


class TestNotFound:
    def test_unknown_asset_lists_known_assets_without_paths(self):
        result = assess_change(view_of([]), ASSET, POINT, known_assets=["Q-7", "P-102"])
        assert result["status"] == "not_found"
        assert result["known_assets"] == ["P-102", "Q-7"]
        assert result["known_points"] == []
        assert "P-101" in result["message"]
        # Closed oracle: ids only, never a path or a directory listing.
        for forbidden in ("\\", "/", ".jsonl", "data"):
            assert forbidden not in result["message"]
        assert result["suggestion"]
        assert "error" not in set(walk(result))

    def test_unknown_point_lists_known_points(self):
        view = view_of(series_events(STABLE))
        result = assess_change(view, ASSET, "pump_nde_v", known_assets=[ASSET])
        assert result["status"] == "not_found"
        assert result["known_points"] == [POINT]
        assert result["known_assets"] == [ASSET]
        assert "pump_nde_v" in result["message"]
        assert "declare_measurement_point" in result["suggestion"]

    def test_point_known_only_through_measurements_is_found(self):
        view = view_of(series_events(STABLE + [1.0], with_point=False))
        result = assess(view)
        assert result["status"] == "assessed"

    def test_view_of_another_asset_is_a_caller_error(self):
        view = view_of(series_events(STABLE))
        with pytest.raises(ValueError, match="belongs to asset"):
            assess_change(view, "P-102", POINT)


class TestParams:
    @pytest.mark.parametrize(
        "field, value",
        [
            ("reference_measurements", 2),
            ("last_k", 0),
            ("persistence_consecutive", 0),
            ("persistence_min_out_of_last", 0),
            ("drift_alpha", 0.0),
            ("drift_alpha", 1.5),
            ("band_sigma", 0.0),
            ("band_relative_floor", -0.1),
            ("iso_change_fraction", 0.0),
            ("acquired_since", "yesterday"),
            ("acquired_until", "2026-13-40"),
        ],
    )
    def test_out_of_range_is_refused(self, field, value):
        params = AssessmentParams(**{field: value})
        with pytest.raises(ValueError, match=field):
            assess_change(view_of(series_events(STABLE)), ASSET, POINT, params=params)

    def test_defaults_are_the_plan_numbers(self):
        params = AssessmentParams()
        assert params.reference_measurements == 10
        assert params.last_k == 5
        assert params.persistence_consecutive == 3
        assert params.persistence_min_out_of_last == 4
        assert params.drift_alpha == 0.05
        assert params.band_sigma == 3.0
        assert params.band_relative_floor == 0.25
        assert params.iso_change_fraction == 0.25
        assert params.acquired_since is None and params.acquired_until is None

    def test_vocabularies(self):
        assert ASSESSMENT_STATUSES == (
            "assessed",
            "not_found",
            "insufficient_history",
            "processing_not_homogeneous",
        )
        assert CLASSIFICATIONS[-1] == "persistent_change"
        assert CLASSIFICATIONS[0] == "no_change"
        assert AMPLITUDE_INDICATORS == ("rms", "peak", "one_x", "iso_velocity")
        assert MIN_USABLE_SLOTS == 4


# ---------------------------------------------------------------------------
# Reference: automatic window (AE6) and history size
# ---------------------------------------------------------------------------


class TestAutomaticWindow:
    def test_ae6_wording_and_the_first_ten_slots(self):
        view = view_of(series_events(STABLE * 3))
        result = assess(view)
        assert result["status"] == "assessed"
        reference = result["reference"]
        assert reference["kind"] == "automatic_window"
        assert reference["health_declared"] is False
        assert reference["measurement_ids"] == [mid(i) for i in range(1, 11)]
        assert reference["count"] == 10
        assert reference["statistics_quality"] == "full"
        assert reference["provisional"] is False
        for text in (reference["message"], result["message"]):
            assert "not declared" in text
            assert "relative comparison" in text
            assert "healthy" not in text
        assert result["assessed"]["classification"] == "no_change"
        assert result["assessed"]["direction"] is None
        assert result["assessed"]["indicators_driving"] == []
        assert result["suggested_verification"] is None
        assert result["observed"]["acquisitions_assessed"] == 20
        assert result["observed"]["slots_assessed"] == 30
        assert len(result["observed"]["measurement_ids_assessed"]) == 5
        assert result["observed"]["measurement_ids_assessed"][-1]["measurement_id"] == (
            mid(30)
        )
        assert result["observed"]["measurement_ids_assessed"][-1]["location"] == (
            "seq_m30.csv"
        )

    def test_sigma_zero_reference_uses_the_relative_floor(self):
        view = view_of(series_events([2.0] * 10 + [2.2]))
        result = assess(view)
        assert result["status"] == "assessed"
        stats = result["observed"]["reference_statistics"]["rms"]
        assert stats["std"] == 0.0
        assert stats["n"] == 10
        assert stats["unit"] == "g"
        assert stats["band"]["half_width"] == pytest.approx(0.5)
        assert stats["band"]["basis"] == "25% of the mean"
        assert result["reference"]["statistics_quality"] == "full"
        assert result["derived"]["deltas"]["rms"]["delta_pct"] == pytest.approx(10.0)
        assert result["assessed"]["classification"] == "no_change"

    def test_three_measurements_are_insufficient(self):
        view = view_of(series_events(STABLE[:3]))
        result = assess(view)
        assert result["status"] == "insufficient_history"
        assert result["available"] == 3
        assert result["required"] == 4
        assert "declare_healthy_baseline" in result["remedy"]
        assert result["reference"]["kind"] == "automatic_window"
        assert result["comparability"]["comparable"] == 3
        assert "error" not in set(walk(result))

    def test_seven_measurements_give_a_provisional_reference_of_six(self):
        view = view_of(series_events(STABLE[:7]))
        result = assess(view)
        assert result["status"] == "assessed"
        assert result["reference"]["provisional"] is True
        assert result["reference"]["measurement_ids"] == [mid(i) for i in range(1, 7)]
        assert result["reference"]["statistics_quality"] == "provisional"
        assert "provisional" in result["reference"]["message"]
        assert result["observed"]["acquisitions_assessed"] == 1
        assert result["observed"]["latest_measurement_id"] == mid(7)

    def test_four_measurements_give_a_relative_only_reference(self):
        result = assess(view_of(series_events(STABLE[:4])))
        assert result["status"] == "assessed"
        assert result["reference"]["statistics_quality"] == "relative_only"
        assert result["reference"]["count"] == 3

    def test_eleven_measurements_fill_the_window_exactly(self):
        result = assess(view_of(series_events(STABLE + [1.0])))
        assert result["reference"]["provisional"] is False
        assert result["reference"]["count"] == 10
        assert result["observed"]["acquisitions_assessed"] == 1

    def test_reference_size_is_a_parameter(self):
        params = AssessmentParams(reference_measurements=5)
        result = assess(view_of(series_events(STABLE)), params=params)
        assert result["reference"]["measurement_ids"] == [mid(i) for i in range(1, 6)]
        assert result["reference"]["statistics_quality"] == "relative_only"
        assert result["observed"]["acquisitions_assessed"] == 5


class TestRequestedWindow:
    def test_window_excluding_the_reference_still_uses_it(self):
        view = view_of(series_events(STABLE * 3))
        params = AssessmentParams(acquired_since=acquired(15))
        result = assess(view, params=params)
        assert result["status"] == "assessed"
        assert result["reference"]["measurement_ids"] == [mid(i) for i in range(1, 11)]
        assert result["reference"]["outside_window"] is True
        assert "outside the requested window" in result["reference"]["message"]
        assert result["observed"]["acquisitions_assessed"] == 16
        assert result["observed"]["slots_assessed"] == 26

    def test_window_inside_the_reference_leaves_nothing_to_assess(self):
        view = view_of(series_events(STABLE * 3))
        params = AssessmentParams(acquired_until=acquired(5))
        result = assess(view, params=params)
        assert result["status"] == "insufficient_history"
        assert result["available"] == 0
        assert result["required"] == 1
        assert "acquired_until" in result["message"]
        assert result["reference"]["outside_window"] is True

    def test_bounds_are_compared_as_instants(self):
        view = view_of(series_events(STABLE * 3))
        # Same instant as M15, spelled in another offset.
        spelled = (FIRST_ACQUIRED + 14 * WEEK).astimezone(timezone.utc).isoformat()
        params = AssessmentParams(acquired_since=spelled, acquired_until=acquired(20))
        result = assess(view, params=params)
        assert result["observed"]["acquisitions_assessed"] == 6


# ---------------------------------------------------------------------------
# Reference: declared baseline (AE7)
# ---------------------------------------------------------------------------


class TestDeclaredBaseline:
    def test_ae7_baseline_cites_declared_by_and_uses_only_its_members(self):
        values = [1.0, 1.1, 0.9, 1.05, 0.95] + STABLE * 2 + STABLE[:5]
        events = series_events(values) + [baseline_event([1, 2, 3, 4, 5])]
        result = assess(view_of(events))
        assert result["status"] == "assessed"
        reference = result["reference"]
        assert reference["kind"] == "declared_baseline"
        assert reference["health_declared"] is True
        assert reference["measurement_ids"] == [mid(i) for i in range(1, 6)]
        assert "declared healthy baseline" in reference["message"]
        assert "declared by L. Rossi" in reference["message"]
        assert "2026-03-01" in reference["message"]
        assert "declared by L. Rossi" in result["message"]
        assert reference["baseline"]["members_used"] == 5
        assert reference["baseline"]["excluded"] == []
        stats = result["observed"]["reference_statistics"]["rms"]
        assert stats["n"] == 5
        assert stats["mean"] == pytest.approx(sum(values[:5]) / 5)
        assert reference["statistics_quality"] == "relative_only"
        assert result["observed"]["acquisitions_assessed"] == 25

    def test_superseded_member_is_excluded_with_a_qualification(self):
        events = series_events(STABLE * 3) + [baseline_event([1, 2, 3, 4, 5])]
        events.append(measurement_event(3, version=2, point="other_point"))
        result = assess(view_of(events))
        assert result["status"] == "assessed"
        assert result["reference"]["count"] == 4
        assert result["reference"]["measurement_ids"] == [mid(i) for i in (1, 2, 4, 5)]
        entry = qualification(result, "baseline_member_superseded")
        assert entry is not None and entry["count"] == 1
        assert mid(3) in entry["detail"]
        assert result["reference"]["baseline"]["members_used"] == 4
        assert result["reference"]["baseline"]["excluded"][0]["measurement_id"] == mid(
            3
        )
        assert "4 of 5 members" in result["reference"]["message"]

    def test_member_with_a_new_declaration_version_is_superseded(self):
        events = series_events(STABLE * 3) + [baseline_event([1, 2, 3, 4, 5])]
        events.append(measurement_event(2, version=2, rpm=1500.0))
        result = assess(view_of(events))
        assert result["status"] == "assessed"
        entry = qualification(result, "baseline_member_superseded")
        assert entry is not None and "version 1" in entry["detail"]
        assert mid(2) not in result["reference"]["measurement_ids"]

    def test_non_comparable_member_is_excluded_with_a_qualification(self):
        events = series_events(
            STABLE * 3, unit_of=lambda i: "mm/s" if i == 2 else "g"
        ) + [baseline_event([1, 2, 3, 4, 5])]
        result = assess(view_of(events))
        assert result["status"] == "assessed"
        entry = qualification(result, "baseline_member_non_comparable")
        assert entry is not None and "unit_incompatible" in entry["detail"]
        assert result["reference"]["count"] == 4

    def test_fewer_than_three_members_is_insufficient_naming_the_baseline(self):
        events = series_events(STABLE * 3) + [baseline_event([1, 2, 3, 4, 5])]
        for index in (2, 3, 4):
            events.append(measurement_event(index, version=2, point="other_point"))
        view = view_of(events)
        result = assess(view)
        assert result["status"] == "insufficient_history"
        assert result["available"] == 2
        assert result["required"] == 3
        assert "re-declare the baseline" in result["remedy"]
        baseline_id = view["baselines"][POINT]["current"]["baseline_id"]
        assert baseline_id in result["message"]
        assert "automatic window is not used" in result["message"]
        assert result["reference"]["kind"] == "declared_baseline"

    def test_withdrawn_baseline_falls_back_to_the_window_with_a_note(self):
        events = series_events(STABLE * 3) + [
            baseline_event([1, 2, 3, 4, 5]),
            baseline_event([], declared_at="2026-03-02T00:00:00+00:00"),
        ]
        result = assess(view_of(events))
        assert result["status"] == "assessed"
        assert result["reference"]["kind"] == "automatic_window"
        assert result["reference"]["health_declared"] is False
        assert result["reference"]["withdrawn_baseline"]["declared_at"] == (
            "2026-03-02T00:00:00+00:00"
        )
        assert "withdrawn on 2026-03-02" in result["reference"]["message"]
        assert "healthy" not in result["message"]

    def test_baseline_members_without_the_lineage_are_not_homogeneous(self):
        events = [point_event()]
        for index, value in enumerate(STABLE * 3, start=1):
            events.append(measurement_event(index))
            lineage = LINEAGE_A if index <= 5 else LINEAGE_B
            events.append(snapshot_event(index, rms=value, processing=lineage))
        events.append(baseline_event([1, 2, 3, 4, 5]))
        result = assess(view_of(events))
        assert result["status"] == "processing_not_homogeneous"
        assert result["lineages"] == {LINEAGE_A: 5, LINEAGE_B: 25}
        assert "declared baseline" in result["message"]
        assert REPROCESS_CALL in result["remedy"]

    def test_non_members_inside_the_baseline_span_are_not_assessed(self):
        events = series_events(STABLE * 3) + [baseline_event([2, 4, 6, 8])]
        result = assess(view_of(events))
        assert result["status"] == "assessed"
        assert result["reference"]["excluded_inside_span"] == [
            mid(i) for i in (1, 3, 5, 7)
        ]
        assert result["observed"]["acquisitions_assessed"] == 22

    def test_baseline_member_wins_a_slot_collision(self):
        """A later export of a baseline member's acquisition does not replace
        the member: the declared baseline is never silently swapped."""
        events = series_events(STABLE * 3) + [baseline_event([1, 2, 3, 4, 5])]
        export = measurement_event(3, measurement_id=mid(103))
        events.append(export)
        events.append(
            snapshot_event(
                3,
                rms=5.0,
                measurement_id=mid(103),
                context_digest=digest_of(export, events[0]),
            )
        )
        result = assess(view_of(events))
        assert result["status"] == "assessed"
        assert result["reference"]["measurement_ids"] == [mid(i) for i in range(1, 6)]
        collapsed = result["comparability"]["collapsed_duplicates"]
        assert [c["measurement_id"] for c in collapsed] == [mid(103)]
        assert collapsed[0]["kept_measurement_id"] == mid(3)


# ---------------------------------------------------------------------------
# Classification (AE8 and the edge cases)
# ---------------------------------------------------------------------------


class TestClassification:
    def test_ae8_spike_then_return_then_ramp(self):
        spike = assess(view_of(series_events(STABLE + [SPIKE])))
        assert spike["status"] == "assessed"
        assert spike["assessed"]["classification"] == "unconfirmed_single_acquisition"
        assert spike["assessed"]["direction"] == "increase"
        assert spike["assessed"]["sudden"] is True
        assert spike["suggested_verification"] == (
            "Repeat the measurement in the same operating conditions."
        )
        assert "rms" in spike["assessed"]["indicators_driving"]
        assert spike["assessed"]["onset_measurement_id"] == mid(11)
        assert spike["assessed"]["onset_acquired_at"] == acquired(11)
        assert spike["assessed"]["onset_coincides_with"] == []
        assert spike["derived"]["deltas"]["rms"]["exceeds"] is True
        assert spike["derived"]["deltas"]["rms"]["side"] == "above"
        assert spike["derived"]["exceedance_runs"]["rms"] == [True]

        returned = assess(view_of(series_events(STABLE + [SPIKE, 1.0])))
        assert returned["assessed"]["classification"] == "isolated_episode"
        assert returned["assessed"]["direction"] == "increase"
        assert returned["suggested_verification"] is None
        assert returned["assessed"]["onset_measurement_id"] == mid(11)
        assert returned["derived"]["exceedance_runs"]["rms"] == [True, False]

        # An unconfirmed run of two: the onset is the start of that run, and
        # the earlier, closed episode is not confused with it.
        two = assess(view_of(series_events(STABLE + [SPIKE, 1.0, 1.0, 1.6, 1.6])))
        assert two["assessed"]["classification"] == "unconfirmed_single_acquisition"
        assert two["assessed"]["onset_measurement_id"] == mid(14)

        values = STABLE + [SPIKE] + STABLE[:9] + RAMP
        ramp = assess(view_of(series_events(values)))
        assert ramp["assessed"]["classification"] == "persistent_change"
        assert ramp["assessed"]["direction"] == "increase"
        criterion = ramp["assessed"]["criterion"]
        assert (
            "consecutive acquisitions outside the band" in criterion
            or "significant drift (p=" in criterion
        )
        assert "mean +/- max(3 sigma, 25%)" in criterion
        assert ramp["assessed"]["onset_measurement_id"] == mid(24)
        assert ramp["assessed"]["onset_acquired_at"] == acquired(24)
        assert ramp["observed"]["acquisitions_assessed"] == 20
        assert ramp["derived"]["per_indicator"]["rms"]["rules"]["consecutive"] is True
        assert ramp["derived"]["per_indicator"]["rms"]["rules"]["consecutive_run"] == 7
        assert ramp["suggested_verification"] is not None
        assert ramp["suggested_verification"].count(".") == 1

    def test_one_spike_exported_three_times_is_one_slot(self):
        events = series_events(STABLE)
        for measurement_id in (mid(11), mid(111), mid(211)):
            export = measurement_event(11, measurement_id=measurement_id)
            events.append(export)
            events.append(
                snapshot_event(
                    11,
                    rms=SPIKE,
                    measurement_id=measurement_id,
                    context_digest=digest_of(export, events[0]),
                )
            )
        result = assess(view_of(events))
        assert result["status"] == "assessed"
        assert result["assessed"]["classification"] == "unconfirmed_single_acquisition"
        assert result["reference"]["measurement_ids"] == [mid(i) for i in range(1, 11)]
        assert result["observed"]["acquisitions_assessed"] == 1
        assert result["observed"]["latest_measurement_id"] == mid(211)
        collapsed = result["comparability"]["collapsed_duplicates"]
        assert [c["measurement_id"] for c in collapsed] == [mid(11), mid(111)]
        assert all(c["kept_measurement_id"] == mid(211) for c in collapsed)
        assert all(c["acquired_at"] == acquired(11) for c in collapsed)

    def test_slow_drift_with_the_latest_outside_is_unconfirmed_until_it_persists(
        self,
    ):
        """A significant drift is reported as supporting evidence, not as a
        persistence rule: ending outside the band it leaves the latest
        acquisition unconfirmed, with the drift in the criterion, until three
        consecutive acquisitions are outside on the same side."""
        drift = [1.0] * 10 + [1.05, 1.10, 1.15, 1.20, 1.30]
        result = assess(view_of(series_events(drift)))
        assert result["assessed"]["classification"] == "unconfirmed_single_acquisition"
        assert result["assessed"]["direction"] == "increase"
        criterion = result["assessed"]["criterion"]
        assert "without persistence: 1 consecutive" in criterion
        assert "drift p=" in criterion
        assert "significant drift" not in criterion
        drift_block = result["derived"]["drift"]["rms"]
        assert drift_block["significant"] is True
        assert drift_block["p_value"] < 0.05
        assert drift_block["trend_direction"] == "increasing"
        rules = result["derived"]["per_indicator"]["rms"]["rules"]
        assert (rules["drift"], rules["consecutive"]) == (True, False)
        assert result["assessed"]["onset_measurement_id"] == mid(15)
        assert result["suggested_verification"] == (
            "Repeat the measurement in the same operating conditions."
        )

        second = assess(view_of(series_events(drift + [1.35])))
        assert second["assessed"]["classification"] == "unconfirmed_single_acquisition"
        third = assess(view_of(series_events(drift + [1.35, 1.40])))
        assert third["assessed"]["classification"] == "persistent_change"
        assert "3 consecutive acquisitions outside the band" in (
            third["assessed"]["criterion"]
        )
        assert third["assessed"]["onset_measurement_id"] == mid(15)

    def test_slow_drift_with_the_latest_inside_is_no_change_with_the_drift(self):
        view = view_of(series_events([1.0] * 10 + [1.05, 1.10, 1.15, 1.20, 1.24]))
        result = assess(view)
        assert result["assessed"]["classification"] == "no_change"
        assert result["assessed"]["direction"] is None
        drift = result["derived"]["drift"]["rms"]
        assert drift["p_value"] < 0.05
        assert drift["trend_direction"] == "increasing"
        assert drift["significant"] is True

    def test_intermittent_four_of_the_last_five_is_persistent(self):
        view = view_of(series_events([1.0] * 10 + [1.5, 1.0, 1.5, 1.5, 1.0, 1.5, 1.5]))
        result = assess(view)
        assert result["assessed"]["classification"] == "persistent_change"
        assert (
            "4 of last 5 acquisitions outside the band"
            in result["assessed"]["criterion"]
        )
        assert (
            result["derived"]["per_indicator"]["rms"]["rules"]["intermittent"] is True
        )
        assert (
            result["derived"]["per_indicator"]["rms"]["rules"]["consecutive"] is False
        )
        # The onset is the first exceedance of the window that fired the rule.
        assert result["assessed"]["onset_measurement_id"] == mid(13)
        assert result["derived"]["exceedance_runs"]["rms"] == [
            True,
            True,
            False,
            True,
            True,
        ]

    def test_intermittent_two_of_five_follows_the_latest_slot(self):
        inside = assess(view_of(series_events([1.0] * 10 + [1.5, 1.0, 1.0, 1.5, 1.0])))
        assert inside["assessed"]["classification"] == "isolated_episode"
        outside = assess(view_of(series_events([1.0] * 10 + [1.0, 1.5, 1.0, 1.0, 1.5])))
        assert outside["assessed"]["classification"] == "unconfirmed_single_acquisition"
        assert "without persistence" in outside["assessed"]["criterion"]

    def test_sustained_decrease_is_persistent_and_never_an_improvement(self):
        result = assess(view_of(series_events([1.0] * 10 + [0.7] * 5)))
        assert result["assessed"]["classification"] == "persistent_change"
        assert result["assessed"]["direction"] == "decrease"
        text = canonical_json(result).lower()
        assert "improv" not in text
        assert "healthy" not in text
        assert result["derived"]["deltas"]["rms"]["delta_pct"] == pytest.approx(-30.0)
        assert result["derived"]["deltas"]["rms"]["side"] == "below"

    @pytest.mark.parametrize(
        "peaks, classification, direction, rule",
        [
            ([2.5, 2.5, 4.0, 4.0, 4.0], "persistent_change", "increase", "consecutive"),
            ([1.5] * 5, "persistent_change", "decrease", "consecutive"),
            (
                [4.0, 2.5, 4.0, 4.0, 2.5, 4.0, 4.0],
                "persistent_change",
                "increase",
                "intermittent",
            ),
            (
                [2.6, 2.75, 2.9, 3.05, 3.25],
                "unconfirmed_single_acquisition",
                "increase",
                "drift",
            ),
            ([2.5, 4.0, 2.5], "isolated_episode", "increase", None),
        ],
    )
    def test_the_peak_follows_the_same_persistence_rules(
        self, peaks, classification, direction, rule
    ):
        """The peak alone (rms, 1x and ISO velocity stay at the reference):
        a sustained step or decrease persists at the third consecutive
        acquisition outside the band, four of the last five on one side
        persist, a significant drift ending outside stays unconfirmed, and a
        spike that returned inside is an isolated episode. Its band is
        [1.88, 3.13] (the 25% floor of the stable reference's 2.5 x rms)."""
        reference = [2.5 * value for value in STABLE]
        values = STABLE + [1.0] * len(peaks)
        result = assess(
            view_of(series_events(values, peak_of=lambda i: (reference + peaks)[i - 1]))
        )
        peak = result["derived"]["per_indicator"]["peak"]
        assert (peak["classification"], peak["direction"]) == (
            classification,
            direction,
        )
        if rule is not None:
            assert peak["rules"][rule] is True
        if rule == "drift":
            assert peak["rules"]["consecutive"] is False
            assert peak["rules"]["intermittent"] is False
        assessed = result["assessed"]
        assert assessed["classification"] == classification
        assert assessed["indicators_driving"] == ["peak"]

    def test_a_generic_verdict_names_no_bearing_fault(self):
        """A change of the generic indicators alone, on the current lineage
        with quiet bearing lines, names no bearing label: no envelope or
        evidence driver, no fault label in the criterion, the message or the
        verification, which compares spectra instead of confirming bearing
        evidence."""
        result = assess(view_of(current_events(STABLE + [1.6] * 5)))
        assessed = result["assessed"]
        assert assessed["classification"] == "persistent_change"
        assert assessed["indicators_driving"]
        assert set(assessed["indicators_driving"]) <= set(AMPLITUDE_INDICATORS)
        text = " ".join(
            (assessed["criterion"], result["message"], result["suggested_verification"])
        )
        assert not re.search(
            r"BPFO|BPFI|BSF|FTF|envelope|bearing fault|race|rolling element|cage",
            text,
        ), text
        assert result["suggested_verification"] == (
            "Compare the spectrum of the latest measurement with a reference "
            "measurement (diagnose_vibration) to characterize the change."
        )

    def test_sudden_step_flag(self):
        gradual = assess(view_of(series_events([1.0] * 10 + [1.2, 1.3, 1.4, 1.5, 1.6])))
        assert gradual["assessed"]["classification"] == "persistent_change"
        assert gradual["assessed"]["sudden"] is False
        stepped = assess(view_of(series_events([1.0] * 10 + [1.0, 1.0, 1.6, 1.6, 1.6])))
        assert stepped["assessed"]["classification"] == "persistent_change"
        assert stepped["assessed"]["sudden"] is True

    def test_onset_coinciding_with_a_sensor_change_is_reported(self):
        sensor_of = lambda index: "ACC02" if index == 11 else "ACC01"  # noqa: E731
        with_change = assess(
            view_of(series_events(STABLE + [SPIKE], sensor_of=sensor_of))
        )
        assert with_change["assessed"]["classification"] == (
            "unconfirmed_single_acquisition"
        )
        assert with_change["assessed"]["onset_coincides_with"] == ["sensor_changed"]
        assert "sensor_changed" in with_change["suggested_verification"]
        without = assess(view_of(series_events(STABLE + [SPIKE])))
        assert without["assessed"]["onset_coincides_with"] == []

    def test_support_indicators_are_reported_not_classified(self):
        result = assess(view_of(series_events(STABLE + [SPIKE])))
        assert set(result["observed"]["reference_statistics"]) >= {
            "crest_factor",
            "kurtosis",
        }
        assert result["derived"]["deltas"]["crest_factor"]["exceeds"] is None
        assert "crest_factor" not in result["derived"]["per_indicator"]
        assert "kurtosis" not in result["assessed"]["indicators_driving"]

    def test_iso_change_against_the_bc_boundary(self):
        result = assess(view_of(series_events([1.0] * 10 + [4.0])))
        iso_change = result["derived"]["iso_change"]
        assert iso_change["machine_group"] == 2
        assert iso_change["support_type"] == "rigid"
        assert iso_change["boundary_bc_mm_s"] == 2.8
        assert iso_change["threshold_mm_s"] == pytest.approx(0.7)
        assert iso_change["delta_mm_s"] == pytest.approx(0.9)
        assert iso_change["exceeded"] is True
        assert result["observed"]["reference_statistics"]["iso_velocity"]["unit"] == (
            "mm/s"
        )

    def test_indicator_missing_in_one_snapshot_is_reported_unavailable(self):
        events = series_events(STABLE + [1.0], with_iso=False)
        result = assess(view_of(events))
        assert result["status"] == "assessed"
        assert "iso_velocity" not in result["observed"]["reference_statistics"]
        assert result["observed"]["indicators_unavailable"]["iso_velocity"] == {
            "missing_in": 11,
            "of": 11,
            "reason": None,
        }


def current_events(values: Sequence[float], **kwargs: Any) -> list[dict[str, Any]]:
    """:func:`series_events` on the current lineage, recorded as algorithm
    version 2 records it: a valid current-lineage fixture."""
    return series_events(
        values, processing=processing_id(), algorithm_version=2, **kwargs
    )


def supported_at(indices: set[int], envelope: float = 5.0, label: str = "BPFO"):
    """``bearing_of``: *label* supported at *envelope* in the slots
    *indices*, every label absent at its quiet amplitude elsewhere."""

    def bearing_of(index: int) -> dict[str, Any]:
        if index in indices:
            return state_block(**{label: ("supported", envelope)})
        return state_block()

    return bearing_of


class TestBearingEvidence:
    """The bearing evidence per label (KTD15, KTD21). On the current lineage
    a slot carries evidence when the label's state is supported AND its
    ``envelope_<label>`` value is above the reference band; the raw presence
    the snapshots record stays reported. The tests of that rule use valid
    current-lineage fixtures (:func:`current_events`); the version 1
    fixtures on LINEAGE_A keep the legacy and version-dispatch tests: an
    earlier lineage's evidence is reported as recorded, never classified."""

    def test_present_in_four_of_the_last_five_is_persistent(self):
        events = current_events(STABLE * 2, bearing_of=supported_at({16, 18, 19, 20}))
        result = assess(view_of(events))
        presence = result["observed"]["evidence_presence"]["BPFO"]
        assert presence["present_in_last_k"] == 4
        assert presence["k"] == 5
        assert presence["presence"] == [True, False, True, True, True]
        assert presence["latest_evidence_strength"] == "moderate"
        assert presence["relative_presence"] == [True, False, True, True, True]
        assert presence["relative_present_in_last_k"] == 4
        assert presence["relative_k"] == 5
        assert presence["reference_present"] == 0
        evidence = result["assessed"]["evidence"]["BPFO"]
        assert evidence["persistent"] is True
        assert evidence["consecutive"] == 3
        assert evidence["classification"] == "persistent_change"
        assert evidence == {
            "classification": "persistent_change",
            "persistent": True,
            "consecutive": 3,
            "present_in_last_k": 4,
            "k": 5,
            "relative_present_in_last_k": 4,
            "relative_k": 5,
            "basis": "reference_relative",
            "algorithm_version": 2,
            "criterion": (
                "supported bearing evidence above the reference band in 4 of the "
                "last 5 acquisitions, 3 consecutive"
            ),
        }
        assert result["assessed"]["classification"] == "persistent_change"
        # Relative presence needs the envelope line above its band. The
        # envelope indicator is classified and reported as context; the
        # bearing evidence alone drives (H2).
        assert result["derived"]["per_indicator"]["envelope_BPFO"][
            "classification"
        ] == ("persistent_change")
        assert result["assessed"]["indicators_driving"] == ["evidence_BPFO"]
        # The onset is the start of the run that made the change persistent.
        assert result["assessed"]["onset_measurement_id"] == mid(18)
        assert "diagnose_vibration" in result["suggested_verification"]

    def test_the_evidence_alone_drives_after_its_run_returned_inside_the_band(self):
        """Three consecutive relative presences persist for the evidence rule
        once the envelope is back inside its band (an isolated episode for
        the amplitude rule): the evidence alone drives, the onset is the
        run's start and the verification confirms the bearing evidence."""
        events = current_events(STABLE * 2, bearing_of=supported_at({16, 17, 18}))
        result = assess(view_of(events))
        envelope = result["derived"]["per_indicator"]["envelope_BPFO"]
        assert envelope["classification"] == "isolated_episode"
        evidence = result["assessed"]["evidence"]["BPFO"]
        assert evidence["classification"] == "persistent_change"
        assert result["assessed"]["indicators_driving"] == ["evidence_BPFO"]
        assert result["assessed"]["onset_measurement_id"] == mid(16)
        assert result["suggested_verification"] == (
            "Compare the bearing lines of the latest measurement with those of a "
            "reference measurement of the same length and sampling rate "
            "(diagnose_vibration on each, at its own speed)."
        )

    def test_present_once_is_reported_but_not_persistent(self):
        events = current_events(STABLE * 2, bearing_of=supported_at({18}))
        result = assess(view_of(events))
        presence = result["observed"]["evidence_presence"]["BPFO"]
        assert presence["present_in_last_k"] == 1
        assert presence["relative_present_in_last_k"] == 1
        evidence = result["assessed"]["evidence"]["BPFO"]
        assert evidence["persistent"] is False
        assert evidence["classification"] == "isolated_episode"
        assert result["assessed"]["classification"] == "isolated_episode"

    def test_present_in_the_latest_only_is_an_unconfirmed_single_acquisition(self):
        events = current_events(STABLE * 2, bearing_of=supported_at({20}))
        result = assess(view_of(events))
        evidence = result["assessed"]["evidence"]["BPFO"]
        assert evidence["classification"] == "unconfirmed_single_acquisition"
        assert evidence["persistent"] is False
        assert evidence["consecutive"] == 1
        assert evidence["criterion"] == (
            "supported bearing evidence above the reference band in the latest "
            "acquisition without persistence: 1 consecutive, 1 of the last 5 "
            "acquisitions"
        )
        assert result["assessed"]["classification"] == (
            "unconfirmed_single_acquisition"
        )
        assert "evidence_BPFO" in result["assessed"]["indicators_driving"]
        assert result["suggested_verification"] == (
            "Repeat the measurement in the same operating conditions."
        )

    def test_a_supported_line_inside_the_reference_band_is_not_counted(self):
        """KTD15: a supported line whose envelope amplitude stays inside the
        reference band is reported as raw presence and classified no change."""
        events = current_events(
            STABLE * 2, bearing_of=supported_at(set(range(11, 21)), envelope=0.5)
        )
        result = assess(view_of(events))
        presence = result["observed"]["evidence_presence"]["BPFO"]
        assert presence["present_in_last_k"] == 5
        assert presence["relative_presence"] == [False] * 5
        assert presence["relative_present_in_last_k"] == 0
        evidence = result["assessed"]["evidence"]["BPFO"]
        assert (evidence["classification"], evidence["persistent"]) == (
            "no_change",
            False,
        )
        assert evidence["criterion"] == (
            "no supported bearing evidence above the reference band in the last "
            "5 acquisitions (the line is supported in 5 of the last 5 "
            "acquisitions)"
        )
        assert result["assessed"]["classification"] == "no_change"
        assert result["assessed"]["criterion"] == (
            "latest acquisition inside the band (mean +/- max(3 sigma, 25%)) of "
            "every amplitude indicator and no supported bearing evidence above "
            "the reference band"
        )

    def test_emerging_line_has_a_defined_envelope_band_and_classifies(self):
        def bearing_of(index: int) -> dict[str, Any]:
            if index >= 18:
                return state_block(BPFO=("supported", 5.0))
            return state_block(BPFO=("absent", 0.5 + 0.01 * (index % 3)))

        result = assess(view_of(current_events(STABLE * 2, bearing_of=bearing_of)))
        stats = result["observed"]["reference_statistics"]["envelope_BPFO"]
        assert stats["band"]["half_width"] > 0
        assert stats["band"]["degenerate"] is False
        assert stats["unit"] == "g"
        assert result["assessed"]["classification"] == "persistent_change"
        assert result["assessed"]["indicators_driving"] == ["evidence_BPFO"]
        assert result["derived"]["per_indicator"]["envelope_BPFO"]["direction"] == (
            "increase"
        )
        assert result["assessed"]["onset_measurement_id"] == mid(18)
        assert result["suggested_verification"] == (
            "Compare the bearing lines of the latest measurement with those of a "
            "reference measurement of the same length and sampling rate "
            "(diagnose_vibration on each, at its own speed)."
        )
        # Quiet labels stay inside their (floor) band.
        assert result["derived"]["per_indicator"]["envelope_BPFI"][
            "classification"
        ] == ("no_change")

    @pytest.mark.parametrize(
        "loud, classification",
        [
            ({18, 19, 20}, "persistent_change"),
            ({20}, "unconfirmed_single_acquisition"),
        ],
    )
    def test_an_envelope_exceedance_without_bearing_evidence_is_context(
        self, loud, classification
    ):
        """H2: an envelope amplitude at a fault frequency above its band with
        no supported line is classified and reported, never drives the
        overall verdict, and the criterion names it instead of claiming that
        every amplitude indicator is inside its band."""

        def bearing_of(index: int) -> dict[str, Any]:
            if index in loud:
                return state_block(BPFO=("absent", 5.0))
            return state_block()

        result = assess(view_of(current_events(STABLE * 2, bearing_of=bearing_of)))
        envelope = result["derived"]["per_indicator"]["envelope_BPFO"]
        assert (envelope["classification"], envelope["direction"]) == (
            classification,
            "increase",
        )
        assert result["assessed"]["evidence"]["BPFO"]["classification"] == "no_change"
        assessed = result["assessed"]
        assert (assessed["classification"], assessed["indicators_driving"]) == (
            "no_change",
            [],
        )
        assert assessed["criterion"] == (
            "latest acquisition inside the band (mean +/- max(3 sigma, 25%)) of "
            "every amplitude indicator except envelope_BPFO and no supported "
            "bearing evidence above the reference band; envelope_BPFO "
            f"({classification}) is reported in derived.per_indicator and not "
            "counted in the overall classification: an envelope amplitude at a "
            "bearing fault frequency is not bearing evidence on its own"
        )
        assert result["suggested_verification"] is None

    def test_an_envelope_change_above_a_generic_verdict_is_named_not_counted(self):
        """A generic spike in the latest acquisition is an unconfirmed
        verdict; an envelope indicator persistent without a supported line
        outranks it but is not counted: the criterion keeps the generic
        drivers and names the envelope indicator as not counted, and the
        envelope indicator's own criterion says it is context."""

        def bearing_of(index: int) -> dict[str, Any]:
            if index >= 18:
                return state_block(BPFO=("absent", 5.0))
            return state_block()

        values = STABLE + [1.0] * 9 + [SPIKE]
        result = assess(view_of(current_events(values, bearing_of=bearing_of)))
        assessed = result["assessed"]
        assert assessed["classification"] == "unconfirmed_single_acquisition"
        assert set(assessed["indicators_driving"]) == set(AMPLITUDE_INDICATORS)
        assert assessed["criterion"].startswith("rms: latest acquisition outside")
        assert assessed["criterion"].endswith(
            "; envelope_BPFO (persistent_change) is reported in "
            "derived.per_indicator and not counted in the overall classification: "
            "an envelope amplitude at a bearing fault frequency is not bearing "
            "evidence on its own"
        )
        assert result["suggested_verification"] == (
            "Repeat the measurement in the same operating conditions."
        )
        per_indicator = result["derived"]["per_indicator"]
        assert per_indicator["envelope_BPFO"]["classification"] == "persistent_change"
        assert per_indicator["envelope_BPFO"]["criterion"] == (
            "3 consecutive acquisitions outside the band (mean +/- max(3 sigma, "
            "25%)); reported as context, not counted in the overall classification"
        )
        assert "context" not in per_indicator["rms"]["criterion"]

    def test_a_verdict_driven_by_bearing_evidence_alone(self):
        """The envelope amplitude leaves its band two acquisitions before the
        line is supported. The verdict, driven by the bearing evidence alone,
        takes its onset from the evidence run, not from the earlier envelope
        exceedance; it reports no direction, because persistent relative
        presence is not an amplitude trend; and its criterion names the
        supported evidence and its persistence."""

        def bearing_of(index: int) -> dict[str, Any]:
            if index >= 18:
                return state_block(BPFO=("supported", 5.0))
            if index >= 16:
                return state_block(BPFO=("absent", 5.0))
            return state_block()

        result = assess(view_of(current_events(STABLE * 2, bearing_of=bearing_of)))
        envelope = result["derived"]["per_indicator"]["envelope_BPFO"]
        assert envelope["classification"] == "persistent_change"
        assert envelope["criterion"].startswith("5 consecutive acquisitions")
        assessed = result["assessed"]
        assert (assessed["classification"], assessed["indicators_driving"]) == (
            "persistent_change",
            ["evidence_BPFO"],
        )
        assert assessed["direction"] is None
        assert assessed["onset_measurement_id"] == mid(18)
        assert assessed["criterion"] == (
            "evidence_BPFO: supported bearing evidence above the reference band "
            "in 3 of the last 5 acquisitions, 3 consecutive"
        )
        assert result["message"].startswith(
            f"persistent change at {POINT} of {ASSET} over 10"
        )
        assert result["suggested_verification"] == (
            "Compare the bearing lines of the latest measurement with those of a "
            "reference measurement of the same length and sampling rate "
            "(diagnose_vibration on each, at its own speed)."
        )

    def test_an_envelope_episode_that_returned_inside_leaves_no_trace_overall(self):
        """An envelope exceedance without a supported line that returned
        inside its band stays an isolated episode of the envelope indicator;
        the overall verdict and its criterion are those of a point whose
        counted indicators never left their bands."""

        def bearing_of(index: int) -> dict[str, Any]:
            if index == 16:
                return state_block(BPFO=("absent", 5.0))
            return state_block()

        result = assess(view_of(current_events(STABLE * 2, bearing_of=bearing_of)))
        envelope = result["derived"]["per_indicator"]["envelope_BPFO"]
        assert envelope["classification"] == "isolated_episode"
        assessed = result["assessed"]
        assert (assessed["classification"], assessed["indicators_driving"]) == (
            "no_change",
            [],
        )
        assert assessed["criterion"] == (
            "latest acquisition inside the band (mean +/- max(3 sigma, 25%)) of "
            "every amplitude indicator and no supported bearing evidence above "
            "the reference band"
        )

    @pytest.mark.parametrize(
        "state, persistent", [("supported", True), ("unconfirmed", False)]
    )
    def test_from_version_2_presence_is_a_supported_state(self, state, persistent):
        """From algorithm version 2 a snapshot records the evidence state, and
        only a supported line is presence: an unconfirmed line in the last five
        slots, detected with a magnitude above the band, is none."""

        def bearing_of(index: int) -> dict[str, Any]:
            if index >= 16:
                return state_block(BPFO=(state, 5.0))
            return state_block()

        result = assess(view_of(current_events(STABLE * 2, bearing_of=bearing_of)))
        presence = result["observed"]["evidence_presence"]["BPFO"]
        assert presence["present_in_last_k"] == (5 if persistent else 0)
        assert result["assessed"]["evidence"]["BPFO"]["persistent"] is persistent

    def test_ae8_a_declared_baseline_showing_the_line_is_no_change(self):
        """AE8: the members of a declared baseline already show a supported
        BPFI line; the later acquisitions show it at the same envelope
        amplitude. BPFI is not counted, its raw presence is reported (in the
        reference too), and the baseline is quoted as declared by its
        declarer, not as verified healthy."""
        events = current_events(
            STABLE * 2, bearing_of=lambda index: state_block(BPFI=("supported", 0.4))
        ) + [baseline_event([1, 2, 3, 4, 5])]
        result = assess(view_of(events))
        reference = result["reference"]
        assert reference["kind"] == "declared_baseline"
        assert reference["message"].startswith(
            "declared healthy baseline (declared by L. Rossi on "
        )
        assert "verified" not in reference["message"]
        presence = result["observed"]["evidence_presence"]["BPFI"]
        assert presence["present_in_last_k"] == 5
        assert presence["reference_present"] == 5
        assert presence["relative_present_in_last_k"] == 0
        evidence = result["assessed"]["evidence"]["BPFI"]
        assert evidence["classification"] == "no_change"
        assert "evidence_BPFI" not in result["assessed"]["indicators_driving"]
        assert result["assessed"]["classification"] == "no_change"

    # -- Version 1 fixtures: legacy evidence and the version dispatch --------

    @staticmethod
    def at_version(
        events: list[dict[str, Any]], version: Optional[int]
    ) -> list[dict[str, Any]]:
        """The same events with every snapshot recorded under algorithm
        *version*."""
        rebuilt = []
        for event in events:
            if event["event_type"] == EVENT_HEALTH_SNAPSHOT_COMPUTED:
                payload = json.loads(canonical_json(event["payload"]))
                payload["processing"]["algorithm_version"] = version
                event = make_event(EVENT_HEALTH_SNAPSHOT_COMPUTED, ASSET, payload)
            rebuilt.append(event)
        return rebuilt

    def test_detection_without_magnitude_is_not_presence(self):
        """The version 1 rule: a detection without a magnitude is no
        presence. The lineage is not the current one, so the evidence is
        reported as recorded and not classified."""

        def bearing_of(index: int) -> dict[str, Any]:
            if index >= 16:
                return bearing_block(True, None, 0.5, strength="low")
            return bearing_block()

        result = assess(view_of(series_events(STABLE * 2, bearing_of=bearing_of)))
        assert result["observed"]["evidence_presence"]["BPFO"]["present_in_last_k"] == 0
        evidence = result["assessed"]["evidence"]["BPFO"]
        assert (evidence["basis"], evidence["classification"]) == ("legacy", None)
        assert evidence["persistent"] is None
        assert result["assessed"]["classification"] == "no_change"

    @pytest.mark.parametrize("version", [1, None])
    def test_a_version_1_snapshot_keeps_its_recorded_rule(self, version):
        """A version 1 snapshot, or one that records no integer version, is
        never read with the newer rule: the same detected line with a
        magnitude is presence, whatever a state key."""

        def bearing_of(index: int) -> dict[str, Any]:
            block = bearing_block(index >= 16, 120.0 if index >= 16 else None)
            block["labels"]["BPFO"]["state"] = "unconfirmed"
            return block

        events = self.at_version(
            series_events(STABLE * 2, bearing_of=bearing_of), version
        )
        result = assess(view_of(events))
        assert result["observed"]["evidence_presence"]["BPFO"]["present_in_last_k"] == 5

    @pytest.mark.parametrize(
        "processing, version",
        [(LINEAGE_A, 1), ("health_snapshot/2+cccccccccccccccc", 2)],
    )
    def test_ae12_an_earlier_lineage_reports_its_evidence_as_recorded(
        self, processing, version
    ):
        """AE12 (evidence part), KTD21: on a lineage other than the current
        one the bearing evidence is reported exactly as recorded, marked
        legacy with the recorded algorithm version, not classified against
        the reference and never among the drivers; the amplitude indicators
        are still classified, and only the opening lineage sentence names
        the re-processing call."""

        def bearing_of(index: int) -> dict[str, Any]:
            if index < 16:
                return state_block() if version == 2 else bearing_block()
            if version == 2:
                return state_block(BPFO=("supported", 0.5))
            return bearing_block(True, 120.0, 0.5, strength="high")

        events = series_events(
            STABLE * 2,
            processing=processing,
            algorithm_version=version,
            bearing_of=bearing_of,
        )
        view = view_of(events)
        recorded = canonical_json(view)
        result = assess(view)
        assert canonical_json(view) == recorded

        presence = result["observed"]["evidence_presence"]["BPFO"]
        assert presence["presence"] == [True] * 5
        assert presence["latest_evidence_strength"] == (
            "high" if version == 1 else "moderate"
        )
        assert [
            presence[key]
            for key in (
                "relative_presence",
                "relative_present_in_last_k",
                "relative_k",
                "reference_present",
            )
        ] == [None] * 4
        assert result["assessed"]["evidence"]["BPFO"] == {
            "classification": None,
            "persistent": None,
            "consecutive": None,
            "present_in_last_k": 5,
            "k": 5,
            "relative_present_in_last_k": None,
            "relative_k": None,
            "basis": "legacy",
            "algorithm_version": version,
            "criterion": (
                f"legacy, algorithm version {version}: bearing evidence as "
                f"recorded in 5 of the last 5 acquisitions, not classified "
                f"against the reference; current-algorithm bearing evidence "
                f"unavailable until re-processing"
            ),
        }
        assessed = result["assessed"]
        assert not any(
            name.startswith("evidence_") for name in assessed["indicators_driving"]
        )
        assert assessed["classification"] == "no_change"
        assert assessed["criterion"] == (
            "latest acquisition inside the band (mean +/- max(3 sigma, 25%)) of "
            "every amplitude indicator; bearing evidence of BPFO, BPFI, BSF, FTF "
            f"not classified (legacy, algorithm version {version}); "
            "current-algorithm bearing evidence unavailable until re-processing"
        )
        assert {"rms", "envelope_BPFO"} <= set(result["derived"]["per_indicator"])
        assert result["message"].count(REPROCESS_CALL) == 1
        assert "no supported bearing evidence" not in result["message"]

    def test_ae12_legacy_evidence_is_named_when_an_amplitude_indicator_drives(self):
        """With an amplitude driver on an earlier lineage, the criterion still
        says the bearing evidence was not classified and why."""
        result = assess(view_of(series_events(STABLE + [SPIKE])))
        assessed = result["assessed"]
        assert "rms" in assessed["indicators_driving"]
        assert assessed["criterion"].endswith(
            "; bearing evidence of BPFO, BPFI, BSF, FTF not classified (legacy, "
            "algorithm version 1); current-algorithm bearing evidence "
            "unavailable until re-processing"
        )


class TestEvidenceTested:
    """Beside the presence, ``evidence_presence`` counts the slots whose
    snapshot tested the label's line: ``tested_in_last_k`` over the last K
    slots and ``reference_tested`` over the reference slots. A snapshot
    without the label's bearing block did not test it, and neither did one of
    algorithm version 2 that records the state ``not_testable``. The counts
    are facts beside the assessment: nothing else in the payload reads them."""

    @staticmethod
    def counts(result: dict[str, Any], label: str = "BPFO") -> tuple[Any, Any]:
        presence = result["observed"]["evidence_presence"][label]
        return presence["tested_in_last_k"], presence["reference_tested"]

    def test_every_slot_that_holds_the_block_counts_as_tested(self):
        result = assess(view_of(current_events(STABLE * 2)))
        assert set(result["observed"]["evidence_presence"]) == {
            "BPFO",
            "BPFI",
            "BSF",
            "FTF",
        }
        for label in result["observed"]["evidence_presence"]:
            assert self.counts(result, label) == (5, 10)

    def test_a_snapshot_without_a_bearing_block_did_not_test_the_line(self):
        events = current_events(
            STABLE * 2, bearing_of=lambda i: None if i in (3, 17, 18) else state_block()
        )
        result = assess(view_of(events))
        presence = result["observed"]["evidence_presence"]["BPFO"]
        assert self.counts(result) == (3, 9)
        # Supported in none of the last five, and tested in three of them
        # only: the raw presence alone does not tell the two apart.
        assert presence["presence"] == [False] * 5
        assert presence["present_in_last_k"] == 0
        assert presence["relative_presence"] == [False, None, None, False, False]

    def test_a_line_recorded_as_not_testable_was_not_tested(self):
        def bearing_of(index: int) -> dict[str, Any]:
            if index in (2, 4, 19):
                return state_block(BPFO=("not_testable", 0.4))
            return state_block()

        result = assess(view_of(current_events(STABLE * 2, bearing_of=bearing_of)))
        assert self.counts(result) == (4, 8)
        # The other labels of the same snapshots were tested.
        assert self.counts(result, "BPFI") == (5, 10)

    @pytest.mark.parametrize("state", ["absent", "unconfirmed", "shared", "supported"])
    def test_every_other_state_is_a_tested_line(self, state):
        events = current_events(
            STABLE * 2, bearing_of=lambda i: state_block(BPFO=(state, 0.5))
        )
        assert self.counts(assess(view_of(events))) == (5, 10)

    def test_an_earlier_snapshot_with_the_block_counts_as_tested(self):
        """Algorithm version 1 recorded no state: a snapshot that holds the
        label's block is read as having tested it, whatever it detected. On
        the legacy basis the reference count is not given, like
        reference_present."""
        result = assess(view_of(series_events(STABLE * 2)))
        presence = result["observed"]["evidence_presence"]["BPFO"]
        assert result["assessed"]["evidence"]["BPFO"]["basis"] == "legacy"
        assert self.counts(result) == (5, None)
        assert presence["reference_present"] is None

    def test_the_counts_are_given_when_the_evidence_is_unavailable(self):
        events = current_events(
            STABLE * 2,
            capture_of=lambda i: (10000.0, 40000) if i == 20 else (10000.0, 20000),
        )
        result = assess(view_of(events))
        assert result["assessed"]["evidence"]["BPFO"]["basis"] == "unavailable"
        assert self.counts(result) == (5, 10)

    def test_the_counts_change_nothing_else_in_the_payload(self):
        """The same history with one line not testable in two slots: the
        payload differs by the two counts and by nothing else, because a
        line that is not testable is recorded as not supported either way.
        (0.5 is the envelope amplitude :func:`state_block` gives BPFO.)"""

        def with_gaps(index: int) -> dict[str, Any]:
            if index in (4, 18):
                return state_block(BPFO=("not_testable", 0.5))
            return state_block()

        plain = assess(view_of(current_events(STABLE * 2)))
        gaps = assess(view_of(current_events(STABLE * 2, bearing_of=with_gaps)))
        assert self.counts(plain) == (5, 10)
        assert self.counts(gaps) == (4, 9)
        for result in (plain, gaps):
            presence = result["observed"]["evidence_presence"]["BPFO"]
            del presence["tested_in_last_k"], presence["reference_tested"]
        assert gaps == plain


def capture_differs(count: int, total: int) -> str:
    """The unavailable reason of an envelope indicator with *count* of
    *total* evaluated acquisitions left out for their capture."""
    return (
        f"the capture of {count} of the {total} evaluated acquisitions differs "
        f"from the reference or is not recorded (see capture_comparison)"
    )


#: The overall criterion's clause when every envelope indicator is unavailable.
ENVELOPE_UNAVAILABLE = (
    "; amplitude indicators envelope_BPFO, envelope_BPFI, envelope_BSF, "
    "envelope_FTF unavailable (see observed.indicators_unavailable)"
)

#: The opening of the overall criterion without a driver when some amplitude
#: indicator is unavailable.
INSIDE_AVAILABLE = (
    "latest acquisition inside the band (mean +/- max(3 sigma, 25%)) of every "
    "available amplitude indicator"
)

#: The verification when an older capture keeps the envelope indicators
#: unavailable.
ENVELOPE_HISTORY_VERIFICATION = (
    "The envelope indicators stay unavailable while an acquisition listed in "
    "observed.capture_comparison is in the evaluated history: assess with "
    "acquired_since after the listed post-reference acquisitions to compare "
    "them with the reference (a listed reference acquisition keeps them "
    "unavailable)."
)


class TestCaptureComparison:
    """Decision B: a slot whose capture (sampling rate, and duration as
    num_samples / sampling_rate) lies outside the sampling-rate tolerance
    (1%) of the reference median is listed with its reasons. For the
    envelope indicators it is an unusable observation under the whole-history
    availability rule, like a missing value (owner decision of 2026-10-26):
    one anywhere in the evaluated history makes them unavailable. The bearing
    evidence does not compare it, per slot (B1, B4); too few comparable
    reference slots, or a latest slot left out, make the evidence
    unavailable, never absent. The other amplitude rules keep every slot."""

    @pytest.mark.parametrize(
        "capture, reasons",
        [
            ((10000.0, 40000), ["capture_duration_differs"]),
            ((12000.0, 24000), ["sampling_rate_differs"]),
            ((10000.0, None), ["capture_not_recorded"]),
        ],
    )
    def test_a_slot_with_another_capture_is_left_out_and_listed(self, capture, reasons):
        rate, samples = capture
        events = current_events(
            STABLE * 2,
            bearing_of=supported_at(set(range(16, 21))),
            capture_of=lambda index: capture if index == 18 else (10000.0, 20000),
        )
        result = assess(view_of(events))
        assert result["observed"]["capture_comparison"] == {
            "reference_sampling_rate_hz": 10000.0,
            "reference_duration_s": 2.0,
            "tolerance_pct": 1.0,
            "excluded": [
                {
                    "measurement_id": mid(18),
                    "acquired_at": acquired(18),
                    "in_reference": False,
                    "sampling_rate_hz": rate,
                    "duration_s": None if samples is None else samples / rate,
                    "reasons": reasons,
                }
            ],
            "excluded_truncated": False,
        }
        presence = result["observed"]["evidence_presence"]["BPFO"]
        # The raw presence keeps every slot; the left-out slot is not compared.
        assert presence["presence"] == [True] * 5
        assert presence["relative_presence"] == [True, True, None, True, True]
        assert (presence["relative_present_in_last_k"], presence["relative_k"]) == (
            4,
            4,
        )
        evidence = result["assessed"]["evidence"]["BPFO"]
        # The left-out slot interrupts the run: two runs of two, no persistence.
        assert (evidence["classification"], evidence["consecutive"]) == (
            "unconfirmed_single_acquisition",
            2,
        )
        assert evidence["criterion"] == (
            "supported bearing evidence above the reference band in the latest "
            "acquisition without persistence: 2 consecutive, 4 of the 4 "
            "acquisitions compared among the last 5 (the line is supported in 5 "
            "of the last 5 acquisitions; 1 of the last 5 not compared: capture "
            "differs from the reference or is not recorded)"
        )
        # The envelope indicator has an unusable slot in its history.
        assert result["observed"]["indicators_unavailable"]["envelope_BPFO"] == {
            "missing_in": 1,
            "of": 20,
            "reason": capture_differs(1, 20),
        }
        assert "envelope_BPFO" not in result["derived"]["exceedance_runs"]
        # The amplitude rules keep the slot: rms reads exactly as on the same
        # acquisitions with one capture.
        uniform = assess(
            view_of(
                current_events(STABLE * 2, bearing_of=supported_at(set(range(16, 21))))
            )
        )
        assert result["observed"]["acquisitions_assessed"] == 10
        for block in ("deltas", "drift", "per_indicator"):
            assert result["derived"][block]["rms"] == uniform["derived"][block]["rms"]

    def test_a_capture_without_a_valid_sampling_rate_is_not_recorded(self):
        events = current_events(
            STABLE * 2,
            capture_of=lambda index: (0.0, 20000) if index == 18 else (10000.0, 20000),
        )
        excluded = assess(view_of(events))["observed"]["capture_comparison"]["excluded"]
        assert [
            (e["measurement_id"], e["sampling_rate_hz"], e["duration_s"], e["reasons"])
            for e in excluded
        ] == [(mid(18), None, None, ["capture_not_recorded"])]

    @staticmethod
    def without_envelope(
        indices: set[int], bearing_of: Any = None, label: str = "BPFO"
    ) -> Any:
        """``bearing_of`` with *label*'s envelope amplitude not recorded in the
        slots *indices*."""

        def wrapped(index: int) -> dict[str, Any]:
            block = bearing_of(index) if bearing_of else state_block()
            if index in indices:
                block["labels"][label]["envelope_amplitude"] = None
            return block

        return wrapped

    def test_an_envelope_missing_in_a_reference_slot_leaves_the_band_to_the_others(
        self,
    ):
        """KTD15 per slot: the envelope indicator is unavailable (its own
        rule), but the evidence band comes from the nine reference slots that
        record the value, and a supported line above it is classified."""
        events = current_events(
            STABLE * 2,
            bearing_of=self.without_envelope({3}, supported_at(set(range(16, 21)))),
        )
        result = assess(view_of(events))
        assert result["observed"]["indicators_unavailable"]["envelope_BPFO"] == {
            "missing_in": 1,
            "of": 20,
            "reason": None,
        }
        evidence = result["assessed"]["evidence"]["BPFO"]
        assert (evidence["basis"], evidence["classification"]) == (
            "reference_relative",
            "persistent_change",
        )
        assert result["assessed"]["indicators_driving"] == ["evidence_BPFO"]

    def test_an_envelope_missing_in_a_window_slot_is_not_compared(self):
        events = current_events(
            STABLE * 2,
            bearing_of=self.without_envelope({18}, supported_at(set(range(16, 21)))),
        )
        result = assess(view_of(events))
        presence = result["observed"]["evidence_presence"]["BPFO"]
        assert presence["relative_presence"] == [True, True, None, True, True]
        evidence = result["assessed"]["evidence"]["BPFO"]
        assert evidence["criterion"] == (
            "supported bearing evidence above the reference band in the latest "
            "acquisition without persistence: 2 consecutive, 4 of the 4 "
            "acquisitions compared among the last 5 (the line is supported in 5 "
            "of the last 5 acquisitions; 1 of the last 5 not compared: no "
            "envelope amplitude recorded)"
        )

    @pytest.mark.parametrize("cause", ["capture", "envelope"])
    def test_a_slot_not_compared_interrupts_a_run(self, cause):
        """Decision B1: absent, present, not compared, present, present is no
        persistence. The slot not compared is unknown, neither presence nor
        absence; the last five slots, their ids, the raw counts and the
        exclusion are all kept."""
        bearing_of = supported_at({17, 18, 19, 20})
        if cause == "envelope":
            bearing_of = self.without_envelope({18}, bearing_of)
        events = current_events(
            STABLE * 2,
            bearing_of=bearing_of,
            capture_of=lambda index: (
                (10000.0, 40000)
                if cause == "capture" and index == 18
                else (10000.0, 20000)
            ),
        )
        result = assess(view_of(events))
        reason = (
            "capture differs from the reference or is not recorded"
            if cause == "capture"
            else "no envelope amplitude recorded"
        )
        observed = result["observed"]
        assert [s["measurement_id"] for s in observed["measurement_ids_assessed"]] == [
            mid(i) for i in range(16, 21)
        ]
        presence = observed["evidence_presence"]["BPFO"]
        assert presence["presence"] == [False, True, True, True, True]
        assert presence["present_in_last_k"] == 4
        assert presence["relative_presence"] == [False, True, None, True, True]
        assert (presence["relative_present_in_last_k"], presence["relative_k"]) == (
            3,
            4,
        )
        evidence = result["assessed"]["evidence"]["BPFO"]
        assert (
            evidence["classification"],
            evidence["persistent"],
            evidence["consecutive"],
        ) == ("unconfirmed_single_acquisition", False, 2)
        assert evidence["criterion"] == (
            "supported bearing evidence above the reference band in the latest "
            "acquisition without persistence: 2 consecutive, 3 of the 4 "
            "acquisitions compared among the last 5 (the line is supported in 4 "
            f"of the last 5 acquisitions; 1 of the last 5 not compared: {reason})"
        )
        excluded = [
            e["measurement_id"] for e in observed["capture_comparison"]["excluded"]
        ]
        assert excluded == ([mid(18)] if cause == "capture" else [])
        # No spurious envelope-driven persistence from M17, M18 (not compared),
        # M19, M20: the envelope indicator is unavailable, the verdict follows
        # the evidence.
        assert "envelope_BPFO" in observed["indicators_unavailable"]
        assert result["assessed"]["classification"] == (
            "unconfirmed_single_acquisition"
        )
        assert result["assessed"]["indicators_driving"] == ["evidence_BPFO"]

    @pytest.mark.parametrize("cause", ["capture", "envelope"])
    def test_a_slot_not_compared_is_never_counted_as_absent(self, cause):
        """With no evidence in the compared slots, the criteria name the
        compared acquisitions, never the slot that was not compared."""
        bearing_of = supported_at({18}, envelope=0.5)
        if cause == "envelope":
            bearing_of = self.without_envelope({18}, bearing_of)
        events = current_events(
            STABLE * 2,
            bearing_of=bearing_of,
            capture_of=lambda index: (
                (10000.0, 40000)
                if cause == "capture" and index == 18
                else (10000.0, 20000)
            ),
        )
        result = assess(view_of(events))
        reason = (
            "capture differs from the reference or is not recorded"
            if cause == "capture"
            else "no envelope amplitude recorded"
        )
        evidence = result["assessed"]["evidence"]["BPFO"]
        assert evidence["classification"] == "no_change"
        assert evidence["criterion"] == (
            "no supported bearing evidence above the reference band in the 4 "
            "acquisitions compared among the last 5 (the line is supported in 1 "
            f"of the last 5 acquisitions; 1 of the last 5 not compared: {reason})"
        )
        # The verdict names the envelope indicators it could not assess.
        assert result["assessed"]["criterion"] == (
            f"{INSIDE_AVAILABLE} and no supported bearing evidence above the "
            "reference band in the acquisitions compared"
            + (
                ENVELOPE_UNAVAILABLE
                if cause == "capture"
                else "; amplitude indicator envelope_BPFO unavailable (see "
                "observed.indicators_unavailable)"
            )
        )

    def test_a_run_of_three_before_a_slot_not_compared_stays_persistent(self):
        """The boundary opposite to the interruption: present, present,
        present, not compared, present keeps the run of three."""
        result = assess(
            view_of(
                current_events(
                    STABLE * 2,
                    bearing_of=supported_at(set(range(16, 21))),
                    capture_of=lambda index: (
                        (10000.0, 40000) if index == 19 else (10000.0, 20000)
                    ),
                )
            )
        )
        evidence = result["assessed"]["evidence"]["BPFO"]
        assert (evidence["classification"], evidence["consecutive"]) == (
            "persistent_change",
            3,
        )
        assert result["assessed"]["criterion"] == (
            "evidence_BPFO: supported bearing evidence above the reference band "
            "in 4 of the 4 acquisitions compared among the last 5, 3 consecutive "
            "(the line is supported in 5 of the last 5 acquisitions; 1 of the "
            "last 5 not compared: capture differs from the reference or is not "
            "recorded)" + ENVELOPE_UNAVAILABLE
        )

    def test_mixed_bases_name_the_compared_acquisitions(self):
        """Classified labels with a slot not compared and an unavailable label
        in one criterion: each named once, with its own clause."""
        result = assess(
            view_of(
                current_events(
                    STABLE * 2,
                    bearing_of=self.without_envelope({20}),
                    capture_of=lambda index: (
                        (10000.0, 40000) if index == 18 else (10000.0, 20000)
                    ),
                )
            )
        )
        assert result["assessed"]["criterion"] == (
            f"{INSIDE_AVAILABLE}; no supported bearing evidence above the "
            "reference band for BPFI, BSF, FTF in the acquisitions compared; "
            "reference-relative bearing evidence of BPFO unavailable"
            + ENVELOPE_UNAVAILABLE
        )

    def test_an_envelope_missing_in_the_latest_slot_makes_the_label_unavailable(
        self,
    ):
        events = current_events(
            STABLE * 2,
            bearing_of=self.without_envelope({20}, supported_at(set(range(16, 21)))),
        )
        evidence = assess(view_of(events))["assessed"]["evidence"]
        assert (evidence["BPFO"]["basis"], evidence["BPFO"]["classification"]) == (
            "unavailable",
            None,
        )
        assert evidence["BPFO"]["criterion"] == (
            "reference-relative bearing evidence unavailable: envelope_BPFO is "
            "missing in 1 of the 20 evaluated acquisitions"
        )
        assert evidence["BPFI"]["basis"] == "reference_relative"

    def test_a_slot_both_left_out_and_missing_is_counted_once_on_both_surfaces(
        self,
    ):
        """M12 left out for its capture and without an envelope value, M20
        without one: the indicator and the bearing evidence give the same
        count of slots without a value, and the slot is counted once."""
        events = current_events(
            STABLE * 2,
            bearing_of=self.without_envelope(
                {12, 20}, supported_at(set(range(16, 21)))
            ),
            capture_of=lambda index: (
                (10000.0, 40000) if index == 12 else (10000.0, 20000)
            ),
        )
        result = assess(view_of(events))
        missing = "envelope_BPFO is missing in 2 of the 20 evaluated acquisitions"
        assert result["observed"]["indicators_unavailable"]["envelope_BPFO"] == {
            "missing_in": 2,
            "of": 20,
            "reason": f"{capture_differs(1, 20)}; {missing}",
        }
        assert result["assessed"]["evidence"]["BPFO"]["criterion"] == (
            f"reference-relative bearing evidence unavailable: {missing}"
        )

    def test_a_missing_envelope_and_a_left_out_capture_count_against_all_slots(self):
        """indicators_unavailable counts the unusable slots (a value missing,
        a capture left out) against every evaluated slot and names both
        causes."""
        events = current_events(
            STABLE * 2,
            bearing_of=self.without_envelope({12}),
            capture_of=lambda index: (
                (10000.0, 40000) if index == 14 else (10000.0, 20000)
            ),
        )
        result = assess(view_of(events))
        assert result["observed"]["indicators_unavailable"]["envelope_BPFO"] == {
            "missing_in": 2,
            "of": 20,
            "reason": capture_differs(1, 20)
            + "; envelope_BPFO is missing in 1 of the 20 evaluated acquisitions",
        }
        assert result["observed"]["indicators_unavailable"]["envelope_BPFI"] == {
            "missing_in": 1,
            "of": 20,
            "reason": capture_differs(1, 20),
        }
        assert result["assessed"]["evidence"]["BPFO"]["basis"] == "reference_relative"

    def test_too_few_reference_slots_recording_the_envelope_make_it_unavailable(
        self,
    ):
        events = current_events(
            STABLE * 2,
            bearing_of=self.without_envelope(set(range(1, 9))),
        )
        evidence = assess(view_of(events))["assessed"]["evidence"]["BPFO"]
        assert (evidence["basis"], evidence["classification"]) == (
            "unavailable",
            None,
        )
        assert evidence["criterion"] == (
            "reference-relative bearing evidence unavailable: envelope_BPFO is "
            "missing in 8 of the 20 evaluated acquisitions"
        )

    @pytest.mark.parametrize(
        "durations, available",
        [
            # median 1.995 s: 1.99, 2.0 and 2.01 lie within 1%.
            ([1.0, 1.2, 1.4, 1.6, 1.99, 2.0, 2.01, 2.6, 2.8, 3.0], True),
            # median 2.0 s: only 1.99 and 2.01 lie within 1%.
            ([1.0, 1.2, 1.4, 1.6, 1.99, 2.01, 2.4, 2.6, 2.8, 3.0], False),
        ],
    )
    def test_three_comparable_reference_captures_are_enough(self, durations, available):
        """The boundary of MIN_REFERENCE_MEASUREMENTS comparable captures for
        the bearing evidence; the envelope indicators are unavailable either
        way (seven or eight reference captures differ)."""

        def capture_of(index: int) -> tuple[float, int]:
            if index <= 10:
                return 10000.0, int(round(durations[index - 1] * 10000))
            return 10000.0, 20000

        result = assess(view_of(current_events(STABLE * 2, capture_of=capture_of)))
        assert "envelope_BPFO" not in result["observed"]["reference_statistics"]
        evidence = result["assessed"]["evidence"]["BPFO"]
        if available:
            assert evidence["basis"] == "reference_relative"
        else:
            assert evidence["criterion"] == (
                "reference-relative bearing evidence unavailable: fewer than 3 "
                "reference acquisitions have a capture comparable with the "
                "reference (see capture_comparison)"
            )

    def test_no_reference_capture_recorded_compares_nothing(self):
        """Without a recorded reference capture there is no median: every
        reference slot is left out, and a later slot that records one is not
        compared against a missing value."""
        events = current_events(
            STABLE * 2,
            capture_of=lambda index: (
                (10000.0, None) if index <= 10 else (10000.0, 20000)
            ),
        )
        result = assess(view_of(events))
        capture = result["observed"]["capture_comparison"]
        assert capture["reference_duration_s"] is None
        assert [e["measurement_id"] for e in capture["excluded"]] == [
            mid(i) for i in range(1, 11)
        ]
        assert result["assessed"]["evidence"]["BPFO"]["basis"] == "unavailable"

    def test_onset_skips_a_left_out_slot(self):
        """The onset is the first compared slot of the evidence run, never a
        left-out slot; with an older slot left out, the envelope indicator is
        unavailable and the evidence run gives the onset."""
        evidence_run = current_events(
            STABLE * 2,
            bearing_of=supported_at({17, 18, 19}),
            capture_of=lambda index: (
                (10000.0, 40000) if index == 16 else (10000.0, 20000)
            ),
        )
        result = assess(view_of(evidence_run))
        assert result["assessed"]["indicators_driving"] == ["evidence_BPFO"]
        assert result["assessed"]["onset_measurement_id"] == mid(17)
        envelope_run = current_events(
            STABLE * 2,
            bearing_of=supported_at(set(range(16, 21))),
            capture_of=lambda index: (
                (10000.0, 40000) if index == 12 else (10000.0, 20000)
            ),
        )
        result = assess(view_of(envelope_run))
        assert "envelope_BPFO" in result["observed"]["indicators_unavailable"]
        assert result["assessed"]["indicators_driving"] == ["evidence_BPFO"]
        assert result["assessed"]["onset_measurement_id"] == mid(16)

    def test_no_bearing_block_says_the_evidence_was_not_computed(self):
        result = assess(
            view_of(current_events(STABLE * 2, bearing_of=lambda index: None))
        )
        assert result["observed"]["evidence_presence"] == {}
        assert result["assessed"]["criterion"] == (
            "latest acquisition inside the band (mean +/- max(3 sigma, 25%)) of "
            "every amplitude indicator; bearing evidence not computed"
        )

    def test_a_reference_slot_with_another_capture_disables_the_envelope_band(self):
        """An excluded reference slot makes the envelope indicators unavailable
        (no band of nine); the bearing evidence builds its own band from the
        nine comparable reference slots (B4)."""
        events = current_events(
            STABLE * 2,
            capture_of=lambda index: (
                (10000.0, 40000) if index == 3 else (10000.0, 20000)
            ),
        )
        result = assess(view_of(events))
        stats = result["observed"]["reference_statistics"]
        assert "envelope_BPFO" not in stats
        assert result["observed"]["indicators_unavailable"]["envelope_BPFO"] == {
            "missing_in": 1,
            "of": 20,
            "reason": capture_differs(1, 20),
        }
        assert stats["rms"]["n"] == 10
        excluded = result["observed"]["capture_comparison"]["excluded"]
        assert [(e["measurement_id"], e["in_reference"]) for e in excluded] == [
            (mid(3), True)
        ]
        assert result["assessed"]["evidence"]["BPFO"]["basis"] == "reference_relative"

    def test_too_few_comparable_reference_captures_make_the_evidence_unavailable(
        self,
    ):
        """Ten reference durations from 1.0 to 1.9 s: none lies within 1% of
        their median (1.45 s). The envelope indicators and the bearing
        evidence are unavailable, the raw presence stays reported, and the
        amplitude rules are untouched."""

        def capture_of(index: int) -> tuple[float, int]:
            if index <= 10:
                return 10000.0, 10000 + 1000 * (index - 1)
            return 10000.0, 14500

        events = current_events(
            STABLE * 2,
            bearing_of=supported_at(set(range(16, 21))),
            capture_of=capture_of,
        )
        result = assess(view_of(events))
        reason = (
            "fewer than 3 reference acquisitions have a capture comparable with "
            "the reference (see capture_comparison)"
        )
        observed = result["observed"]
        assert observed["indicators_unavailable"]["envelope_BPFO"] == {
            "missing_in": 10,
            "of": 20,
            "reason": capture_differs(10, 20),
        }
        assert "envelope_BPFO" not in observed["reference_statistics"]
        assert observed["reference_statistics"]["rms"]["n"] == 10
        presence = observed["evidence_presence"]["BPFO"]
        assert presence["present_in_last_k"] == 5
        assert presence["relative_presence"] is None
        assert presence["reference_present"] == 0
        evidence = result["assessed"]["evidence"]["BPFO"]
        assert (evidence["basis"], evidence["classification"]) == (
            "unavailable",
            None,
        )
        assert evidence["persistent"] is None
        assert evidence["criterion"] == (
            f"reference-relative bearing evidence unavailable: {reason}"
        )
        assessed = result["assessed"]
        assert assessed["indicators_driving"] == []
        assert assessed["classification"] == "no_change"
        assert assessed["criterion"] == (
            f"{INSIDE_AVAILABLE}; reference-relative bearing evidence of "
            "BPFO, BPFI, BSF, FTF unavailable" + ENVELOPE_UNAVAILABLE
        )
        assert result["derived"]["per_indicator"]["rms"]["classification"] == (
            "no_change"
        )

    def test_a_latest_acquisition_with_another_capture_makes_the_evidence_unavailable(
        self,
    ):
        events = current_events(
            STABLE * 2,
            bearing_of=supported_at(set(range(16, 21))),
            capture_of=lambda index: (
                (10000.0, 40000) if index == 20 else (10000.0, 20000)
            ),
        )
        result = assess(view_of(events))
        reason = (
            "the capture of the latest acquisition differs from the reference "
            "or is not recorded (see capture_comparison)"
        )
        assert result["observed"]["indicators_unavailable"]["envelope_BPFO"] == {
            "missing_in": 1,
            "of": 20,
            "reason": capture_differs(1, 20),
        }
        evidence = result["assessed"]["evidence"]["BPFO"]
        assert (evidence["basis"], evidence["classification"]) == (
            "unavailable",
            None,
        )
        assert evidence["criterion"] == (
            f"reference-relative bearing evidence unavailable: {reason}"
        )
        assert evidence["present_in_last_k"] == 5
        assert not any(
            name.startswith(("evidence_", "envelope_"))
            for name in result["assessed"]["indicators_driving"]
        )
        # The verdict says how to make the bearing evidence comparable again.
        assert result["assessed"]["classification"] == "no_change"
        assert result["suggested_verification"] == (
            "Repeat the measurement with the sampling rate and capture duration "
            "of the reference (observed.capture_comparison gives both), so that "
            "the bearing evidence can be compared with the reference."
        )

    @pytest.mark.parametrize(
        "excluded, evidence_class",
        [
            (3, "persistent_change"),  # a reference acquisition
            (12, "persistent_change"),  # a post-reference one before the last K
            (18, "unconfirmed_single_acquisition"),  # inside the last K (B1)
            (20, None),  # the latest (evidence unavailable, B2)
        ],
    )
    def test_an_excluded_acquisition_makes_every_envelope_indicator_unavailable(
        self, excluded, evidence_class
    ):
        """Owner decision of 2026-10-26: an acquisition left out for its
        capture anywhere in the evaluated history is an unusable observation
        for the envelope indicators, as a missing value is. They are
        unavailable, never classified on a series joined across it or
        backfilled; every other indicator reads exactly as with one capture,
        and the bearing evidence keeps its per-slot rules."""
        bearing_of = supported_at(set(range(16, 21)))
        result = assess(
            view_of(
                current_events(
                    STABLE * 2,
                    bearing_of=bearing_of,
                    capture_of=lambda index: (
                        (10000.0, 40000) if index == excluded else (10000.0, 20000)
                    ),
                )
            )
        )
        uniform = assess(view_of(current_events(STABLE * 2, bearing_of=bearing_of)))
        observed, derived = result["observed"], result["derived"]
        for label in ("BPFO", "BPFI", "BSF", "FTF"):
            name = f"envelope_{label}"
            assert observed["indicators_unavailable"][name] == {
                "missing_in": 1,
                "of": 20,
                "reason": capture_differs(1, 20),
            }
            assert name not in observed["reference_statistics"]
            assert name not in observed["latest"]
            for block in ("deltas", "drift", "exceedance_runs", "per_indicator"):
                assert name not in derived[block]
        for name, stats in uniform["observed"]["reference_statistics"].items():
            if name.startswith("envelope_"):
                continue
            assert observed["reference_statistics"][name] == stats
            assert observed["latest"][name] == uniform["observed"]["latest"][name]
            for block in ("deltas", "drift", "exceedance_runs", "per_indicator"):
                assert derived[block].get(name) == uniform["derived"][block].get(name)
        assert not any(
            name.startswith("envelope_")
            for name in result["assessed"]["indicators_driving"]
        )
        assert result["assessed"]["evidence"]["BPFO"]["classification"] == (
            evidence_class
        )
        # The verdict names the envelope indicators it could not assess.
        assert result["assessed"]["criterion"].endswith(ENVELOPE_UNAVAILABLE)
        assert result["assessed"]["criterion"] in result["message"]

    def test_not_recorded_capture_makes_the_envelope_indicators_unavailable(self):
        events = current_events(
            STABLE * 2,
            capture_of=lambda index: (
                (10000.0, None) if index == 15 else (10000.0, 20000)
            ),
        )
        result = assess(view_of(events))
        assert result["observed"]["capture_comparison"]["excluded"][0]["reasons"] == [
            "capture_not_recorded"
        ]
        assert result["observed"]["indicators_unavailable"]["envelope_BPFO"] == {
            "missing_in": 1,
            "of": 20,
            "reason": capture_differs(1, 20),
        }

    def test_a_reference_exclusion_is_named_without_a_verification(self):
        """An envelope rise after a reference acquisition with another capture:
        no change on the available indicators, the envelope indicators named
        as unavailable; acquired_since cannot leave a reference acquisition
        out, so no verification is suggested."""
        result = assess(
            view_of(
                current_events(
                    STABLE * 2,
                    bearing_of=lambda index: (
                        state_block(BPFO=("absent", 5.0))
                        if index >= 16
                        else state_block()
                    ),
                    capture_of=lambda index: (
                        (10000.0, 40000) if index == 3 else (10000.0, 20000)
                    ),
                )
            )
        )
        assert result["assessed"]["classification"] == "no_change"
        assert result["assessed"]["criterion"] == (
            f"{INSIDE_AVAILABLE} and no supported bearing evidence above the "
            "reference band" + ENVELOPE_UNAVAILABLE
        )
        assert result["suggested_verification"] is None

    def test_an_older_exclusion_is_never_joined_across(self):
        """The envelope above its band from M14 to M30 with M15 left out
        before the last five: no run of sixteen joined across M15, no older
        slot taking its place; the indicators are unavailable."""
        result = assess(
            view_of(
                current_events(
                    STABLE * 3,
                    bearing_of=lambda index: (
                        state_block(BPFO=("absent", 5.0))
                        if index >= 14
                        else state_block()
                    ),
                    capture_of=lambda index: (
                        (10000.0, 40000) if index == 15 else (10000.0, 20000)
                    ),
                )
            )
        )
        assert result["observed"]["indicators_unavailable"]["envelope_BPFO"] == {
            "missing_in": 1,
            "of": 30,
            "reason": capture_differs(1, 30),
        }
        assert "envelope_BPFO" not in result["derived"]["per_indicator"]
        # No change on the available indicators, never presented as covering
        # the envelope indicators, with the way to assess them again.
        assessed = result["assessed"]
        assert assessed["classification"] == "no_change"
        assert assessed["criterion"] == (
            f"{INSIDE_AVAILABLE} and no supported bearing evidence above the "
            "reference band" + ENVELOPE_UNAVAILABLE
        )
        assert assessed["criterion"] in result["message"]
        assert result["suggested_verification"] == ENVELOPE_HISTORY_VERIFICATION

    def test_the_vocabularies_cover_every_emitted_value(self):
        """Every basis and capture reason the payload carries is in its
        exported vocabulary."""
        events = current_events(
            STABLE * 2,
            capture_of=lambda index: {
                16: (12000.0, 24000),
                17: (10000.0, 40000),
                18: (10000.0, None),
            }.get(index, (10000.0, 20000)),
        )
        current = assess(view_of(events))
        legacy = assess(view_of(series_events(STABLE * 2)))
        reasons = {
            reason
            for entry in current["observed"]["capture_comparison"]["excluded"]
            for reason in entry["reasons"]
        }
        assert reasons == set(assessment.CAPTURE_EXCLUSION_CODES)
        bases = {
            entry["basis"]
            for result in (current, legacy)
            for entry in result["assessed"]["evidence"].values()
        }
        assert bases <= set(assessment.EVIDENCE_BASES)


# ---------------------------------------------------------------------------
# Comparability (AE3, AE4) and slots
# ---------------------------------------------------------------------------


def without_indicators(
    events: Sequence[dict[str, Any]], index: int, *names: str
) -> list[dict[str, Any]]:
    """*events* with the snapshot of slot *index* recording no value for the
    indicators *names* (as a non-finite value is recorded)."""
    out: list[dict[str, Any]] = []
    for event in events:
        payload = event["payload"]
        if event["event_type"] == EVENT_HEALTH_SNAPSHOT_COMPUTED and payload[
            "measurement_id"
        ] == mid(index):
            payload = copy.deepcopy(payload)
            for name in names:
                payload["indicators"][name] = None
            event = make_event(EVENT_HEALTH_SNAPSHOT_COMPUTED, ASSET, payload)
        out.append(event)
    return out


class TestUnavailableAmplitudeIndicators:
    """The overall criterion never says inside a band of amplitude
    indicators that were not compared, and names the unavailable ones; the
    support indicators are never counted as amplitude indicators. The
    verdict precedence is unchanged."""

    def test_no_available_amplitude_indicator_is_not_worded_as_inside_a_band(self):
        """rms and peak not recorded in M13, no 1x or ISO velocity, M12 left
        out for its capture: no amplitude indicator is compared; the bearing
        evidence is classified on its own."""
        events = without_indicators(
            current_events(
                STABLE * 2,
                with_iso=False,
                with_one_x=False,
                capture_of=lambda index: (
                    (10000.0, 40000) if index == 12 else (10000.0, 20000)
                ),
            ),
            13,
            "rms",
            "peak",
        )
        result = assess(view_of(events))
        assert result["derived"]["per_indicator"] == {}
        assert result["assessed"]["criterion"] == (
            "no amplitude indicator available to compare with the reference; no "
            "supported bearing evidence above the reference band; amplitude "
            "indicators rms, peak, one_x, iso_velocity, envelope_BPFO, "
            "envelope_BPFI, envelope_BSF, envelope_FTF unavailable (see "
            "observed.indicators_unavailable)"
        )
        assert result["assessed"]["criterion"] in result["message"]

    @pytest.mark.parametrize(
        "bearing_of, latest_capture, evidence_clause",
        [
            (
                None,
                (10000.0, 40000),
                "reference-relative bearing evidence of BPFO, BPFI, BSF, FTF "
                "unavailable; amplitude indicators rms, peak, one_x, iso_velocity, "
                "envelope_BPFO, envelope_BPFI, envelope_BSF, envelope_FTF",
            ),
            (
                lambda index: None,
                (10000.0, 20000),
                "bearing evidence not computed; amplitude indicators rms, peak, "
                "one_x, iso_velocity",
            ),
        ],
    )
    def test_nothing_compared_is_named_as_such(
        self, bearing_of, latest_capture, evidence_clause
    ):
        """No amplitude indicator and no classified bearing evidence: the
        criterion says that nothing was compared; the classification keeps
        today's precedence."""
        events = without_indicators(
            current_events(
                STABLE * 2,
                with_iso=False,
                with_one_x=False,
                bearing_of=bearing_of,
                capture_of=lambda index: (
                    latest_capture if index == 20 else (10000.0, 20000)
                ),
            ),
            13,
            "rms",
            "peak",
        )
        assessed = assess(view_of(events))["assessed"]
        assert (assessed["classification"], assessed["indicators_driving"]) == (
            "no_change",
            [],
        )
        assert assessed["criterion"] == (
            "no amplitude indicator available to compare with the reference; "
            f"{evidence_clause} unavailable (see observed.indicators_unavailable)"
        )

    def test_a_missing_support_indicator_is_not_an_amplitude_indicator(self):
        events = without_indicators(current_events(STABLE * 2), 13, "crest_factor")
        result = assess(view_of(events))
        assert "crest_factor" in result["observed"]["indicators_unavailable"]
        assert result["assessed"]["criterion"] == (
            "latest acquisition inside the band (mean +/- max(3 sigma, 25%)) of "
            "every amplitude indicator and no supported bearing evidence above "
            "the reference band"
        )

    def test_an_unrecorded_reference_capture_is_never_said_to_be_given(self):
        """The reference and the latest acquisition record no capture
        duration: capture_comparison has no reference duration, and the
        verification does not say that it gives one."""
        events = current_events(
            STABLE * 2,
            capture_of=lambda index: (
                (10000.0, None) if index <= 10 or index == 20 else (10000.0, 20000)
            ),
        )
        result = assess(view_of(events))
        capture = result["observed"]["capture_comparison"]
        assert (
            capture["reference_sampling_rate_hz"],
            capture["reference_duration_s"],
        ) == (
            10000.0,
            None,
        )
        assert result["suggested_verification"] == (
            "The reference capture is not fully recorded "
            "(observed.capture_comparison lacks the reference sampling rate, the "
            "reference capture duration or both): a reference whose acquisitions "
            "record their sampling rate and capture duration is needed before the "
            "bearing evidence can be compared with the reference."
        )


class TestComparability:
    def test_ae3_undeclared_rpm_qualifies_and_participates(self):
        missing = (3, 6, 9, 13, 16, 19, 23, 26, 29, 30)
        result = assess(view_of(series_events(STABLE * 3, rpm_missing=missing)))
        assert result["status"] == "assessed"
        comparability = result["comparability"]
        assert comparability["comparable"] == 20
        assert comparability["qualified"] == 10
        assert comparability["non_comparable"] == 0
        entry = qualification(result, "rpm_not_declared")
        assert entry is not None
        assert entry["count"] == 10
        assert "constant regime" in entry["detail"]
        assert result["observed"]["slots_assessed"] == 30
        assert result["reference"]["measurement_ids"] == [mid(i) for i in range(1, 11)]
        assert result["reference"]["qualification_codes"] == {"rpm_not_declared": 3}
        assert "rpm_not_declared (3)" in result["reference"]["message"]

    def test_ae4_velocity_measurement_is_excluded_and_listed(self):
        events = series_events(
            STABLE * 3 + [1.0], unit_of=lambda i: "mm/s" if i == 31 else "g"
        )
        result = assess(view_of(events))
        assert result["status"] == "assessed"
        comparability = result["comparability"]
        assert comparability["non_comparable"] == 1
        assert comparability["excluded"] == [
            {
                "measurement_id": mid(31),
                "acquired_at": acquired(31),
                "reasons": ["unit_incompatible"],
            }
        ]
        assert comparability["excluded_truncated"] is False
        assert mid(31) not in result["reference"]["measurement_ids"]
        assert result["observed"]["slots_assessed"] == 30
        assert result["observed"]["latest_measurement_id"] == mid(30)

    def test_same_family_unit_is_converted_into_the_expected_unit(self):
        events = series_events(
            STABLE + [1.0], unit_of=lambda i: "m/s2" if i == 11 else "g"
        )
        result = assess(view_of(events))
        assert result["status"] == "assessed"
        assert result["comparability"]["comparable"] == 11
        assert result["observed"]["reference_statistics"]["rms"]["unit"] == "g"
        # 1.0 m/s2 is about 0.102 g: 90% below the reference mean.
        assert result["derived"]["deltas"]["rms"]["latest"] == pytest.approx(
            1.0 / 9.80665
        )
        assert result["assessed"]["classification"] == "unconfirmed_single_acquisition"
        assert result["assessed"]["direction"] == "decrease"

    def test_direction_mismatch_is_excluded_and_the_other_axis_collides(self):
        events = series_events(STABLE + [1.0])
        events.append(
            measurement_event(11, measurement_id=mid(111), direction="vertical")
        )
        events.append(snapshot_event(11, rms=3.0, measurement_id=mid(111)))
        result = assess(view_of(events))
        assert result["status"] == "assessed"
        assert result["comparability"]["excluded"][0]["reasons"] == [
            "direction_mismatch",
            "timestamp_collision",
        ]
        collision = qualification(result, "timestamp_collision")
        assert collision is not None and collision["count"] == 2
        assert result["assessed"]["classification"] == "no_change"

    def test_point_redeclared_after_the_acquisitions_qualifies_them(self):
        events = series_events(STABLE * 3)
        events.append(
            point_event(
                2,
                machine_group=1,
                recorded_at=datetime(2026, 9, 1, tzinfo=timezone.utc),
            )
        )
        result = assess(view_of(events))
        assert result["status"] == "assessed"
        entry = qualification(result, "point_declaration_changed")
        assert entry is not None and entry["count"] == 30
        assert "2026-09-01" in entry["detail"]
        assert result["comparability"]["qualified"] == 30

    def test_collect_point_slots_exposes_the_staging(self):
        staged = collect_point_slots(view_of(series_events(STABLE * 2)), POINT)
        assert staged["found"] is True
        assert staged["point"]["declaration_version"] == 1
        assert [s["measurement_id"] for s in staged["reference"]["slots"]] == [
            mid(i) for i in range(1, 11)
        ]
        assert [s["measurement_id"] for s in staged["sequence"]] == [
            mid(i) for i in range(11, 21)
        ]
        assert len(staged["usable"]) == 20
        assert staged["reference"]["insufficient"] is None


# ---------------------------------------------------------------------------
# Lineage (AE5)
# ---------------------------------------------------------------------------


class TestLineage:
    @staticmethod
    def split(lineage_of) -> list[dict[str, Any]]:
        events = [point_event()]
        for index, value in enumerate(STABLE * 3, start=1):
            events.append(measurement_event(index))
            for lineage in lineage_of(index):
                events.append(snapshot_event(index, rms=value, processing=lineage))
        return events

    def test_ae5_split_lineages_are_not_homogeneous(self):
        events = self.split(lambda i: [LINEAGE_A] if i <= 20 else [LINEAGE_B])
        result = assess(view_of(events))
        assert result["status"] == "processing_not_homogeneous"
        assert result["lineages"] == {LINEAGE_A: 20, LINEAGE_B: 10}
        assert result["evaluated_slots"] == 30
        assert result["missing_for_current"] == 30
        assert result["current_processing_id"] == processing_id()
        assert REPROCESS_CALL in result["remedy"]
        assert "idempotent" in result["remedy"]
        assert result["reference"]["measurement_ids"] == [mid(i) for i in range(1, 11)]
        assert "error" not in set(walk(result))

    def test_ae5_both_lineages_everywhere_the_newest_wins(self):
        newest_b = self.split(lambda i: [LINEAGE_A, LINEAGE_B])
        result = assess(view_of(newest_b))
        assert result["status"] == "assessed"
        assert result["lineage"]["processing_id"] == LINEAGE_B
        assert result["lineage"]["candidates"] == {LINEAGE_A: 30, LINEAGE_B: 30}
        assert result["lineage"]["covered"] == 30
        assert result["lineage"]["is_current"] is False
        newest_a = self.split(lambda i: [LINEAGE_B, LINEAGE_A])
        assert assess(view_of(newest_a))["lineage"]["processing_id"] == LINEAGE_A

    def test_newest_lineage_with_holes_is_never_used(self):
        events = self.split(
            lambda i: [LINEAGE_B] if i <= 10 or i >= 26 else [LINEAGE_A]
        )
        result = assess(view_of(events))
        assert result["status"] == "processing_not_homogeneous"
        assert result["lineages"] == {LINEAGE_A: 15, LINEAGE_B: 15}

    def test_complete_old_lineage_is_used_while_the_new_one_has_holes(self):
        events = self.split(
            lambda i: [LINEAGE_A, LINEAGE_B] if i <= 10 or i >= 26 else [LINEAGE_A]
        )
        result = assess(view_of(events))
        assert result["status"] == "assessed"
        assert result["lineage"]["processing_id"] == LINEAGE_A
        assert result["lineage"]["candidates"] == {LINEAGE_A: 30, LINEAGE_B: 15}

    def test_missing_snapshot_is_not_homogeneous(self):
        events = self.split(lambda i: [] if i == 17 else [LINEAGE_A])
        result = assess(view_of(events))
        assert result["status"] == "processing_not_homogeneous"
        assert result["lineages"] == {LINEAGE_A: 29}

    def test_current_lineage_is_recognized(self):
        events = series_events(STABLE + [1.0], processing=processing_id())
        result = assess(view_of(events))
        assert result["lineage"]["is_current"] is True
        assert result["lineage"]["missing_for_current"] == 0
        assert result["lineage"]["algorithm_version"] == 1

    def test_current_context_leaves_no_stale_snapshot(self):
        """Snapshots carrying the digest the current point declaration
        produces are not stale: no count and no re-processing suggestion. The
        fixture's lineage is not the current one, so the message opens with
        the lineage sentence, which names the call; nothing after it does."""
        result = assess(view_of(series_events(STABLE + [1.0])))
        assert result["status"] == "assessed"
        assert result["lineage"]["stale_context"] == 0
        assert "previous declaration" not in result["message"]
        rest = split_lineage_sentence(
            result["message"], older_lineage_clause(11, 11, 11)
        )
        assert REPROCESS_CALL not in rest
        # The placeholder digest never matches the current context: every
        # evaluated slot counts as stale.
        placeholder = assess(
            view_of(series_events(STABLE + [1.0], placeholder_digests=True))
        )
        assert (
            placeholder["lineage"]["stale_context"] == placeholder["lineage"]["covered"]
        )

    def test_window_shrinks_the_evaluated_set_for_the_lineage(self):
        events = self.split(
            lambda i: [LINEAGE_A] if i <= 20 else [LINEAGE_A, LINEAGE_B]
        )
        params = AssessmentParams(acquired_since=acquired(21))
        result = assess(view_of(events), params=params)
        assert result["status"] == "assessed"
        assert result["lineage"]["processing_id"] == LINEAGE_A
        assert result["lineage"]["candidates"] == {LINEAGE_A: 20, LINEAGE_B: 10}


# ---------------------------------------------------------------------------
# Restored interpretation: a declaration changed and changed back
# ---------------------------------------------------------------------------

#: Recording instants of the later point declarations, after every
#: acquisition of the fixtures, in declaration order.
REDECLARED_AT = datetime(2026, 9, 1, tzinfo=timezone.utc)
RESTORED_AT = datetime(2026, 9, 8, tzinfo=timezone.utc)


def of_type(events: Sequence[dict[str, Any]], event_type: str) -> list[dict[str, Any]]:
    return [event for event in events if event["event_type"] == event_type]


def without(
    events: Sequence[dict[str, Any]], removed: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The event list with *removed* taken out (same order otherwise)."""
    gone = {event["event_id"] for event in removed}
    return [event for event in events if event["event_id"] not in gone]


def b_snapshot(
    measurement: dict[str, Any], point: dict[str, Any], rms: float, **overrides: Any
) -> dict[str, Any]:
    """The snapshot a measurement gets under point declaration *point*: the
    series' proportional indicators, the digest of that context and the
    point's machine group in the ISO block."""
    index = int(measurement["payload"]["measurement_id"], 16)
    fields: dict[str, Any] = {
        "rms": rms,
        "measurement_id": measurement["payload"]["measurement_id"],
        "one_x": 0.1 * rms,
        "iso_velocity": 0.3 * rms,
        "bearing": bearing_block(),
        "context_digest": digest_of(measurement, point),
        "point_version": point["payload"]["declaration_version"],
        "machine_group": point["payload"]["machine_group"],
    }
    fields.update(overrides)
    return snapshot_event(index, **fields)


def revert_events(
    values: Sequence[float],
    b_values: Sequence[float],
    *,
    restore: bool = True,
    processing: str = LINEAGE_A,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Point A and one snapshot per value; point B (machine group 1) with
    every measurement re-processed under it; then point A again (version 3,
    the content of version 1). Returns the events and the snapshot events
    computed under B."""
    events = series_events(values, processing=processing)
    point_b = point_event(2, machine_group=1, recorded_at=REDECLARED_AT)
    events.append(point_b)
    measurements = of_type(events, EVENT_MEASUREMENT_RECORDED)
    b_snapshots = [
        b_snapshot(measurement, point_b, value, processing=processing)
        for measurement, value in zip(measurements, b_values)
    ]
    events.extend(b_snapshots)
    if restore:
        events.append(point_event(3, recorded_at=RESTORED_AT))
    return events, b_snapshots


def recomputed(
    events: Sequence[dict[str, Any]],
    point: dict[str, Any],
    *,
    processing: str = LINEAGE_A,
) -> list[dict[str, Any]]:
    """The snapshots every measurement of *events* gets under *point*, each
    with the rms of its latest snapshot: appended, they bring every slot to
    the current interpretation without changing a value."""
    rms = {
        event["payload"]["measurement_id"]: event["payload"]["indicators"]["rms"]
        for event in of_type(events, EVENT_HEALTH_SNAPSHOT_COMPUTED)
    }
    return [
        b_snapshot(
            measurement,
            point,
            rms[measurement["payload"]["measurement_id"]],
            processing=processing,
        )
        for measurement in of_type(events, EVENT_MEASUREMENT_RECORDED)
    ]


class TestRestoredInterpretation:
    """A declaration changed from A to B and back to A: the snapshot A
    produced is already recorded, so nothing new is appended, and the
    assessment must score it although the lineage's latest snapshot is B's.
    The latest snapshot is used only when no snapshot of the current
    interpretation exists."""

    revert = staticmethod(revert_events)

    def test_point_revert_scores_the_restored_snapshots(self):
        """The result equals the one the same ledger gives
        without the snapshots computed under B."""
        events, b_snapshots = self.revert(STABLE + [1.0], [2.0] * 11)
        view = view_of(events)
        # The scenario is the real one: A's snapshot was recorded first and
        # the view still reports B's as the lineage's latest.
        slot = view["measurements"][mid(11)]
        assert len(slot["snapshots"]) == 2
        assert slot["snapshots_by_lineage"][LINEAGE_A]["snapshot_id"] == (
            b_snapshots[-1]["payload"]["snapshot_id"]
        )
        result = assess(view)
        assert result["status"] == "assessed"
        assert result["lineage"]["stale_context"] == 0
        assert result["observed"]["latest"]["rms"] == pytest.approx(1.0)
        assert result["observed"]["reference_statistics"]["rms"]["mean"] == (
            pytest.approx(sum(STABLE) / len(STABLE))
        )
        assert canonical_json(result) == canonical_json(
            assess(view_of(without(events, b_snapshots)))
        )

    def test_machine_group_revert_restores_the_iso_boundary(self):
        """Only the machine group changes, so every indicator but the ISO
        context is equal: the B/C boundary is group 2's again."""
        events, _ = self.revert(STABLE + [1.0], STABLE + [1.0])
        iso_change = assess(view_of(events))["derived"]["iso_change"]
        assert iso_change["machine_group"] == 2
        assert iso_change["boundary_bc_mm_s"] == pytest.approx(2.8)

    def test_measurement_revert_scores_the_restored_snapshot(self):
        """The latest slot declared with rpm 1800, then 1500, then 1800."""
        events = series_events(STABLE + [1.0])
        point = events[0]
        changed = measurement_event(11, rpm=1500.0, version=2)
        events.append(changed)
        events.append(
            b_snapshot(
                changed,
                point,
                3.0,
                one_x=0.9,
                iso_velocity=0.9,
                bearing=bearing_block(envelope=2.0),
            )
        )
        events.append(measurement_event(11, rpm=1800.0, version=3))
        result = assess(view_of(events))
        latest = result["observed"]["latest"]
        assert result["lineage"]["stale_context"] == 0
        assert latest["rms"] == pytest.approx(1.0)
        assert latest["one_x"] == pytest.approx(0.1)
        assert latest["envelope_BPFO"] == pytest.approx(0.5)
        assert result["assessed"]["classification"] == "no_change"

    def test_interpretation_never_computed_falls_back_to_the_latest(self):
        """A, B, C with no snapshot under C: every slot keeps the lineage's
        latest snapshot (B's) and counts as stale."""
        events, _ = self.revert(STABLE + [1.0], [2.0] * 11, restore=False)
        events.append(point_event(3, machine_group=3, recorded_at=RESTORED_AT))
        result = assess(view_of(events))
        assert result["lineage"]["stale_context"] == 11
        assert result["observed"]["latest"]["rms"] == pytest.approx(2.0)

    def test_changing_back_to_b_matches_the_b_snapshots(self):
        events, _ = self.revert(STABLE + [1.0], [2.0] * 11)
        events.append(point_event(4, machine_group=1, recorded_at=RESTORED_AT + WEEK))
        result = assess(view_of(events))
        assert result["lineage"]["stale_context"] == 0
        assert result["observed"]["latest"]["rms"] == pytest.approx(2.0)

    @pytest.mark.parametrize(
        "order, expected",
        [
            (("match", "match_again", "other"), 1.1),
            (("match_again", "match", "other"), 1.0),
            (("match", "other", "other_again"), 1.0),
            (("other", "match", "other_again"), 1.0),
        ],
    )
    def test_matching_snapshot_is_found_wherever_it_was_recorded(self, order, expected):
        """Two payloads can share a snapshot id (another server version
        recorded it): the later one is used. Snapshots of other contexts
        recorded before or after never displace the match."""
        events = series_events(STABLE)
        point = events[0]
        measurement = measurement_event(11)
        events.append(measurement)
        candidates = {
            "match": b_snapshot(measurement, point, 1.0),
            "match_again": b_snapshot(measurement, point, 1.1, point_version=3),
            "other": b_snapshot(measurement, point, 2.0, context_digest="ctx"),
            "other_again": b_snapshot(
                measurement, point, 2.5, context_digest="ctx-other"
            ),
        }
        events.extend(candidates[name] for name in order)
        result = assess(view_of(events))
        assert result["lineage"]["stale_context"] == 0
        assert result["observed"]["latest"]["rms"] == pytest.approx(expected)

    def test_older_complete_lineage_is_matched_while_the_current_has_holes(self):
        """The current lineage covers four slots only, so the complete
        lineage is chosen as today; inside it the restored interpretation
        is matched."""
        events, _ = self.revert(STABLE + [1.0], [2.0] * 11, restore=False)
        point_b = of_type(events, EVENT_MEASUREMENT_POINT_DECLARED)[-1]
        measurements = of_type(events, EVENT_MEASUREMENT_RECORDED)
        events.extend(
            b_snapshot(measurement, point_b, 2.0, processing=processing_id())
            for measurement in measurements[:4]
        )
        events.append(point_event(3, recorded_at=RESTORED_AT))
        lineage = assess(view_of(events))["lineage"]
        assert lineage["processing_id"] == LINEAGE_A
        assert lineage["is_current"] is False
        assert lineage["missing_for_current"] == 7
        assert lineage["stale_context"] == 0

    def test_slots_first_loaded_under_b_are_the_only_stale_ones(self):
        """Nine slots reverted, two loaded only while B was declared: the
        reference mixes nine A snapshots and one B snapshot."""
        events, _ = self.revert([1.0] * 9, [2.0] * 9, restore=False)
        point_b = of_type(events, EVENT_MEASUREMENT_POINT_DECLARED)[-1]
        for index in (10, 11):
            measurement = measurement_event(index)
            events.append(measurement)
            events.append(b_snapshot(measurement, point_b, 2.0))
        events.append(point_event(3, recorded_at=RESTORED_AT))
        result = assess(view_of(events))
        assert result["lineage"]["stale_context"] == 2
        assert result["observed"]["reference_statistics"]["rms"]["mean"] == (
            pytest.approx(1.1)
        )
        assert result["observed"]["latest"]["rms"] == pytest.approx(2.0)

    def test_collapsed_duplicate_export_keeps_its_matched_representative(self):
        events = series_events(STABLE + [1.0])
        point_a = events[0]
        export = measurement_event(11, measurement_id=mid(111))
        events.append(export)
        events.append(b_snapshot(export, point_a, 1.0))
        point_b = point_event(2, machine_group=1, recorded_at=REDECLARED_AT)
        events.append(point_b)
        events.extend(
            b_snapshot(measurement, point_b, 2.0)
            for measurement in of_type(events, EVENT_MEASUREMENT_RECORDED)
        )
        events.append(point_event(3, recorded_at=RESTORED_AT))
        result = assess(view_of(events))
        collapsed = result["comparability"]["collapsed_duplicates"]
        assert [c["measurement_id"] for c in collapsed] == [mid(11)]
        assert collapsed[0]["kept_measurement_id"] == mid(111)
        assert result["lineage"]["stale_context"] == 0
        assert result["observed"]["latest"]["rms"] == pytest.approx(1.0)

    def test_point_revert_keeps_every_baseline_member(self):
        events, _ = self.revert(STABLE * 3, [2.0] * 30)
        events.append(baseline_event([1, 2, 3, 4, 5]))
        result = assess(view_of(events))
        reference = result["reference"]
        assert reference["kind"] == "declared_baseline"
        assert reference["measurement_ids"] == [mid(i) for i in range(1, 6)]
        assert result["lineage"]["stale_context"] == 0
        assert reference_rms_mean(result) == pytest.approx(sum(STABLE[:5]) / 5)

    def test_measurement_revert_of_a_member_still_supersedes_it(self):
        """Unchanged behavior: baseline membership compares declaration
        versions, so a member re-loaded with B and then with A again is
        superseded although its interpretation is the validated one."""
        events = series_events(STABLE * 2) + [baseline_event([1, 2, 3])]
        point = events[0]
        changed = measurement_event(2, rpm=1500.0, version=2)
        events.append(changed)
        events.append(b_snapshot(changed, point, 3.0))
        events.append(measurement_event(2, rpm=1800.0, version=3))
        result = assess(view_of(events))
        assert result["status"] == "insufficient_history"
        assert "baseline_member_superseded" in result["message"]

    def test_unresolvable_declaration_keeps_todays_handling(self):
        """A declaration the snapshot code cannot resolve (an rpm recorded as
        text) leaves nothing to match: the slot is scored from its latest
        snapshot and is not counted as stale."""
        events = series_events(STABLE)
        events.append(measurement_event(11, rpm="1800"))
        events.append(snapshot_event(11, rms=1.0))
        result = assess(view_of(events))
        assessed_ids = [
            ref["measurement_id"]
            for ref in result["observed"]["measurement_ids_assessed"]
        ]
        assert mid(11) in assessed_ids
        assert result["lineage"]["stale_context"] == 0
        assert result["observed"]["latest"]["rms"] == pytest.approx(1.0)

    def test_revert_assessment_is_deterministic_and_replayable(self):
        events, _ = self.revert(STABLE + [1.0], [2.0] * 11)
        view = view_of(events)
        first = canonical_json(assess(view))
        assert canonical_json(assess(view)) == first
        assert canonical_json(assess(view_of(list(events)))) == first


def reference_rms_mean(result: dict[str, Any]) -> float:
    return float(result["observed"]["reference_statistics"]["rms"]["mean"])


# ---------------------------------------------------------------------------
# Stale evidence: the opening sentence and the remedies that can act
# ---------------------------------------------------------------------------

CURRENT_LINEAGE = processing_id()
REPROCESS_CAVEAT = (
    "in bounded batches across the point's stale measurements, and a "
    "measurement it cannot re-process keeps its previous snapshot (the "
    "reprocess block gives the reason)"
)
STALE_VERIFICATION = (
    "Treat this classification as provisional: before relying on it, check "
    "the lineage assessed and whether the snapshots of the evaluated "
    "acquisitions were computed under their current declarations."
)


def stale_opening(stale: int, covered: int) -> str:
    verb = "was" if stale == 1 else "were"
    return (
        f"{stale} of the {covered} evaluated acquisition slots {verb} scored "
        "from snapshots computed under a previous declaration of the point or "
        "the measurement, so this verdict does not reflect the current "
        "declaration yet"
    )


def older_lineage_clause(missing: int, covered: int, actionable: int) -> str:
    return (
        f"; this assessment uses lineage {LINEAGE_A} because {missing} of the "
        f"{covered} evaluated slots still lack a snapshot of the current "
        f"lineage {CURRENT_LINEAGE}, re-processing writes lineage "
        f"{CURRENT_LINEAGE} only and leaves the {LINEAGE_A} snapshots unchanged, "
        f"and the assessment moves to {CURRENT_LINEAGE} once every evaluated "
        f"slot has one; {REPROCESS_CALL} attempts to compute the {actionable} "
        f"missing or outdated {CURRENT_LINEAGE} snapshot(s) of the evaluated "
        f"slots {REPROCESS_CAVEAT}"
    )


def recorded_later_clause() -> str:
    return (
        f"; every evaluated slot already has a snapshot of the current lineage "
        f"{CURRENT_LINEAGE}, but lineage {LINEAGE_A} was recorded later and is "
        f"the one assessed"
    )


def as_sentence(clause: str) -> str:
    """A lineage clause of the stale sentence (``"; this assessment ..."``)
    as the sentence that opens a message with nothing stale."""
    text = clause.removeprefix("; ")
    return text[0].upper() + text[1:]


def split_lineage_sentence(message: str, clause: str) -> str:
    """The rest of *message* after its opening lineage sentence, which must
    be *clause* as a sentence."""
    sentence = as_sentence(clause) + ". "
    assert message.startswith(sentence), message
    return message[len(sentence) :]


#: The action a declaration that does not resolve needs.
CORRECTED_DECLARATION = (
    "ask the user to correct the measurement object of the companion and "
    "re-load the file with load_signal, or to re-declare the point with "
    "declare_measurement_point"
)


def blocked_clause(total: int, counts: str) -> str:
    """The clause counting the evaluated slots re-processing cannot act on."""
    return (
        f"; {total} evaluated slot(s) lacking the {CURRENT_LINEAGE} snapshot of "
        f"their current declarations stay stale until an action is taken: "
        f"{counts}"
    )


class TestLineageSentence:
    """With nothing stale, an assessment on a lineage other than the current
    one opens with the lineage clause as a sentence and names the
    re-processing call when re-processing can compute the current snapshots.
    The sentence discloses the lineage used: the amplitude indicators of that
    lineage are scored exactly as they would be on the current one, and its
    bearing evidence is reported as recorded, outside the classification
    (KTD21)."""

    def test_a_non_current_lineage_opens_with_the_sentence_and_the_call(self):
        result = assess(view_of(series_events(STABLE + [1.0])))
        assert (
            result["lineage"]["is_current"],
            result["lineage"]["stale_context"],
        ) == (
            False,
            0,
        )
        sentence = as_sentence(older_lineage_clause(11, 11, 11))
        assert result["message"].startswith(sentence + ". ")
        assert result["message"].count(REPROCESS_CALL) == 1
        assert REPROCESS_CALL == reprocess_call(ASSET, POINT)

    def test_the_current_lineage_carries_no_lineage_sentence(self):
        result = assess(
            view_of(series_events(STABLE + [1.0], processing=processing_id()))
        )
        assert result["lineage"]["is_current"] is True
        assert "This assessment uses lineage" not in result["message"]
        assert "was recorded later and is the one assessed" not in result["message"]
        assert REPROCESS_CALL not in result["message"]

    def test_the_sentence_changes_no_amplitude_classification(self):
        """The same view on a non-current and on the current lineage: every
        block but the lineage and the bearing evidence is equal; the evidence
        is legacy on the earlier lineage and reference-relative on the
        current one, and the messages differ by the opening sentence and the
        criterion's evidence clause only."""
        earlier = assess(view_of(series_events(STABLE + [1.0])))
        current = assess(view_of(current_events(STABLE + [1.0])))
        for key in set(earlier) - {"lineage", "message", "observed", "assessed"}:
            assert earlier[key] == current[key], key
        for block, evidence_keys in (
            ("observed", {"evidence_presence"}),
            ("assessed", {"evidence", "criterion"}),
        ):
            for key in set(earlier[block]) - evidence_keys:
                assert earlier[block][key] == current[block][key], (block, key)
        assert {e["basis"] for e in earlier["assessed"]["evidence"].values()} == {
            "legacy"
        }
        assert {e["basis"] for e in current["assessed"]["evidence"].values()} == {
            "reference_relative"
        }
        legacy = (
            "; bearing evidence of BPFO, BPFI, BSF, FTF not classified (legacy, "
            "algorithm version 1); current-algorithm bearing evidence "
            "unavailable until re-processing"
        )
        relative = " and no supported bearing evidence above the reference band"
        assert split_lineage_sentence(
            earlier["message"], older_lineage_clause(11, 11, 11)
        ) == current["message"].replace(CURRENT_LINEAGE, LINEAGE_A).replace(
            relative, legacy
        )


class TestStaleEvidence:
    """When stale_context is above 0 the message opens with how many slots
    were scored under a previous declaration, then the message the same view
    would carry with nothing stale; the re-processing call is named only
    when re-processing writes something for the evaluated slots. With
    nothing stale, a lineage that is not the current one opens the message
    with the same lineage clause as a sentence; with stale slots the stale
    sentence carries that clause instead."""

    def test_redeclared_point_counts_every_evaluated_slot_as_stale(self):
        """A re-declaration changing the resolved context (machine group)
        with no snapshot added since. The fixture's lineage is not the
        current one, so the remedy says re-processing writes the current
        lineage and leaves the assessed one unchanged."""
        events = series_events(STABLE + [1.0])
        point_v2 = point_event(2, machine_group=1, recorded_at=REDECLARED_AT)
        events.append(point_v2)
        result = assess(view_of(events))
        assert result["status"] == "assessed"
        assert result["lineage"]["covered"] == 11
        assert result["lineage"]["stale_context"] == 11
        current = assess(view_of(events + recomputed(events, point_v2)))
        assert current["lineage"]["stale_context"] == 0
        clause = older_lineage_clause(11, 11, 11)
        assert result["message"] == (
            stale_opening(11, 11)
            + clause
            + ". "
            + split_lineage_sentence(current["message"], clause)
        )
        assert result["suggested_verification"] == STALE_VERIFICATION

    def test_unresolvable_declaration_needs_a_corrected_declaration(self):
        """A declaration that cannot be resolved stays out of the stale count,
        which cannot judge it, and it lacks its current snapshot. The view
        checks re-processing applies find it without reading the file, so it
        counts as needing a corrected declaration and no call is named for it:
        a call could not act on it."""
        events = unresolvable_declaration_events()
        point = events[0]
        older = [
            b_snapshot(measurement, point, value, context_digest="ctx")
            for measurement, value in zip(
                of_type(events, EVENT_MEASUREMENT_RECORDED), STABLE
            )
        ]
        older.append(snapshot_event(11, rms=1.0))
        result = assess(view_of(events + older))
        lineage = result["lineage"]
        assert (
            lineage["processing_id"],
            lineage["stale_context"],
            lineage["missing_for_current"],
        ) == (LINEAGE_A, 10, 0)
        assert result["message"].startswith(
            stale_opening(10, 11)
            + recorded_later_clause()
            + blocked_clause(1, "1 needs a corrected declaration")
            + f" (for a corrected declaration, {CORRECTED_DECLARATION}). "
        )
        assert REPROCESS_CALL not in result["message"]

    def test_current_lineage_names_the_call_with_its_caveat(self):
        """A slot first loaded while B was declared is the only
        stale one; its classification is no_change, which alone would call
        for no verification."""
        events, _ = revert_events(
            STABLE, STABLE, restore=False, processing=CURRENT_LINEAGE
        )
        point_b = of_type(events, EVENT_MEASUREMENT_POINT_DECLARED)[-1]
        late = measurement_event(11)
        events += [late, b_snapshot(late, point_b, 1.0, processing=CURRENT_LINEAGE)]
        point_a = point_event(3, recorded_at=RESTORED_AT)
        events.append(point_a)
        result = assess(view_of(events))
        assert result["lineage"]["is_current"] is True
        assert result["lineage"]["stale_context"] == 1
        current = assess(
            view_of(
                events + [b_snapshot(late, point_a, 1.0, processing=CURRENT_LINEAGE)]
            )
        )
        assert current["lineage"]["stale_context"] == 0
        assert result["message"] == (
            stale_opening(1, 11)
            + f"; {REPROCESS_CALL} attempts to recompute them {REPROCESS_CAVEAT}. "
            + current["message"]
        )
        assert result["assessed"]["classification"] == "no_change"
        assert result["suggested_verification"] == STALE_VERIFICATION
        assert current["suggested_verification"] is None

    def test_older_lineage_clause_counts_the_slots_still_missing(self):
        """While re-processing fills the current lineage, the
        stale count on the assessed lineage stays 25 and the clause shows the
        count of slots still missing fall; once the current lineage covers
        every slot the assessment moves to it."""
        values = STABLE * 2 + STABLE[:5]
        events = series_events(values)
        point_b = point_event(2, machine_group=1, recorded_at=REDECLARED_AT)
        events.append(point_b)
        filled = recomputed(events, point_b, processing=CURRENT_LINEAGE)
        for done in (0, 10, 20):
            result = assess(view_of(events + filled[:done]))
            lineage = result["lineage"]
            assert lineage["processing_id"] == LINEAGE_A
            assert lineage["stale_context"] == 25
            assert lineage["missing_for_current"] == 25 - done
            assert result["message"].startswith(
                stale_opening(25, 25)
                + older_lineage_clause(25 - done, 25, 25 - done)
                + ". "
            )
        final = assess(view_of(events + filled))["lineage"]
        assert final["processing_id"] == CURRENT_LINEAGE
        assert final["stale_context"] == 0

    def test_older_lineage_recorded_later_has_nothing_to_write(self):
        """The current lineage holds every current snapshot and
        an older lineage, recorded later, holds snapshots of another
        context. No call is named."""
        values = STABLE + [1.0]
        events = series_events(values, processing=CURRENT_LINEAGE)
        point = events[0]
        older = [
            b_snapshot(measurement, point, value, context_digest="ctx")
            for measurement, value in zip(
                of_type(events, EVENT_MEASUREMENT_RECORDED), values
            )
        ]
        result = assess(view_of(events + older))
        lineage = result["lineage"]
        assert lineage["processing_id"] == LINEAGE_A
        assert lineage["missing_for_current"] == 0
        assert lineage["stale_context"] == 11
        current = assess(view_of(events + older + recomputed(events, point)))
        assert current["lineage"]["processing_id"] == LINEAGE_A
        assert current["lineage"]["stale_context"] == 0
        clause = (
            recorded_later_clause()
            + ", so re-processing has nothing to write on lineage "
            + f"{CURRENT_LINEAGE} for the evaluated slots"
        )
        assert result["message"] == (
            stale_opening(11, 11)
            + clause
            + ". "
            + split_lineage_sentence(current["message"], clause)
        )
        assert REPROCESS_CALL not in result["message"]
        assert REPROCESS_CALL not in current["message"]

    def test_nothing_to_write_ignores_measurements_outside_the_evaluated_set(self):
        """A non-comparable measurement without a current-lineage snapshot is
        something re-processing may still reach; the sentence only speaks of
        the evaluated slots, so it stays as it is."""
        values = STABLE + [1.0]
        events = series_events(values, processing=CURRENT_LINEAGE)
        point = events[0]
        measurements = of_type(events, EVENT_MEASUREMENT_RECORDED)
        older = [
            b_snapshot(measurement, point, value, context_digest="ctx")
            for measurement, value in zip(measurements, values)
        ]
        other_axis = measurement_event(12, direction="vertical")
        events += older + [
            other_axis,
            b_snapshot(other_axis, point, 1.0, context_digest="ctx"),
        ]
        result = assess(view_of(events))
        excluded = [e["measurement_id"] for e in result["comparability"]["excluded"]]
        assert mid(12) in excluded
        assert result["lineage"]["stale_context"] == 11
        assert (
            stale_opening(11, 11)
            + recorded_later_clause()
            + ", so re-processing has nothing to write on lineage "
            + f"{CURRENT_LINEAGE} for the evaluated slots. "
        ) in result["message"]

    def test_older_lineage_recorded_later_names_the_call_for_outdated_ones(self):
        """The current lineage covers every slot, but its snapshot of the
        latest slot was computed under another context: re-processing has
        that one to rewrite, and the assessment moves as soon as it does."""
        events = series_events(STABLE, processing=CURRENT_LINEAGE)
        point = events[0]
        late = measurement_event(11)
        events += [
            late,
            b_snapshot(
                late, point, 1.0, processing=CURRENT_LINEAGE, context_digest="ctx"
            ),
        ]
        older = [
            b_snapshot(measurement, point, value, context_digest="ctx")
            for measurement, value in zip(
                of_type(events, EVENT_MEASUREMENT_RECORDED), STABLE + [1.0]
            )
        ]
        result = assess(view_of(events + older))
        lineage = result["lineage"]
        assert (lineage["processing_id"], lineage["missing_for_current"]) == (
            LINEAGE_A,
            0,
        )
        assert result["message"].startswith(
            stale_opening(11, 11)
            + recorded_later_clause()
            + f"; {REPROCESS_CALL} attempts to recompute the 1 {CURRENT_LINEAGE} "
            f"snapshot(s) computed under a previous declaration {REPROCESS_CAVEAT}, "
            f"and the assessment moves to {CURRENT_LINEAGE} as soon as "
            f"re-processing appends a {CURRENT_LINEAGE} snapshot to one of the "
            "evaluated slots. "
        )


def partly_recomputed_events() -> list[dict[str, Any]]:
    """Every slot on the older lineage, the first five also on the current
    one."""
    events = series_events(STABLE)
    point = events[0]
    measurements = of_type(events, EVENT_MEASUREMENT_RECORDED)
    return events + [
        b_snapshot(measurement, point, value, processing=CURRENT_LINEAGE)
        for measurement, value in zip(measurements[:5], STABLE)
    ]


def partly_reprocessed_under_b_events() -> list[dict[str, Any]]:
    """Point B still declared, re-processing stopped after six of the ten
    measurements."""
    events, under_b = revert_events(
        STABLE, [2.0] * 10, restore=False, processing=CURRENT_LINEAGE
    )
    return without(events, under_b[:4])


def unresolvable_declaration_events() -> list[dict[str, Any]]:
    """Ten current slots on the current lineage and one whose declaration
    cannot be resolved."""
    events = series_events(STABLE, processing=CURRENT_LINEAGE)
    events.append(measurement_event(11, rpm="1800"))
    events.append(snapshot_event(11, rms=1.0, processing=CURRENT_LINEAGE))
    return events


class TestStalenessAgreesWithReprocessing:
    """The re-processing call is named when the assessment finds a slot
    lacking its current snapshot on the current lineage; re-processing
    attempts the measurements its own staleness test selects. Both tests
    must agree, or the call is named with nothing to attempt, or withheld
    while re-processing has work."""

    @pytest.mark.parametrize(
        ("build", "lacking"),
        [
            (lambda: series_events(STABLE), 10),
            (partly_recomputed_events, 5),
            (
                lambda: revert_events(STABLE, [2.0] * 10, processing=CURRENT_LINEAGE)[
                    0
                ],
                0,
            ),
            (partly_reprocessed_under_b_events, 4),
            (unresolvable_declaration_events, 1),
        ],
        ids=[
            "older_lineage_only",
            "partly_on_the_current_lineage",
            "restored_declaration",
            "partly_reprocessed_redeclaration",
            "unresolvable_declaration",
        ],
    )
    def test_each_slot_gets_the_same_answer(self, build, lacking):
        view = view_of(build())
        staged = collect_point_slots(view, POINT)
        point = staged["point"]
        answers = {
            slot["measurement_id"]: (
                assessment._lacks_current_snapshot(slot, point, CURRENT_LINEAGE),
                service._snapshot_is_current(
                    view,
                    slot["measurement_id"],
                    slot["declaration"],
                    point,
                    CURRENT_LINEAGE,
                ),
            )
            for slot in staged["slots"]
        }
        assert all(lacks is not current for lacks, current in answers.values())
        assert sum(lacks for lacks, _ in answers.values()) == lacking


def s12_events() -> list[dict[str, Any]]:
    """S12: a stale evaluated slot whose declaration does not resolve (11)
    and a stale evaluated slot re-processing can act on (12)."""
    events = unresolvable_declaration_events()
    events += [
        measurement_event(12),
        snapshot_event(12, rms=1.0, processing=CURRENT_LINEAGE),
    ]
    return events


def one_stale_slot_events() -> list[dict[str, Any]]:
    """Ten current slots and an eleventh scored from a snapshot of another
    context, all on the current lineage."""
    events = series_events(STABLE, processing=CURRENT_LINEAGE)
    events += [
        measurement_event(11),
        snapshot_event(11, rms=1.0, processing=CURRENT_LINEAGE),
    ]
    return events


def split_lineage_events(
    *, rate_missing: bool = False, baseline: Sequence[int] = ()
) -> list[dict[str, Any]]:
    """Slots 1..10 only on an older lineage, 11..30 only on the current one:
    no lineage covers the evaluated slots."""
    events = [point_event()]
    for index, value in enumerate(STABLE * 3, start=1):
        events.append(
            measurement_event(
                index,
                sampling_rate=None if rate_missing and index <= 10 else 10000.0,
            )
        )
        lineage = LINEAGE_A if index <= 10 else CURRENT_LINEAGE
        events.append(snapshot_event(index, rms=value, processing=lineage))
    if baseline:
        events.append(baseline_event(baseline))
    return events


#: The action a missing file of a measurement outside the baseline needs.
RESTORE_ACTION = (
    "restore the file at one of its recorded locations, or load it with "
    "load_signal from where the user says it is now, with its companion beside "
    "it; the load succeeds when it reports the same measurement_id"
)

#: The escape the processing_not_homogeneous remedy names as the user's.
BASELINE_ESCAPE = (
    "; or, as a decision for the user, declare a baseline with "
    "declare_healthy_baseline over measurements that carry the current lineage "
    f"{CURRENT_LINEAGE}, which also excludes the usable non-members inside the "
    "baseline's time span"
)

#: A next_call carrying a continuation token, as a reprocess block gives it.
TOKEN_CALL = REPROCESS_CALL[:-1] + ", reprocess_cursor='r1.token')"


def ids_text(indices: Sequence[int]) -> str:
    shown = ", ".join(mid(i) for i in indices[:5])
    return shown + (f" and {len(indices) - 5} more" if len(indices) > 5 else "")


class TestReprocessCoupling:
    """A call is named only for slots re-processing can act on: the view
    checks apply on every assessment, and what a re-processing run in the
    same call found applies with it, whose next_call is the one named."""

    def test_ae16_s12_names_the_call_for_the_attemptable_slot_only(self):
        result = assess(view_of(s12_events()))
        assert result["lineage"]["processing_id"] == CURRENT_LINEAGE
        assert result["lineage"]["stale_context"] == 1  # PR #87's meaning
        assert result["message"].startswith(
            stale_opening(1, 12)
            + f"; {REPROCESS_CALL} attempts to recompute them {REPROCESS_CAVEAT}"
            + blocked_clause(1, "1 needs a corrected declaration")
            + f" (for a corrected declaration, {CORRECTED_DECLARATION}). "
        )

    def test_a_slot_the_block_found_is_counted_and_no_call_named(self):
        """AE7 on the pure function: the run in the same call found the only
        stale slot not reprocessable and gives no next_call."""
        view = view_of(one_stale_slot_events())
        found = ReprocessCoupling(blocked={mid(11): "file_missing"}, next_call=None)
        result = assess(view, reprocess=found)
        assert result["message"].startswith(
            stale_opening(1, 11)
            + blocked_clause(1, "1 needs the file restored or located")
            + " (the reprocess block reports them). "
        )
        assert "reprocess=True" not in result["message"]
        assert result["suggested_verification"] == STALE_VERIFICATION

        earlier = ReprocessCoupling(blocked={mid(11): None}, next_call=None)
        assert (
            blocked_clause(
                1, "1 was found not reprocessable by an earlier call of this sequence"
            )
            in assess(view, reprocess=earlier)["message"]
        )

    def test_the_block_call_is_the_one_named(self):
        view = view_of(one_stale_slot_events())
        coupling = ReprocessCoupling(blocked={}, next_call=TOKEN_CALL)
        message = assess(view, reprocess=coupling)["message"]
        assert message.startswith(
            stale_opening(1, 11)
            + f"; {TOKEN_CALL} attempts to recompute them {REPROCESS_CAVEAT}. "
        )

    def test_ae4_processing_not_homogeneous_names_the_actions(self):
        """S4: the reference slots lack the current lineage and their files
        are gone; the remedy names the action with counts and ids, and the
        baseline as the user's decision, never a repetition."""
        found = ReprocessCoupling(
            blocked={mid(i): "file_missing" for i in range(1, 11)}, next_call=None
        )
        result = assess(view_of(split_lineage_events()), reprocess=found)
        assert result["status"] == "processing_not_homogeneous"
        assert result["missing_for_current"] == 10
        assert result["remedy"] == (
            f"re-processing cannot compute the 10 missing {CURRENT_LINEAGE} "
            "snapshot(s) of the evaluated slots until an action is taken: 10 need "
            f"the file restored or located ({ids_text(range(1, 11))}): "
            f"{RESTORE_ACTION}{BASELINE_ESCAPE}"
        )
        assert "repeat until" not in result["remedy"]
        assert "reprocess=True" not in result["remedy"]

    def test_ae11_the_remedy_restores_baseline_members_first(self):
        found = ReprocessCoupling(
            blocked={mid(i): "file_missing" for i in range(1, 11)}, next_call=None
        )
        events = split_lineage_events(baseline=(1, 2, 3))
        result = assess(view_of(events), reprocess=found)
        assert result["status"] == "processing_not_homogeneous"
        assert (
            "restore the file at one of its recorded locations, the only action "
            "that keeps it in the declared baseline; loading it from anywhere else "
            "records a new declaration version and removes it from the baseline "
            "until the baseline is declared again"
        ) in result["remedy"]

    def test_the_remedy_names_the_block_call_while_some_slots_can_progress(self):
        found = ReprocessCoupling(
            blocked={mid(i): "file_missing" for i in range(1, 6)},
            next_call=TOKEN_CALL,
        )
        result = assess(view_of(split_lineage_events()), reprocess=found)
        assert result["remedy"] == (
            f"call {TOKEN_CALL} to attempt the missing {CURRENT_LINEAGE} "
            "snapshots of the evaluated slots (idempotent, bounded per call); "
            "while its reprocess block gives a next_call, make exactly that call; "
            "5 of the 10 slots missing one stay without it until an action is "
            "taken: 5 need the file restored or located "
            f"({ids_text(range(1, 6))}): {RESTORE_ACTION}"
        )

    def test_the_remedy_counts_earlier_failures_it_does_not_detail(self):
        found = ReprocessCoupling(
            blocked={mid(i): None for i in range(1, 11)}, next_call=None
        )
        result = assess(view_of(split_lineage_events()), reprocess=found)
        assert result["remedy"] == (
            f"re-processing cannot compute the 10 missing {CURRENT_LINEAGE} "
            "snapshot(s) of the evaluated slots until an action is taken: 10 found "
            "not reprocessable by an earlier call of this sequence "
            f"({ids_text(range(1, 11))}): the responses of the calls that found "
            "them give the reason and the action, or one new sequence lists them "
            f"again{BASELINE_ESCAPE}"
        )

    def test_a_plain_assessment_names_the_actions_the_view_checks_find(self):
        result = assess(view_of(split_lineage_events(rate_missing=True)))
        assert result["status"] == "processing_not_homogeneous"
        assert result["remedy"].startswith(
            f"re-processing cannot compute the 10 missing {CURRENT_LINEAGE} "
            "snapshot(s) of the evaluated slots until an action is taken: 10 need "
            f"a declared sampling rate ({ids_text(range(1, 11))}): ask the user "
            "for the sampling rate"
        )
        assert "reprocess=True" not in result["remedy"]

    def test_named_calls_repeat_the_non_default_parameters(self):
        params = AssessmentParams(
            last_k=7, reference_measurements=12, acquired_since=acquired(13)
        )
        call = reprocess_call(ASSET, POINT, params=params)
        assert call == (
            "assess_asset_change(asset_id='P-101', measurement_point_id='motor_de_h', "
            f"acquired_since={acquired(13)!r}, last_k=7, reference_measurements=12, "
            "reprocess=True)"
        )
        assert reprocess_call(ASSET, POINT, params=AssessmentParams()) == REPROCESS_CALL
        assert reprocess_call(ASSET, POINT, cursor="r1.token") == TOKEN_CALL
        result = assess(view_of(split_lineage_events()), params=params)
        assert result["remedy"].startswith(f"call {call} to attempt")
        assert service.reprocess_call is assessment.reprocess_call


def older_lineage_partly_current_events(
    rate_missing_from: int = 11,
) -> list[dict[str, Any]]:
    """Ten slots on an older lineage, every one stale there, the first five
    also current on the current lineage; the last five lack it. The slots
    from *rate_missing_from* on declare no sampling rate."""
    events = [point_event()]
    for index, value in enumerate(STABLE, start=1):
        measurement = measurement_event(
            index, sampling_rate=None if index >= rate_missing_from else 10000.0
        )
        events.append(measurement)
        events.append(snapshot_event(index, rms=value, processing=LINEAGE_A))
        if index <= 5:
            events.append(
                b_snapshot(measurement, events[0], value, processing=CURRENT_LINEAGE)
            )
    return events


def older_lineage_missing_clause() -> str:
    return (
        f"; this assessment uses lineage {LINEAGE_A} because 5 of the 10 evaluated "
        f"slots still lack a snapshot of the current lineage {CURRENT_LINEAGE}, "
        f"re-processing writes lineage {CURRENT_LINEAGE} only and leaves the "
        f"{LINEAGE_A} snapshots unchanged, and the assessment moves to "
        f"{CURRENT_LINEAGE} once every evaluated slot has one"
    )


class TestBlockedSlotsOnAnOlderLineage:
    """The clause counting slots re-processing cannot act on also follows the
    older-lineage sentence, and says the reprocess block reports them only
    when the block did."""

    def test_the_block_found_them(self):
        found = ReprocessCoupling(
            blocked={mid(i): "file_missing" for i in range(6, 11)}, next_call=None
        )
        result = assess(view_of(older_lineage_partly_current_events()), reprocess=found)
        assert result["lineage"]["processing_id"] == LINEAGE_A
        assert result["message"].startswith(
            stale_opening(10, 10)
            + older_lineage_missing_clause()
            + blocked_clause(5, "5 need the file restored or located")
            + " (the reprocess block reports them). "
        )

    def test_the_view_checks_found_them_and_the_block_did_not_reach_them(self):
        """With reprocess=True, a slot the view checks block but the call never
        reached is not in the block: the clause gives its action itself."""
        events = older_lineage_partly_current_events(rate_missing_from=6)
        for coupling in (None, ReprocessCoupling(blocked={}, next_call=None)):
            result = assess(view_of(events), reprocess=coupling)
            assert result["message"].startswith(
                stale_opening(10, 10)
                + older_lineage_missing_clause()
                + blocked_clause(5, "5 need a declared sampling rate")
                + " (for a declared sampling rate, ask the user for the sampling "
                "rate, then re-load the file with load_signal and a companion that "
                "declares it (the same bytes keep the same measurement_id)). "
            )

    def test_a_block_that_did_not_reach_every_slot_gives_every_action(self):
        """Slots the block found and slots the view checks block that the
        call never reached: the clause gives each action itself, the
        earlier failures it cannot detail included."""
        events = older_lineage_partly_current_events(rate_missing_from=9)
        found = ReprocessCoupling(
            blocked={mid(6): "file_missing", mid(7): None}, next_call=None
        )
        result = assess(view_of(events), reprocess=found)
        assert result["message"].startswith(
            stale_opening(10, 10)
            + older_lineage_missing_clause()
            + blocked_clause(
                4,
                "2 need a declared sampling rate, 1 needs the file restored or "
                "located, 1 was found not reprocessable by an earlier call of this "
                "sequence",
            )
            + " (for a declared sampling rate, ask the user for the sampling rate, "
            "then re-load the file with load_signal and a companion that declares "
            "it (the same bytes keep the same measurement_id); for the file "
            f"restored or located, {RESTORE_ACTION}; for those found by an earlier "
            "call, the responses of the calls that found them give the reason and "
            "the action, or one new sequence lists them again). "
        )

    def test_an_inline_action_of_a_baseline_member_keeps_it_in_the_baseline(self):
        """The member form of an action goes to the code whose slots include a
        member of the declared baseline, and only to it."""
        clause = assessment._blocked_clause(
            {"file_missing": [mid(1), mid(2)], "no_valid_sampling_rate": [mid(3)]},
            CURRENT_LINEAGE,
            listed=False,
            members=frozenset({mid(1)}),
        )
        assert clause == blocked_clause(
            3, "1 needs a declared sampling rate, 2 need the file restored or located"
        ) + (
            " (for a declared sampling rate, ask the user for the sampling rate, "
            "then re-load the file with load_signal and a companion that declares "
            "it (the same bytes keep the same measurement_id); for the file "
            "restored or located, restore the file at one of its recorded "
            "locations, the only action that keeps it in the declared baseline; "
            "loading it from anywhere else records a new declaration version and "
            "removes it from the baseline until the baseline is declared again)"
        )

    def test_the_named_call_repeats_acquired_until(self):
        params = AssessmentParams(
            acquired_since=acquired(3), acquired_until=acquired(9), last_k=4
        )
        assert reprocess_call(ASSET, POINT, params=params) == (
            "assess_asset_change(asset_id='P-101', measurement_point_id='motor_de_h', "
            f"acquired_since={acquired(3)!r}, acquired_until={acquired(9)!r}, "
            "last_k=4, reprocess=True)"
        )


class TestViewChecksAgree:
    """The assessment and re-processing apply one view-check function to the
    same recorded payload and point declaration."""

    def test_one_function(self):
        assert assessment.snapshot_blocker is service.snapshot_blocker

    def test_every_blocking_code_has_what_it_needs(self):
        """The assessment cannot import the service's vocabulary, so its
        table of needs follows it here."""
        assert list(assessment._BLOCKED_NEEDS) == list(
            service.REPROCESS_REASON_CODES[:-1]
        )
        assert service.REPROCESS_REASON_CODES[-1] == "superseded_in_slot"

    @pytest.mark.parametrize(
        "build",
        [
            lambda: series_events(STABLE),
            partly_recomputed_events,
            partly_reprocessed_under_b_events,
            unresolvable_declaration_events,
            s12_events,
            lambda: split_lineage_events(rate_missing=True),
        ],
        ids=[
            "older_lineage_only",
            "partly_on_the_current_lineage",
            "partly_reprocessed_redeclaration",
            "unresolvable_declaration",
            "s12",
            "no_sampling_rate",
        ],
    )
    def test_each_slot_gets_the_same_answer(self, build):
        view = view_of(build())
        staged = collect_point_slots(view, POINT)
        point = service._current_point(view, POINT)
        for slot in staged["slots"]:
            payload = view["measurements"][slot["measurement_id"]]["current"]
            found = service.snapshot_blocker(payload, point)
            assert assessment._reprocess_blocker(slot, staged["point"], None) == (
                found is not None,
                None if found is None else found[0],
            )


# ---------------------------------------------------------------------------
# Contract: determinism, serialization, purity
# ---------------------------------------------------------------------------

#: Payloads of views no revert touched, recorded before the snapshot
#: selection inside a lineage changed. Shape, strings, integers, bools and
#: Nones must match exactly; floats within a tolerance far below any
#: algorithmic drift and above the ulp differences numpy and scipy may show
#: across the CI matrix.
PAYLOAD_GOLDEN = Path(__file__).parent / "fixtures" / "assessment_payload_golden.json"
#: From the repo root, with the checkout's interpreter (``import conftest``
#: pins the import to THIS tree, also inside a git worktree).
PAYLOAD_RECIPE = (
    "python -c \"import sys; sys.path.insert(0, 'tests'); import conftest; "
    "from test_asset_ledger_assessment import write_payload_golden; "
    'write_payload_golden()"'
)


def golden_views() -> dict[str, list[dict[str, Any]]]:
    return {
        "stable": series_events(STABLE + [1.0]),
        "spike": series_events(STABLE + [SPIKE]),
        "ramp_with_rpm_gaps": series_events(
            STABLE + [SPIKE] + STABLE[:9] + RAMP, rpm_missing=(3, 6)
        ),
        "declared_baseline": series_events(STABLE * 3)
        + [baseline_event([1, 2, 3, 4, 5])],
    }


def write_payload_golden(path: Path = PAYLOAD_GOLDEN) -> None:
    """Regenerate the payload golden ON PURPOSE only (never to make a red
    test green), with ``PAYLOAD_RECIPE``."""
    payloads = {
        name: json.loads(canonical_json(assess(view_of(events))))
        for name, events in golden_views().items()
    }
    path.write_text(
        json.dumps(payloads, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def assert_matches_golden(new: Any, old: Any, path: str) -> None:
    """Recursive comparison of two decoded payloads, floats via
    ``pytest.approx`` and everything else exactly."""
    hint = f"(regenerate on purpose with {PAYLOAD_RECIPE} if the change is intended)"
    if isinstance(old, dict):
        assert isinstance(new, dict), f"{path}: expected an object {hint}"
        assert set(new) == set(old), (
            f"{path}: keys {sorted(set(new) ^ set(old))} differ from the golden "
            f"shape {hint}"
        )
        for key, old_value in old.items():
            assert_matches_golden(new[key], old_value, f"{path}.{key}")
    elif isinstance(old, list):
        assert isinstance(new, list), f"{path}: expected a list {hint}"
        assert len(new) == len(
            old
        ), f"{path}: length {len(new)} != golden {len(old)} {hint}"
        for index, (new_item, old_item) in enumerate(zip(new, old)):
            assert_matches_golden(new_item, old_item, f"{path}[{index}]")
    elif isinstance(old, float):
        assert isinstance(new, float) and new == pytest.approx(
            old, rel=1e-9, abs=1e-12
        ), f"{path}: {new!r} != golden {old!r} {hint}"
    else:
        assert (
            type(new) is type(old) and new == old
        ), f"{path}: {new!r} != golden {old!r} {hint}"


class TestContract:
    def test_views_without_a_revert_keep_their_payloads(self):
        golden = json.loads(PAYLOAD_GOLDEN.read_text(encoding="utf-8"))
        views = golden_views()
        assert set(golden) == set(views)
        for name, events in views.items():
            payload = json.loads(canonical_json(assess(view_of(events))))
            assert_matches_golden(payload, golden[name], name)

    def test_same_view_gives_the_same_canonical_payload(self):
        values = STABLE + [SPIKE] + STABLE[:9] + RAMP
        events = series_events(values, rpm_missing=(3, 6))
        view = view_of(events)
        first = canonical_json(assess(view))
        second = canonical_json(assess(view_of(events)))
        assert first == second
        assert canonical_json(assess(view)) == first

    @pytest.mark.parametrize(
        "values",
        [STABLE[:3], STABLE + [SPIKE], [1.0] * 10 + [0.7] * 5],
    )
    def test_payloads_are_json_serializable_without_an_error_key(self, values):
        result = assess(view_of(series_events(values)))
        json.dumps(result, allow_nan=False)
        assert "error" not in set(walk(result))
        assert result["status"] in ASSESSMENT_STATUSES

    def test_assessed_payload_top_level_keys(self):
        result = assess(view_of(series_events(STABLE + [1.0])))
        assert list(result) == [
            "status",
            "asset_id",
            "measurement_point_id",
            "reference",
            "lineage",
            "observed",
            "derived",
            "assessed",
            "comparability",
            "suggested_verification",
            "message",
        ]
        assert set(result["lineage"]) == {
            "processing_id",
            "algorithm_version",
            "covered",
            "candidates",
            "current_processing_id",
            "is_current",
            "missing_for_current",
            "stale_context",
        }
        assert set(result["observed"]) == {
            "reference_statistics",
            "latest",
            "latest_measurement_id",
            "latest_acquired_at",
            "evidence_presence",
            "capture_comparison",
            "envelope_quantity",
            "indicators_unavailable",
            "acquisitions_assessed",
            "slots_assessed",
            "measurement_ids_assessed",
        }
        assert set(result["derived"]) == {
            "deltas",
            "exceedance_runs",
            "drift",
            "iso_change",
            "per_indicator",
        }
        assert set(result["assessed"]) == {
            "classification",
            "direction",
            "sudden",
            "criterion",
            "indicators_driving",
            "onset_measurement_id",
            "onset_acquired_at",
            "onset_coincides_with",
            "evidence",
        }
        assert set(result["comparability"]) == {
            "comparable",
            "qualified",
            "non_comparable",
            "qualifications",
            "excluded",
            "excluded_truncated",
            "collapsed_duplicates",
            "collapsed_truncated",
        }


class TestModulePurity:
    def test_imports_only_the_declared_pure_dependencies(self):
        source = Path(assessment.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                modules.add(node.module or "")
            elif isinstance(node, ast.Import):
                modules.update(alias.name for alias in node.names)
        assert modules == {
            "logging",
            "math",
            "datetime",
            "typing",
            "numpy",
            "diagnostics.iso20816",
            "prognostics.trend_analyzer",
            "comparability",
            "snapshot",
        }
        # Never a file, a signal or the clock.
        for forbidden in (
            r"\bopen\(",
            r"\bPath\(",
            r"np\.fromfile",
            r"datetime\.now",
            r"\btime\.",
        ):
            assert re.search(forbidden, source) is None, forbidden

    def test_healthy_appears_only_in_the_declared_baseline_branch(self):
        source = Path(assessment.__file__).read_text(encoding="utf-8")
        code_lines = [
            line
            for line in source.splitlines()
            if "healthy" in line.lower() and not line.lstrip().startswith(("#", "*"))
        ]
        # The declared-baseline wording, the tool name in the remedies, and
        # the docstring sentences that state the rule.
        for line in code_lines:
            assert (
                "declared healthy baseline" in line
                or "declare_healthy_baseline" in line
                or "never called healthy" in line
                or "never" in line
            ), line

    def test_package_reexports(self):
        import predictive_maintenance_mcp.asset_ledger as pkg

        for name in (
            "AssessmentParams",
            "assess_change",
            "collect_point_slots",
            "current_snapshot_id_of",
            "validate_params",
            "ASSESSMENT_STATUSES",
            "CLASSIFICATIONS",
        ):
            assert getattr(pkg, name) is getattr(assessment, name), name
