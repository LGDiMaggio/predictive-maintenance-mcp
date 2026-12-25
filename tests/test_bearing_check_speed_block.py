"""The ``speed_check`` block of the bearing check.

The block is the result of ``diagnostics.speed_check.check_declared_speed`` on
the signal, sampling rate and declared speed of a bearing check. The two tools
that return a bearing summary, ``check_bearing_faults`` and
``diagnose_vibration``, attach it after the check has finished. The bearing
analyzers, the diagnosis pipeline and the snapshot of the asset history, which
call the same analyzers, neither compute nor carry it. These tests pin five
things:

- the block is there, with each status, through both tools, on records whose
  content is known by construction (the constructions of
  ``tests/test_speed_check.py``);
- only the tool routes compute it: the analyzers, the pipeline and the
  snapshot return what they returned before and never run the speed check;
- nothing else in a tool result depends on it: with the speed check replaced
  by a stub, every other field is identical, on seeded signals that cover
  every outcome of the bearing check, through every route of both tools;
- the declared source follows the rule: a measurement point's nominal speed
  is ``nominal``, a speed passed as an argument or declared in a companion
  file stays ``not_stated``, and an import that states a source for exactly
  the speed used is reported;
- the typed model carries the nine fields with the module's own descriptions,
  and the tool description gains one sentence.

What a test expects from a record follows from how the record was built,
never from what the check returns. Seeds 78_000 to 78_999 are used by no other
test.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from typing import Any, Callable, Optional
from unittest.mock import AsyncMock

import numpy as np
import pytest

from _bearing_scenarios import (
    BD_6205,
    FAULT_FREE,
    FREQUENCIES_6205,
    PD_6205,
    RPM_6205,
    Z_6205,
    ae5_stand_in,
    defect,
    shared_line,
)
from _golden_signals import FS as GOLDEN_FS, load_golden_signals
from test_asset_ledger_service import (
    declare_point as declare_ledger_point,
    make_info,
    payloads,
    record_one,
)
from test_diagnostics_tools import (  # noqa: F401  (data_dir is a fixture)
    _declare_point,
    _write_identified_signal,
    data_dir,
)
from test_speed_check import DECLARED_RPM, FS, SCENARIOS, _record
from predictive_maintenance_mcp.asset_ledger.snapshot import compute_health_snapshot
from predictive_maintenance_mcp.asset_ledger.store import (
    EVENT_HEALTH_SNAPSHOT_COMPUTED,
    LedgerStore,
)
from predictive_maintenance_mcp.decision_support.diagnosis_pipeline import (
    diagnose_vibration as pipeline_diagnose_vibration,
)
from predictive_maintenance_mcp.diagnostics import speed_check as speed_check_module
from predictive_maintenance_mcp.diagnostics.bearing_analyzer import (
    check_all_bearing_faults,
    check_bearing_faults_from_geometry,
    check_frequency_set,
)
from predictive_maintenance_mcp.diagnostics.shaft_orders import MAX_ABS_SAMPLE
from predictive_maintenance_mcp.diagnostics.speed_check import (
    DECLARED_SOURCES,
    FIELD_DESCRIPTIONS,
    STATUSES,
    check_declared_speed,
    speed_check_block,
)
from predictive_maintenance_mcp.mcp_tools import diagnostics_tools
from predictive_maintenance_mcp.mcp_tools.diagnostics_tools import (
    declared_speed_source,
)
from predictive_maintenance_mcp.models import (
    BearingBaselineComparison,
    BearingFaultsSummary,
    BearingSpeedCheck,
    StoredSignalInfo,
)
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository

SEED = 78_000

#: Sampling rate and duration of the seeded bearing scenarios.
BEARING_FS = 12000.0
BEARING_SECONDS = 10.0
SHAFT_HZ = RPM_6205 / 60.0

GEOMETRY_6205 = {
    "num_balls": Z_6205,
    "ball_diameter_mm": BD_6205,
    "pitch_diameter_mm": PD_6205,
}

#: The one-second record of ``tests/test_speed_check.py`` that is too short
#: to check: (components, duration in s, declared rpm).
TOO_SHORT = ([(1.0, 24.5), (0.3, 49.0)], 1.0, 1470.0)

#: The four outcomes of a bearing check.
BEARING_OUTCOMES = {"no_indication", "inconclusive", "indicated", "several_types"}

#: The golden bearing signal and the speed its envelope lines were built for.
GOLDEN_SIGNAL = "golden_bearing"
GOLDEN_RPM = 1800.0

#: The two blocks a bearing summary gained, in the order of the model.
NEW_BLOCKS = ["speed_check", "baseline_comparison"]

#: The keys of an analyzer's summary: those it had before the blocks.
ANALYZER_KEYS = [
    "signal_id",
    "bearing_id",
    "rpm",
    "shaft_frequency_hz",
    "bearing_frequencies",
    "fault_checks",
    "source",
    "bearing_geometry",
    "overall_assessment",
    "most_likely_fault",
    "most_likely_fault_canonical",
    "outcome",
    "outcome_reason",
    "next_step",
    "candidates",
    "evidence_policy",
    "claim",
]

#: The sentence the description of check_bearing_faults gained.
TOOL_SENTENCE = (
    "speed_check: what the record's own spectrum shows near the declared shaft "
    "speed; an estimate, not a measured speed."
)

#: Words no new text of the block may hold.
FORBIDDEN_WORDS = (
    "stable",
    "trend",
    "worsening",
    "increase",
    "worse",
    "degradation",
    "damage",
    "fault",
    "alarm",
    "healthy",
)

#: What the stub returns in place of the speed check: a block no record gives.
STUB_BLOCK = {
    "status": "not_observed",
    "declared_rpm": 1.0,
    "declared_source": "not_stated",
    "estimated_rpm": None,
    "deviation_pct": None,
    "resolution_pct": 1.0,
    "search_tolerance_pct": 5.0,
    "confirming_harmonics": [],
    "statement": "stub",
}

#: Fixed provenance of the snapshots computed here: nothing host-dependent.
PROVENANCE = {
    "platform": "speed-block-test",
    "python_version": "0.0.0",
    "numpy_version": "0.0.0",
    "scipy_version": "0.0.0",
    "pipeline_version": "0.0.0",
}


# --- Records ------------------------------------------------------------------


def _speed_record(name: str) -> tuple[np.ndarray, float]:
    """A record of ``tests/test_speed_check.py`` and its declared speed."""
    components, duration_s, declared_rpm = (
        TOO_SHORT if name == "too_short" else SCENARIOS[name]
    )
    return _record(components, duration_s), declared_rpm


def _fault_free(family: str) -> Callable[[], np.ndarray]:
    return lambda: FAULT_FREE[family](
        np.random.default_rng(SEED), BEARING_FS, BEARING_SECONDS, SHAFT_HZ
    )


def _defect(kind: str, snr_db: float, offset: int) -> Callable[[], np.ndarray]:
    return lambda: defect(
        kind,
        np.random.default_rng(SEED + 100 + offset),
        BEARING_FS,
        BEARING_SECONDS,
        FREQUENCIES_6205,
        SHAFT_HZ,
        snr_db,
    )


def _no_change_cases() -> dict[str, tuple[Callable[[], np.ndarray], float, float]]:
    """Seeded records for the no-change proof: name -> (builder, fs, rpm).

    The six fault-free families, the five defect scenarios at two signal to
    noise ratios and two seeds, the shared-line scenario, the fixed record of
    the inconclusive branch, one defect checked at a speed declared 2 % low,
    and the records of ``tests/test_speed_check.py``.
    """
    cases: dict[str, tuple[Callable[[], np.ndarray], float, float]] = {}
    for family in FAULT_FREE:
        cases[f"fault_free_{family}"] = (_fault_free(family), BEARING_FS, RPM_6205)
    for kind in ("outer", "inner", "rolling_element", "cage", "combined"):
        for snr_db in (-15.0, 0.0):
            for offset in (0, 1):
                name = f"{kind}_snr{snr_db:+.0f}_seed{offset}"
                cases[name] = (_defect(kind, snr_db, offset), BEARING_FS, RPM_6205)
    cases["shared_line"] = (
        lambda: shared_line(
            np.random.default_rng(SEED + 200),
            BEARING_FS,
            BEARING_SECONDS,
            FREQUENCIES_6205,
        ),
        BEARING_FS,
        RPM_6205,
    )
    cases["inconclusive_stand_in"] = (lambda: ae5_stand_in()[0], BEARING_FS, RPM_6205)
    cases["outer_declared_2pct_low"] = (
        _defect("outer", 0.0, 0),
        BEARING_FS,
        0.98 * RPM_6205,
    )
    for name in (*SCENARIOS, "too_short"):
        cases[f"speed_{name}"] = (
            lambda name=name: _speed_record(name)[0],
            FS,
            _speed_record(name)[1],
        )
    return cases


NO_CHANGE_CASES = _no_change_cases()

#: A few of them for the slower diagnosis tool: outcomes of the bearing check
#: with and without a line, a deviating speed and the record too short to
#: check.
DIAGNOSIS_CASES = [
    f"fault_free_{next(iter(FAULT_FREE))}",
    "outer_snr+0_seed0",
    "combined_snr+0_seed0",
    "inconclusive_stand_in",
    "speed_deviates",
    "speed_too_short",
]


def _frequencies_at(rpm: float) -> dict[str, float]:
    return {k: v * rpm / RPM_6205 for k, v in FREQUENCIES_6205.items()}


#: The analyzer routes of a bearing check: name -> call(signal, fs, rpm, **extra).
ROUTES: dict[str, Callable[..., dict]] = {
    "catalog": lambda signal, fs, rpm, **extra: check_all_bearing_faults(
        signal, fs, "6205", rpm, signal_id="s", **extra
    ),
    "frequencies": lambda signal, fs, rpm, **extra: check_frequency_set(
        signal, fs, _frequencies_at(rpm), rpm, signal_id="s", **extra
    ),
    "geometry": lambda signal, fs, rpm, **extra: check_bearing_faults_from_geometry(
        signal, fs, rpm, signal_id="s", **GEOMETRY_6205, **extra
    ),
}

#: Each tool with each of its bearing routes: name -> (tool, arguments(rpm)).
TOOL_CALLS: dict[str, tuple[str, Callable[[float], dict[str, Any]]]] = {
    "check_catalog": ("check_bearing_faults", lambda rpm: {"bearing_id": "6205"}),
    "check_frequencies": (
        "check_bearing_faults",
        lambda rpm: {"frequencies": _frequencies_at(rpm)},
    ),
    "check_geometry": ("check_bearing_faults", lambda rpm: dict(GEOMETRY_6205)),
    "diagnose_catalog": ("diagnose_vibration", lambda rpm: {"bearing_id": "6205"}),
    "diagnose_geometry": ("diagnose_vibration", lambda rpm: dict(GEOMETRY_6205)),
}
CHECK_CALLS = sorted(call for call in TOOL_CALLS if call.startswith("check_"))
DIAGNOSIS_CALLS = sorted(call for call in TOOL_CALLS if call.startswith("diagnose_"))
BOTH_TOOLS = ["check_bearing_faults", "diagnose_vibration"]


def _canonical(value: Any) -> str:
    """A summary as canonical JSON, so two of them compare field for field."""

    def plain(item: Any) -> Any:
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"not JSON: {type(item).__name__}")

    return json.dumps(value, sort_keys=True, default=plain)


def _keys(tree: Any):
    """Every key of a nested structure of dicts and lists."""
    if isinstance(tree, dict):
        for key, value in tree.items():
            yield key
            yield from _keys(value)
    elif isinstance(tree, (list, tuple)):
        for item in tree:
            yield from _keys(item)


# --- Stored signals and tool calls --------------------------------------------


def _info(
    import_provenance: Optional[dict] = None,
    *,
    fs: float = FS,
    samples: int = 20000,
    **overrides: Any,
) -> StoredSignalInfo:
    fields: dict[str, Any] = {
        "signal_id": "s",
        "filepath": "s.csv",
        "load_timestamp": "2026-01-01T00:00:00+00:00",
        "shape": [samples],
        "num_samples": samples,
        "sampling_rate": fs,
        "duration_s": samples / fs,
        "size_bytes": 8 * samples,
        "import_provenance": import_provenance,
    }
    return StoredSignalInfo(**{**fields, **overrides})


def _reference(source: Any, rpm: Any = DECLARED_RPM) -> dict:
    return {"import_id": "i", "speed_reference": {"rpm": rpm, "source": source}}


def _identity(rpm: Optional[float] = None) -> dict[str, Any]:
    """The "measurement" object of a companion file, with or without a speed."""
    identity: dict[str, Any] = {
        "asset_id": "P-101",
        "measurement_point_id": "motor_de_h",
        "acquired_at": "2026-08-20T11:42:00+00:00",
        "direction": "horizontal",
    }
    if rpm is not None:
        identity["rpm"] = rpm
    return identity


def _tool(name: str, **arguments):
    """One call of a diagnostics tool (a coroutine), with a mock context."""
    return getattr(diagnostics_tools, name)(ctx=AsyncMock(), **arguments)


def _bearing_summary(result) -> BearingFaultsSummary:
    return result if isinstance(result, BearingFaultsSummary) else result.bearing_faults


def _dump_without_block(result) -> str:
    """A tool result as canonical JSON, without the bearing summary's block."""
    dump = result.model_dump()
    summary = (
        dump if isinstance(result, BearingFaultsSummary) else dump["bearing_faults"]
    )
    assert "speed_check" in summary
    del summary["speed_check"]
    return _canonical(dump)


@pytest.fixture
def stored(monkeypatch):
    """Serve one record with chosen metadata as the stored signal 's'; the
    array is read-only, as the signal store's are."""

    def serve(signal: np.ndarray, info: Optional[StoredSignalInfo] = None) -> None:
        frozen = signal.copy()
        frozen.setflags(write=False)
        served = _info(None, samples=frozen.size) if info is None else info
        monkeypatch.setattr(
            diagnostics_tools, "resolve_signal", lambda signal_id: (frozen, served)
        )

    return serve


@pytest.fixture
def point(monkeypatch):
    """Give the stored signal's measurement point a current declaration."""

    def declare(**declared: Any) -> None:
        payload = {"measurement_point_id": "motor_de_h", **declared}
        monkeypatch.setattr(
            diagnostics_tools, "_point_context_for", lambda signal_id, identity: payload
        )

    return declare


@pytest.fixture
def stubbed_speed_check(monkeypatch) -> list[tuple]:
    """Replace the speed check with a stub; record each call as
    (signal, fs, rpm, source). The name this module imported stays the real
    check."""
    calls: list[tuple] = []

    def stub(signal, fs, declared_rpm, declared_source="not_stated"):
        calls.append((signal, fs, declared_rpm, declared_source))
        return dict(STUB_BLOCK)

    monkeypatch.setattr(speed_check_module, "check_declared_speed", stub)
    return calls


@pytest.fixture
def golden_repo(data_dir, tmp_path):  # noqa: F811  (the imported fixture)
    """The repository holding the golden signals; no model is read from the
    checkout (data_dir points every model directory at an empty one)."""
    repo = get_repository()
    repo.clear_all()
    folder = tmp_path / "golden"
    folder.mkdir()
    load_golden_signals(repo, folder)
    yield repo
    repo.clear_all()


# --- The block is present, with each status, through both tools ----------------


class TestBlockPresent:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("call", sorted(TOOL_CALLS))
    @pytest.mark.parametrize("name", sorted(SCENARIOS))
    async def test_each_status_on_the_record_built_for_it(
        self, data_dir, stored, name, call  # noqa: F811
    ):
        signal, rpm = _speed_record(name)
        stored(signal)
        tool, arguments = TOOL_CALLS[call]
        result = await _tool(tool, signal_id="s", rpm=rpm, **arguments(rpm))
        block = _bearing_summary(result).speed_check
        assert isinstance(block, BearingSpeedCheck)
        assert block.status == name
        assert set(block.model_dump()) == set(FIELD_DESCRIPTIONS)
        assert block.declared_rpm == rpm == _bearing_summary(result).rpm
        assert block.declared_source == "not_stated"

    def test_every_status_of_the_speed_check_is_covered(self):
        assert set(SCENARIOS) == set(STATUSES)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call", sorted(TOOL_CALLS))
    @pytest.mark.parametrize("name", [*sorted(SCENARIOS), "too_short"])
    async def test_the_block_is_the_speed_check_of_the_same_record_and_speed(
        self, data_dir, stored, name, call  # noqa: F811
    ):
        signal, rpm = _speed_record(name)
        stored(signal)
        tool, arguments = TOOL_CALLS[call]
        result = await _tool(tool, signal_id="s", rpm=rpm, **arguments(rpm))
        block = _bearing_summary(result).speed_check
        assert block.model_dump() == check_declared_speed(signal, FS, rpm)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call", sorted(TOOL_CALLS))
    async def test_the_too_short_record(self, data_dir, stored, call):  # noqa: F811
        signal, rpm = _speed_record("too_short")
        stored(signal)
        tool, arguments = TOOL_CALLS[call]
        result = await _tool(tool, signal_id="s", rpm=rpm, **arguments(rpm))
        block = _bearing_summary(result).speed_check
        assert block.status == "not_observed"
        assert block.statement.startswith("This record is too short")

    @pytest.mark.asyncio
    async def test_a_shaft_line_2_percent_above_the_declared_speed_is_reported_not_used(
        self, stored
    ):
        # The record holds a shaft line at 25.5 Hz; the speed declared is 1500
        # rpm (25 Hz). The block reports the line; the summary keeps the
        # declared speed and the frequencies computed for it.
        signal, rpm = _speed_record("deviates")
        stored(signal)
        summary = await _tool(
            "check_bearing_faults", signal_id="s", rpm=rpm, bearing_id="6205"
        )
        block = summary.speed_check
        assert block.status == "deviates"
        assert block.estimated_rpm == pytest.approx(1530.0, abs=6.0)
        assert summary.rpm == rpm == block.declared_rpm
        assert summary.shaft_frequency_hz == rpm / 60.0
        # A record without that line, checked at the same declared speed, has
        # the same expected frequencies: they follow the declaration alone.
        other, _ = _speed_record("not_observed")
        stored(other)
        at_declared = await _tool(
            "check_bearing_faults", signal_id="s", rpm=rpm, bearing_id="6205"
        )
        assert summary.bearing_frequencies == at_declared.bearing_frequencies
        assert [c.expected_frequency_hz for c in summary.fault_checks] == [
            c.expected_frequency_hz for c in at_declared.fault_checks
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call", sorted(TOOL_CALLS))
    async def test_the_typed_block_of_a_signal_of_the_real_store(
        self, golden_repo, call
    ):
        tool, arguments = TOOL_CALLS[call]
        result = await _tool(
            tool, signal_id=GOLDEN_SIGNAL, rpm=GOLDEN_RPM, **arguments(GOLDEN_RPM)
        )
        block = _bearing_summary(result).speed_check
        assert isinstance(block, BearingSpeedCheck)
        assert block.model_dump() == check_declared_speed(
            golden_repo.get_signal(GOLDEN_SIGNAL), GOLDEN_FS, GOLDEN_RPM
        )
        # A golden signal is loaded from a file: nothing states a source.
        assert block.declared_source == "not_stated"
        assert block.declared_rpm == GOLDEN_RPM == _bearing_summary(result).rpm

    @pytest.mark.asyncio
    async def test_both_tools_give_the_same_block_for_the_same_signal_and_speed(
        self, data_dir, stored  # noqa: F811
    ):
        signal, rpm = _speed_record("deviates")
        stored(signal, _info(_reference("measured", rpm)))
        arguments = {"signal_id": "s", "rpm": rpm, "bearing_id": "6205"}
        by_check = await _tool("check_bearing_faults", **arguments)
        by_diagnosis = await _tool("diagnose_vibration", **arguments)
        assert by_check.speed_check.status == "deviates"
        assert by_check.speed_check.declared_source == "measured"
        assert by_diagnosis.bearing_faults.speed_check == by_check.speed_check
        assert by_diagnosis.bearing_faults == by_check


# --- Only the tool routes compute it ------------------------------------------


@pytest.fixture(scope="module")
def summaries() -> dict[tuple[str, str], dict]:
    """Every case through every analyzer route."""
    return {
        (name, route): ROUTES[route](build(), fs, rpm)
        for name, (build, fs, rpm) in NO_CHANGE_CASES.items()
        for route in ROUTES
    }


#: The two ways a measurement point names its bearing, which reach the two
#: analyzers the snapshot calls.
SNAPSHOT_POINTS = {
    "catalog": {"bearing_id": "6205"},
    "fault_orders": {
        "fault_orders": {label: hz / SHAFT_HZ for label, hz in FREQUENCIES_6205.items()}
    },
}


def _snapshot(signal: np.ndarray, **point_declares: Any) -> dict[str, Any]:
    """The health snapshot of one seeded 6205 record at its own speed."""
    return compute_health_snapshot(
        signal,
        BEARING_FS,
        declaration={
            "rpm": RPM_6205,
            "direction": "horizontal",
            "signal_unit": "g",
            "sampling_rate": BEARING_FS,
            "raw_format": None,
        },
        point={"machine_group": 2, "support_type": "rigid", **point_declares},
        provenance_overrides=PROVENANCE,
    )


class TestOnlyTheToolRoutes:
    def test_an_analyzer_summary_has_the_keys_it_had_and_no_block(self, summaries):
        for summary in summaries.values():
            assert list(summary) == ANALYZER_KEYS
        assert not set(NEW_BLOCKS) & set(ANALYZER_KEYS)

    def test_the_cases_cover_every_outcome_of_the_bearing_check(self, summaries):
        for route in ROUTES:
            outcomes = {
                summary["outcome"]
                for (_, case_route), summary in summaries.items()
                if case_route == route
            }
            assert outcomes == BEARING_OUTCOMES, route

    @pytest.mark.parametrize(
        "function",
        [
            check_all_bearing_faults,
            check_frequency_set,
            check_bearing_faults_from_geometry,
            pipeline_diagnose_vibration,
            compute_health_snapshot,
        ],
        ids=lambda function: function.__name__,
    )
    def test_no_analyzer_takes_a_speed_source(self, function):
        assert "speed_source" not in inspect.signature(function).parameters

    @pytest.mark.parametrize("route", sorted(ROUTES))
    @pytest.mark.parametrize("name", ["outer_snr+0_seed0", "speed_deviates"])
    def test_an_analyzer_does_not_run_the_speed_check(
        self, summaries, stubbed_speed_check, name, route
    ):
        build, fs, rpm = NO_CHANGE_CASES[name]
        summary = ROUTES[route](build(), fs, rpm)
        assert stubbed_speed_check == []
        assert _canonical(summary) == _canonical(summaries[(name, route)])

    @pytest.mark.parametrize(
        "bearing", [{"bearing_id": "6205"}, dict(GEOMETRY_6205)], ids=["id", "geometry"]
    )
    def test_the_diagnosis_pipeline_neither_runs_nor_carries_it(
        self, data_dir, stubbed_speed_check, bearing  # noqa: F811
    ):
        signal, rpm = _speed_record("deviates")
        result = pipeline_diagnose_vibration(signal, FS, rpm, signal_id="s", **bearing)
        assert stubbed_speed_check == []
        assert list(result["bearing_faults"]) == ANALYZER_KEYS
        assert not set(NEW_BLOCKS) & set(_keys(result))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call", sorted(TOOL_CALLS))
    async def test_a_tool_runs_it_once_on_the_stored_record(
        self, data_dir, stored, stubbed_speed_check, call  # noqa: F811
    ):
        signal, rpm = _speed_record("deviates")
        stored(signal)
        tool, arguments = TOOL_CALLS[call]
        result = await _tool(tool, signal_id="s", rpm=rpm, **arguments(rpm))
        ((seen_signal, seen_fs, seen_rpm, seen_source),) = stubbed_speed_check
        assert np.array_equal(seen_signal, signal)
        assert (seen_fs, seen_rpm, seen_source) == (FS, rpm, "not_stated")
        assert _bearing_summary(result).speed_check.model_dump() == STUB_BLOCK

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", BOTH_TOOLS)
    async def test_without_the_call_on_the_tool_route_there_is_no_block(
        self, data_dir, stored, monkeypatch, tool  # noqa: F811
    ):
        # The removal check: the call in the tool is the only place the block
        # comes from. With it taken out, the summary carries none.
        signal, rpm = _speed_record("deviates")
        stored(signal)
        arguments = {"signal_id": "s", "rpm": rpm, "bearing_id": "6205"}
        with_call = await _tool(tool, **arguments)
        monkeypatch.setattr(
            diagnostics_tools, "_speed_check_block", lambda *args, **kwargs: None
        )
        without_call = await _tool(tool, **arguments)
        assert _bearing_summary(with_call).speed_check.status == "deviates"
        assert _bearing_summary(without_call).speed_check is None
        assert _dump_without_block(with_call) == _dump_without_block(without_call)


class TestLedgerSnapshot:
    """The snapshot of the asset history holds neither block and runs neither."""

    @pytest.mark.parametrize("route", sorted(SNAPSHOT_POINTS))
    def test_a_computed_snapshot_holds_neither_block(self, stubbed_speed_check, route):
        snapshot = _snapshot(_defect("outer", 0.0, 0)(), **SNAPSHOT_POINTS[route])
        # The bearing block was computed, through the analyzer of this route.
        assert snapshot["missing"] == {}
        assert snapshot["bearing"]["source"] == route
        assert set(snapshot["bearing"]["labels"]) == set(FREQUENCIES_6205)
        assert not set(NEW_BLOCKS) & set(_keys(snapshot))
        text = _canonical(snapshot)
        assert "speed_check" not in text and "baseline_comparison" not in text
        assert stubbed_speed_check == []

    def test_a_stored_snapshot_holds_neither_block(
        self, tmp_path, monkeypatch, stubbed_speed_check
    ):
        def refuse(*args, **kwargs):
            raise AssertionError("the baseline comparison ran for a snapshot")

        monkeypatch.setattr(diagnostics_tools, "_compare_with_baseline", refuse)
        store = LedgerStore(tmp_path / "ledger")
        signals_dir = tmp_path / "data" / "signals"
        signals_dir.mkdir(parents=True)
        declare_ledger_point(store)
        values = _defect("outer", 0.0, 0)()
        info = make_info(
            signals_dir / "record.csv", values, sampling_rate=BEARING_FS, rpm=RPM_6205
        )
        outcome = record_one(store, signals_dir, info, values)
        assert outcome["snapshot_status"] == "complete"
        (payload,) = payloads(store, EVENT_HEALTH_SNAPSHOT_COMPUTED)
        assert payload["snapshot_id"] == outcome["snapshot_id"]
        assert set(payload["bearing"]["labels"]) == set(FREQUENCIES_6205)
        assert not set(NEW_BLOCKS) & set(_keys(payload))
        # And the bytes the ledger wrote.
        written = b"".join(
            path.read_bytes()
            for path in sorted(Path(tmp_path / "ledger").rglob("*"))
            if path.is_file()
        )
        assert b"health_snapshot_computed" in written
        assert b"speed_check" not in written
        assert b"baseline_comparison" not in written
        assert stubbed_speed_check == []


# --- Nothing else changes -----------------------------------------------------


@pytest.fixture(scope="module")
def case_records() -> dict[str, np.ndarray]:
    return {name: build() for name, (build, _, _) in NO_CHANGE_CASES.items()}


@pytest.fixture(scope="module")
def seen() -> dict[str, set]:
    """What the no-change cases covered, checked after they ran."""
    return {"cases": set(), "outcomes": set(), "statuses": set()}


async def _real_and_stubbed(monkeypatch, stored, case_records, name, call):
    """One case through one tool route, with the speed check and with a stub
    in its place; the result with the speed check."""
    _, fs, rpm = NO_CHANGE_CASES[name]
    signal = case_records[name]
    stored(signal, _info(None, fs=fs, samples=signal.size))
    tool, arguments = TOOL_CALLS[call]
    call_arguments = {"signal_id": "s", "rpm": rpm, **arguments(rpm)}
    real = await _tool(tool, **call_arguments)
    calls: list[tuple] = []

    def stub(seen_signal, seen_fs, declared_rpm, declared_source="not_stated"):
        calls.append((seen_signal, seen_fs, declared_rpm, declared_source))
        return dict(STUB_BLOCK)

    monkeypatch.setattr(speed_check_module, "check_declared_speed", stub)
    stubbed = await _tool(tool, **call_arguments)

    # The stub ran once, on this record, rate and speed, and its result is
    # the block: the tool neither reads nor rewrites it.
    ((seen_signal, seen_fs, seen_rpm, seen_source),) = calls
    assert np.array_equal(seen_signal, signal)
    assert (seen_fs, seen_rpm, seen_source) == (fs, rpm, "not_stated")
    assert _bearing_summary(stubbed).speed_check.model_dump() == STUB_BLOCK
    assert _bearing_summary(real).speed_check.model_dump() != STUB_BLOCK
    # Every other field, value for value.
    assert _dump_without_block(real) == _dump_without_block(stubbed)
    return real


class TestNothingElseChanges:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("call", CHECK_CALLS)
    @pytest.mark.parametrize("name", sorted(NO_CHANGE_CASES))
    async def test_a_check_is_the_same_with_the_speed_check_replaced_by_a_stub(
        self, monkeypatch, stored, case_records, seen, name, call
    ):
        real = await _real_and_stubbed(monkeypatch, stored, case_records, name, call)
        seen["cases"].add((name, call))
        seen["outcomes"].add((call, real.outcome))
        seen["statuses"].add(real.speed_check.status)

    def test_the_cases_cover_every_outcome_and_every_status(self, seen):
        # Runs after the cases above (same class, later in the file).
        if len(seen["cases"]) < len(NO_CHANGE_CASES) * len(CHECK_CALLS):
            pytest.skip("the no-change cases were not all selected")
        for call in CHECK_CALLS:
            assert {
                outcome for seen_call, outcome in seen["outcomes"] if seen_call == call
            } == BEARING_OUTCOMES
        assert seen["statuses"] == set(STATUSES)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call", DIAGNOSIS_CALLS)
    @pytest.mark.parametrize("name", DIAGNOSIS_CASES)
    async def test_a_diagnosis_is_the_same_with_the_speed_check_replaced_by_a_stub(
        self, data_dir, monkeypatch, stored, case_records, name, call  # noqa: F811
    ):
        real = await _real_and_stubbed(monkeypatch, stored, case_records, name, call)
        assert real.bearing_check.status == "assessed"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call", CHECK_CALLS)
    @pytest.mark.parametrize("name", ["outer_snr+0_seed0", "inner_snr-15_seed1"])
    async def test_the_same_holds_under_the_experimental_rule(
        self, monkeypatch, stored, case_records, name, call
    ):
        _, fs, rpm = NO_CHANGE_CASES[name]
        signal = case_records[name]
        stored(signal, _info(None, fs=fs, samples=signal.size))
        tool, arguments = TOOL_CALLS[call]
        call_arguments = {
            "signal_id": "s",
            "rpm": rpm,
            "corroboration_rule": "controlled_union_v1",
            **arguments(rpm),
        }
        real = await _tool(tool, **call_arguments)
        monkeypatch.setattr(
            speed_check_module,
            "check_declared_speed",
            lambda *args, **kwargs: dict(STUB_BLOCK),
        )
        stubbed = await _tool(tool, **call_arguments)
        assert real.evidence_policy.corroboration_rule == "controlled_union_v1"
        assert stubbed.speed_check.model_dump() == STUB_BLOCK
        assert _dump_without_block(real) == _dump_without_block(stubbed)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", BOTH_TOOLS)
    async def test_the_stated_source_changes_nothing_but_the_block(
        self, data_dir, stored, tool  # noqa: F811
    ):
        signal, rpm = _speed_record("deviates")
        arguments = {"signal_id": "s", "rpm": rpm, "bearing_id": "6205"}
        stored(signal, _info(None))
        plain = await _tool(tool, **arguments)
        stored(signal, _info(_reference("measured", rpm)))
        measured = await _tool(tool, **arguments)
        assert _bearing_summary(plain).speed_check.declared_source == "not_stated"
        assert _bearing_summary(measured).speed_check.declared_source == "measured"
        assert _dump_without_block(plain) == _dump_without_block(measured)

    @pytest.mark.asyncio
    async def test_the_two_blocks_follow_the_fields_of_the_analyzer(self, stored):
        signal, rpm = _speed_record("consistent")
        stored(signal)
        result = await _tool(
            "check_bearing_faults", signal_id="s", rpm=rpm, bearing_id="6205"
        )
        fields = list(result.model_dump())
        # After the two blocks comes the unit of the rows' envelope line
        # amplitudes, which the tool route adds too.
        assert fields[-3:] == [*NEW_BLOCKS, "amplitude_unit"]
        assert sorted(fields[:-3]) == sorted(ANALYZER_KEYS)


# --- When there is no block, and what is refused ------------------------------


@pytest.fixture(scope="module")
def record() -> np.ndarray:
    """Four seconds with a shaft line at the declared 25 Hz and its harmonic."""
    return _record([(1.0, 25.0), (0.3, 50.0)], 4.0)


class TestNoBlock:
    def test_a_check_without_a_speed_has_no_block(self, record, stubbed_speed_check):
        assert speed_check_block(record, FS, None) is None
        assert stubbed_speed_check == []

    def test_a_record_the_speed_check_takes_gives_its_result(self, record):
        block = speed_check_block(record, FS, DECLARED_RPM)
        assert block == check_declared_speed(record, FS, DECLARED_RPM)
        assert block["status"] == "consistent"

    @pytest.mark.parametrize("source", DECLARED_SOURCES)
    def test_the_stated_source_is_echoed(self, source):
        signal, rpm = _speed_record("deviates")
        block = speed_check_block(signal, FS, rpm, source)
        assert block["declared_source"] == source
        assert block == check_declared_speed(signal, FS, rpm, source)
        kept = block["statement"].endswith(
            "The declared speed is stated as measured and was kept."
        )
        assert kept == (source == "measured")

    @pytest.mark.parametrize(
        "unusable, refused",
        [
            (lambda x: x[:2], True),
            (lambda x: np.vstack([x, x]), True),
            (lambda x: x * (10 * MAX_ABS_SAMPLE), True),
            # Not refused by the speed check, which would read the real part.
            (lambda x: x.astype(complex), False),
        ],
        ids=["two_samples", "two_dimensional", "beyond_the_sample_bound", "complex"],
    )
    def test_a_record_the_speed_check_cannot_take_gives_no_block_and_no_error(
        self, record, stubbed_speed_check, unusable, refused
    ):
        # The bearing check accepts records the speed check refuses, or would
        # read in part: for those there is no block, and the speed check is
        # never called.
        signal = unusable(record)
        if refused:
            with pytest.raises(ValueError):
                check_declared_speed(signal, FS, DECLARED_RPM)
        assert speed_check_block(signal, FS, DECLARED_RPM) is None
        assert stubbed_speed_check == []

    @pytest.mark.parametrize("rpm", [5e-324, 1e-310])
    def test_a_speed_too_small_for_finite_percentages_gives_no_block(self, record, rpm):
        assert speed_check_block(record, FS, rpm) is None

    def test_a_text_column_that_parses_is_checked_like_its_numbers(self, record):
        as_text = np.array([repr(float(v)) for v in record])
        assert speed_check_block(as_text, FS, DECLARED_RPM) == check_declared_speed(
            record, FS, DECLARED_RPM
        )

    @pytest.mark.parametrize("source", ["tachometer", "Measured", "", None])
    def test_an_unknown_source_is_refused(self, record, source):
        with pytest.raises(ValueError) as refusal:
            speed_check_block(record, FS, DECLARED_RPM, source)
        assert str(refusal.value) == (
            "declared_source must be one of measured, nominal, estimated, "
            f"not_stated, got {source!r}; pass 'not_stated' when it is not known "
            "how the speed was obtained."
        )

    def test_the_input_array_is_not_modified(self):
        signal, rpm = _speed_record("deviates")
        before = signal.copy()
        signal.setflags(write=False)
        speed_check_block(signal, FS, rpm)
        assert np.array_equal(signal, before)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", BOTH_TOOLS)
    async def test_a_refused_check_has_no_result_and_runs_no_speed_check(
        self, data_dir, stored, stubbed_speed_check, record, tool  # noqa: F811
    ):
        bad = record.copy()
        bad[100] = np.nan
        stored(bad)
        with pytest.raises(ValueError, match="non-finite"):
            await _tool(tool, signal_id="s", rpm=DECLARED_RPM, bearing_id="6205")
        stored(record)
        with pytest.raises(ValueError, match="rpm"):
            await _tool(tool, signal_id="s", rpm=0.0, bearing_id="6205")
        assert stubbed_speed_check == []

    @pytest.mark.asyncio
    async def test_an_unknown_bearing_is_refused_before_the_speed_check(
        self, stored, stubbed_speed_check, record
    ):
        stored(record)
        with pytest.raises(ValueError, match="not found in catalog"):
            await _tool(
                "check_bearing_faults",
                signal_id="s",
                rpm=DECLARED_RPM,
                bearing_id="no-such-bearing",
            )
        assert stubbed_speed_check == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bearing, status",
        [({}, "not_requested"), ({"bearing_id": "no-such-bearing"}, "not_computed")],
        ids=["no_bearing", "unknown_bearing"],
    )
    async def test_a_diagnosis_without_a_bearing_check_has_no_block(
        self,
        data_dir,  # noqa: F811
        stored,
        stubbed_speed_check,
        record,
        bearing,
        status,
    ):
        stored(record)
        result = await _tool(
            "diagnose_vibration", signal_id="s", rpm=DECLARED_RPM, **bearing
        )
        assert result.bearing_check.status == status
        assert result.bearing_faults is None
        assert stubbed_speed_check == []


# --- The declared source ------------------------------------------------------


class TestDeclaredSource:
    def test_a_signal_without_import_provenance_states_no_source(self):
        assert declared_speed_source(_info(None), DECLARED_RPM) == "not_stated"

    def test_import_provenance_without_the_key_states_no_source(self):
        provenance = {"import_id": "i", "column": 2}
        assert declared_speed_source(_info(provenance), DECLARED_RPM) == "not_stated"

    @pytest.mark.parametrize("source", ["measured", "nominal", "estimated"])
    def test_the_stated_source_of_the_stated_speed_is_returned(self, source):
        info = _info(_reference(source))
        assert declared_speed_source(info, DECLARED_RPM) == source
        # An integer speed that equals the stated one is the stated speed.
        assert declared_speed_source(info, int(DECLARED_RPM)) == source

    @pytest.mark.parametrize("source", ["measured", "nominal", "estimated"])
    @pytest.mark.parametrize("text", ["1500", "1500.0", "1500.00", "1.5E+3"])
    def test_the_decimal_text_an_import_records_is_the_stated_speed(self, source, text):
        # An import records the speed as the decimal text of its
        # configuration; the check is given a number.
        info = _info(_reference(source, rpm=text))
        assert declared_speed_source(info, DECLARED_RPM) == source
        assert declared_speed_source(info, int(DECLARED_RPM)) == source
        assert declared_speed_source(info, 1500.5) == "not_stated"

    @pytest.mark.parametrize("source", ["measured", "nominal", "estimated"])
    @pytest.mark.parametrize("rpm", [1499.0, 1500.5, 1530.0, 3000.0])
    def test_a_speed_other_than_the_stated_one_has_no_stated_source(self, source, rpm):
        assert declared_speed_source(_info(_reference(source)), rpm) == "not_stated"

    @pytest.mark.parametrize(
        "source", ["not_stated", "tachometer", "Measured", "", None, 1, ["measured"]]
    )
    def test_a_source_outside_the_three_values_is_not_stated(self, source):
        info = _info(_reference(source))
        assert declared_speed_source(info, DECLARED_RPM) == "not_stated"

    @pytest.mark.parametrize(
        "reference",
        [
            None,
            "measured",
            ["measured", 1500.0],
            {"source": "measured"},
            {"source": "measured", "rpm": None},
            {"source": "measured", "rpm": "fast"},
            {"source": "measured", "rpm": ""},
            {"source": "measured", "rpm": "nan"},
            {"source": "measured", "rpm": "Infinity"},
            {"source": "measured", "rpm": True},
            {"source": "measured", "rpm": float("nan")},
            {"source": "measured", "rpm": [1500.0]},
        ],
        ids=[
            "null",
            "text",
            "list",
            "no_speed",
            "null_speed",
            "text_speed",
            "empty_text_speed",
            "nan_text_speed",
            "infinite_text_speed",
            "boolean_speed",
            "nan_speed",
            "list_speed",
        ],
    )
    def test_a_block_that_does_not_state_a_speed_and_its_source_is_not_stated(
        self, reference
    ):
        info = _info({"import_id": "i", "speed_reference": reference})
        assert declared_speed_source(info, DECLARED_RPM) == "not_stated"
        assert declared_speed_source(info, 1.0) == "not_stated"

    @pytest.mark.parametrize(
        "info",
        [
            _info(None),
            _info(None, measurement=_identity()),
            _info({"import_id": "i", "column": 2}),
            # An import that states another source for the same speed: the
            # speed used was still taken from the point.
            _info(_reference("measured")),
            _info(_reference("estimated", 1499.0)),
        ],
        ids=["nothing", "identity", "import", "import_measured", "import_other_speed"],
    )
    def test_the_nominal_speed_of_a_measurement_point_is_nominal(self, info):
        assert declared_speed_source(info, DECLARED_RPM, point_nominal=True) == (
            "nominal"
        )

    @pytest.mark.parametrize("companion_rpm", [None, DECLARED_RPM, 1480.0])
    def test_a_speed_declared_in_a_companion_file_states_no_source(self, companion_rpm):
        # The "measurement" object of a companion declares a speed, not how
        # it was obtained.
        info = _info(None, measurement=_identity(companion_rpm))
        assert declared_speed_source(info, DECLARED_RPM) == "not_stated"

    def test_the_result_is_always_a_source_the_speed_check_accepts(self):
        for source in ("measured", "nominal", "estimated", "other", None):
            for rpm in (DECLARED_RPM, 1.0):
                for point_nominal in (False, True):
                    assert declared_speed_source(
                        _info(_reference(source)), rpm, point_nominal=point_nominal
                    ) in (DECLARED_SOURCES)


class TestSourceThroughTheTools:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", BOTH_TOOLS)
    @pytest.mark.parametrize("source", ["measured", "nominal", "estimated"])
    async def test_the_source_an_import_states_for_the_speed_used_is_reported(
        self, data_dir, stored, tool, source  # noqa: F811
    ):
        # A shaft line at 25.5 Hz, and a signal that states 1500 rpm.
        signal, rpm = _speed_record("deviates")
        stored(signal, _info(_reference(source, rpm)))
        result = await _tool(tool, signal_id="s", rpm=rpm, bearing_id="6205")
        block = _bearing_summary(result).speed_check
        assert block.status == "deviates"
        assert block.declared_source == source
        assert block.declared_rpm == rpm == _bearing_summary(result).rpm
        kept = block.statement.endswith(
            "The declared speed is stated as measured and was kept."
        )
        assert kept == (source == "measured")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", BOTH_TOOLS)
    @pytest.mark.parametrize(
        "provenance",
        [None, {"import_id": "i", "column": 2}],
        ids=["no_provenance", "no_key"],
    )
    async def test_a_speed_passed_as_an_argument_is_not_stated(
        self, data_dir, stored, tool, provenance  # noqa: F811
    ):
        signal, rpm = _speed_record("deviates")
        stored(signal, _info(provenance))
        result = await _tool(tool, signal_id="s", rpm=rpm, bearing_id="6205")
        block = _bearing_summary(result).speed_check
        assert block.status == "deviates"
        assert block.declared_source == "not_stated"
        assert "stated as measured" not in block.statement

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", BOTH_TOOLS)
    async def test_an_rpm_argument_other_than_the_stated_speed_is_not_stated(
        self, data_dir, stored, tool  # noqa: F811
    ):
        # The signal states 1500 rpm as measured; the call passes 1530 rpm,
        # which is where the record's shaft line lies. The stated source does
        # not describe the speed passed, however well the record supports it.
        signal, stated_rpm = _speed_record("deviates")
        stored(signal, _info(_reference("measured", stated_rpm)))
        result = await _tool(tool, signal_id="s", rpm=1530.0, bearing_id="6205")
        block = _bearing_summary(result).speed_check
        assert block.status == "consistent"
        assert block.declared_rpm == 1530.0
        assert block.declared_source == "not_stated"

    @pytest.mark.asyncio
    async def test_an_argument_equal_to_the_nominal_speed_of_the_point_is_not_stated(
        self, data_dir, stored, point  # noqa: F811
    ):
        # The point declares 1500 rpm as its nominal speed and the call passes
        # 1500 rpm: the speed used is the argument.
        signal, rpm = _speed_record("deviates")
        stored(signal, _info(None, measurement=_identity()))
        point(nominal_rpm=rpm)
        result = await _tool(
            "diagnose_vibration", signal_id="s", rpm=rpm, bearing_id="6205"
        )
        assert result.parameter_sources["rpm"] == "explicit"
        assert result.bearing_faults.speed_check.declared_source == "not_stated"

    @pytest.mark.asyncio
    async def test_a_speed_declared_in_the_companion_file_is_not_stated(
        self, data_dir, stored, point  # noqa: F811
    ):
        # No rpm argument: the speed comes from the "measurement" object of
        # the companion, which wins over the point's nominal speed.
        signal, rpm = _speed_record("deviates")
        stored(signal, _info(None, measurement=_identity(rpm)))
        point(nominal_rpm=1800.0)
        result = await _tool("diagnose_vibration", signal_id="s", bearing_id="6205")
        assert result.parameter_sources["rpm"] == "measurement"
        block = result.bearing_faults.speed_check
        assert block.declared_rpm == rpm == result.rpm
        assert block.status == "deviates"
        assert block.declared_source == "not_stated"

    @pytest.mark.asyncio
    async def test_a_companion_speed_that_the_import_states_a_source_for_reports_it(
        self, data_dir, stored  # noqa: F811
    ):
        signal, rpm = _speed_record("deviates")
        stored(signal, _info(_reference("measured", rpm), measurement=_identity(rpm)))
        result = await _tool("diagnose_vibration", signal_id="s", bearing_id="6205")
        assert result.parameter_sources["rpm"] == "measurement"
        assert result.bearing_faults.speed_check.declared_source == "measured"

    @pytest.mark.asyncio
    async def test_the_nominal_speed_of_the_measurement_point_is_nominal(
        self, data_dir, stored, point  # noqa: F811
    ):
        # No rpm argument and no speed in the companion: the speed used is the
        # point's nominal_rpm.
        signal, rpm = _speed_record("deviates")
        stored(signal, _info(None, measurement=_identity()))
        point(nominal_rpm=rpm, bearing_id="6205")
        result = await _tool("diagnose_vibration", signal_id="s")
        assert result.parameter_sources["rpm"] == "point"
        block = result.bearing_faults.speed_check
        assert block.declared_rpm == rpm == result.rpm
        assert block.status == "deviates"
        assert block.declared_source == "nominal"
        # A nominal speed is not a measured one: no sentence says it was kept.
        assert "stated as measured" not in block.statement

    @pytest.mark.asyncio
    async def test_the_nominal_label_changes_nothing_but_the_block(
        self, data_dir, stored, point  # noqa: F811
    ):
        signal, rpm = _speed_record("deviates")
        stored(signal, _info(None, measurement=_identity()))
        point(nominal_rpm=rpm, bearing_id="6205")
        from_point = await _tool("diagnose_vibration", signal_id="s")
        by_argument = await _tool("diagnose_vibration", signal_id="s", rpm=rpm)
        assert from_point.bearing_faults.speed_check.declared_source == "nominal"
        assert by_argument.bearing_faults.speed_check.declared_source == "not_stated"
        nominal, not_stated = from_point.model_dump(), by_argument.model_dump()
        for dump in (nominal, not_stated):
            # Where the speed came from is the one other difference, and it
            # is the difference the label reports.
            del dump["parameter_sources"]["rpm"]
            del dump["bearing_faults"]["speed_check"]["declared_source"]
        assert _canonical(nominal) == _canonical(not_stated)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "companion_rpm, source, label",
        [(None, "point", "nominal"), (1800.0, "measurement", "not_stated")],
        ids=["point_nominal", "companion"],
    )
    async def test_through_a_loaded_file_and_the_asset_ledger(
        self, data_dir, companion_rpm, source, label  # noqa: F811
    ):
        # The real store and the real ledger: a file whose companion declares
        # a measurement identity, loaded with load_signal's own reader, and a
        # point declared with a nominal speed of 1800 rpm.
        repo = get_repository()
        repo.clear_all()
        try:
            _write_identified_signal(data_dir, "identified", rpm=companion_rpm)
            repo.load_signal("identified.csv")
            _declare_point(nominal_rpm=1800.0)
            result = await _tool("diagnose_vibration", signal_id="identified")
        finally:
            repo.clear_all()
        assert result.rpm == 1800.0
        assert result.parameter_sources["rpm"] == source
        assert result.bearing_faults.speed_check.declared_rpm == 1800.0
        assert result.bearing_faults.speed_check.declared_source == label


# --- The typed model and the texts --------------------------------------------


class TestTypedModel:
    def test_the_nine_fields_carry_the_descriptions_of_the_module_word_for_word(self):
        assert list(BearingSpeedCheck.model_fields) == list(FIELD_DESCRIPTIONS)
        assert len(FIELD_DESCRIPTIONS) == 9
        for name, text in FIELD_DESCRIPTIONS.items():
            assert BearingSpeedCheck.model_fields[name].description == text, name

    def test_every_field_of_the_block_is_required(self):
        assert all(
            field.is_required() for field in BearingSpeedCheck.model_fields.values()
        )

    def test_the_enumerations_are_those_of_the_module(self):
        properties = BearingSpeedCheck.model_json_schema()["properties"]
        assert properties["status"]["enum"] == list(STATUSES)
        assert properties["declared_source"]["enum"] == list(DECLARED_SOURCES)

    @pytest.mark.parametrize("name", [*sorted(SCENARIOS), "too_short"])
    def test_the_model_takes_each_result_of_the_speed_check_unchanged(self, name):
        signal, rpm = _speed_record(name)
        block = check_declared_speed(signal, FS, rpm)
        assert BearingSpeedCheck(**block).model_dump() == block

    def test_the_summary_field_is_optional_and_defaults_to_none(self):
        field = BearingFaultsSummary.model_fields["speed_check"]
        assert field.annotation == Optional[BearingSpeedCheck]
        assert field.default is None
        assert not field.is_required()

    def test_the_two_blocks_follow_the_analyzer_fields_in_this_order(self):
        fields = BearingFaultsSummary.model_fields
        # The unit of the rows' envelope line amplitudes was added after them.
        assert list(fields)[-3:] == [*NEW_BLOCKS, "amplitude_unit"]
        assert NEW_BLOCKS == ["speed_check", "baseline_comparison"]
        assert fields["baseline_comparison"].annotation == (
            Optional[BearingBaselineComparison]
        )
        assert sorted(list(fields)[:-3]) == sorted(ANALYZER_KEYS)

    def test_the_summary_description_says_the_block_is_a_report(self):
        assert BearingFaultsSummary.model_fields["speed_check"].description == (
            "What this recording's own spectrum says about the declared shaft speed "
            "(rpm). A report only: no other field of this result depends on it, and "
            "every frequency is computed for the declared speed. None when the record "
            "cannot be given to this check."
        )

    def test_no_text_of_the_block_holds_a_non_ascii_character(self):
        texts = [f.description for f in BearingSpeedCheck.model_fields.values()]
        texts.append(BearingFaultsSummary.model_fields["speed_check"].description)
        texts.append(TOOL_SENTENCE)
        assert all(text.isascii() for text in texts)

    def test_no_text_of_the_block_holds_a_word_about_the_condition(self):
        texts = [f.description for f in BearingSpeedCheck.model_fields.values()]
        texts.append(BearingFaultsSummary.model_fields["speed_check"].description)
        texts.append(TOOL_SENTENCE)
        for name in (*SCENARIOS, "too_short"):
            signal, rpm = _speed_record(name)
            texts.append(check_declared_speed(signal, FS, rpm)["statement"])
        signal, rpm = _speed_record("deviates")
        texts.append(check_declared_speed(signal, FS, rpm, "measured")["statement"])
        for text in texts:
            lowered = text.lower()
            assert [word for word in FORBIDDEN_WORDS if word in lowered] == [], text


class TestToolTexts:
    def test_the_description_of_the_check_gains_one_sentence(self):
        doc = inspect.getdoc(diagnostics_tools.check_bearing_faults)
        assert " ".join(doc.split()).count(TOOL_SENTENCE) == 1
        assert len(TOOL_SENTENCE) == 115
        # Nothing else in the description names the block.
        assert doc.count("speed_check") == 1

    def test_the_two_blocks_add_at_most_250_characters_to_the_description(self):
        # The sentence of this block and the parameter of the baseline block,
        # counted as the docstring holds them: with the line breaks and the
        # indentation of the lines they add. It is read from the source file:
        # from Python 3.13 the compiler strips that indentation from __doc__.
        source = inspect.getsource(diagnostics_tools.check_bearing_faults)
        doc = ast.get_docstring(ast.parse(source).body[0], clean=False)
        parameter = (
            "\n        baseline_signal_id: Stored baseline record of the same "
            "machine; adds\n            baseline_comparison."
        )
        sentence = (
            " speed_check: what the record's own spectrum shows\n            near the "
            "declared shaft speed; an estimate, not a measured speed."
        )
        assert doc.count(parameter) == 1 and doc.count(sentence) == 1
        assert len(parameter) + len(sentence) <= 250

    def test_the_description_of_the_diagnosis_names_neither_block(self):
        tool = diagnostics_tools.diagnose_vibration
        doc = inspect.getdoc(tool)
        assert "speed_check" not in doc
        assert "baseline_signal_id" not in doc and "baseline_comparison" not in doc
        assert "speed_source" not in inspect.signature(tool).parameters
