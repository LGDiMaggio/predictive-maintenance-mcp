"""MCP tools for the asset health ledger (ISO 13374 Block 3, change over time).

Four tools over the local append-only asset ledger: declare the context of
a measurement point, declare which measurements are its healthy baseline,
read the history of an asset (or the index of the assets) and assess the
change of a point against its reference. Every tool resolves the ledger
directory at call time (``LedgerStore(get_ledger_dir())``) and the data
directory as ``config.DATA_DIR``, and hands both to the service by
argument; nothing here computes a snapshot or reads a signal file.

Misuse (invalid ids, out-of-range limits, empty declarer, an id of another
point) raises ``ValueError`` naming the problem and the remedy; legitimate
negative outcomes (unknown asset or point, insufficient history, no
homogeneous lineage) are typed results discriminated by ``status``.

Logging note
------------
Every tool here takes a ``ctx`` parameter it never uses. That is deliberate,
not leftover: ``tests/fixtures/tool_inventory.json`` pins ``context_kwarg``
per tool, so dropping the parameter would be a protocol-visible change to
the tool surface.

What changed in 0.12.0 is *how* progress is emitted, not whether tools
accept a context. SEP-2577 deprecated the MCP logging capability with no
in-protocol replacement, so narration goes to this module's logger, which
``server.configure_logging`` binds to stderr (stdout is the stdio
transport's JSON-RPC channel). Clients no longer receive progress
notifications; any fact a caller needs is carried by the return value.
"""

import logging
from functools import partial
from typing import Any, Literal, Optional

import anyio

from mcp.server.mcpserver import MCPServer, Context

from .. import config
from ..asset_ledger import service as ledger_service
from ..asset_ledger.assessment import (
    MIN_REFERENCE_MEASUREMENTS,
    AssessmentParams,
    ReprocessCoupling,
    assess_change,
    validate_params,
)
from ..asset_ledger.store import LedgerStore
from ..config import get_ledger_dir
from ..models import (
    AssetChangeAssessment,
    AssetHistoryResult,
    BaselineDeclarationResult,
    MeasurementPointDeclarationResult,
)
from ..signal_acquisition.measurement import validate_ledger_id
from ._call_origin import NETWORK_FILES_CLOSED, signal_file_access
from ._utils import OptionalText, refusal_boundary

logger = logging.getLogger(__name__)

#: Ledgers read (and assets listed) at most by the index form of
#: ``get_asset_history``; the ids beyond it are counted, never read.
MAX_INDEX_ASSETS = 50

#: Upper bound of ``max_measurements`` in ``get_asset_history``.
MAX_HISTORY_MEASUREMENTS = 200

#: Upper bound of ``last_k`` in ``assess_asset_change`` (the slots listed
#: for drill-down and scanned for bearing evidence).
MAX_LAST_K = 50

#: Upper bound of ``reference_measurements`` in ``assess_asset_change``.
MAX_REFERENCE_MEASUREMENTS = 100


def _check_range(name: str, value: object, low: int, high: int) -> int:
    """Refuse a limit outside ``[low, high]`` naming both bounds."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not low <= value <= high
    ):
        raise ValueError(
            f"{name} must be an integer between {low} and {high}, got {value!r}; "
            f"pass a value in that range."
        )
    return value


# ------------------------------------------------------------------
# TOOLS
# ------------------------------------------------------------------


async def declare_measurement_point(
    ctx: Context,
    asset_id: str,
    measurement_point_id: str,
    bearing_id: OptionalText = None,
    fault_orders: Optional[dict[str, float]] = None,
    machine_group: Optional[Literal[1, 2]] = None,
    support_type: Optional[Literal["rigid", "flexible"]] = None,
    machine_power_kw: Optional[float] = None,
    expected_signal_unit: Optional[Literal["g", "m/s2", "mm/s", "m/s"]] = None,
    expected_sensor_id: OptionalText = None,
    expected_direction: Optional[
        Literal["horizontal", "vertical", "axial", "x", "y", "z"]
    ] = None,
    nominal_rpm: Optional[float] = None,
    declared_by: OptionalText = None,
    note: OptionalText = None,
) -> MeasurementPointDeclarationResult:
    """Declare the context of a measurement point in the local asset ledger.

    The declaration is what the health snapshots and diagnose_vibration
    default to for every measurement of the point: the bearing at the
    point (bearing_id from the verified catalog, or fault_orders as
    multiples of the shaft frequency: BPFO, BPFI, BSF, FTF), the design
    speed nominal_rpm (distinct from the rpm a measurement declares, which
    wins when present), the ISO 20816-3 machine_group and support_type
    (undeclared means no ISO block, never a silent default), the rated
    power, and what the point expects of its measurements: signal unit,
    sensor and direction (a measurement contradicting them is excluded
    from the trend, one omitting them is qualified).

    Versioned per point: a re-declaration that changes nothing appends
    nothing and returns the current version; one that changes a value
    appends the next version and reports the changed keys. Measurements
    without a snapshot computed with the current context are counted in
    measurements_with_stale_context (a note-only change makes nothing
    stale), and remedy is the exact assess_asset_change(..., reprocess=True)
    call when the checks re-processing reads from the ledger find one a
    call can act on; the message counts the others by reason. That call
    starts a new re-processing sequence, and a named call is an attempt,
    not a promise that it succeeds: while the reprocess block gives a
    next_call, make exactly that call; when it gives none, read
    sequence_state and report the measurements under needs_action. A new
    sequence attempts again the failures only an attempt finds.

    Args:
        ctx: MCP context. Unused, see this module's docstring on logging.
        asset_id: The asset (letters, digits, '_', '-', '.', starting with
            a letter or digit; case-sensitive).
        measurement_point_id: The point on the asset (same grammar).
        bearing_id: Catalog designation of the bearing at the point.
        fault_orders: {label: order} with labels BPFO, BPFI, BSF, FTF and
            orders in multiples of the shaft frequency (e.g. BPFO 3.58).
        machine_group: ISO 20816-3 group, 1 (large) or 2 (medium).
        support_type: 'rigid' or 'flexible'.
        machine_power_kw: Rated power in kW (positive).
        expected_signal_unit: Unit the point's measurements are expected in.
        expected_sensor_id: Sensor expected at the point (free text, at
            most 200 characters, one line).
        expected_direction: Expected measurement direction.
        nominal_rpm: Design speed of the point in rev/min (positive).
        declared_by: Who declares (free text, at most 200 characters).
        note: Free-text note (at most 200 characters, one line).

    Returns:
        MeasurementPointDeclarationResult with the version, whether an
        event was appended, the changed keys, the stale-snapshot count and
        remedy, the recorded declaration and a summary message.

    Raises:
        ValueError: Invalid ids, a value outside its vocabulary, a
            non-positive number, free text over the limit or with control
            characters (one message names every problem), or a ledger
            that cannot be read or written.
    """
    result = ledger_service.declare_measurement_point(
        store=LedgerStore(get_ledger_dir()),
        asset_id=asset_id,
        measurement_point_id=measurement_point_id,
        bearing_id=bearing_id,
        fault_orders=fault_orders,
        machine_group=machine_group,
        support_type=support_type,
        machine_power_kw=machine_power_kw,
        expected_signal_unit=expected_signal_unit,
        expected_sensor_id=expected_sensor_id,
        expected_direction=expected_direction,
        nominal_rpm=nominal_rpm,
        declared_by=declared_by,
        note=note,
    )
    logger.info(result["message"])
    return MeasurementPointDeclarationResult(
        asset_id=result["asset_id"],
        measurement_point_id=result["measurement_point_id"],
        declaration_version=result["declaration_version"],
        appended=result["appended"],
        changed=result["changed"],
        previous_version=result["previous_version"],
        measurements_with_stale_context=result["measurements_with_stale_context"],
        remedy=result["remedy"],
        declaration=result["declaration"],
        event_id=result["event_id"],
        bearing_in_catalog=result["bearing_in_catalog"],
        message=result["message"],
    )


async def declare_healthy_baseline(
    ctx: Context,
    asset_id: str,
    measurement_point_id: str,
    measurement_ids: list[str],
    declared_by: str,
    note: OptionalText = None,
) -> BaselineDeclarationResult:
    """Declare which recorded measurements are the healthy reference of a point.

    Until a baseline is declared, assess_asset_change compares against the
    first comparable acquisitions of the point and says so
    (health_declared False); a declared baseline is the only reference
    reported as declared healthy, and every assessment cites declared_by,
    the date and the note verbatim. The ids come from load_signal or
    get_asset_history (measurement_id); every member must be a recorded
    measurement of THIS point, comparable or qualified against the point's
    current declaration and against the other members (a contradicting
    unit, direction or speed is refused with the reason), and no two may
    share an acquisition slot. At least 3 members. An empty
    measurement_ids withdraws the active baseline and requires a note;
    later assessments fall back to the automatic window and name the
    withdrawal. Each member records the declaration versions it was
    validated against, so a later re-declaration excludes it with a
    qualification instead of silently changing the reference.

    Args:
        ctx: MCP context. Unused, see this module's docstring on logging.
        asset_id: The asset (ledger id).
        measurement_point_id: The point (ledger id).
        measurement_ids: measurement_id values of the members (at least 3,
            at most 100), or an empty list to withdraw.
        declared_by: Who declares (required, free text, at most 200
            characters, one line); quoted verbatim in later assessments.
        note: Free-text note (at most 200 characters); required for a
            withdrawal.

    Returns:
        BaselineDeclarationResult with the baseline_id, the members with
        their recorded versions, the superseded baseline and a summary.

    Raises:
        ValueError: Invalid ids or free text, an empty declared_by, an
            asset without a ledger (naming the known assets), an id that is
            not a measurement of the point (naming the valid ids), fewer
            than 3 members, two members in one acquisition slot, a member
            that is not comparable (naming the reason), a withdrawal
            without a note or without an active baseline, or a ledger that
            cannot be read or written.
    """
    result = ledger_service.declare_healthy_baseline(
        store=LedgerStore(get_ledger_dir()),
        asset_id=asset_id,
        measurement_point_id=measurement_point_id,
        measurement_ids=measurement_ids,
        declared_by=declared_by,
        note=note,
    )
    logger.info(result["message"])
    return BaselineDeclarationResult(
        asset_id=result["asset_id"],
        measurement_point_id=result["measurement_point_id"],
        baseline_id=result["baseline_id"],
        measurement_ids=result["measurement_ids"],
        members=result["members"],
        declared_by=result["declared_by"],
        note=result["note"],
        declared_at=result["declared_at"],
        superseded_baseline_id=result["superseded_baseline_id"],
        withdrawn=result["withdrawn"],
        event_id=result["event_id"],
        message=result["message"],
    )


async def get_asset_history(
    ctx: Context,
    asset_id: Optional[str] = None,
    measurement_point_id: Optional[str] = None,
    max_measurements: int = 20,
) -> AssetHistoryResult:
    """Read the asset ledger: the index of the assets, or one asset's history.

    Without asset_id (the index): every asset the ledger directory lists,
    at most 50, each with its points (measurement counts, first and last
    acquired_at, latest processing lineage, whether a baseline is
    declared, declaration version), event count, ledger size and
    integrity counters; truncated says whether more assets exist. With
    asset_id: that asset's history read from its ledger alone, the last
    max_measurements measurements newest first (identity, acquired_at,
    signal_id, file location, declaration version, lineages, a preview of
    the indicators of the last snapshot recorded, comparability grade and
    codes against the point, and acquisition_completeness: whether the import
    behind the current declaration leaves out rows that could be part of the
    acquisition, or null when no result is recorded), the point declarations
    and baselines with their history, the measurements re-attributed to
    another asset, and the integrity block. measurement_point_id restricts the
    history to one
    point and needs asset_id. An unknown asset or point is a typed
    'not_found' naming the known ids, not an exception. After a declaration
    was changed and restored, the preview can still show the snapshot of
    the declaration in between; assess_asset_change scores the snapshot of
    the current declarations.

    Args:
        ctx: MCP context. Unused, see this module's docstring on logging.
        asset_id: The asset (ledger id), or None for the index.
        measurement_point_id: Restrict to one point of the asset, or None.
        max_measurements: Measurements listed at most (1 to 200), newest
            first.

    Returns:
        AssetHistoryResult with status 'index', 'found' or 'not_found'.

    Raises:
        ValueError: measurement_point_id without asset_id, an invalid id,
            max_measurements outside 1..200, or a ledger that cannot be
            read.
    """
    if asset_id is None and measurement_point_id is not None:
        raise ValueError(
            "measurement_point_id needs an asset_id: a point is identified within "
            "its asset. Pass asset_id (call get_asset_history() with no arguments "
            "to list the assets and their points)."
        )
    limit = _check_range(
        "max_measurements", max_measurements, 1, MAX_HISTORY_MEASUREMENTS
    )
    store = LedgerStore(get_ledger_dir())

    if asset_id is None:
        index = ledger_service.asset_index(store, max_assets=MAX_INDEX_ASSETS)
        listed = [str(entry["asset_id"]) for entry in index["assets"]]
        message = (
            f"{index['asset_count']} asset(s) in the ledger, {len(listed)} listed"
            + (
                f" (the first {MAX_INDEX_ASSETS}; pass asset_id to read one beyond)"
                if index["truncated"]
                else ""
            )
            + "."
        )
        logger.info(message)
        return AssetHistoryResult(
            status="index",
            assets=index["assets"],
            asset=None,
            known_assets=listed,
            known_points=[],
            suggestion=None,
            truncated=bool(index["truncated"]),
            message=message,
        )

    validate_ledger_id(asset_id, kind="asset_id")
    if measurement_point_id is not None:
        validate_ledger_id(measurement_point_id, kind="measurement_point_id")
    history = ledger_service.asset_history(
        store,
        asset_id,
        measurement_point_id=measurement_point_id,
        max_measurements=limit,
    )
    if history is None:
        known = store.list_assets()
        message = f"Asset {asset_id!r} has no ledger; known assets: {known or 'none'}."
        logger.info(message)
        return AssetHistoryResult(
            status="not_found",
            assets=[],
            asset=None,
            known_assets=known,
            known_points=[],
            suggestion=(
                "Use one of the known assets, or load a measurement whose companion "
                f'declares "asset_id": "{asset_id}".'
            ),
            truncated=False,
            message=message,
        )
    known_points = [str(point) for point in history["known_points"]]
    if not history["point_found"]:
        message = (
            f"Measurement point {measurement_point_id!r} is not declared for asset "
            f"{asset_id!r} and no measurement names it; known points: "
            f"{known_points or 'none'}."
        )
        logger.info(message)
        return AssetHistoryResult(
            status="not_found",
            assets=[],
            asset=None,
            known_assets=[],
            known_points=known_points,
            suggestion=(
                "Use one of the known points, declare the point via "
                "declare_measurement_point, or load a measurement whose companion "
                f'declares "measurement_point_id": "{measurement_point_id}".'
            ),
            truncated=False,
            message=message,
        )
    listed_count = len(history["measurements"])
    message = (
        f"Asset {asset_id!r}: {history['event_count']} ledger event(s), "
        f"{history['summary']['measurement_count']} recorded measurement(s) over "
        f"{history['summary']['point_count']} point(s); {listed_count} of "
        f"{history['measurement_count']} listed newest first"
        + (f" for point {measurement_point_id!r}" if measurement_point_id else "")
        + "."
    )
    logger.info(message)
    return AssetHistoryResult(
        status="found",
        assets=[],
        asset=history,
        known_assets=[],
        known_points=known_points,
        suggestion=None,
        truncated=bool(history["truncated"]),
        message=message,
    )


async def assess_asset_change(
    ctx: Context,
    asset_id: str,
    measurement_point_id: str,
    acquired_since: Optional[str] = None,
    acquired_until: Optional[str] = None,
    last_k: int = 5,
    reference_measurements: int = 10,
    reprocess: bool = False,
    reprocess_cursor: Optional[str] = None,
) -> AssetChangeAssessment:
    """Assess the change of one measurement point against its reference.

    The reference is the active declared baseline (health_declared True), else the first
    reference_measurements comparable acquisitions: a relative comparison whose health
    is not declared.

    Each amplitude indicator (rms, peak, 1x, ISO velocity, envelope amplitude at each
    tested bearing line) gets a band of mean plus or minus max(3 sigma, 25 percent);
    later acquisitions are classified no_change, isolated_episode,
    unconfirmed_single_acquisition or persistent_change, with the criterion. A drift
    alone never makes a change persistent. The verdict is the most severe of rms, peak,
    1x, ISO velocity and the classified bearing evidence; envelope indicators are
    context only.

    Bearing evidence counts only when its state is supported and its envelope amplitude
    is above the band. An acquisition whose sampling rate or duration differs from the
    reference by more than 1 percent, or is not recorded, is listed in
    observed.capture_comparison; its bearing evidence is unknown. present_in_last_k and
    latest_evidence_strength are the raw presence and per-check grade; neither is the
    classification. For reference_relative evidence quote relative_present_in_last_k of
    relative_k; a no_change classification is not evidence that the bearing is free of
    defects. For legacy and unavailable evidence quote the criterion: it is not
    classified, never absent, and never evidence of no fault or of no change; a legacy
    presence or grade, recorded by an earlier algorithm, is never current evidence for a
    fault type. A persistent_change driven by an evidence_<label> indicator is supported
    bearing evidence above the reference band in the acquisitions its criterion counts,
    not a confirmed fault.

    Comparability qualifications are all reported and non-comparable acquisitions
    listed. At most one suggested_verification, never a list of actions. When
    stale_context is above 0 the classification is provisional: say so.

    Snapshots compare only on one lineage; otherwise the status is
    processing_not_homogeneous, nothing is classified, and the remedy names this call or
    the actions that close the gap. reprocess=True runs one call of a sequence: at most
    10 attempts, 500 file checks and 50 failures; a failure writes nothing. A call
    without reprocess_cursor starts a new re-processing sequence, including the call a
    message, a remedy or a declaration names: start one only when no sequence of the
    point has ended in this conversation, after the user took an action a sequence
    listed, after a load or a declaration changed the point, once after an environment
    fix, or when the user asks to list the blocked measurements again; a named call is
    an attempt, not a promise. While the reprocess block gives a next_call, make exactly
    that call. Without one, sequence_state 'complete' means every stale acquisition slot
    has a current snapshot; 'exhausted' means the measurements under needs_action stay
    stale: report them grouped by action and ask the user before any action that is
    theirs. A new sequence attempts again the failures only an attempt finds.

    Args:
        asset_id: The asset (ledger id).
        measurement_point_id: The point (ledger id).
        acquired_since: ISO 8601 lower bound of the assessed acquisitions, or None.
        acquired_until: ISO 8601 upper bound, or None.
        last_k: Acquisitions listed and scanned for bearing evidence (1 to 50).
        reference_measurements: Automatic reference size, without a baseline (3 to 100).
        reprocess: Run one re-processing call first.
        reprocess_cursor: The token of a next_call: pass it exactly, with
            reprocess=True.

    Returns:
        AssetChangeAssessment with status 'assessed', 'not_found',
            'insufficient_history' or 'processing_not_homogeneous'.
    """
    validate_ledger_id(asset_id, kind="asset_id")
    validate_ledger_id(measurement_point_id, kind="measurement_point_id")
    _check_range("last_k", last_k, 1, MAX_LAST_K)
    _check_range(
        "reference_measurements",
        reference_measurements,
        MIN_REFERENCE_MEASUREMENTS,
        MAX_REFERENCE_MEASUREMENTS,
    )
    params = AssessmentParams(
        reference_measurements=reference_measurements,
        last_k=last_k,
        acquired_since=acquired_since,
        acquired_until=acquired_until,
    )
    validate_params(params)
    if reprocess_cursor is not None:
        if not reprocess:
            raise ValueError(
                "reprocess_cursor continues a re-processing sequence and needs "
                "reprocess=True; pass the token exactly as next_call gives it, "
                "with reprocess=True, or leave reprocess_cursor out to start a new "
                "sequence."
            )
        ledger_service.parse_reprocess_cursor(reprocess_cursor)
    store = LedgerStore(get_ledger_dir())

    reprocess_block: Optional[dict[str, Any]] = None
    coupling: Optional[ReprocessCoupling] = None
    if reprocess:
        # Re-processing reads recorded signal files: none for a caller that
        # may be on another machine, unless the operator opted in, and then
        # the data directory only.
        access = signal_file_access(ctx)
        if access == "none":
            raise ValueError(NETWORK_FILES_CLOSED)
        data_dir_only = access == "data_dir"
        try:
            import_roots = None if data_dir_only else config.get_import_roots()
        except ValueError as exc:
            # Imported measurements are then read under the data directory
            # only; every other measurement re-processes as before.
            logger.warning("%s", exc)
            import_roots = None
        # Re-processing decodes recorded files (an imported text file can take
        # seconds), so it runs on a worker thread: other tools keep answering.
        reprocess_block, coupling = await anyio.to_thread.run_sync(
            partial(
                ledger_service.reprocess_for_assessment,
                asset_id,
                measurement_point_id,
                store=store,
                data_dir=config.DATA_DIR,
                params=params,
                cursor=reprocess_cursor,
                import_roots=import_roots,
                data_dir_only=data_dir_only,
            )
        )
        logger.info(reprocess_block["message"])

    verdict = assess_change(
        store.read_view(asset_id),
        asset_id,
        measurement_point_id,
        params=params,
        known_assets=store.list_assets(),
        reprocess=coupling,
    )
    logger.info(
        "Change assessment of %s/%s: %s",
        asset_id,
        measurement_point_id,
        verdict["status"],
    )
    return AssetChangeAssessment(
        status=verdict["status"],
        asset_id=asset_id,
        measurement_point_id=measurement_point_id,
        reference=verdict.get("reference"),
        lineage=verdict.get("lineage"),
        observed=verdict.get("observed"),
        derived=verdict.get("derived"),
        assessed=verdict.get("assessed"),
        comparability=verdict.get("comparability"),
        suggested_verification=verdict.get("suggested_verification"),
        remedy=verdict.get("remedy"),
        suggestion=verdict.get("suggestion"),
        known_assets=list(verdict.get("known_assets") or []),
        known_points=list(verdict.get("known_points") or []),
        available=verdict.get("available"),
        required=verdict.get("required"),
        lineages=verdict.get("lineages"),
        evaluated_slots=verdict.get("evaluated_slots"),
        missing_for_current=verdict.get("missing_for_current"),
        current_processing_id=verdict.get("current_processing_id"),
        reprocess=reprocess_block,
        message=str(verdict["message"]),
    )


def register(mcp: MCPServer) -> None:
    """Register the asset health ledger tools on *mcp*."""
    mcp.tool()(refusal_boundary(declare_measurement_point))
    mcp.tool()(refusal_boundary(declare_healthy_baseline))
    mcp.tool()(refusal_boundary(get_asset_history))
    mcp.tool()(refusal_boundary(assess_asset_change))
