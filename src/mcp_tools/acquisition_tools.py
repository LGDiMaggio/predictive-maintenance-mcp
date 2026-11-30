"""MCP tools for signal acquisition and data management (ISO 13374 Block 1).

Logging note
------------
Every tool here takes a ``ctx`` parameter it never uses. That is deliberate,
not leftover: ``tests/fixtures/tool_inventory.json`` pins ``context_kwarg``
per tool, so dropping the parameter would be a protocol-visible change to
the tool surface.

What changed in 0.12.0 is *how* progress is emitted, not whether tools
accept a context. SEP-2577 deprecated the MCP logging capability with no
in-protocol replacement, so narration goes to this module's logger, which
``server.configure_logging`` binds to stderr — stdout is the stdio
transport's JSON-RPC channel. Clients no longer receive progress
notifications; any fact a caller needs is carried by the return value.
"""

import itertools
import logging
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from mcp.server.mcpserver import MCPServer, Context

from .. import config
from ..asset_ledger.service import LOAD_OUTCOME_KEYS, record_measurements
from ..asset_ledger.store import LedgerStore
from ..config import DATA_DIR, get_ledger_dir
from ..signal_acquisition.loaders import SUPPORTED_EXTENSIONS
from ..signal_acquisition.repository import SignalRepository, get_repository
from ..models import StoredSignalInfo
from ..path_safety import gate_import_path, safe_resolve
from ..signal_validation import (
    validate_finite_samples,
    validate_positive_finite,
    validate_sampling_rate,
)
from ._call_origin import NETWORK_FILES_CLOSED, signal_file_access
from ._utils import refusal_boundary

logger = logging.getLogger(__name__)

#: The refusal, under the operator's opt-in, of a file outside the data
#: directory; it names no path.
_NETWORK_FILE_REFUSAL = (
    "This file is not read for a network connection: this server does not "
    "authenticate its clients, so a caller that may be on another machine "
    "reaches only files under the data directory. Pass a path relative to the "
    "data directory (list_signals(scope='disk') shows them), or load the file "
    "over stdio or with the server started on 127.0.0.1 from its command line "
    "and reached directly."
)


def _refuse_network_file_access(ctx: Any, filepath: "str | list[str]") -> None:
    """Refuse a load that may come from another machine: every load, unless
    the operator opted in, and then any path leaving the data directory, first
    on the path's text with no file-system call, then with its links followed
    the way the repository will open it, for the file and for the companion
    read beside it."""
    access = signal_file_access(ctx)
    if access == "all":
        return
    if access == "none":
        raise ValueError(NETWORK_FILES_CLOSED)
    data_dir = config.DATA_DIR
    for raw in [filepath] if isinstance(filepath, str) else filepath:
        try:
            gate_import_path(raw, [data_dir], base=data_dir)
            safe_resolve(data_dir, raw)
            source = Path(data_dir) / raw
            safe_resolve(
                data_dir, str(source.with_name(f"{source.stem}_metadata.json"))
            )
        except (ValueError, OSError, RuntimeError):
            raise ValueError(_NETWORK_FILE_REFUSAL) from None


def _record_in_ledger(repo: SignalRepository, infos: list[dict]) -> list[dict]:
    """Register the loaded signals that declare an identity in the asset ledger.

    Called after the repository insert succeeded, so a ledger failure can
    never undo a load: the service reports it in the outcome instead of
    raising. Returns NEW info dicts (the repository's cached dicts are
    never mutated, so ``get_signal_info`` keeps showing the identity only):
    a signal with an identity block gets a copy of that block extended with
    the outcome fields (``LOAD_OUTCOME_KEYS``); a signal without one is
    returned as is.

    The ledger directory and the data directory are read here, at call
    time (``get_ledger_dir()`` reads the environment; ``config.DATA_DIR`` is
    the module attribute), and passed to the service by argument.
    """
    with_identity = [i for i in infos if isinstance(i.get("measurement"), dict)]
    if not with_identity:
        return infos
    outcomes = record_measurements(
        with_identity,
        repo.get_signal,
        store=LedgerStore(get_ledger_dir()),
        data_dir=config.DATA_DIR,
    )
    by_signal = {outcome["signal_id"]: outcome for outcome in outcomes}
    annotated: list[dict] = []
    for info in infos:
        outcome = by_signal.get(info["signal_id"])
        if outcome is None:
            annotated.append(info)
            continue
        block = dict(info["measurement"])
        block.update({key: outcome[key] for key in LOAD_OUTCOME_KEYS})
        annotated.append({**info, "measurement": block})
        logger.info(
            f"Asset ledger: signal '{info['signal_id']}' -> "
            f"{outcome['asset_id']}/{outcome['measurement_point_id']} "
            f"{outcome['ledger_status']}, snapshot {outcome['snapshot_status']}, "
            f"comparability {outcome['comparability']['grade']}"
        )
    return annotated


#: Process-local sequence for generated test-signal filenames — the Windows
#: clock can return identical timestamps for back-to-back calls, so a
#: monotonic counter guarantees unique filenames (and thus unique ids).
_test_signal_sequence = itertools.count()


# ------------------------------------------------------------------
# TOOLS
# ------------------------------------------------------------------


async def list_signals(
    ctx: Context = None,
    scope: Literal["disk", "memory"] = "disk",
) -> dict[str, Any]:
    """List signal files on disk or signals loaded in the repository.

    scope='disk' (default): files under data/signals/ that load_signal can
    open — use before loading. scope='memory': signals currently cached in
    the in-memory repository with their metadata (signal_id, sampling_rate,
    declared unit) — use to see which signal_ids are available for analysis.

    Args:
        ctx: MCP context. Unused — see this module's docstring on logging.
        scope: 'disk' for loadable files, 'memory' for loaded signal_ids.

    Returns:
        Dict with scope, count, and either 'files' (relative paths, disk)
        or 'signals' (StoredSignalInfo entries, memory).
    """
    if scope == "memory":
        repo = get_repository()
        signals = repo.list_signals()
        logger.info(f"{len(signals)} signal(s) in repository")
        return {
            "scope": "memory",
            "count": len(signals),
            "signals": [
                StoredSignalInfo(**shown_info(s)).model_dump() for s in signals
            ],
        }

    # scope == "disk"
    if signal_file_access(ctx) == "none":
        raise ValueError(NETWORK_FILES_CLOSED)
    files: list[str] = []
    if DATA_DIR.exists():
        for file_path in DATA_DIR.glob("**/*"):
            if file_path.is_file() and file_path.suffix in SUPPORTED_EXTENSIONS:
                rel = file_path.relative_to(DATA_DIR)
                files.append(str(rel).replace("\\", "/"))
    files.sort()
    logger.info(f"{len(files)} signal file(s) on disk")
    return {"scope": "disk", "count": len(files), "files": files}


async def generate_test_signal(
    signal_type: Literal[
        "bearing_fault", "gear_fault", "imbalance", "normal"
    ] = "bearing_fault",
    duration: float = 10.0,
    sampling_rate: float = 10000.0,
    noise_level: float = 0.1,
    random_seed: Optional[int] = None,
    ctx: Context = None,
) -> StoredSignalInfo:
    """Generate a synthetic test signal, save it, and load it into the repository.

    The signal is written to data/signals/ with a timestamped filename and a
    companion _metadata.json declaring sampling_rate and signal_unit='g'
    (synthetic acceleration), then auto-registered in the repository — the
    returned signal_id is immediately usable by every analysis, diagnosis,
    and ISO severity tool with no manual steps.

    Signal content: 'bearing_fault' = 10 Hz impacts modulating a 1 kHz
    carrier; 'gear_fault' = 200 Hz mesh tone + harmonics; 'imbalance' =
    25 Hz (1500 RPM) tone; 'normal' = broadband noise.

    Args:
        signal_type: Synthetic fault pattern to generate.
        duration: Signal duration in seconds (10 s gives 0.1 Hz resolution).
        sampling_rate: Sampling frequency in Hz.
        noise_level: Additive white-noise amplitude.
        random_seed: Seed for reproducible noise (None = non-deterministic).
        ctx: MCP context. Unused — see this module's docstring on logging.

    Returns:
        StoredSignalInfo of the auto-loaded signal (signal_id, declared
        sampling_rate and unit 'g').

    Raises:
        ValueError: If sampling_rate or duration is not a finite number
            above zero, or if the synthesized samples are not all finite
            (a non-finite noise_level). Nothing is written in either case.
    """
    # Checked before synthesis: a zero or negative value would write an empty
    # CSV that the loader then refuses, and NaN or infinity would fail in the
    # sample-count conversion with a message that names neither parameter.
    sampling_rate = validate_sampling_rate(
        sampling_rate, source="the sampling_rate parameter"
    )
    duration = validate_positive_finite(
        duration,
        name="duration",
        source="the duration parameter",
        remedy="pass the signal length in seconds as a positive number",
    )

    logger.info(f"Generating {signal_type} test signal...")

    rng = np.random.default_rng(random_seed)

    # Time parameters: sample k at k / sampling_rate seconds, the rate the
    # companion metadata declares.
    t = np.arange(int(sampling_rate * duration)) / sampling_rate

    # Generate signal based on type
    if signal_type == "bearing_fault":
        # Faulty bearing: periodic impulses + harmonics
        fault_freq = 10.0  # Hz - fault frequency
        carrier_freq = 1000.0  # Hz - carrier frequency

        # Periodic impulses
        impulses = np.zeros_like(t)
        impulse_times = np.arange(0, duration, 1 / fault_freq)
        for imp_time in impulse_times:
            idx = np.argmin(np.abs(t - imp_time))
            impulses[idx] = 1.0

        # Convolution with impulse response
        impulse_response = np.exp(-50 * np.abs(t - t[len(t) // 2]))
        signal_clean = np.convolve(impulses, impulse_response, mode="same")

        # Modulation with carrier
        signal_clean = signal_clean * np.sin(2 * np.pi * carrier_freq * t)

    elif signal_type == "gear_fault":
        # Faulty gear: component at mesh frequency
        mesh_freq = 200.0  # Hz
        signal_clean = np.sin(2 * np.pi * mesh_freq * t)
        # Add harmonics
        signal_clean += 0.5 * np.sin(2 * np.pi * 2 * mesh_freq * t)
        signal_clean += 0.3 * np.sin(2 * np.pi * 3 * mesh_freq * t)

    elif signal_type == "imbalance":
        # Imbalance: 1x RPM component
        rpm = 1500  # RPM
        rotation_freq_hz = rpm / 60.0
        signal_clean = np.sin(2 * np.pi * rotation_freq_hz * t)

    else:  # "normal"
        # Normal signal: broadband noise only
        signal_clean = rng.standard_normal(len(t)) * 0.1

    # Add noise
    noise = rng.standard_normal(len(t)) * noise_level
    signal_data = validate_finite_samples(
        signal_clean + noise,
        source="The synthesized test signal",
        remedy="pass a finite noise_level (the additive white-noise amplitude)",
    )

    # Save the signal with a timestamped filename (consecutive runs never
    # overwrite each other) plus companion metadata so the loaded entry
    # carries a declared rate AND unit — ISO-assessable with no extra steps.
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    seq = next(_test_signal_sequence)
    filename = f"test_{signal_type}_{stamp}-{seq:06d}.csv"
    filepath = DATA_DIR / filename
    pd.DataFrame(signal_data, columns=["amplitude"]).to_csv(
        filepath, index=False, header=False
    )

    metadata = {
        "sampling_rate": sampling_rate,
        "signal_unit": "g",
        "generator": "generate_test_signal",
        "signal_type": signal_type,
        "duration_s": duration,
        "noise_level": noise_level,
        "random_seed": random_seed,
    }
    meta_path = DATA_DIR / f"{filepath.stem}_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Auto-register: the loop closes here — the caller gets a signal_id
    # that every analysis/diagnosis/report tool accepts immediately.
    repo = get_repository()
    info = repo.load_signal(filename)

    logger.info(
        f"Test signal saved as {filename} and loaded as signal_id "
        f"'{info['signal_id']}' ({signal_type}, {duration}s @ "
        f"{sampling_rate:g} Hz, unit 'g')"
    )

    return StoredSignalInfo(**info)


async def load_signal(
    ctx: Context,
    filepath: str | list[str],
    signal_id: Optional[str] = None,
    sampling_rate: Optional[float] = None,
    signal_unit: Optional[Literal["g", "m/s2", "mm/s", "m/s"]] = None,
    overwrite: bool = False,
    sample_format: Optional[Literal["float32", "float64", "int16", "int32"]] = None,
    byte_order: Optional[Literal["little", "big"]] = None,
    n_channels: Optional[int] = None,
    channel_index: Optional[int] = None,
    header_offset: Optional[int] = None,
    scale_factor: Optional[float] = None,
) -> StoredSignalInfo | list[StoredSignalInfo]:
    """Load one signal — or a batch — into the in-memory repository.

    Once loaded, reference the signal by its signal_id in every analysis,
    diagnosis, report, and prognostics tool (the load -> analyze ->
    diagnose -> report flow uses signal_id as the single handle).

    Ledger side effect: when the file's companion declares a "measurement"
    object, the load also attempts to record the measurement in the local
    append-only asset ledger. Loading and recording succeed separately: the
    returned measurement.ledger_status reports the outcome ('recorded',
    'superseded', 'already_recorded', or 'not_recorded' with a reason), and
    a ledger problem never fails the load. Details under "Asset ledger"
    below.

    Batch form: pass a LIST of file paths (e.g. for training sets). The
    batch is fail-fast and atomic — all paths and derived ids are
    validated up front, and on the first problem ONE error names the
    offending entries and nothing is loaded. One declared sampling_rate/
    signal_unit applies to all files; per-file metadata wins only when
    the parameter is omitted. Custom signal_id is not allowed for a
    batch (ids derive from each file's relative path).

    signal_id default: the path relative to data/signals/ with separators
    replaced by underscores — 'site_a/run_1.csv' loads as
    'site_a_run_1', so same-named files in different folders
    never collide silently. Re-loading a path whose id already exists is
    an explicit error unless overwrite=True.

    Text files (.csv/.txt): the first column is read. One leading header
    row (a non-numeric first field followed only by numbers) is left out
    and reported under text_header; its text sets no unit, rate or
    channel. Any other text row (a units row, a preamble) is refused and
    points to inspect_signal_file.

    Signal unit discipline: ISO 20816-3 severity verdicts require a
    DECLARED unit — either via this parameter or a 'signal_unit' field in
    the companion _metadata.json (explicit parameter wins). Units are
    never guessed from signal amplitude; without a declared unit the ISO
    severity block is refused with a structured reason and remedy.

    Raw binary files (.bin/.raw/.dat): a headerless raw waveform loads
    only with a declared decode contract — sample_format AND
    sampling_rate are REQUIRED, either as explicit parameters here or as
    fields of the companion <stem>_metadata.json next to the file
    (explicit parameter wins). The other raw parameters carry documented
    defaults, applied by the repository after that merge: byte_order
    'little', n_channels 1, channel_index 0, header_offset 0, no
    scale_factor. Integer sample formats (int16/int32) decode to raw ADC
    counts — declare scale_factor to convert counts into the declared
    physical unit (there is no implicit normalization). In a batch the
    raw parameters broadcast to ALL files, exactly like sampling_rate.
    Declaring raw parameters for a self-describing format (.csv, .npy,
    ...) is refused as a contradiction. With n_channels > 1 each load
    extracts ONE channel and the DERIVED id gains a _ch<channel_index>
    suffix; an explicit signal_id is used verbatim — no suffix applies.

    Args:
        ctx: MCP context. Unused — see this module's docstring on logging.
        filepath: Filename relative to data/signals/ or absolute path —
            or a list of such paths for an atomic batch load.
        signal_id: Custom ID (single-file loads only; default derives
            from the relative path).
        sampling_rate: Sampling rate in Hz (overrides metadata file).
            Required for raw binary files (here or in the companion).
        signal_unit: Declared signal unit — 'g' or 'm/s2' (acceleration),
            'mm/s' or 'm/s' (velocity). Overrides the metadata file.
        overwrite: Replace existing entries on signal_id collision
            instead of raising.
        sample_format: Raw files only — declared sample dtype ('float32',
            'float64', 'int16', 'int32'). REQUIRED for .bin/.raw/.dat
            (here or in the companion metadata).
        byte_order: Raw files only — declared endianness ('little' or
            'big'); documented default 'little'.
        n_channels: Raw files only — interleaved channel count in the
            file; documented default 1.
        channel_index: Raw files only — 0-based channel to extract;
            documented default 0.
        header_offset: Raw files only — bytes to skip before the first
            sample; documented default 0.
        scale_factor: Raw files only — optional multiplier applied after
            decoding (e.g. ADC counts -> physical unit); default: no
            scaling.

    Asset ledger: a file whose companion declares a "measurement" object
    (asset_id, measurement_point_id, acquired_at, ...) is also RECORDED in
    the local append-only asset ledger after the load, and its health
    snapshot is derived and appended; the returned measurement block
    carries the outcome (ledger_status, snapshot_status, changed keys of a
    corrected declaration, comparability against the declared point,
    missing snapshot blocks with their remedy). A ledger problem never
    fails the load: it is reported as ledger_status 'not_recorded' with
    the reason, and re-loading the file is a safe retry. Re-loading the
    same file with the same declaration appends nothing
    ('already_recorded'); a corrected companion supersedes the previous
    declaration ('superseded') and the history keeps both.

    Returns:
        StoredSignalInfo for a single load; a list of StoredSignalInfo
        (input order) for a batch. Raw loads record the effective decode
        parameters under raw_format; loads with an asset identity carry
        the ledger outcome in the measurement block (see StoredSignalInfo).

    Raises:
        ValueError: If signal_unit is invalid, the signal data cannot be
            loaded, a signal_id collides without overwrite=True, a batch
            contains any invalid entry (nothing is loaded), a raw binary
            file is missing a required declaration (ONE message names
            everything missing plus both remedies), or raw parameters
            are declared for a self-describing format.
    """
    _refuse_network_file_access(ctx, filepath)
    repo = get_repository()

    if isinstance(filepath, list):
        if signal_id is not None:
            raise ValueError(
                "signal_id cannot be combined with a batch load — batch ids "
                "derive from each file's relative path. Load files "
                "individually to assign custom ids."
            )
        infos = repo.load_signals(
            filepath,
            sampling_rate=sampling_rate,
            signal_unit=signal_unit,
            overwrite=overwrite,
            sample_format=sample_format,
            byte_order=byte_order,
            n_channels=n_channels,
            channel_index=channel_index,
            header_offset=header_offset,
            scale_factor=scale_factor,
        )
        ids = [i["signal_id"] for i in infos]
        logger.info(f"Loaded {len(infos)} signals: {ids}")
        undeclared = [i["signal_id"] for i in infos if not i.get("signal_unit")]
        if undeclared:
            logger.info(
                f"Signal unit not declared for {undeclared} — ISO "
                f"severity verdicts will be refused for these until "
                f"the unit is declared."
            )
        return [StoredSignalInfo(**i) for i in _record_in_ledger(repo, infos)]

    info = repo.load_signal(
        filepath,
        signal_id=signal_id,
        sampling_rate=sampling_rate,
        signal_unit=signal_unit,
        overwrite=overwrite,
        sample_format=sample_format,
        byte_order=byte_order,
        n_channels=n_channels,
        channel_index=channel_index,
        header_offset=header_offset,
        scale_factor=scale_factor,
    )
    logger.info(
        f"Loaded signal '{info['signal_id']}': {info['num_samples']} samples, {info['size_bytes'] / 1024:.1f} KB"
    )
    if info.get("signal_unit"):
        logger.info(f"Signal unit: '{info['signal_unit']}' (declared)")
    else:
        logger.info(
            "Signal unit: not declared — ISO severity verdicts will be "
            "refused until the unit is declared "
            "(load_signal(signal_unit=...) or metadata 'signal_unit')."
        )
    return StoredSignalInfo(**_record_in_ledger(repo, [info])[0])


async def get_signal_info(ctx: Context, signal_id: str) -> StoredSignalInfo:
    """Get metadata for a stored signal without loading the full array.

    Includes the COMPLETE companion-metadata dict (source_metadata: rpm/
    shaft_speed, reference frequencies, ...) alongside the repository
    fields (sampling_rate, declared signal_unit, shape, timestamps).

    Args:
        ctx: MCP context. Unused — see this module's docstring on logging.
        signal_id: ID of a signal previously loaded via load_signal.

    Returns:
        StoredSignalInfo with source_metadata populated from the companion
        _metadata.json (empty dict when the file has none).

    Raises:
        ValueError: If the signal_id is not in the repository.
    """
    repo = get_repository()
    try:
        info = repo.get_signal_info(signal_id)
    except KeyError as exc:
        raise ValueError(str(exc.args[0])) from None
    return StoredSignalInfo(**shown_info(info))


def shown_info(info: dict) -> dict:
    """The info as a client sees it: an imported signal's file path is file
    text, so its ``filepath`` names the import and column instead (the
    import provenance carries the column label as file text)."""
    provenance = info.get("import_provenance")
    if not provenance:
        return info
    return {
        **info,
        "filepath": (
            f"import {str(provenance.get('import_id', ''))[:12]} column "
            f"{provenance.get('column')}"
        ),
    }


async def clear_signals(
    ctx: Context, signal_id: Optional[str] = None
) -> dict[str, Any]:
    """Remove one signal — or all signals — from the in-memory repository.

    Memory only; the asset ledger on disk is untouched. A measurement
    recorded at load time stays in its asset's history, and re-loading the
    file later is recognized as the same measurement.

    Args:
        ctx: MCP context. Unused — see this module's docstring on logging.
        signal_id: ID to remove; None (default) clears the whole cache.

    Returns:
        Dict with cleared_count, plus signal_id and status ('removed' or
        'not_found') for single-signal calls.
    """
    repo = get_repository()
    if signal_id is None:
        count = repo.clear_all()
        logger.info(f"Cleared {count} signal(s) from repository")
        return {"cleared_count": count}

    removed = repo.clear_signal(signal_id)
    status = "removed" if removed else "not_found"
    logger.info(f"Signal '{signal_id}': {status}")
    return {
        "signal_id": signal_id,
        "status": status,
        "cleared_count": 1 if removed else 0,
    }


def register(mcp: MCPServer) -> None:
    """Register acquisition tools on the given MCPServer instance."""
    mcp.tool()(refusal_boundary(list_signals))
    mcp.tool()(refusal_boundary(generate_test_signal))
    mcp.tool()(refusal_boundary(load_signal))
    mcp.tool()(refusal_boundary(get_signal_info))
    mcp.tool()(refusal_boundary(clear_signals))
