"""MCP tools for diagnostics, anomaly detection, and documentation (ISO 13374 Blocks 3-4).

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

import decimal
import logging
import math
import json
import numbers
import pickle
from typing import Annotated, Any, Literal, NamedTuple, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from mcp.server.mcpserver import MCPServer, Context
from pydantic import Field, ValidationError

from ..asset_ledger.service import resolve_point_context
from ..asset_ledger.snapshot import (
    expected_frequencies as _expected_frequencies,
    resolve_context as _resolve_declared_context,
)
from ..asset_ledger.store import LedgerStore
from ..asset_ledger.assessment import AssessmentParams, assess_change
from ..asset_ledger.history_summary import (
    STATUS_NO_MEASUREMENT_POINT,
    STATUS_UNAVAILABLE,
    UNEXPECTED_ERROR_REASON,
    not_assessed_block,
    summarize_assessment,
)
from ..config import MODELS_DIR, RESOURCES_DIR, get_ledger_dir
from ..models import (
    AnomalyModelResult,
    AnomalyPredictionResult,
    BearingBaselineComparison,
    BearingCatalogMiss,
    BearingCheckOutcome,
    BearingFaultCheckResult,
    BearingFaultsSummary,
    VibrationSeverityResult,
    ISOSeverityRefusal,
    DiagnosisAssetHistory,
    DiagnosisParameterSource,
    DiagnosisResult,
    ShaftDetail,
    ShaftDirection,
    ShaftFaultEvidenceResult,
    ShaftParameterSource,
    StoredSignalInfo,
)
from ..document_reader import (
    calculate_bearing_frequencies,
    extract_machine_specs,
    extract_text_from_pdf,
    lookup_bearing_in_catalog,
)
from ..diagnostics.bearing_catalog import (
    list_catalog_bearings as _list_catalog,
)
from ..diagnostics.bearing_analyzer import (
    check_all_bearing_faults as _check_all_faults,
    check_bearing_faults_from_geometry as _check_geometry_faults,
    check_frequency_set as _check_frequency_set,
    designation_with_geometry_message,
    incomplete_geometry_message,
)
from ..diagnostics.bearing_claims import acquisition_eligibility_from_companion
from ..diagnostics.baseline_lines import (
    Recording as _BaselineRecording,
    compare_with_baseline as _compare_with_baseline,
    significant_lines as _significant_lines,
)
from ..diagnostics.shaft_fault_evidence import (
    MAX_CHANNELS as _SHAFT_MAX_CHANNELS,
    assess_shaft_fault_evidence as _assess_shaft_fault_evidence,
    with_detail as _shaft_with_detail,
)
from ..diagnostics.shaft_orders import (
    DEFAULT_MAX_ORDER as _SHAFT_DEFAULT_MAX_ORDER,
    DEFAULT_SPEED_TOLERANCE_PCT as _SHAFT_DEFAULT_TOLERANCE,
)
from ..diagnostics.speed_check import speed_check_block as _speed_check_block
from ..diagnostics.iso20816 import (
    assess_severity_raw,
    classify_zone,
    describe_zone,
    check_power_scope,
    severity_limits,
)
from ..decision_support.alerts import check_custom_alert as _check_custom_alert
from ..decision_support.anomaly_labels import health_label
from ..decision_support.diagnosis_pipeline import (
    EARLIER_VERSION,
    FEATURE_VERSION_MISMATCH,
    HASH_MISMATCH,
    NOT_LOADABLE,
    ModelNotLoadable,
    SavedModelCheck,
    build_model_manifest,
    check_saved_model,
    content_sha256,
    diagnose_vibration as _diagnose_vibration,
    installed_library_versions,
    library_version_differences,
    load_checked_model,
)
from ..decision_support.statements import rates_text, shown_rate

from ..signal_processing import features as _features
from ..signal_processing.features import (
    MODEL_SEGMENT_REMEDY,
    plan_segments,
    segment_and_extract_features as _segment_and_extract_features,
    segment_features,
)
from ..signal_processing.spectral import (
    LINE_INTERPOLATED as _LINE_INTERPOLATED,
    SpectralLine as _SpectralLine,
)
from ..signal_validation import (
    InvalidInputError,
    validate_finite_number,
    validate_overlap_ratio,
    validate_pca_variance,
    validate_rpm,
    validate_segment_duration,
)
from ._utils import (
    ModelPaths,
    refusal_boundary,
    resolve_signal,
    safe_resolve,
    resolve_model_paths,
    validate_name_component,
)

logger = logging.getLogger(__name__)


class _SignalFeatures(NamedTuple):
    """Window features of a list of stored signals, in signal order."""

    #: One feature dictionary per window, all signals concatenated.
    features: list[dict]
    #: Each signal's stored sampling rate, by signal id.
    rates: dict[str, float]
    #: Number of windows each signal contributed, in signal order.
    window_counts: list[int]


async def _extract_features_from_ids(
    signal_ids: list[str],
    segment_duration: float,
    overlap_ratio: float,
) -> _SignalFeatures:
    """
    Resolve stored signals, segment them, and extract features.

    Every signal must already be in the repository (load_signal — the batch
    form accepts a list of files) and must carry a sampling rate; a missing
    id or rate raises the standard actionable error (fail fast: a training
    set silently missing entries would train a misleading model).

    Args:
        signal_ids: Stored signal IDs (from load_signal)
        segment_duration: Segment duration in seconds (checked by the calling tool)
        overlap_ratio: Overlap ratio, at least 0 and below 1 (checked by the calling tool)

    Returns:
        The window features, the rate of each signal and each signal's
        window count.

    Raises:
        InvalidInputError: If a segment holds no samples at a signal's rate.
    """
    all_features = []
    detected_rates: dict[str, float] = {}
    window_counts: list[int] = []

    for sid in signal_ids:
        signal_data, info = resolve_signal(sid)
        file_rate = info.sampling_rate

        logger.info(f"  '{sid}': {file_rate} Hz")

        detected_rates[sid] = file_rate

        features = _segment_and_extract_features(
            signal_data, file_rate, segment_duration, overlap_ratio
        )
        all_features.extend(features)
        window_counts.append(len(features))

    return _SignalFeatures(all_features, detected_rates, window_counts)


async def _extract_and_transform_validation_features(
    signal_ids: list[str],
    segment_duration: float,
    overlap_ratio: float,
    scaler,
    pca,
) -> tuple[Optional[np.ndarray], int]:
    """
    Extract features from stored validation signals and apply scaler + PCA.

    Args:
        signal_ids: Stored signal IDs (from load_signal)
        segment_duration: Segment duration in seconds (checked by the calling tool)
        overlap_ratio: Overlap ratio, at least 0 and below 1 (checked by the calling tool)
        scaler: Fitted StandardScaler
        pca: Fitted PCA transformer

    Returns:
        The PCA-transformed feature matrix, or None if no features were
        extracted, and the number of signals that contributed a window.
    """
    extracted = await _extract_features_from_ids(
        signal_ids, segment_duration, overlap_ratio
    )
    contributing = sum(1 for count in extracted.window_counts if count)

    if not extracted.features:
        return None, contributing

    features_df = pd.DataFrame(extracted.features)
    features_scaled = scaler.transform(features_df.values)
    features_pca = pca.transform(features_scaled)
    return features_pca, contributing


def _signals_with_windows_in(window_counts: list[int], start: int, stop: int) -> int:
    """How many signals contributed windows to positions start..stop-1 of the
    concatenated window list (signals in the order of *window_counts*)."""
    contributing, first = 0, 0
    for count in window_counts:
        last = first + count
        if count and first < stop and last > start:
            contributing += 1
        first = last
    return contributing


# ------------------------------------------------------------------
# Anomaly-model compatibility: what training records and every
# prediction checks before anything is un-pickled
# ------------------------------------------------------------------

_NO_STORED_RATE = (
    "Signal '{signal_id}' has no stored sampling rate. Model '{model_name}' was "
    "trained at {training_rates}, and a prediction needs a signal at one of those "
    "rates. Re-load the signal with the rate it was actually recorded at, "
    "load_signal(filepath=..., sampling_rate=..., signal_unit=..., overwrite=True), "
    "passing its unit again because a re-load replaces the stored entry, or add a "
    "'sampling_rate' field to the companion _metadata.json."
)
_UNTRAINED_RATE = (
    "Signal '{signal_id}' is stored at {signal_rate:g} Hz, but model '{model_name}' "
    "was trained at {training_rates}. Its features depend on the sampling rate, so a "
    "prediction at another rate is refused. Use a signal recorded at a training rate, "
    "or train a separate model with train_anomaly_model on healthy signals at "
    "{signal_rate:g} Hz under another model_name."
)
_NO_DECLARED_UNIT = (
    "Signal '{signal_id}' declares no unit, and model '{model_name}' was trained on "
    "signals in '{training_unit}'. The unit is never guessed from amplitude. Declare "
    "the signal's actual unit with load_signal(filepath=..., sampling_rate=..., "
    "signal_unit='g'|'m/s2'|'mm/s'|'m/s', overwrite=True), passing its sampling rate "
    "again because a re-load replaces the stored entry, or a 'signal_unit' field in "
    "the companion _metadata.json."
)
_OTHER_UNIT = (
    "Signal '{signal_id}' is in '{signal_unit}', but model '{model_name}' was trained "
    "on signals in '{training_unit}'. Its features depend on the unit, so a prediction "
    "across units is refused. Use another recording made in '{training_unit}', or "
    "train a separate model with train_anomaly_model on healthy signals in "
    "'{signal_unit}' under another model_name."
)
_EARLIER_VERSION = (
    "Model '{model_name}' was saved by an earlier version: it has no manifest and "
    "records no unit, so it cannot be checked before loading. Retrain it with "
    "train_anomaly_model on healthy signals from this machine, passing overwrite=True "
    "to replace it under the same name."
)
_NOT_LOADABLE = (
    "Model '{model_name}' is on disk but could not be loaded: its files may be "
    "incomplete, or it needs library versions other than the installed ones. Retrain "
    "it with train_anomaly_model on healthy signals from this machine, passing "
    "overwrite=True to replace it under the same name."
)
_HASH_MISMATCH = (
    "The files of model '{model_name}' do not match the hashes in its manifest, so the "
    "model is not loaded. Retrain it with train_anomaly_model on healthy signals from "
    "this machine, passing overwrite=True to replace it under the same name."
)
_FEATURE_VERSION_MISMATCH = (
    "Model '{model_name}' was built with feature version {model_feature_version}, and "
    "this server computes feature version {server_feature_version}, so its features "
    "would not match. Retrain it with train_anomaly_model on healthy signals from this "
    "machine, passing overwrite=True to replace it under the same name."
)

_TRAINING_UNIT_UNDECLARED = (
    "Signal '{signal_id}' declares no unit, so a model trained on it could not check "
    "the unit of the signals it is later used on. Declare its actual unit with "
    "load_signal(filepath=..., sampling_rate=..., signal_unit='g'|'m/s2'|'mm/s'|'m/s', "
    "overwrite=True), passing its sampling rate again because a re-load replaces the "
    "stored entry, or a 'signal_unit' field in the companion _metadata.json, then "
    "train again."
)
_TRAINING_UNITS_DIFFER = (
    "The training signals declare different units: {first_signal} in '{first_unit}', "
    "{other_signal} in '{other_unit}'. A model is trained on one unit. Train on "
    "signals that declare the same unit."
)
_MODEL_EXISTS = (
    "A model named '{model_name}' already exists. Pass overwrite=True to replace it, "
    "or choose another model_name."
)

_MODEL_REFUSALS = {
    EARLIER_VERSION: _EARLIER_VERSION,
    NOT_LOADABLE: _NOT_LOADABLE,
    HASH_MISMATCH: _HASH_MISMATCH,
}


def checked_anomaly_model(paths: ModelPaths, model_name: str) -> SavedModelCheck:
    """Check a saved model's files against its manifest, or refuse it.

    Nothing is un-pickled. The checks run in order: a model saved by an
    earlier version, files that cannot be read, a hash mismatch, a feature
    version this server does not compute.

    Args:
        paths: The model's paths; its model file exists.
        model_name: The name the refusal gives.

    Returns:
        The outcome of the checks, with the bytes to un-pickle.

    Raises:
        ValueError: The refusal of the first check that failed.
    """
    saved = check_saved_model(paths)
    if saved.problem == FEATURE_VERSION_MISMATCH:
        raise ValueError(
            _FEATURE_VERSION_MISMATCH.format(
                model_name=model_name,
                model_feature_version=saved.manifest["feature_version"],
                server_feature_version=_features.FEATURE_VERSION,
            )
        )
    if saved.problem is not None:
        raise ValueError(_MODEL_REFUSALS[saved.problem].format(model_name=model_name))
    return saved


def refuse_incompatible_signal(
    signal_id: str,
    info: StoredSignalInfo,
    manifest: dict[str, Any],
    model_name: str,
) -> float:
    """Refuse a stored signal whose rate or unit the model was not trained on.

    The rate comes first: it must be stored and be one of the model's training
    rates, compared exactly. Then the unit: it must be declared and be the
    model's.

    Args:
        signal_id: The stored signal's id.
        info: Its stored metadata.
        manifest: The checked manifest of the model.
        model_name: The model's name.

    Returns:
        The signal's stored sampling rate, at which it is segmented.

    Raises:
        ValueError: If the rate or the unit is missing or not the model's.
    """
    rates = [float(rate) for rate in manifest["sampling_rates"]]
    training_unit = manifest["signal_unit"]
    if info.sampling_rate is None:
        raise ValueError(
            _NO_STORED_RATE.format(
                signal_id=signal_id,
                model_name=model_name,
                training_rates=rates_text(rates),
            )
        )
    signal_rate = float(info.sampling_rate)
    if signal_rate not in rates:
        raise ValueError(
            _UNTRAINED_RATE.format(
                signal_id=signal_id,
                signal_rate=shown_rate(signal_rate),
                model_name=model_name,
                training_rates=rates_text(rates),
            )
        )
    if info.signal_unit is None:
        raise ValueError(
            _NO_DECLARED_UNIT.format(
                signal_id=signal_id, model_name=model_name, training_unit=training_unit
            )
        )
    if info.signal_unit != training_unit:
        raise ValueError(
            _OTHER_UNIT.format(
                signal_id=signal_id,
                signal_unit=info.signal_unit,
                model_name=model_name,
                training_unit=training_unit,
            )
        )
    return signal_rate


def load_anomaly_model(saved: SavedModelCheck, model_name: str) -> tuple[Any, Any, Any]:
    """Un-pickle a checked model's model, scaler and PCA, or refuse it.

    Raises:
        ValueError: If un-pickling fails, for example under other library
            versions; never the library's own error.
    """
    try:
        return load_checked_model(saved)
    except ModelNotLoadable as exc:
        raise ValueError(_NOT_LOADABLE.format(model_name=model_name)) from exc


def _training_signals(
    lists: dict[str, list[str]],
) -> tuple[dict[str, list[dict[str, str]]], Optional[str]]:
    """Resolve every training signal and check that all declare one unit.

    The healthy, fault and validation lists are checked together, before any
    feature is extracted.

    Args:
        lists: Each list of signal ids, by its name in the manifest.

    Returns:
        Each list as entries with ``signal_id`` and ``content_sha256``, and
        the unit they declare (None when no signal was given).

    Raises:
        ValueError: If a signal is not loaded, has no sampling rate or
            declares no unit, or two signals declare different units.
    """
    resolved = [
        (name, signal_id, *resolve_signal(signal_id))
        for name, ids in lists.items()
        for signal_id in ids
    ]
    for _, signal_id, _, info in resolved:
        if info.signal_unit is None:
            raise ValueError(_TRAINING_UNIT_UNDECLARED.format(signal_id=signal_id))
    if not resolved:
        return {name: [] for name in lists}, None
    _, first_signal, _, first_info = resolved[0]
    for _, other_signal, _, info in resolved[1:]:
        if info.signal_unit != first_info.signal_unit:
            raise ValueError(
                _TRAINING_UNITS_DIFFER.format(
                    first_signal=first_signal,
                    first_unit=first_info.signal_unit,
                    other_signal=other_signal,
                    other_unit=info.signal_unit,
                )
            )
    records = {
        name: [
            {"signal_id": signal_id, "content_sha256": content_sha256(data)}
            for owner, signal_id, data, _ in resolved
            if owner == name
        ]
        for name in lists
    }
    return records, first_info.signal_unit


# ------------------------------------------------------------------
# Unified severity assessment (U9 merge)
# ------------------------------------------------------------------

#: Provenance note attached when user-defined custom thresholds are used.
_CUSTOM_THRESHOLD_PROVENANCE = (
    "User-defined custom thresholds (warning/alarm/danger boundaries) — "
    "ISO 10816-3:2009 zone values NOT applied."
)


def _validate_custom_thresholds(thresholds: dict[str, float]) -> dict[str, float]:
    """Validate a custom {warning, alarm, danger} threshold dict, or raise."""
    expected = {"warning", "alarm", "danger"}
    keys = set(thresholds)
    if keys != expected:
        raise ValueError(
            f"Invalid custom thresholds keys {sorted(keys)} — provide "
            f"exactly {{'warning': <mm/s>, 'alarm': <mm/s>, "
            f"'danger': <mm/s>}} (zone boundaries A/B, B/C, C/D)."
        )
    w, a, d = (
        float(thresholds["warning"]),
        float(thresholds["alarm"]),
        float(thresholds["danger"]),
    )
    if not (0 < w < a < d):
        raise ValueError(
            f"Invalid custom thresholds: need 0 < warning < alarm < danger, "
            f"got warning={w:g}, alarm={a:g}, danger={d:g} mm/s."
        )
    return {"warning": w, "alarm": a, "danger": d}


def _declared_axis(
    identity: Optional[dict[str, Any]],
) -> tuple[str, Literal["measurement", "none"]]:
    """The measurement direction a stored signal declares, and its source."""
    if isinstance(identity, dict) and identity.get("direction") is not None:
        return identity["direction"], "measurement"
    return "not_declared", "none"


async def assess_severity(
    ctx: Context,
    signal_id: Optional[str] = None,
    rms_velocity_mm_s: Optional[float] = None,
    machine_group: Literal[1, 2] = 2,
    support_type: Literal["rigid", "flexible"] = "rigid",
    thresholds: Optional[dict[str, float]] = None,
    machine_power_kw: Optional[float] = None,
    rpm: Optional[float] = None,
) -> VibrationSeverityResult:
    """Assess vibration severity (ISO 20816-3 zones A-D) and alert level.

    THE unified severity tool: ISO zone assessment and alert
    classification in one call. Zone boundary values are those of
    ISO 10816-3:2009 (ISO 20816-3:2022 merges zones A/B — provenance is
    noted in the result). Scope: machines rated above 15 kW; a declared
    machine_power_kw below 15 kW is refused.

    Input routes (exactly ONE required):
    - signal_id: a stored signal (load_signal first). Sampling rate AND
      declared unit come from the stored metadata; an undeclared unit is
      refused, never guessed from amplitude.
    - rms_velocity_mm_s: a direct broadband RMS velocity reading in mm/s
      (e.g. from a portable instrument) — no unit declaration needed.

    Args:
        ctx: MCP context. Unused — see this module's docstring on logging.
        signal_id: ID of the stored signal (mutually exclusive with
            rms_velocity_mm_s).
        rms_velocity_mm_s: Direct broadband RMS velocity in mm/s
            (mutually exclusive with signal_id).
        machine_group: 1 (large, >300 kW) or 2 (medium, 15-300 kW).
            Ignored when custom thresholds are given. Default 2.
        support_type: 'rigid' or 'flexible'. Ignored when custom
            thresholds are given. Default 'rigid'.
        thresholds: Optional custom zone boundaries {'warning': A/B,
            'alarm': B/C, 'danger': C/D} in mm/s, strictly increasing —
            replaces the ISO table for this call.
        machine_power_kw: Rated machine power, if known. Declared values
            below 15 kW are refused (out of ISO scope); None means
            unknown and is not refused.
        rpm: Operating speed in RPM; below 600 RPM the band of the signal
            route starts at 2 Hz instead of 10 Hz. When omitted, that route
            uses the speed declared with the recording, then the nominal_rpm
            of its measurement point; without either, the default band from
            10 Hz, and frequency_range says so. A given value must be
            positive and finite on both routes.

    Returns:
        VibrationSeverityResult (status='assessed') with zone, severity,
        boundaries, derived alert_level/exceeded_threshold, and threshold
        provenance.

    Raises:
        ValueError: On route misuse (both/neither inputs), undeclared
            signal unit, missing sampling rate, Nyquist below the ISO
            band, declared power below 15 kW, a negative or non-finite RMS,
            invalid custom thresholds, a given rpm that is not a positive
            finite number, or a declared speed that cannot be used.
    """
    if (signal_id is None) == (rms_velocity_mm_s is None):
        raise ValueError(
            "Provide exactly one of signal_id or rms_velocity_mm_s — "
            "signal_id for a stored recording (load_signal first), "
            "rms_velocity_mm_s for a direct broadband RMS velocity "
            "reading in mm/s (e.g. from a portable instrument)."
        )

    # Scope refusal fails fast on BOTH routes (the engine re-checks it on
    # the signal route).
    check_power_scope(machine_power_kw)

    custom = _validate_custom_thresholds(thresholds) if thresholds is not None else None

    # Both routes: the direct-RMS route only echoes the speed, but an echoed
    # speed must be one the caller could have measured.
    if rpm is not None:
        validate_rpm(rpm, source="the rpm parameter", optional=True)
    speed_source: Optional[str] = None

    if signal_id is not None:
        # --- Stored-signal route (former evaluate_iso_20816 /
        # assess_vibration_severity) ----------------------------------
        signal_data, info = resolve_signal(signal_id)
        fs = info.sampling_rate
        axis, axis_source = _declared_axis(info.measurement)

        unit = info.signal_unit
        if unit is None:
            raise ValueError(
                f"ISO severity refused for '{signal_id}': signal unit not "
                f"declared — units are never guessed from amplitude. "
                f"Re-load with load_signal(filepath=..., "
                f"signal_unit='g'|'m/s2'|'mm/s'|'m/s', overwrite=True) or "
                f"add a 'signal_unit' field to the companion "
                f"_metadata.json."
            )

        # Explicit rpm, else the declared speed as diagnose_vibration resolves
        # it, else None: the default band, which would hide the vibration of a
        # slow machine. An explicit rpm never reads the declared one.
        declared_at = None
        if rpm is None:
            rpm, declared_at = declared_rpm(signal_id, info)
        if rpm is not None:
            speed_source = declared_speed_source(
                info, rpm, point_nominal=declared_at == "point"
            )
        logger.info(
            f"Assessing severity for '{signal_id}' (group "
            f"{machine_group}, {support_type}, unit: {unit})"
        )

        raw = assess_severity_raw(
            signal=signal_data,
            fs=fs,
            machine_group=machine_group,
            support_type=support_type,
            signal_unit=unit,
            operating_speed_rpm=rpm,
            machine_power_kw=machine_power_kw,
        )
        rms = raw["rms_velocity_mm_s"]
        frequency_range = raw["frequency_range"]
        unit_conversion = raw["unit_conversion_performed"]
        original_unit = raw["original_unit"]
        zone_block = {
            "zone": raw["zone"],
            "zone_description": raw["zone_description"],
            "severity_level": raw["severity_level"],
            "color_code": raw["color_code"],
            "boundaries": raw["boundaries"],
            "threshold_provenance": raw["threshold_provenance"],
        }
    else:
        # --- Direct-RMS route (former check_vibration_alert) ----------
        # A NaN reading fails every comparison of the zone ladder and would be
        # graded Zone D; infinity has no zone either. Refused before grading.
        # A negative reading still reaches the zone engine's own refusal.
        rms = validate_finite_number(
            rms_velocity_mm_s,
            name="rms_velocity_mm_s",
            source="the rms_velocity_mm_s parameter",
            remedy=(
                "Pass the measured broadband RMS velocity in mm/s, or pass "
                "signal_id instead to assess a stored recording"
            ),
        )
        frequency_range = "not applicable — direct RMS velocity reading"
        unit_conversion = False
        original_unit = "mm/s"
        axis, axis_source = "not_declared", "none"
        logger.info(f"Assessing severity for a direct reading of {rms:.2f} mm/s")
        zone_info = classify_zone(rms, machine_group, support_type)
        zone_block = {
            "zone": zone_info["zone"],
            "zone_description": zone_info["zone_description"],
            "severity_level": zone_info["severity_level"],
            "color_code": zone_info["color_code"],
            "boundaries": zone_info["boundaries"],
            "threshold_provenance": zone_info["threshold_provenance"],
        }

    if custom is not None:
        # --- Custom thresholds override the zone classification
        # (former check_custom_vibration_alert) ------------------------
        zone = _check_custom_alert(rms, custom)["zone"]
        zone_block = {
            "zone": zone,
            **describe_zone(zone),
            "boundaries": {
                "AB": custom["warning"],
                "BC": custom["alarm"],
                "CD": custom["danger"],
            },
            # The caller's limits replace the ISO table, not the band filter.
            "threshold_provenance": (
                _CUSTOM_THRESHOLD_PROVENANCE
                if signal_id is None
                else f"{_CUSTOM_THRESHOLD_PROVENANCE} {severity_limits(rpm)}"
            ),
        }

    logger.info(
        f"Zone {zone_block['zone']} ({zone_block['severity_level']}): "
        f"{rms:.2f} mm/s"
    )

    return VibrationSeverityResult(
        signal_id=signal_id,
        rms_velocity_mm_s=round(rms, 4),
        machine_group=machine_group,
        support_type=str(support_type).lower(),
        axis=axis,
        axis_source=axis_source,
        frequency_range=frequency_range,
        unit_conversion_performed=unit_conversion,
        original_unit=original_unit,
        operating_speed_rpm=rpm,
        operating_speed_source=speed_source,
        machine_power_kw=machine_power_kw,
        **zone_block,
    )


# ------------------------------------------------------------------
# ML anomaly detection – training
# ------------------------------------------------------------------


async def train_anomaly_model(
    healthy_signal_ids: list[str],
    segment_duration: float = 0.1,
    overlap_ratio: float = 0.5,
    model_type: str = "OneClassSVM",
    pca_variance: float = 0.95,
    fault_signal_ids: Optional[list[str]] = None,
    healthy_validation_ids: Optional[list[str]] = None,
    model_name: str = "anomaly_model",
    overwrite: bool = False,
    ctx: Context = None,
) -> AnomalyModelResult:
    """
    Train an anomaly detection model on healthy data (unsupervised or semi-supervised).

    All signals are referenced by signal_id: load them first with load_signal (its batch
    form takes a list of paths). Each signal's sampling rate comes from its stored
    metadata, and every signal must declare the same unit.

    Pipeline: time-domain features of fixed segments, a StandardScaler fitted on
    training data only, PCA to pca_variance, and a novelty model (OneClassSVM or
    LocalOutlierFactor) trained ONLY on healthy data; model, scaler and PCA are saved.
    This is NOT supervised learning. Fault signals, when given, only tune the
    hyperparameters (training_mode "semi_supervised"; otherwise "unsupervised").

    Validation, as reported:
    - healthy_validation_ids given: used as given; without fault signals, only the
      healthy rate (specificity) is reported.
    - No healthy_validation_ids but fault signals: the healthy rate is measured on the
      last 20% of the training windows, from the same signals as the fit. A OneClassSVM
      is refit on the first 80% and saved; a LocalOutlierFactor keeps its fit on all
      windows, so its healthy rate comes from windows it was fit on. The metadata
      records the windows behind the saved estimator.
    - The fault detection rate is measured on the same fault windows that chose the
      hyperparameters: it is not a held-out figure.
    - With fault signals, validation_accuracy is the balanced accuracy (mean of the
      healthy rate and the fault detection rate); validation_metrics also gives the
      pooled overall_accuracy and the windows and signals behind each rate. With neither
      list, no validation is reported.

    Args:
        healthy_signal_ids: Stored signal IDs of healthy machine data (training).
        segment_duration: Segment length in seconds, above 0 and at least one sample
            period at each signal's rate (default 0.1).
        overlap_ratio: Overlap ratio, at least 0 and below 1 (default 0.5).
        model_type: 'OneClassSVM' (default) or 'LocalOutlierFactor'.
        pca_variance: Cumulative variance kept by PCA, above 0 and below 1 (default
            0.95).
        fault_signal_ids: Optional fault signals for hyperparameter tuning; the reported
            fault detection rate comes from the same signals.
        healthy_validation_ids: Optional healthy signals for validation; if omitted with
            fault signals, the last 20% of the training windows are used.
        model_name: Name of the saved model files (default 'anomaly_model').
        overwrite: Replace an existing model of the same name (default False refuses).

    Returns:
        AnomalyModelResult with model paths and performance metrics.

    Raises:
        ValueError: A signal not loaded, without a sampling rate or a unit, signals with
            different units, an existing model without overwrite=True, an invalid
            model_name or model_type, or overlap_ratio, segment_duration or pca_variance
            out of range.
    """
    # Fail fast on an unsafe model_name or an invalid parameter before doing
    # any expensive work or touching the filesystem (the write happens in step 6).
    validate_name_component(model_name, kind="model_name")
    overlap_ratio = validate_overlap_ratio(overlap_ratio)
    segment_duration = validate_segment_duration(segment_duration)
    pca_variance = validate_pca_variance(pca_variance)
    if resolve_model_paths(MODELS_DIR, model_name).model.exists() and not overwrite:
        raise ValueError(_MODEL_EXISTS.format(model_name=model_name))

    training_signals, signal_unit = _training_signals(
        {
            "healthy": healthy_signal_ids,
            "fault": fault_signal_ids or [],
            "healthy_validation": healthy_validation_ids or [],
        }
    )

    logger.info(
        f"Training {model_type} model on {len(healthy_signal_ids)} healthy signals..."
    )

    # Step 1: Extract features from all healthy signals
    training = await _extract_features_from_ids(
        healthy_signal_ids, segment_duration, overlap_ratio
    )
    detected_rates = training.rates

    features_df = pd.DataFrame(training.features)
    X_train = features_df.values

    logger.info(f"Extracted {X_train.shape[0]} feature vectors from healthy data")
    logger.info(f"Original feature dimension: {X_train.shape[1]}")

    # Step 2: Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    # Step 3: PCA for dimensionality reduction
    pca = PCA(n_components=pca_variance)
    X_pca = pca.fit_transform(X_scaled)

    logger.info(f"PCA components: {pca.n_components_}")
    logger.info(f"Variance explained: {pca.explained_variance_ratio_.sum():.3f}")

    # Step 4: Train anomaly detection model
    # Strategy: Train on healthy data only (unsupervised), then use validation for hyperparameter tuning

    if model_type == "OneClassSVM":
        if fault_signal_ids:
            # SEMI-SUPERVISED MODE: Train on healthy, tune hyperparameters with validation (healthy + fault)
            logger.info("Training in SEMI-SUPERVISED mode")
            logger.info("- Training: Healthy data only (unsupervised)")
            logger.info(
                "- Hyperparameter tuning: Using validation set (healthy + fault)"
            )
            logger.info("Evaluating hyperparameter grid...")

            # Prepare validation features for fault signals
            X_fault, _ = await _extract_and_transform_validation_features(
                fault_signal_ids, segment_duration, overlap_ratio, scaler, pca
            )

            # Prepare validation features for healthy signals
            X_healthy_val = None
            if healthy_validation_ids:
                X_healthy_val, _ = await _extract_and_transform_validation_features(
                    healthy_validation_ids, segment_duration, overlap_ratio, scaler, pca
                )

            # Hyperparameter grid
            param_grid = {
                "nu": [0.01, 0.05, 0.1, 0.2],
                "gamma": ["scale", "auto", 0.001, 0.01, 0.1],
                "kernel": ["rbf"],
            }

            # Manual hyperparameter search with validation scoring
            best_score = -np.inf
            best_params = None
            best_model = None

            for nu in param_grid["nu"]:
                for gamma in param_grid["gamma"]:
                    # Train on HEALTHY DATA ONLY
                    model_candidate = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma)
                    model_candidate.fit(X_pca)  # Only healthy training data

                    # Evaluate on validation set (healthy + fault)
                    validation_score = 0.0
                    validation_count = 0

                    # Score healthy validation (should predict +1)
                    if X_healthy_val is not None:
                        healthy_predictions = model_candidate.predict(X_healthy_val)
                        healthy_accuracy = np.mean(healthy_predictions == 1)
                        validation_score += healthy_accuracy
                        validation_count += 1

                    # Score fault validation (should predict -1)
                    if X_fault is not None:
                        fault_predictions = model_candidate.predict(X_fault)
                        fault_accuracy = np.mean(fault_predictions == -1)
                        validation_score += fault_accuracy
                        validation_count += 1

                    # Balanced accuracy across healthy + fault
                    if validation_count > 0:
                        validation_score /= validation_count

                    if validation_score > best_score:
                        best_score = validation_score
                        best_params = {"kernel": "rbf", "nu": nu, "gamma": gamma}
                        best_model = model_candidate

            model = best_model

            logger.info(
                f"Best hyperparameters: nu={best_params['nu']}, gamma={best_params['gamma']}"
            )
            logger.info(f"Validation balanced accuracy: {best_score:.3f}")

        else:
            # UNSUPERVISED MODE: No fault data -> Use automatic parameters
            logger.info("Training in UNSUPERVISED mode (novelty detection)")
            logger.info("Using automatic parameters: nu='auto', gamma='scale'")

            # Auto-calculate nu based on expected outlier fraction (rule of thumb: 5%)
            nu_auto = min(0.1, max(0.01, 1.0 / np.sqrt(len(X_pca))))

            model = OneClassSVM(
                kernel="rbf",
                nu=nu_auto,  # Adaptive based on sample size
                gamma="scale",  # Automatic scaling based on features
            )
            model.fit(X_pca)

            best_params = {
                "kernel": "rbf",
                "nu": float(nu_auto),
                "gamma": "scale",
                "mode": "unsupervised_auto",
            }

            logger.info(f"Auto-calculated nu={nu_auto:.4f} based on sample size")

    elif model_type == "LocalOutlierFactor":
        if fault_signal_ids:
            # SEMI-SUPERVISED MODE with LOF
            logger.info("Training LOF in SEMI-SUPERVISED mode")
            logger.info("- Training: Healthy data only (unsupervised)")
            logger.info("- Hyperparameter tuning: Using validation set")

            # Prepare validation features for fault signals
            X_fault, _ = await _extract_and_transform_validation_features(
                fault_signal_ids, segment_duration, overlap_ratio, scaler, pca
            )

            # Prepare healthy validation features
            X_healthy_val = None
            if healthy_validation_ids:
                X_healthy_val, _ = await _extract_and_transform_validation_features(
                    healthy_validation_ids, segment_duration, overlap_ratio, scaler, pca
                )

            # Hyperparameter search for LOF
            best_score = -np.inf
            best_params = None
            best_model = None

            for n_neighbors in [10, 20, 30, 50]:
                for contamination in [0.05, 0.1, 0.15, 0.2]:
                    model_candidate = LocalOutlierFactor(
                        n_neighbors=n_neighbors,
                        contamination=contamination,
                        novelty=True,
                    )
                    model_candidate.fit(X_pca)  # Only healthy training data

                    # Evaluate on validation set
                    validation_score = 0.0
                    validation_count = 0

                    # Score healthy validation
                    if X_healthy_val is not None:
                        healthy_predictions = model_candidate.predict(X_healthy_val)
                        healthy_accuracy = np.mean(healthy_predictions == 1)
                        validation_score += healthy_accuracy
                        validation_count += 1

                    # Score fault validation
                    if X_fault is not None:
                        fault_predictions = model_candidate.predict(X_fault)
                        fault_accuracy = np.mean(fault_predictions == -1)
                        validation_score += fault_accuracy
                        validation_count += 1

                    # Balanced accuracy
                    if validation_count > 0:
                        validation_score /= validation_count

                    if validation_score > best_score:
                        best_score = validation_score
                        best_params = {
                            "n_neighbors": n_neighbors,
                            "contamination": contamination,
                        }
                        best_model = model_candidate

            model = best_model

            logger.info(
                f"Best parameters: n_neighbors={best_params['n_neighbors']}, contamination={best_params['contamination']}"
            )

        else:
            # UNSUPERVISED MODE: Auto parameters
            logger.info("Training LOF in UNSUPERVISED mode")
            logger.info("Using automatic parameters based on sample size")

            # Auto-calculate n_neighbors (rule of thumb: sqrt(n) or ~5% of samples)
            n_auto = max(10, min(50, int(np.sqrt(len(X_pca)))))
            contamination_auto = 0.1  # Conservative 10% outlier assumption

            model = LocalOutlierFactor(
                n_neighbors=n_auto, contamination=contamination_auto, novelty=True
            )
            model.fit(X_pca)

            best_params = {
                "n_neighbors": int(n_auto),
                "contamination": contamination_auto,
                "mode": "unsupervised_auto",
            }

            logger.info(f"Auto-calculated n_neighbors={n_auto}")

    else:
        raise ValueError(
            f"Unknown model_type: {model_type}. Use 'OneClassSVM' or 'LocalOutlierFactor'"
        )

    # Step 5: Optional validation on healthy + fault data
    validation_accuracy = None
    validation_details = None
    validation_metrics = None
    # Windows the saved estimator is fit on (fewer when it is refit below).
    estimator_fit_windows = int(X_pca.shape[0])

    if fault_signal_ids or healthy_validation_ids:
        # Part A: Validate on HEALTHY data
        # Two options:
        # 1. User provides explicit healthy_validation_ids -> Use those
        # 2. User doesn't provide -> Auto-split training data 80/20

        if healthy_validation_ids:
            # Option 1: User provided explicit healthy validation files
            logger.info(
                f"Using {len(healthy_validation_ids)} explicitly provided healthy validation files"
            )

            # Extract and transform features from validation signals
            X_pca_healthy_val, healthy_signals = (
                await _extract_and_transform_validation_features(
                    healthy_validation_ids, segment_duration, overlap_ratio, scaler, pca
                )
            )

            if X_pca_healthy_val is not None:
                healthy_predictions = model.predict(X_pca_healthy_val)
                healthy_correct = np.sum(healthy_predictions == 1)
                healthy_total = len(healthy_predictions)
                healthy_accuracy = healthy_correct / healthy_total

                logger.info(
                    f"Healthy validation: {healthy_correct}/{healthy_total} correctly classified ({healthy_accuracy*100:.1f}%)"
                )
            else:
                healthy_correct = 0
                healthy_total = 0
                healthy_accuracy = 0.0

        else:
            # Option 2: Auto-split training data 80/20
            logger.info(
                "No healthy validation files provided - using 80/20 split of training data"
            )

            split_idx = int(0.8 * len(X_pca))
            X_pca_train = X_pca[:split_idx]
            X_pca_healthy_val = X_pca[split_idx:]

            # Retrain model on 80% split for proper validation
            if model_type == "OneClassSVM":
                model_retrained = OneClassSVM(
                    kernel=best_params.get("kernel", "rbf"),
                    nu=best_params["nu"],
                    gamma=best_params["gamma"],
                )
                model_retrained.fit(X_pca_train)
                model = model_retrained  # Use retrained model
                estimator_fit_windows = int(split_idx)

                logger.info("Model retrained on 80% of data for validation")

            healthy_signals = _signals_with_windows_in(
                training.window_counts, split_idx, len(X_pca)
            )

            # Validate on 20% split
            healthy_predictions = model.predict(X_pca_healthy_val)
            healthy_correct = np.sum(healthy_predictions == 1)
            healthy_total = len(healthy_predictions)
            healthy_accuracy = healthy_correct / healthy_total

            logger.info(
                f"Healthy validation: {healthy_correct}/{healthy_total} correctly classified ({healthy_accuracy*100:.1f}%)"
            )

        # Part B: Validate on FAULT data (only if fault files were provided)
        X_fault_pca = None
        fault_signals = 0
        if fault_signal_ids:
            X_fault_pca, fault_signals = (
                await _extract_and_transform_validation_features(
                    fault_signal_ids, segment_duration, overlap_ratio, scaler, pca
                )
            )

        if X_fault_pca is not None:
            # Predict (should be -1 for anomalies)
            fault_predictions = model.predict(X_fault_pca)

            # Calculate fault detection rate
            anomaly_detected = np.sum(fault_predictions == -1)
            fault_total = len(fault_predictions)
            fault_accuracy = anomaly_detected / fault_total

            # Overall (pooled) accuracy = (healthy_correct + fault_correct) /
            # (healthy_total + fault_total); balanced accuracy = the mean of
            # the healthy rate and the fault detection rate, which needs both.
            total_correct = healthy_correct + anomaly_detected
            total_samples = healthy_total + fault_total
            overall_accuracy = (
                float(total_correct / total_samples) if total_samples > 0 else 0.0
            )
            validation_accuracy = (
                float((healthy_accuracy + fault_accuracy) / 2)
                if healthy_total > 0
                else None
            )

            validation_details = (
                f"Healthy: {healthy_correct}/{healthy_total} correct ({healthy_accuracy*100:.1f}%), "
                f"Fault: {anomaly_detected}/{fault_total} detected ({fault_accuracy*100:.1f}%)"
            )

            validation_metrics = {
                "healthy_correct": int(healthy_correct),
                "healthy_total": int(healthy_total),
                "healthy_accuracy": float(healthy_accuracy),
                "healthy_signals": int(healthy_signals),
                "fault_detected": int(anomaly_detected),
                "fault_total": int(fault_total),
                "fault_accuracy": float(fault_accuracy),
                "fault_signals": int(fault_signals),
                "overall_accuracy": overall_accuracy,
                "balanced_accuracy": validation_accuracy,
            }

            logger.info(
                f"Fault validation: {anomaly_detected}/{fault_total} detected as anomalies ({fault_accuracy*100:.1f}%)"
            )
            logger.info(f"Overall validation accuracy: {overall_accuracy*100:.1f}%")
            if validation_accuracy is not None:
                logger.info(
                    f"Balanced validation accuracy: {validation_accuracy*100:.1f}%"
                )

        elif healthy_total > 0:
            # Healthy windows only: the specificity, with its denominators.
            validation_details = (
                f"Healthy: {healthy_correct}/{healthy_total} correct "
                f"({healthy_accuracy*100:.1f}%)"
            )
            validation_metrics = {
                "healthy_correct": int(healthy_correct),
                "healthy_total": int(healthy_total),
                "healthy_accuracy": float(healthy_accuracy),
                "healthy_signals": int(healthy_signals),
            }

    # Record the neighbour count a LocalOutlierFactor actually uses:
    # scikit-learn lowers it when the model has fewer training windows.
    if model_type == "LocalOutlierFactor":
        requested_neighbors = best_params["n_neighbors"]
        effective_neighbors = int(model.n_neighbors_)
        if effective_neighbors != requested_neighbors:
            best_params = {
                **best_params,
                "n_neighbors": effective_neighbors,
                "n_neighbors_requested": requested_neighbors,
            }

    # Step 6: Save model, scaler, and PCA
    # Validate model_name and contain every derived path before writing —
    # these are pickle files, so an unvalidated name is an arbitrary-write
    # (and later arbitrary-code-execution) primitive.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    _model_paths = resolve_model_paths(MODELS_DIR, model_name)
    model_path = _model_paths.model
    scaler_path = _model_paths.scaler
    pca_path = _model_paths.pca

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    with open(pca_path, "wb") as f:
        pickle.dump(pca, f)

    # Save metadata. Each training signal carries its own stored sampling
    # rate; a single uniform rate is recorded numerically, mixed rates as
    # 'per_file' (prediction then uses the test signal's own stored rate).
    unique_rates = sorted(set(detected_rates.values()))
    metadata = {
        "model_type": model_type,
        "training_mode": "semi_supervised" if fault_signal_ids else "unsupervised",
        "feature_names": list(features_df.columns),
        "num_features_original": X_train.shape[1],
        "num_features_pca": X_pca.shape[1],
        "pca_variance": float(pca.explained_variance_ratio_.sum()),
        "best_params": best_params,
        "sampling_rate": unique_rates[0] if len(unique_rates) == 1 else "per_file",
        "sampling_rates_detected": detected_rates,
        "segment_duration": segment_duration,
        "overlap_ratio": overlap_ratio,
        "training_windows": int(X_train.shape[0]),
        "estimator_fit_windows": estimator_fit_windows,
        "multi_rate_training": len(unique_rates) > 1,
        "validation_with_faults": fault_signal_ids is not None,
        "num_validation_files": len(fault_signal_ids) if fault_signal_ids else 0,
        "signal_unit": signal_unit,
        "feature_version": _features.FEATURE_VERSION,
        "library_versions": installed_library_versions(),
    }

    metadata_path = _model_paths.metadata
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    manifest = build_model_manifest(
        _model_paths,
        signal_unit=signal_unit,
        sampling_rates=unique_rates,
        segment_duration=segment_duration,
        overlap_ratio=overlap_ratio,
        training_signals=training_signals,
    )
    _model_paths.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logger.info(f"Model saved to {model_path}")
    logger.info(f"Scaler saved to {scaler_path}")
    logger.info(f"PCA saved to {pca_path}")

    return AnomalyModelResult(
        model_name=model_name,
        model_type=model_type,
        num_training_samples=X_train.shape[0],
        num_features_original=X_train.shape[1],
        num_features_pca=X_pca.shape[1],
        variance_explained=float(pca.explained_variance_ratio_.sum()),
        model_params=best_params,
        model_path=str(model_path),
        scaler_path=str(scaler_path),
        pca_path=str(pca_path),
        validation_accuracy=validation_accuracy,
        validation_details=validation_details,
        validation_metrics=validation_metrics,
    )


# ------------------------------------------------------------------
# ML anomaly detection – prediction
# ------------------------------------------------------------------


async def predict_anomalies(
    signal_id: str, model_name: str = "anomaly_model", ctx: Context = None
) -> AnomalyPredictionResult:
    """
    Predict anomalies in a stored signal using a trained model.

    Requires the signal loaded via load_signal() first and a model
    trained via train_anomaly_model (its result echoes the model_name
    to pass here). Pipeline: segment -> features -> scaler -> PCA ->
    predict -> aggregate.

    Output is BOUNDED: counts, anomaly ratio, score percentiles, and
    up to 10 worst segments — never per-segment arrays, regardless of
    signal length.

    overall_health labels the share of segments outside the learned
    pattern at fixed cut-offs that are not calibrated to the model.
    Report it with that limit: it does not identify a fault, a sound
    machine can get 'Faulty' too, and 'Healthy' does not show that the
    machine is free of faults.

    Args:
        signal_id: ID of the stored signal to analyze (from load_signal)
        model_name: Name of trained model (default: 'anomaly_model')
        ctx: MCP context. Unused — see this module's docstring on logging.

    Returns:
        AnomalyPredictionResult with aggregate statistics and
        overall_health, a label of the anomaly ratio that does not
        identify a fault.

    Raises:
        FileNotFoundError: If the model does not exist (the message
            lists the models actually on disk).
        ValueError: If the signal_id is not loaded; the signal has no stored
            sampling rate or one the model was not trained at; it declares no
            unit or another unit than the model's; the model was saved by an
            earlier version, cannot be read, or does not match its manifest; a
            segment of the model holds no samples at the signal's rate; or the
            signal is shorter than one segment.
    """
    logger.info(f"Predicting anomalies in '{signal_id}'...")

    # Validate model_name and contain every derived path (single source of
    # truth shared with the training/PCA/pipeline model-load sites).
    _model_paths = resolve_model_paths(MODELS_DIR, model_name)
    model_path = _model_paths.model

    if not model_path.exists():
        available = (
            sorted(p.name[: -len("_model.pkl")] for p in MODELS_DIR.glob("*_model.pkl"))
            if MODELS_DIR.exists()
            else []
        )
        raise FileNotFoundError(
            f"Model '{model_name}' not found — models on disk: "
            f"{available if available else 'none'}. Train one with "
            f"train_anomaly_model(model_name=...) first."
        )

    saved = checked_anomaly_model(_model_paths, model_name)
    signal_data, info = resolve_signal(signal_id, require_sampling_rate=False)
    sampling_rate_val = refuse_incompatible_signal(
        signal_id, info, saved.manifest, model_name
    )
    model, scaler, pca = load_anomaly_model(saved, model_name)
    metadata = saved.metadata
    segment_duration = metadata["segment_duration"]
    overlap_ratio = metadata["overlap_ratio"]

    # The segmentation every anomaly consumer shares: at least one sample
    # between segment starts (start times reported at that pace), and a
    # segment of no samples refused.
    plan = plan_segments(
        sampling_rate_val, segment_duration, overlap_ratio, remedy=MODEL_SEGMENT_REMEDY
    )

    # Guard: a signal shorter than one segment yields an empty feature matrix
    # and an opaque sklearn "X has 0 features" error at scaler.transform.
    # Fail early with an actionable message instead.
    if len(signal_data) < plan.length:
        raise ValueError(
            f"Signal '{signal_id}' ({len(signal_data)} samples) is shorter than "
            f"one {segment_duration}s segment at {sampling_rate_val:g} Hz. "
            f"Provide a recording at least one segment long, or retrain the model "
            f"with a smaller segment_duration."
        )

    X_test = pd.DataFrame(segment_features(signal_data, plan)).values

    # Apply preprocessing
    X_scaled = scaler.transform(X_test)
    X_pca = pca.transform(X_scaled)

    # Predict
    predictions = model.predict(X_pca)

    # Decision scores when the model exposes them (negative = anomalous).
    scores = None
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X_pca), dtype=float)

    # Aggregate statistics — the per-segment arrays never leave this
    # function (bounded output regardless of signal length).
    anomaly_count = int(np.sum(predictions == -1))
    anomaly_ratio = float(anomaly_count / len(predictions))

    score_percentiles = None
    if scores is not None:
        score_percentiles = {
            f"p{p}": round(float(np.percentile(scores, p)), 6)
            for p in (5, 25, 50, 75, 95)
        }

    # Worst segments: lowest decision score (or, without scores, the
    # first predicted anomalies), capped at 10 entries.
    if scores is not None:
        worst_idx = np.argsort(scores)[:10]
    else:
        worst_idx = np.flatnonzero(predictions == -1)[:10]
    worst_segments = [
        {
            "segment_index": int(i),
            "start_time_s": round(float(i * plan.hop_s), 4),
            **({"score": round(float(scores[i]), 6)} if scores is not None else {}),
        }
        for i in worst_idx
    ]

    # Assess overall health (thresholds on the anomaly ratio itself —
    # no separate "confidence" label is derived from them).
    overall_health = health_label(anomaly_ratio)

    logger.info(f"Analyzed {len(predictions)} segments")
    logger.info(f"Anomalies detected: {anomaly_count} ({anomaly_ratio*100:.1f}%)")
    logger.info(f"Health status: {overall_health}")

    return AnomalyPredictionResult(
        model_name=model_name,
        num_segments=len(predictions),
        anomaly_count=anomaly_count,
        anomaly_ratio=anomaly_ratio,
        segment_duration_s=float(segment_duration),
        score_percentiles=score_percentiles,
        worst_segments=worst_segments,
        overall_health=overall_health,
        library_version_differences=library_version_differences(saved.manifest),
    )


# ------------------------------------------------------------------
# Machine documentation tools
# ------------------------------------------------------------------


async def list_machine_manuals(ctx: Context | None = None) -> list[dict[str, Any]]:
    """
    List all machine manuals in resources/machine_manuals/ (PDF/TXT).

    Use before read_manual_excerpt / extract_manual_specs, and pass the
    returned filenames exactly as-is.

    Returns:
        List of dicts with filename, size_mb, modified, and path.
    """
    manuals_dir = RESOURCES_DIR / "machine_manuals"
    manuals = []

    # Support both PDF and TXT files
    for manual_file in list(manuals_dir.glob("*.pdf")) + list(
        manuals_dir.glob("*.txt")
    ):
        stat = manual_file.stat()
        manuals.append(
            {
                "filename": manual_file.name,
                "size_mb": stat.st_size / (1024 * 1024),
                "modified": stat.st_mtime,
                "path": str(manual_file.relative_to(RESOURCES_DIR)),
            }
        )

    logger.info(f"Found {len(manuals)} machine manuals in resources/machine_manuals/")

    return sorted(manuals, key=lambda x: x["filename"])


async def extract_manual_specs(
    file_name: str, use_cache: bool = True, ctx: Context | None = None
) -> dict[str, Any]:
    """
    Extract machine specifications from an equipment manual (PDF).

    Extracts bearing designations, operating speeds
    (RPM), power ratings (kW/HP/MW), and a text excerpt. Results are
    cached. If a bearing's geometry is not in the manual, follow up
    with search_bearing_catalog(bearing_id=...); if it is not in the
    catalog either, ask the user for the geometry — never invent it.

    Args:
        file_name: Manual filename in resources/machine_manuals/
        use_cache: Use cached extraction if available (default: True)
        ctx: MCP context. Unused — see this module's docstring on logging.

    Returns:
        Dictionary with extracted specifications and text excerpt.

    Raises:
        FileNotFoundError: If the manual does not exist (the message
            lists the available manuals).
    """
    logger.info(f"Extracting specifications from: {file_name}")

    manual_path = safe_resolve(RESOURCES_DIR / "machine_manuals", file_name)

    if not manual_path.exists():
        raise FileNotFoundError(
            f"Manual not found: {file_name}\n"
            f"Available manuals: {[f.name for f in (RESOURCES_DIR / 'machine_manuals').glob('*.pdf')]}"
        )

    # Extract specs (with caching)
    specs = extract_machine_specs(manual_path, use_cache=use_cache)

    logger.info(f"Found {len(specs['bearings'])} bearing designations")
    logger.info(f"Found {len(specs['rpm_values'])} RPM values")
    if specs["bearings"]:
        logger.info(f"Bearings: {', '.join(specs['bearings'][:5])}")

    return specs


#: The keys calculate_bearing_characteristic_frequencies returns over MCP.
_BEARING_FREQUENCY_KEYS = ("BPFO", "BPFI", "BSF", "FTF", "shaft_freq_hz")


async def calculate_bearing_characteristic_frequencies(
    num_balls: int,
    ball_diameter_mm: float,
    pitch_diameter_mm: float,
    contact_angle_deg: float = 0.0,
    rpm: float = 1500.0,
    ctx: Context | None = None,
) -> dict[str, float]:
    """
    Calculate bearing characteristic frequencies from geometry.

    Standard rolling-element kinematic formulas (Randall & Antoni 2011,
    "Rolling element bearing diagnostics — A tutorial", MSSP 25(2)).
    Requires the EXACT geometry — from the manual, the catalog
    (search_bearing_catalog), or the user; never guessed. Deep-groove
    ball bearings have contact_angle_deg = 0.

    Args:
        num_balls: Number of rolling elements (Z)
        ball_diameter_mm: Ball/roller diameter (Bd) in mm
        pitch_diameter_mm: Pitch circle diameter (Pd) in mm
        contact_angle_deg: Contact angle (alpha) in degrees
        rpm: Shaft rotation speed in RPM, positive and finite
        ctx: MCP context. Unused — see this module's docstring on logging.

    Returns:
        Dictionary with BPFO, BPFI, BSF, FTF in Hz.

    Raises:
        ValueError: If rpm is not a positive finite number (a zero speed
            would return an all-zero table).

    Example:
        >>> # Geometry from the bearing manufacturer's data (example values) at 1797 RPM
        >>> freqs = calculate_bearing_characteristic_frequencies(
        ...     num_balls=9, ball_diameter_mm=7.94,
        ...     pitch_diameter_mm=39.04, rpm=1797
        ... )
        >>> round(freqs['BPFO'], 2)
        107.36
    """
    validate_rpm(rpm, source="the rpm parameter")
    logger.info(f"Calculating bearing frequencies for {num_balls} balls at {rpm} RPM")

    freqs = calculate_bearing_frequencies(
        num_balls=num_balls,
        ball_diameter_mm=ball_diameter_mm,
        pitch_diameter_mm=pitch_diameter_mm,
        contact_angle_deg=contact_angle_deg,
        shaft_speed_rpm=rpm,
    )

    logger.info(f"BPFO (outer race): {freqs['BPFO']:.2f} Hz")
    logger.info(f"BPFI (inner race): {freqs['BPFI']:.2f} Hz")
    logger.info(f"BSF (ball spin): {freqs['BSF']:.2f} Hz")
    logger.info(f"FTF (cage): {freqs['FTF']:.2f} Hz")

    # The published output schema is dict[str, float]. calculate_bearing_frequencies
    # also echoes its inputs as a nested ``input_parameters`` object, which that
    # schema cannot hold, and the SDK rejected the whole result on every MCP call.
    # Return the numeric keys only; their values are unchanged.
    return {key: freqs[key] for key in _BEARING_FREQUENCY_KEYS}


async def read_manual_excerpt(
    file_name: str, max_pages: int = 10, ctx: Context | None = None
) -> str:
    """
    Read a text excerpt from a machine manual (PDF or TXT).

    Use for consecutive-page reading; for targeted questions prefer
    search_documentation. Start with max_pages=10 and increase only if
    needed (pages consume tokens).

    Args:
        file_name: Manual filename in resources/machine_manuals/
            (PDF or TXT)
        max_pages: Maximum pages to extract (ignored for TXT files)
        ctx: MCP context. Unused — see this module's docstring on logging.

    Returns:
        Extracted text from the manual.

    Raises:
        FileNotFoundError: If the manual does not exist.
    """
    logger.info(f"Reading from: {file_name}")

    manual_path = safe_resolve(RESOURCES_DIR / "machine_manuals", file_name)

    if not manual_path.exists():
        available = [
            f.name
            for f in (RESOURCES_DIR / "machine_manuals").glob("*")
            if f.suffix.lower() in (".pdf", ".txt")
        ]
        raise FileNotFoundError(
            f"Manual not found: {file_name} — available manuals: "
            f"{available if available else 'none'} "
            f"(see list_machine_manuals())."
        )

    # Read based on file type
    if manual_path.suffix.lower() == ".txt":
        with open(manual_path, "r", encoding="utf-8") as f:
            text = f.read()
        logger.info(f"Extracted {len(text)} characters from text file")
    else:
        text = extract_text_from_pdf(manual_path, max_pages=max_pages)
        logger.info(f"Extracted {len(text)} characters from {max_pages} pages")

    return text


async def search_bearing_catalog(
    bearing_id: str, ctx: Context | None = None
) -> dict[str, Any] | BearingCatalogMiss:
    """
    Search for bearing specifications in the local verified catalog.

    Fallback for when the machine manual names a bearing but not its
    geometry. The catalog is small BY DESIGN: only entries whose
    geometry is traceable to a public source (mandatory `source`
    citation). A miss is a legitimate negative outcome — ask the user
    for the geometry; never guess it.

    Args:
        bearing_id: Bearing designation as documented for this machine, with or
            without a manufacturer prefix (prefixes are resolved)
        ctx: MCP context. Unused — see this module's docstring on logging.

    Returns:
        Dictionary with bearing specifications if found, or a
        BearingCatalogMiss (status='not_found', suggestion,
        catalog_contains) when the bearing is not in the catalog.

    Raises:
        Exception: If the catalog itself cannot be read (missing or
            malformed common_bearings_catalog.json).
    """
    logger.info(f"Searching catalog for bearing: {bearing_id}")

    bearing_specs = lookup_bearing_in_catalog(bearing_id)

    if bearing_specs:
        logger.info(
            f"Found {bearing_specs['designation']} in catalog (source: {bearing_specs.get('source', 'unknown')})"
        )
        logger.info(f"  Type: {bearing_specs.get('type', 'N/A')}")
        logger.info(
            f"  Balls: {bearing_specs['num_balls']}, Ball diameter: {bearing_specs['ball_diameter_mm']} mm"
        )
        logger.info(f"  Pitch diameter: {bearing_specs['pitch_diameter_mm']} mm")
        return bearing_specs

    # Not in catalog: a legitimate negative outcome — typed result, never an
    # ad-hoc {"error": ...} dict returned as success. No geometry is invented.
    logger.warning(f"Bearing {bearing_id} not found in catalog")
    logger.warning(
        "  LLM should ask user for bearing geometry or suggest uploading manufacturer catalog"
    )

    available = sorted(b["designation"] for b in _list_catalog())
    return BearingCatalogMiss(
        bearing_id=bearing_id,
        suggestion=(
            "Ask user for bearing geometry (num_balls, ball_diameter_mm, "
            "pitch_diameter_mm, contact_angle_deg) or upload manufacturer "
            "catalog PDF to resources/bearing_catalogs/"
        ),
        catalog_contains=available,
    )


# ------------------------------------------------------------------
# Document search (RAG)
# ------------------------------------------------------------------


async def search_documentation(
    query: str, top_k: int = 5, force_reindex: bool = False, ctx: Context | None = None
) -> dict[str, Any]:
    """
    Semantic search across all machine manuals and bearing catalogs.

    Uses vector retrieval (RAG) to find the most relevant passages from
    PDFs, text files, and JSON catalogs in resources/.

    Backends (chosen automatically):
      - FAISS + sentence-transformers  (pip install predictive-maintenance-mcp[vector-search])
      - TF-IDF keyword search          (default, zero extra deps)

    The index is built lazily on first call and cached on disk.  It is
    automatically rebuilt when source files change.

    Args:
        query: Natural-language question or keywords
               (e.g. "bearing geometry", "maintenance interval pump")
        top_k: Number of passages to return (default: 5)
        force_reindex: Rebuild the index even if cache is fresh (default: False)
        ctx: MCP context. Unused — see this module's docstring on logging.

    Returns:
        Dictionary with ranked results, each containing text passage, source
        file, relevance score, and chunk index.
    """
    # Deliberately lazy: the RAG backend may pull in FAISS /
    # sentence-transformers, which are heavy optional dependencies —
    # importing them at module load would slow server startup for
    # everyone, including users who never search documentation.
    from ..rag import get_or_build_index, backend_name

    logger.info(f"Searching documentation for: {query!r} (backend: {backend_name()})")

    idx = get_or_build_index(force_rebuild=force_reindex)

    if idx.num_chunks == 0:
        return {
            "results": [],
            "backend": backend_name(),
            "note": "No documents indexed. Add PDFs or TXT files to resources/machine_manuals/ or resources/bearing_catalogs/.",
        }

    results = idx.query(query, top_k=top_k)

    logger.info(
        f"Found {len(results)} relevant passages from {len(set(r['source'] for r in results))} documents"
    )

    return {
        "query": query,
        "num_results": len(results),
        "total_chunks_indexed": idx.num_chunks,
        "backend": backend_name(),
        "results": results,
    }


# ------------------------------------------------------------------
# Unified bearing fault check (U9 merge)
# ------------------------------------------------------------------

#: Sources a stored signal can state for its speed; anything else is reported
#: as "not_stated".
_STATED_SPEED_SOURCES = ("measured", "nominal", "estimated")
#: Where an imported signal states its speed and how it was obtained:
#: ``import_provenance[_SPEED_REFERENCE_KEY]`` with the speed under
#: ``_SPEED_REFERENCE_RPM_KEY`` and its source under "source".
_SPEED_REFERENCE_KEY = "speed_reference"
_SPEED_REFERENCE_RPM_KEY = "rpm"


def _reference_speed(value: Any) -> Optional[float]:
    """The speed a speed_reference block states, as a number, or None.

    An import records that speed as the decimal text of its configuration
    ("1480"), so such a text is read as the number it writes. A number is
    taken as it is. Any other text, a boolean, a value of another type and a
    value that is not finite state no speed.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        try:
            value = float(decimal.Decimal(value))
        except (decimal.InvalidOperation, ValueError):
            return None
    if not isinstance(value, numbers.Real):
        return None
    speed = float(value)
    return speed if math.isfinite(speed) else None


def declared_speed_source(
    info: StoredSignalInfo, rpm: float, *, point_nominal: bool = False
) -> str:
    """How the speed a check uses was obtained: read, never guessed.

    The rule: "A speed given in a load_signal companion file or as a tool
    argument stays not_stated; a measurement point's nominal speed is nominal
    by definition." In this order:

    1. With ``point_nominal``, the speed used is the nominal_rpm of the
       measurement point's current declaration: "nominal".
    2. The ``source`` of the signal's
       ``import_provenance["speed_reference"]``, when that block states one
       of "measured", "nominal" or "estimated" and states the speed it
       describes, and the check uses exactly that speed.
    3. Everything else is "not_stated": a speed passed as a tool argument or
       declared in the companion's "measurement" object, a signal without
       import provenance or without the block, a block that is not an
       object, a source outside the three values, a block that states no
       speed, and a check run at another speed than the stated one (the
       source describes the stated speed, not the one the check uses).

    The stated speed is a number or the decimal text an import records
    ("1480"); it is compared with ``rpm`` as a number.

    Args:
        info: The stored signal's metadata.
        rpm: The speed the check uses, already validated.
        point_nominal: Whether that speed was taken from the measurement
            point's nominal_rpm (diagnose_vibration's parameter_sources["rpm"]
            is then "point").

    Returns:
        "measured", "nominal", "estimated" or "not_stated".
    """
    if point_nominal:
        return "nominal"
    provenance = info.import_provenance
    reference = (
        provenance.get(_SPEED_REFERENCE_KEY) if isinstance(provenance, dict) else None
    )
    if not isinstance(reference, dict):
        return "not_stated"
    source = reference.get("source")
    if not isinstance(source, str) or source not in _STATED_SPEED_SOURCES:
        return "not_stated"
    stated = _reference_speed(reference.get(_SPEED_REFERENCE_RPM_KEY))
    if stated is None or stated != rpm:
        return "not_stated"
    return source


def stored_rpm(info: StoredSignalInfo) -> Optional[float]:
    """The shaft speed a stored signal states for itself, or None.

    Read from the signal's own metadata and never guessed: the rpm of the
    companion's "measurement" object, else the speed an imported signal
    states in ``import_provenance["speed_reference"]``, a number or the
    decimal text an import records. A value that is not a positive finite
    number states no speed. The asset ledger is not read, so the nominal
    speed of a measurement point is not used.

    Args:
        info: The stored signal's metadata.

    Returns:
        The stated speed in RPM, or None when the signal states none.
    """
    identity = info.measurement
    provenance = info.import_provenance
    reference = (
        provenance.get(_SPEED_REFERENCE_KEY) if isinstance(provenance, dict) else None
    )
    stated = identity.get("rpm") if isinstance(identity, dict) else None
    if stated is not None:
        if isinstance(stated, bool) or not isinstance(stated, numbers.Real):
            return None
        speed = float(stated)
        return speed if math.isfinite(speed) and speed > 0 else None
    if isinstance(reference, dict):
        speed = _reference_speed(reference.get(_SPEED_REFERENCE_RPM_KEY))
        return speed if speed is not None and speed > 0 else None
    return None


def _stored_recording(
    samples: np.ndarray, info: StoredSignalInfo, rpm: Optional[float]
) -> _BaselineRecording:
    """A stored signal as a record of the baseline comparison.

    The unit, the sampling rate, the raw decode parameters and the location
    are the stored signal's; the direction, the sensor, the load, the
    operating state, the machine (``asset_id``) and the measurement point
    (``measurement_point_id``) are those of its "measurement" object, None
    without one. That object is the one place a stored signal states its
    machine and point: a companion file declares them there, and an import
    stores a bound channel's identity there too (``import_provenance`` holds
    neither, and a channel without a binding has no "measurement" object).
    """
    identity = info.measurement if isinstance(info.measurement, dict) else {}
    return _BaselineRecording(
        samples=samples,
        sampling_rate=info.sampling_rate,
        rpm=rpm,
        signal_unit=info.signal_unit,
        direction=identity.get("direction"),
        sensor_id=identity.get("sensor_id"),
        load=identity.get("load"),
        operating_state=identity.get("operating_state"),
        raw_format=info.raw_format,
        location=info.filepath,
        asset_id=identity.get("asset_id"),
        measurement_point_id=identity.get("measurement_point_id"),
    )


def _resolve_baseline(
    signal_id: str, baseline_signal_id: str
) -> tuple[np.ndarray, StoredSignalInfo]:
    """The stored baseline record of a bearing check.

    Raises:
        ValueError: If the baseline is the signal being checked, is not in the
            signal store, or has no sampling rate.
    """
    if baseline_signal_id == signal_id:
        raise ValueError(
            f"baseline_signal_id is the signal being checked ('{signal_id}'). Pass "
            f"the id of another stored recording of the same machine, or leave "
            f"baseline_signal_id out to run the check without a baseline."
        )
    return resolve_signal(baseline_signal_id)


def _baseline_comparison(
    current: _BaselineRecording,
    baseline_signal_id: str,
    baseline: tuple[np.ndarray, StoredSignalInfo],
    result: dict[str, Any],
    **route: Any,
) -> BearingBaselineComparison:
    """The ``baseline_comparison`` block of a finished bearing check.

    The baseline is compared at the speed it states for itself
    (:func:`stored_rpm`); without one the block is ``not_comparable``. The
    speed of the check is never used in its place.

    Args:
        current: The checked signal as a record, at the speed of the check.
        baseline_signal_id: The id of the baseline record.
        baseline: Its samples and stored metadata.
        result: The summary of the finished check; read, never modified.
        **route: The expected-frequency route, tolerance and corroboration
            rule of the check, as it received them.

    Raises:
        ValueError: If the bearing check refuses the baseline record.
    """
    samples, info = baseline
    try:
        comparison = _compare_with_baseline(
            current,
            _stored_recording(samples, info, stored_rpm(info)),
            current_summary=result,
            **route,
        )
    except ValueError as exc:
        raise ValueError(
            f"The baseline signal '{baseline_signal_id}' could not be checked: {exc}"
        ) from exc
    return BearingBaselineComparison(
        baseline_signal_id=baseline_signal_id, **comparison.to_dict()
    )


def _fault_checks_with_line_amplitudes(
    samples: np.ndarray,
    fs: float,
    summary: dict[str, Any],
    expected: Optional[dict[str, float]],
) -> list[BearingFaultCheckResult]:
    """The rows of a finished bearing check, each with the amplitude of its
    envelope line and the ratio of that amplitude to the envelope mean.

    Computed on the tool routes only, after the check and from its result:
    the analyzers neither compute nor carry the three fields, so the asset
    history's snapshot and the reports hold what they held. The amplitude is
    read by the function the baseline comparison reads a line with, on the
    whole record, for the rows whose state says a significant line was read;
    the other rows keep None. The ratio is the one the envelope analysis
    gives its peaks, kept only for an interpolated amplitude (see
    :func:`_modulation_depth`). This route does not hold the envelope spectrum
    of the check, so reading a line computes it once more. The search window
    is the one the check records in its evidence policy.

    Args:
        samples: The checked record, whole.
        fs: Its sampling frequency (Hz).
        summary: The summary of the finished check; read, never modified.
        expected: The expected frequencies given to the check on the
            explicit-frequencies route; None on the other routes.

    Raises:
        RuntimeError: If a line read here is not the line the check reports.
    """
    lines = _significant_lines(
        samples,
        fs,
        summary,
        expected,
        summary["evidence_policy"]["search_window_pct"],
    )
    return [
        BearingFaultCheckResult(
            **check,
            envelope_line_amplitude=None if line is None else line.amplitude,
            envelope_line_reading=None if line is None else line.status,
            envelope_modulation_depth=_modulation_depth(line),
        )
        for check, line in zip(summary["fault_checks"], lines)
    ]


def _modulation_depth(line: Optional[_SpectralLine]) -> Optional[float]:
    """The ratio of an envelope line to the mean of the envelope, for a line
    whose amplitude was interpolated; None for any other line and for no
    line. A lower bound of the amplitude gives no ratio: the value would be a
    lower bound read as a number."""
    if line is None or line.status != _LINE_INTERPOLATED:
        return None
    return line.ratio_to_mean


async def check_bearing_faults(
    ctx: Context,
    signal_id: str,
    rpm: float,
    bearing_id: Optional[str] = None,
    frequencies: Optional[dict[str, float]] = None,
    num_balls: Optional[int] = None,
    ball_diameter_mm: Optional[float] = None,
    pitch_diameter_mm: Optional[float] = None,
    contact_angle_deg: float = 0.0,
    tolerance_pct: float = 5.0,
    corroboration_rule: Literal["any_line", "controlled_union_v1"] = "any_line",
    baseline_signal_id: Optional[str] = None,
) -> BearingFaultsSummary:
    """Check expected fault frequencies in a stored signal's envelope spectrum.

    The unified bearing check, on a signal loaded with load_signal. Exactly ONE route:
    bearing_id (verified catalog entries; the source is echoed), frequencies ({label:
    hz}, also for non-bearing lines such as a gearbox GMF; BPFO/BPFI/BSF/FTF map to the
    fault vocabulary), or the explicit geometry. BSF is the ball spin frequency: the
    rolling-element line is tested at twice it, so never pass an already doubled defect
    frequency as BSF. Each check names the hypothesis it tests (outer_race, inner_race,
    ball, cage) whatever its state: the name alone is not a finding.

    Args:
        signal_id: ID of the stored signal.
        rpm: Shaft speed in RPM, positive and finite: the speed measured during the
            recording, not the nameplate value, and never estimated. A speed that is off
            by a percent or two can make other lines, such as shaft or supply harmonics,
            look like bearing lines. If the speed was not measured, say so with any
            supported type. A measured speed removes this error only: a bearing in good
            condition can still show bearing lines.
        bearing_id: Bearing designation documented for this machine (nameplate, drawing
            or maintenance record), for the catalog route. Do not pass an example or a
            guessed designation: when only the geometry is known, pass num_balls,
            ball_diameter_mm and pitch_diameter_mm.
        frequencies: Expected frequencies {label: hz}, positive and finite.
        num_balls: Rolling elements (geometry route).
        ball_diameter_mm: Ball or roller diameter in mm.
        pitch_diameter_mm: Pitch circle diameter in mm.
        contact_angle_deg: Contact angle in degrees (default 0.0).
        tolerance_pct: Search window half-width, percent of the line (default 5).
            Another value is a new test: the false-alarm budget applies to one check,
            not to repeated checks.
        corroboration_rule: Keep 'any_line' unless the user names the experimental
            'controlled_union_v1' (evaluated on synthetic signals only, not comparable
            with 'any_line'; it can support a line with no further line counted on its
            own, with evidence_strength 'low'). Say that the experimental rule was used
            whenever you relay its result. A check repeated under the other rule is a
            new test.
        baseline_signal_id: Stored baseline record of the same machine; adds
            baseline_comparison.

    Returns:
        BearingFaultsSummary with one check per frequency, the claim, its overall
            assessment, and most_likely_fault and its canonical form, which no check
            sets from claim policy 3 (4 under controlled_union_v1). outcome is
            no_indication, inconclusive, indicated or several_types; claim.level
            (withheld, qualified or single_spectrum_evidence), not outcome, decides what
            may be said about a fault type. outcome_reason and next_step describe the
            evidence outcome before the claim: do not relay them to name a fault type or
            a single element. Neither an outcome nor a claim level confirms a fault, and
            no_indication is not evidence that the bearing is free of defects. The
            bearing evidence is experimental. A supported line is not a sign of a fault
            by itself: a bearing in good condition can show it too. Each check's
            evidence_strength ('none', 'low', 'moderate' or 'high') grades lines of one
            envelope spectrum: it is not a probability. candidates are listed by level,
            which does not rank them. speed_check: what the record's own spectrum shows
            near the declared shaft speed; an estimate, not a measured speed.

    Raises:
    """
    geometry_given = [
        p is not None for p in (num_balls, ball_diameter_mm, pitch_diameter_mm)
    ]
    if bearing_id is not None and frequencies is None and all(geometry_given):
        raise ValueError(
            designation_with_geometry_message(
                bearing_id,
                num_balls,
                ball_diameter_mm,
                pitch_diameter_mm,
                contact_angle_deg,
            )
        )
    routes = sum([bearing_id is not None, frequencies is not None, any(geometry_given)])
    if routes != 1:
        raise ValueError(
            "Provide exactly ONE expected-frequency route — bearing_id "
            "(catalog lookup), frequencies (explicit {label: hz} dict, "
            "e.g. {'GMF': 350.0}), or the full bearing geometry "
            "(num_balls + ball_diameter_mm + pitch_diameter_mm)."
        )
    if any(geometry_given) and not all(geometry_given):
        raise ValueError(
            incomplete_geometry_message(num_balls, ball_diameter_mm, pitch_diameter_mm)
        )
    # Before any lookup and before the geometry route derives frequencies
    # from it: the caller is told about the speed it passed, not about
    # all-zero frequencies it never typed.
    validate_rpm(rpm, source="the rpm parameter")

    signal_data, info = resolve_signal(signal_id)
    fs = info.sampling_rate
    eligibility = acquisition_eligibility_from_companion(info.source_metadata)
    # Refused before anything is computed; read only after the check below.
    baseline = (
        None
        if baseline_signal_id is None
        else _resolve_baseline(signal_id, baseline_signal_id)
    )

    if bearing_id is not None:
        # --- Catalog route (former check_bearing_faults_direct /
        # lookup_bearing_and_compute_tool) -----------------------------
        logger.info(f"Checking catalog bearing {bearing_id} at {rpm} RPM")
        result = _check_all_faults(
            signal=signal_data,
            fs=fs,
            bearing_id=bearing_id,
            rpm=rpm,
            signal_id=signal_id,
            tolerance_pct=tolerance_pct,
            acquisition_eligibility=eligibility,
            corroboration_rule=corroboration_rule,
        )
    elif frequencies is not None:
        # --- Explicit-frequencies route (gearbox / out-of-catalog) -----
        logger.info(
            f"Checking {len(frequencies)} explicit frequencies at "
            f"{rpm} RPM: {sorted(frequencies)}"
        )
        result = _check_frequency_set(
            signal=signal_data,
            fs=fs,
            frequencies=frequencies,
            rpm=rpm,
            signal_id=signal_id,
            tolerance_pct=tolerance_pct,
            acquisition_eligibility=eligibility,
            corroboration_rule=corroboration_rule,
        )
        result["source"] = "user-provided frequencies"
    else:
        # --- Explicit-geometry route (bearing not in catalog) ----------
        logger.info(
            f"Checking user geometry (Z={num_balls}, Bd="
            f"{ball_diameter_mm} mm, Pd={pitch_diameter_mm} mm) at "
            f"{rpm} RPM"
        )
        result = _check_geometry_faults(
            signal=signal_data,
            fs=fs,
            rpm=rpm,
            num_balls=num_balls,
            ball_diameter_mm=ball_diameter_mm,
            pitch_diameter_mm=pitch_diameter_mm,
            contact_angle_deg=contact_angle_deg,
            signal_id=signal_id,
            tolerance_pct=tolerance_pct,
            acquisition_eligibility=eligibility,
            corroboration_rule=corroboration_rule,
        )

    logger.info(result["overall_assessment"])

    # Last, and from the inputs only: the result above is complete without
    # it, and nothing in it is read back. Computed on this route, not in the
    # analyzers, so their other callers (the asset history's snapshot, the
    # reports) do not pay for it. This route holds the envelope spectrum of
    # the record, not the spectrum of the record itself, so the speed check
    # computes its own amplitude spectrum, once.
    speed_check = _speed_check_block(
        signal_data, fs, rpm, declared_speed_source(info, rpm)
    )

    # Last, and from the finished check only: the result above is complete
    # without it, and nothing in it is read back.
    baseline_comparison = None
    if baseline is not None:
        baseline_comparison = _baseline_comparison(
            _stored_recording(signal_data, info, rpm),
            baseline_signal_id,
            baseline,
            result,
            bearing_id=bearing_id,
            frequencies=frequencies,
            num_balls=num_balls,
            ball_diameter_mm=ball_diameter_mm,
            pitch_diameter_mm=pitch_diameter_mm,
            contact_angle_deg=contact_angle_deg,
            tolerance_pct=tolerance_pct,
            corroboration_rule=corroboration_rule,
        )

    return BearingFaultsSummary(
        signal_id=result["signal_id"],
        bearing_id=result["bearing_id"],
        rpm=result["rpm"],
        shaft_frequency_hz=result["shaft_frequency_hz"],
        bearing_frequencies=result["bearing_frequencies"],
        fault_checks=_fault_checks_with_line_amplitudes(
            signal_data, fs, result, frequencies
        ),
        overall_assessment=result["overall_assessment"],
        most_likely_fault=result["most_likely_fault"],
        most_likely_fault_canonical=result["most_likely_fault_canonical"],
        source=result["source"],
        bearing_geometry=result["bearing_geometry"],
        outcome=result["outcome"],
        outcome_reason=result["outcome_reason"],
        next_step=result["next_step"],
        candidates=result["candidates"],
        evidence_policy=result["evidence_policy"],
        claim=result["claim"],
        speed_check=speed_check,
        baseline_comparison=baseline_comparison,
        amplitude_unit=info.signal_unit,
    )


# ------------------------------------------------------------------
# Integrated diagnosis (signal_id based)
# ------------------------------------------------------------------

#: Historical defaults of the ISO 20816-3 context, applied only when neither
#: the call nor the measurement point declares a value. rpm has no default.
_DEFAULT_MACHINE_GROUP: Literal[1, 2] = 2
_DEFAULT_SUPPORT_TYPE: Literal["rigid", "flexible"] = "rigid"

#: Why the bearing block is absent when the point declares fault orders
#: instead of a designation (the plan's wording, stated in the result).
_FAULT_ORDERS_NOT_SUPPORTED = (
    "frequency sets are not supported by diagnose_vibration in this stage"
)


class _DiagnosisParameters(NamedTuple):
    """The effective diagnostic parameters after the precedence is applied.

    Attributes:
        rpm: Operating speed (rpm), always resolved (never defaulted).
        bearing_id: Catalog designation, or None (bearing block skipped, or
            run on the explicit geometry).
        machine_group: ISO 20816-3 machine group.
        support_type: ISO 20816-3 support type.
        fault_orders: The point's declared ``{label: order}`` set, kept so
            the result can say how to check it when no designation exists.
        geometry: The explicit bearing geometry as the pipeline's keyword
            arguments (num_balls, ball_diameter_mm, pitch_diameter_mm,
            contact_angle_deg), or None when the call gives none.
    """

    rpm: float
    bearing_id: Optional[str]
    machine_group: Literal[1, 2]
    support_type: Literal["rigid", "flexible"]
    fault_orders: Optional[dict[str, float]]
    geometry: Optional[dict[str, Any]]


def _declared_point(
    identity: Optional[dict[str, Any]],
) -> Optional[tuple[str, str]]:
    """The asset id and measurement point id *identity* declares, or None."""
    if not isinstance(identity, dict):
        return None
    asset_id = identity.get("asset_id")
    point_id = identity.get("measurement_point_id")
    if not isinstance(asset_id, str) or not isinstance(point_id, str):
        return None
    return asset_id, point_id


def _point_context_for(
    signal_id: str, identity: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """The current declaration of the signal's measurement point, or None.

    Only a signal whose companion declared a measurement identity has a
    point to look up. A ledger that cannot be read (``LedgerError``) or an
    id the store refuses (``ValueError``) is logged and treated as "no
    point context": the diagnosis still runs on the explicit arguments,
    the measurement's own declaration and the historical defaults, and
    ``parameter_sources`` says so.
    """
    declared = _declared_point(identity)
    if declared is None:
        return None
    asset_id, point_id = declared
    try:
        return resolve_point_context(LedgerStore(get_ledger_dir()), asset_id, point_id)
    except ValueError as exc:  # LedgerError is a ValueError
        logger.warning(
            f"Point context {asset_id}/{point_id} of signal '{signal_id}' not "
            f"available ({exc}); diagnosing without it"
        )
        return None


def asset_history_of(
    signal_id: str, identity: Optional[dict[str, Any]]
) -> DiagnosisAssetHistory:
    """The ``asset_history`` block of a diagnosis of a stored signal.

    The change assessment the asset history makes of the measurement point
    the signal declares (ISO 13374 Block 3, ``asset_ledger.assessment.
    assess_change``, the function behind assess_asset_change, with that
    tool's default settings), summarized by
    ``asset_ledger.history_summary``. It reads the ledger and nothing else:
    it records no measurement, appends no event, re-processes nothing and
    creates no directory. The diagnosis and the diagnostic report both call
    it, so they show the same block.

    A signal without an asset and a measurement point gives the status
    ``no_measurement_point``. A ledger that cannot be read (``LedgerError``)
    or an id the store refuses (``ValueError``) is logged and gives the
    status ``unavailable`` with the reason. Any other failure of the
    assessment, of its summary or of the typed block is logged with its
    traceback and gives ``unavailable`` with one fixed sentence
    (``UNEXPECTED_ERROR_REASON``): the failure's own text stays in the log.
    The block is a report, so it never fails the diagnosis.

    Args:
        signal_id: The stored signal (for the log).
        identity: ``StoredSignalInfo.measurement`` (None without identity).

    Returns:
        The block, typed.
    """
    declared = _declared_point(identity)
    if declared is None:
        return DiagnosisAssetHistory(**not_assessed_block(STATUS_NO_MEASUREMENT_POINT))
    asset_id, point_id = declared
    params = AssessmentParams()
    try:
        store = LedgerStore(get_ledger_dir())
        view = store.read_view(asset_id)
        verdict = assess_change(view, asset_id, point_id, params=params)
        if verdict["status"] == "not_found":
            # Only this verdict carries the known assets, and listing them
            # opens the ledger file of every asset.
            verdict = assess_change(
                view,
                asset_id,
                point_id,
                params=params,
                known_assets=store.list_assets(),
            )
        measurement_id = identity.get("measurement_id")
        return DiagnosisAssetHistory(
            **summarize_assessment(
                verdict,
                measurement_id=(
                    measurement_id if isinstance(measurement_id, str) else None
                ),
                params=params,
            )
        )
    except ValidationError:
        # A block the model refuses. A pydantic ValidationError is a
        # ValueError, and its text is not the ledger's refusal: it goes to the
        # log like any other unexpected failure.
        return _asset_history_failed(signal_id, asset_id, point_id)
    except ValueError as exc:
        logger.warning(
            f"Asset history {asset_id}/{point_id} of signal '{signal_id}' not "
            f"available ({exc}); diagnosing without it"
        )
        return DiagnosisAssetHistory(
            **not_assessed_block(
                STATUS_UNAVAILABLE,
                asset_id=asset_id,
                measurement_point_id=point_id,
                reason=str(exc),
            )
        )
    except Exception:  # noqa: BLE001 - a report never takes the diagnosis down
        return _asset_history_failed(signal_id, asset_id, point_id)


def _asset_history_failed(
    signal_id: str, asset_id: str, point_id: str
) -> DiagnosisAssetHistory:
    """The ``unavailable`` block of an asset history whose assessment failed
    unexpectedly, logged with the traceback of the exception being handled.

    The block carries one fixed sentence and never the exception's text."""
    logger.exception(
        f"Asset history {asset_id}/{point_id} of signal '{signal_id}' failed "
        f"unexpectedly; diagnosing without it"
    )
    return DiagnosisAssetHistory(
        **not_assessed_block(
            STATUS_UNAVAILABLE,
            asset_id=asset_id,
            measurement_point_id=point_id,
            reason=UNEXPECTED_ERROR_REASON,
        )
    )


def _point_machine_group(value: object, signal_id: str) -> Literal[1, 2]:
    """The point's declared machine group, checked against the ISO vocabulary."""
    if not isinstance(value, bool) and value == 1:
        return 1
    if not isinstance(value, bool) and value == 2:
        return 2
    raise ValueError(
        f"The measurement point of signal '{signal_id}' declares machine_group "
        f"{value!r}, which is neither 1 nor 2 — re-declare the point with "
        f"declare_measurement_point(machine_group=1|2), or pass machine_group= "
        f"to this call."
    )


def _point_support_type(value: object, signal_id: str) -> Literal["rigid", "flexible"]:
    """The point's declared support type, checked against the ISO vocabulary."""
    if value == "rigid":
        return "rigid"
    if value == "flexible":
        return "flexible"
    raise ValueError(
        f"The measurement point of signal '{signal_id}' declares support_type "
        f"{value!r}, which is neither 'rigid' nor 'flexible' — re-declare the "
        f"point with declare_measurement_point(support_type=...), or pass "
        f"support_type= to this call."
    )


def _missing_rpm_message(
    signal_id: str,
    identity: Optional[dict[str, Any]],
    point: Optional[dict[str, Any]],
) -> str:
    """The refusal for an rpm with no source, naming the three remedies."""
    if identity is None:
        situation = (
            'the signal declares no measurement identity (no "measurement" '
            "object in its companion), so no declared rpm exists"
        )
    else:
        where = f"{identity.get('asset_id')}/{identity.get('measurement_point_id')}"
        if point is None:
            situation = (
                f"the measurement declares no rpm and its point {where} has no "
                f"current declaration in the asset ledger"
            )
        else:
            situation = (
                f"the measurement declares no rpm and the current declaration "
                f"of its point {where} has no nominal_rpm"
            )
    return (
        f"Cannot resolve the operating speed of signal '{signal_id}': no rpm "
        f"was passed and {situation}. Pass rpm=... to this call, declare "
        f'"rpm" in the companion\'s "measurement" object and re-load the '
        f"file, or declare nominal_rpm for the point with "
        f"declare_measurement_point(asset_id=..., measurement_point_id=..., "
        f"nominal_rpm=...)."
    )


def _declared_context(
    signal_id: str,
    identity: Optional[dict[str, Any]],
    point: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """The declared context of a signal: its measurement, then its point.

    Raises:
        ValueError: If a declared value is malformed (the message names the
            remedies).
    """
    declared: dict[str, Any] = dict(identity) if identity is not None else {}
    try:
        return _resolve_declared_context(declared, point)
    except ValueError as exc:
        raise ValueError(
            f"The declared context of signal '{signal_id}' cannot be used: "
            f"{exc} Re-declare the measurement point with "
            f"declare_measurement_point(...), fix the companion and re-load "
            f"the file, or pass the parameter explicitly to this call."
        ) from exc


def declared_rpm(
    signal_id: str, info: StoredSignalInfo
) -> tuple[Optional[float], Optional[str]]:
    """The operating speed a stored signal declares, and where, or Nones.

    Resolved as diagnose_vibration resolves an rpm it is not given: the rpm
    of the companion's "measurement" object, then the nominal_rpm of the
    measurement point's current declaration in the asset ledger. Never
    estimated and never defaulted.

    Args:
        signal_id: The stored signal (for messages).
        info: Its stored metadata.

    Returns:
        The declared rpm and its source, "measurement" or "point" as
        diagnose_vibration's parameter_sources name them; (None, None) when
        neither source declares one.

    Raises:
        ValueError: If a declared value is malformed.
    """
    identity = info.measurement
    point = _point_context_for(signal_id, identity)
    context = _declared_context(signal_id, identity, point)
    if context["rpm"] is None:
        return None, None
    return float(context["rpm"]), context["rpm_source"]


def _resolve_diagnosis_parameters(
    signal_id: str,
    identity: Optional[dict[str, Any]],
    point: Optional[dict[str, Any]],
    *,
    rpm: Optional[float],
    bearing_id: Optional[str],
    machine_group: Optional[Literal[1, 2]],
    support_type: Optional[Literal["rigid", "flexible"]],
    geometry: Optional[dict[str, Any]],
) -> tuple[_DiagnosisParameters, dict[str, DiagnosisParameterSource]]:
    """Apply the diagnostic-parameter precedence and record each origin.

    Explicit argument > the measurement's own declaration (rpm) > the
    point's current declaration (nominal_rpm, bearing_id, machine_group,
    support_type) > historical defaults (machine_group 2, support 'rigid').
    For the bearing: an explicit designation, then an explicit geometry,
    then the point's bearing_id, then the point's fault_orders. The two
    declared layers are read by ``asset_ledger.snapshot.
    resolve_context``, the function the health snapshot uses, so the tool
    and the snapshot can never disagree on what a declaration means.

    Args:
        signal_id: The stored signal (for messages).
        identity: ``StoredSignalInfo.measurement`` (None without identity).
        point: The point's current declaration payload, or None.
        rpm: Explicit operating speed, or None.
        bearing_id: Explicit designation, or None (an empty string counts
            as not given, as the pipeline treats it).
        machine_group: Explicit ISO machine group, or None.
        support_type: Explicit ISO support type, or None.
        geometry: Explicit bearing geometry (the pipeline's keyword
            arguments), or None. The caller refuses it together with an
            explicit designation before this runs.

    Returns:
        The effective parameters and, keyed ``rpm``, ``bearing_id``,
        ``machine_group`` and ``support_type``, the origin of each with the
        values of ``DiagnosisParameterSource``.

    Raises:
        ValueError: If no source provides an rpm (the message names the
            three remedies), or if a declared value is malformed.
    """
    context = _declared_context(signal_id, identity, point)

    sources: dict[str, DiagnosisParameterSource] = {}

    effective_rpm: float
    if rpm is not None:
        effective_rpm = float(rpm)
        sources["rpm"] = "explicit"
    elif context["rpm"] is not None:
        effective_rpm = float(context["rpm"])
        if context["rpm_source"] == "measurement":
            sources["rpm"] = "measurement"
        else:
            sources["rpm"] = "point"
    else:
        raise ValueError(_missing_rpm_message(signal_id, identity, point))

    effective_bearing: Optional[str]
    if bearing_id:
        effective_bearing = bearing_id
        sources["bearing_id"] = "explicit"
    elif geometry is not None:
        effective_bearing = None
        sources["bearing_id"] = "explicit_geometry"
    elif context["bearing_id"] is not None:
        effective_bearing = str(context["bearing_id"])
        sources["bearing_id"] = "point"
    elif context["fault_orders"] is not None:
        # A frequency set has no route through this tool yet: the result
        # says so instead of skipping the bearing block silently.
        effective_bearing = None
        sources["bearing_id"] = "not_supported_fault_orders"
    else:
        effective_bearing = None
        sources["bearing_id"] = "none"

    effective_group: Literal[1, 2]
    if machine_group is not None:
        effective_group = machine_group
        sources["machine_group"] = "explicit"
    elif context["machine_group"] is not None:
        effective_group = _point_machine_group(context["machine_group"], signal_id)
        sources["machine_group"] = "point"
    else:
        effective_group = _DEFAULT_MACHINE_GROUP
        sources["machine_group"] = "default"

    effective_support: Literal["rigid", "flexible"]
    if support_type is not None:
        effective_support = support_type
        sources["support_type"] = "explicit"
    elif context["support_type"] is not None:
        effective_support = _point_support_type(context["support_type"], signal_id)
        sources["support_type"] = "point"
    else:
        effective_support = _DEFAULT_SUPPORT_TYPE
        sources["support_type"] = "default"

    parameters = _DiagnosisParameters(
        rpm=effective_rpm,
        bearing_id=effective_bearing,
        machine_group=effective_group,
        support_type=effective_support,
        fault_orders=context["fault_orders"],
        geometry=geometry,
    )
    return parameters, sources


def _fault_orders_remedy(
    signal_id: str, rpm: float, fault_orders: dict[str, float]
) -> str:
    """How to check the point's declared orders outside this tool."""
    targets = _expected_frequencies(rpm, fault_orders=fault_orders)
    frequencies = {
        label: round(float(hz), 2)
        for label, hz in (targets["frequencies"] or {}).items()
    }
    return (
        f"Bearing block not computed: the measurement point declares "
        f"fault_orders {fault_orders} without a bearing_id, and "
        f"{_FAULT_ORDERS_NOT_SUPPORTED}. Check them with "
        f"check_bearing_faults(signal_id='{signal_id}', rpm={rpm:g}, "
        f"frequencies={frequencies}), or pass bearing_id=... to "
        f"diagnose_vibration."
    )


async def diagnose_vibration(
    ctx: Context,
    signal_id: Annotated[str, Field(description="ID of the stored signal.")],
    rpm: Optional[float] = None,
    bearing_id: Optional[str] = None,
    machine_group: Optional[Literal[1, 2]] = None,
    support_type: Optional[Literal["rigid", "flexible"]] = None,
    anomaly_model_name: Optional[str] = None,
    num_balls: Optional[int] = None,
    ball_diameter_mm: Optional[float] = None,
    pitch_diameter_mm: Optional[float] = None,
    contact_angle_deg: float = 0.0,
) -> DiagnosisResult:
    """Full integrated diagnosis: FFT + PSD + STFT + bearing faults + ISO severity.

    Without a declared unit or a rate covering the ISO band, iso_severity is refused
    with a reason and remedy. A named anomaly model also needs the declared unit.

    Omitted bearing_id, machine_group and support_type come from the point, then 2 and
    'rigid'. bearing_check is 'assessed', 'not_requested' (no bearing_id, no geometry
    and no fault_orders anywhere) or 'not_computed' with reason and remedy; when not
    computed, the result says nothing about the bearing. The bearing evidence is
    experimental: it reports lines that a bearing in good condition can show too.
    asset_history: the point's change assessment from the asset history, or why none.

    Args:
        rpm: Machine operating speed in RPM, positive and finite. Optional: the
            measurement's declared rpm, then the point's nominal_rpm. An explicit value
            that is zero, negative or not a finite number is refused, never replaced by
            a declared speed. Use the speed measured during the recording: nominal_rpm
            is a design speed, and a speed that is off by a percent or two can make
            other lines look like bearing lines. parameter_sources says where the speed
            came from. If it was not measured, say so with any supported bearing type. A
            measured speed removes this error only: a bearing in good condition can
            still show bearing lines.
        bearing_id: Bearing designation documented for this machine (nameplate, drawing
            or maintenance record), used only when in the catalog. Do not pass an
            example or a guessed designation: with only the geometry, pass num_balls,
            ball_diameter_mm and pitch_diameter_mm.
        machine_group: ISO 20816-3 group (zone boundaries from ISO 10816-3:2009), 1
            (above 300 kW) or 2 (15-300 kW).
        anomaly_model_name: Name of a model trained with train_anomaly_model on healthy
            signals from this machine. Optional: without it no anomaly model is used or
            loaded. Pass it only when the user names the model; never guess one. A named
            model that is missing, or does not match the signal's sampling rate or unit,
            gives an anomaly_detection section with status 'not_computed', a reason and
            a remedy, and the rest of the diagnosis still runs.
        num_balls: Number of rolling elements, from the bearing manufacturer's data,
            never estimated. Geometry and bearing_id are alternatives: passing both is
            refused.
        ball_diameter_mm: Ball or roller diameter Bd in mm (explicit-geometry route).
        pitch_diameter_mm: Pitch circle diameter Pd in mm (explicit-geometry route).
        contact_angle_deg: Contact angle in degrees (explicit-geometry route; default
            0.0).

    Returns:
        DiagnosisResult. Quote overall_diagnosis and recommendations, server sentences,
            never more strongly. The "Bearing" entries follow the claim; those entries
            are confirmation, comparison, reference, repeat or acquisition steps, never
            a replacement, and there are none when the claim asks for none.
            evidence_strength counts the findings of the analyses that ran, and only the
            ISO zone counts as one: it is not a confidence score or a probability, it
            does not identify or confirm a fault type, and 'none' does not establish
            that the machine is healthy. A strongest line near 1x or 2x of the shaft
            speed is stated as a measurement: it attributes no fault, adds nothing to
            evidence_strength and adds no recommendation. A strongest line elsewhere
            excludes none of these readings. Another result that reads the same spectral
            line of the same signal, from this tool or another, repeats that observation
            and does not corroborate it.
    """
    geometry_given = [
        p is not None for p in (num_balls, ball_diameter_mm, pitch_diameter_mm)
    ]
    if any(geometry_given) and not all(geometry_given):
        raise ValueError(
            incomplete_geometry_message(num_balls, ball_diameter_mm, pitch_diameter_mm)
        )
    if bearing_id and all(geometry_given):
        raise ValueError(
            designation_with_geometry_message(
                bearing_id,
                num_balls,
                ball_diameter_mm,
                pitch_diameter_mm,
                contact_angle_deg,
            )
        )
    geometry = (
        {
            "num_balls": num_balls,
            "ball_diameter_mm": ball_diameter_mm,
            "pitch_diameter_mm": pitch_diameter_mm,
            "contact_angle_deg": contact_angle_deg,
        }
        if any(geometry_given)
        else None
    )

    # Before any lookup, and outside the declared-context wrapper below, so
    # the caller is told about the speed it passed.
    if rpm is not None:
        validate_rpm(rpm, source="the rpm parameter", optional=True)

    signal_data, info = resolve_signal(signal_id)
    fs = info.sampling_rate

    # The point is looked up only for a signal that declares an identity;
    # an unreadable ledger is logged and counts as "no point context".
    identity = info.measurement
    point = _point_context_for(signal_id, identity)
    parameters, sources = _resolve_diagnosis_parameters(
        signal_id,
        identity,
        point,
        rpm=rpm,
        bearing_id=bearing_id,
        machine_group=machine_group,
        support_type=support_type,
        geometry=geometry,
    )

    # None = undeclared: pipeline degrades to a refused ISO block while the
    # spectral and bearing blocks still run (no unit guessing).
    signal_unit = info.signal_unit
    logger.info(
        f"Running full diagnosis for '{signal_id}' at {parameters.rpm} RPM "
        f"(rpm: {sources['rpm']}; group {parameters.machine_group}: "
        f"{sources['machine_group']}; support {parameters.support_type}: "
        f"{sources['support_type']})"
    )
    if parameters.bearing_id:
        logger.info(
            f"Bearing analysis: {parameters.bearing_id} ({sources['bearing_id']})"
        )
    elif parameters.geometry is not None:
        logger.info(f"Bearing analysis: the geometry given ({sources['bearing_id']})")
    elif sources["bearing_id"] == "not_supported_fault_orders":
        logger.info(
            f"Bearing analysis: not computed — the point declares fault_orders "
            f"and {_FAULT_ORDERS_NOT_SUPPORTED}"
        )

    # The pipeline sees no bearing for a point with fault orders only; it is
    # handed the outcome so it states it like its own not-computed checks.
    unchecked_bearing: Optional[dict[str, Any]] = None
    if sources["bearing_id"] == "not_supported_fault_orders":
        unchecked_bearing = {
            "status": "not_computed",
            "reason_code": "fault_orders_not_supported",
            "reason": (
                f"The measurement point declares fault_orders without a "
                f"bearing_id, and {_FAULT_ORDERS_NOT_SUPPORTED}."
            ),
            "remedy": _fault_orders_remedy(
                signal_id, parameters.rpm, parameters.fault_orders or {}
            ),
        }

    result = _diagnose_vibration(
        signal=signal_data,
        fs=fs,
        rpm=parameters.rpm,
        signal_id=signal_id,
        bearing_id=parameters.bearing_id,
        machine_group=parameters.machine_group,
        support_type=parameters.support_type,
        signal_unit=signal_unit,
        anomaly_model_name=anomaly_model_name,
        unchecked_bearing=unchecked_bearing,
        acquisition_eligibility=acquisition_eligibility_from_companion(
            info.source_metadata
        ),
        **(parameters.geometry or {}),
    )

    overall_diagnosis: str = result["overall_diagnosis"]
    recommendations: list[str] = list(result["recommendations"])
    bearing_check = BearingCheckOutcome(**result["bearing_check"])

    # Convert nested dicts to Pydantic models
    bearing_faults_model = None
    if result["bearing_faults"]:
        bf = result["bearing_faults"]
        # The speed_check block, on this tool route only: the pipeline and the
        # analyzers are called by the reports and the asset history too, and
        # they neither compute nor carry it. The pipeline's own amplitude
        # spectrum (fft_summary) is not handed out, so the speed check
        # computes one more, once. A point's nominal speed is "nominal".
        speed_check = _speed_check_block(
            signal_data,
            fs,
            parameters.rpm,
            declared_speed_source(
                info, parameters.rpm, point_nominal=sources["rpm"] == "point"
            ),
        )
        bearing_faults_model = BearingFaultsSummary(
            signal_id=bf["signal_id"],
            bearing_id=bf["bearing_id"],
            rpm=bf["rpm"],
            shaft_frequency_hz=bf["shaft_frequency_hz"],
            bearing_frequencies=bf["bearing_frequencies"],
            fault_checks=_fault_checks_with_line_amplitudes(
                signal_data, fs, bf, expected=None
            ),
            overall_assessment=bf["overall_assessment"],
            most_likely_fault=bf["most_likely_fault"],
            most_likely_fault_canonical=bf.get("most_likely_fault_canonical"),
            source=bf.get("source"),
            bearing_geometry=bf.get("bearing_geometry"),
            outcome=bf.get("outcome"),
            outcome_reason=bf.get("outcome_reason"),
            next_step=bf.get("next_step"),
            candidates=bf.get("candidates", []),
            evidence_policy=bf.get("evidence_policy"),
            claim=bf.get("claim"),
            speed_check=speed_check,
            amplitude_unit=signal_unit,
        )

    # ISO block: assessed result or schema-level refusal (reason + remedy)
    iso_block = result["iso_severity"]
    if iso_block.get("status") == "refused":
        iso_model: VibrationSeverityResult | ISOSeverityRefusal = ISOSeverityRefusal(
            signal_id=iso_block.get("signal_id", signal_id),
            reason=iso_block["reason"],
            remedy=iso_block["remedy"],
        )
    else:
        axis, axis_source = _declared_axis(identity)
        iso_model = VibrationSeverityResult(
            **{
                **iso_block,
                "axis": axis,
                "axis_source": axis_source,
                "operating_speed_source": declared_speed_source(
                    info, parameters.rpm, point_nominal=sources["rpm"] == "point"
                ),
            }
        )

    logger.info(
        f"Diagnosis complete: evidence strength {result['evidence_strength']}, "
        "which follows the ISO zone"
    )
    if iso_block.get("status") == "refused":
        logger.info(f"ISO severity: refused — {iso_block['reason']}")
    else:
        logger.info(f"ISO Zone: {iso_block['zone']}")
    for rec in recommendations:
        logger.info(f"  -> {rec}")

    return DiagnosisResult(
        signal_id=result["signal_id"],
        rpm=result["rpm"],
        bearing_id=result["bearing_id"],
        machine_group=result["machine_group"],
        support_type=result["support_type"],
        fft_summary=result["fft_summary"],
        psd_summary=result["psd_summary"],
        stft_summary=result["stft_summary"],
        bearing_faults=bearing_faults_model,
        bearing_check=bearing_check,
        iso_severity=iso_model,
        anomaly_detection=result.get("anomaly_detection"),
        overall_diagnosis=overall_diagnosis,
        evidence_strength=result["evidence_strength"],
        recommendations=recommendations,
        parameter_sources=sources,
        asset_history=asset_history_of(signal_id, identity),
    )


def _shaft_declared(
    signal_ids: list[str],
    contexts: list[dict[str, Any]],
    key: str,
    label: str,
    parameter: str,
    check: Any,
) -> tuple[Any, ShaftParameterSource]:
    """The one value the channels' points declare for *key*, or (None, 'none').

    Raises:
        InvalidInputError: If channels declare different values.
    """
    found = [
        (sid, check(context[key], sid))
        for sid, context in zip(signal_ids, contexts)
        if context[key] is not None
    ]
    values = {value for _, value in found}
    if len(values) > 1:
        listed = ", ".join(f"{sid}: {value!r}" for sid, value in found)
        raise InvalidInputError(
            f"The measurement points of the channels declare different {label} "
            f"({listed}); the assessment needs one machine. Pass {parameter}=... to "
            f"state it, or assess the channels of each machine separately."
        )
    if not found:
        return None, "none"
    return found[0][1], "point"


def _shaft_rpm(
    signal_ids: list[str], contexts: list[dict[str, Any]], rpm: Optional[float]
) -> tuple[float, ShaftParameterSource]:
    """The speed: explicit, else the one the channels declare; never estimated.

    Raises:
        InvalidInputError: If no channel declares a speed, or channels declare
            different speeds.
    """
    if rpm is not None:
        return float(rpm), "explicit"
    found = [
        (sid, float(context["rpm"]), context["rpm_source"])
        for sid, context in zip(signal_ids, contexts)
        if context["rpm"] is not None
    ]
    if not found:
        raise InvalidInputError(
            f"Cannot resolve the operating speed: no rpm was passed and none of "
            f'{signal_ids} declares one. Pass rpm=... to this call, declare "rpm" in '
            f'the companion\'s "measurement" object and re-load the file, or declare '
            f"nominal_rpm for the point with declare_measurement_point(...)."
        )
    if len({value for _, value, _ in found}) > 1:
        listed = ", ".join(f"{sid}: {value:g} rpm" for sid, value, _ in found)
        raise InvalidInputError(
            f"The channels declare different speeds ({listed}); the assessment needs "
            f"records of one operating condition. Pass rpm=... to state the speed, or "
            f"assess the channels of each speed separately."
        )
    _, value, source = found[0]
    return value, "measurement" if source == "measurement" else "point"


def _shaft_location(info: StoredSignalInfo) -> Optional[str]:
    """'asset/point' of a signal that declares a measurement identity, else None."""
    identity = info.measurement
    if not isinstance(identity, dict):
        return None
    asset, point = identity.get("asset_id"), identity.get("measurement_point_id")
    if isinstance(asset, str) and isinstance(point, str):
        return f"{asset}/{point}"
    return None


def _positive_power(value: object, signal_id: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise InvalidInputError(
            f"The measurement point of signal '{signal_id}' declares machine_power_kw "
            f"{value!r}, which is not a positive number; re-declare the point or pass "
            f"machine_power_kw= to this call."
        )
    return float(value)


def _six_significant(value: Any) -> Any:
    """Floats of a result rounded to 6 significant digits, recursively.

    The computation keeps full precision; only the returned numbers are
    rounded, which halves the size of the response an LLM client reads.
    """
    if isinstance(value, float):
        return float(f"{value:.6g}") if math.isfinite(value) else value
    if isinstance(value, dict):
        return {k: _six_significant(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_six_significant(v) for v in value]
    return value


async def assess_shaft_fault_evidence(
    ctx: Context,
    signal_ids: list[str],
    rpm: Optional[float] = None,
    directions: Optional[list[Optional[ShaftDirection]]] = None,
    machine_group: Optional[Literal[1, 2]] = None,
    support_type: Optional[Literal["rigid", "flexible"]] = None,
    machine_power_kw: Optional[float] = None,
    speed_tolerance_pct: float = _SHAFT_DEFAULT_TOLERANCE,
    max_order: int = _SHAFT_DEFAULT_MAX_ORDER,
    line_frequency_hz: Optional[float] = None,
    detail: ShaftDetail = "summary",
) -> ShaftFaultEvidenceResult:
    """EXPERIMENTAL evidence assessment for unbalance, misalignment and looseness.

    Measures the lines at integer and half shaft orders (0.5X up to max_order) of one to
    six channels of one machine at one operating condition, tests each against its local
    noise floor, and reports for each fault family which observations match the pattern
    this assessment uses for it, what conflicts with it, which measurements are missing
    and what else could explain it. The patterns use fixed cut points of this assessment
    (each hypothesis states its pattern_definition), not validated thresholds, and are
    not validated as fault detectors. A significant line means a periodic component
    stands above the noise floor, which is normal for shaft orders, not that it is
    abnormal. Records at one operating condition cannot establish any of these faults,
    and this version attributes none: an observed pattern is 'inconclusive'
    (pattern_observed true, reason attribution_not_validated), an absent one
    'not_observed'; resonance is always 'not_assessable_from_record'. An observed
    pattern stays evidence. ISO 20816-3 severity, evaluated only with a declared unit,
    machine group and support type, is per-channel context, never evidence of a specific
    fault. The limitations field states what the result cannot establish, including the
    measured false-alarm rates of the line test.

    A status here does not verify a fault: passing a family to
    generate_maintenance_recommendations does not make it a finding. When
    diagnose_vibration reports a strongest line near 1x or 2x of a signal also passed
    here, it reads the same spectrum of that signal: a pattern here that rests on that
    line repeats the observation, and the two readings of that line do not corroborate
    each other.

    Args:
        ctx: MCP context. Unused.
        signal_ids: One to six stored signals of one machine at one operating condition
            (for example horizontal, vertical and axial at a bearing).
        rpm: Shaft speed in RPM, positive and finite. Optional: the speed the channels
            declare (companion "measurement" rpm, then the point's nominal_rpm); never
            estimated or defaulted. parameter_sources says where it came from.
        directions: Direction of each channel, aligned with signal_ids ('horizontal',
            'vertical', 'axial', 'x', 'y', 'z', or null for the declared one). Patterns
            on a channel without a declared horizontal, vertical or axial direction stay
            inconclusive.
        machine_group: ISO 20816-3 group, 1 (above 300 kW) or 2 (15 to 300 kW).
            Optional: the points' declaration. No default: without it no overall
            severity.
        support_type: 'rigid' or 'flexible'. Optional: the points' declaration. No
            default.
        machine_power_kw: Rated power in kW, if known. Below 15 kW the zone is not used
            as context.
        speed_tolerance_pct: Speed uncertainty in percent (default 5, at most 15);
            smaller for a measured speed.
        max_order: Highest integer order tested, 2 to 20 (default 10).
        line_frequency_hz: Supply frequency in Hz, if known; for a variable-frequency
            drive, its output frequency. When omitted only 50 and 60 Hz are checked,
            which covers line-fed motors only.
        detail: 'summary' (default) or 'full' (every order line and comparison, and the
            full line-test policy).

    Returns:
        ShaftFaultEvidenceResult. summary and each hypothesis statement are server
            sentences: quote them, never restate them more strongly.

    Raises:
        ValueError: Empty, over six or repeated signal_ids, mismatched directions, an
            invalid rpm, parameter or sample, no speed, channels declaring different
            speeds or classes, a malformed declaration, or no sampling rate.
    """
    if rpm is not None:
        validate_rpm(rpm, source="the rpm parameter", optional=True)
    if detail not in ("summary", "full"):
        raise InvalidInputError(
            f"detail must be 'summary' or 'full', got {detail!r} — pass 'full' for "
            f"every order line and the full policy and source texts."
        )
    if not signal_ids or len(signal_ids) > _SHAFT_MAX_CHANNELS:
        raise InvalidInputError(
            f"signal_ids must name 1 to {_SHAFT_MAX_CHANNELS} stored signals, got "
            f"{len(signal_ids)} — pass the channels of one machine at one operating "
            f"condition."
        )
    if len(set(signal_ids)) != len(signal_ids):
        raise InvalidInputError(
            f"Each channel must be a different signal, got {signal_ids} — remove the "
            f"repeated ids."
        )
    if directions is not None and len(directions) != len(signal_ids):
        raise InvalidInputError(
            f"directions has {len(directions)} entries for {len(signal_ids)} signals — "
            f"pass one direction (or null) per signal id, in the same order."
        )

    resolved = [resolve_signal(sid) for sid in signal_ids]
    infos = [info for _, info in resolved]
    # Each point is read once; an unreadable ledger counts as no point.
    contexts = [
        _declared_context(
            sid, info.measurement, _point_context_for(sid, info.measurement)
        )
        for sid, info in zip(signal_ids, infos)
    ]
    effective_rpm, rpm_source = _shaft_rpm(signal_ids, contexts, rpm)
    sources: dict[str, ShaftParameterSource] = {"rpm": rpm_source}
    group: Optional[int] = machine_group
    support: Optional[str] = support_type
    power: Optional[float] = machine_power_kw
    if group is None:
        group, sources["machine_group"] = _shaft_declared(
            signal_ids,
            contexts,
            "machine_group",
            "machine groups",
            "machine_group",
            _point_machine_group,
        )
    else:
        sources["machine_group"] = "explicit"
    if support is None:
        support, sources["support_type"] = _shaft_declared(
            signal_ids,
            contexts,
            "support_type",
            "support types",
            "support_type",
            _point_support_type,
        )
    else:
        sources["support_type"] = "explicit"
    if power is None:
        power, sources["machine_power_kw"] = _shaft_declared(
            signal_ids,
            contexts,
            "machine_power_kw",
            "machine powers",
            "machine_power_kw",
            _positive_power,
        )
    else:
        sources["machine_power_kw"] = "explicit"

    channels = []
    direction_sources: list[ShaftParameterSource] = []
    for n, (sid, (data, info)) in enumerate(zip(signal_ids, resolved)):
        direction = directions[n] if directions is not None else None
        direction_sources.append("explicit" if direction is not None else "none")
        if direction is None and isinstance(info.measurement, dict):
            direction = info.measurement.get("direction")
            if direction is not None:
                direction_sources[-1] = "measurement"
        channels.append(
            {
                "signal": data,
                "fs": info.sampling_rate,
                "signal_id": sid,
                "signal_unit": info.signal_unit,
                "direction": direction,
                "location": _shaft_location(info),
                "acquisition_eligibility": acquisition_eligibility_from_companion(
                    info.source_metadata
                ),
            }
        )

    result = _assess_shaft_fault_evidence(
        channels,
        effective_rpm,
        machine_group=group,
        support_type=support,
        machine_power_kw=power,
        speed_tolerance_pct=speed_tolerance_pct,
        max_order=max_order,
        line_frequency_hz=line_frequency_hz,
    )
    result = _six_significant(_shaft_with_detail(result, detail))
    for channel, direction_source in zip(result["channels"], direction_sources):
        channel["direction_source"] = direction_source
    logger.info(f"Shaft-order evidence for {signal_ids}: {result['summary']}")
    return ShaftFaultEvidenceResult(
        **result, rpm=effective_rpm, parameter_sources=sources
    )


def register(mcp: MCPServer) -> None:
    """Register diagnostics, anomaly-detection, and documentation tools on *mcp*."""
    mcp.tool()(refusal_boundary(assess_severity))
    mcp.tool()(refusal_boundary(train_anomaly_model))
    mcp.tool()(refusal_boundary(predict_anomalies))
    mcp.tool()(refusal_boundary(list_machine_manuals))
    mcp.tool()(refusal_boundary(extract_manual_specs))
    mcp.tool()(refusal_boundary(calculate_bearing_characteristic_frequencies))
    mcp.tool()(refusal_boundary(read_manual_excerpt))
    mcp.tool()(refusal_boundary(search_bearing_catalog))
    mcp.tool()(refusal_boundary(search_documentation))
    mcp.tool()(refusal_boundary(check_bearing_faults))
    mcp.tool()(refusal_boundary(diagnose_vibration))
    mcp.tool()(refusal_boundary(assess_shaft_fault_evidence))
