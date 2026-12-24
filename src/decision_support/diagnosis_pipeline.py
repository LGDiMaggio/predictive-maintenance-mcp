"""
Integrated vibration diagnosis pipeline.

Combines FFT, PSD, STFT, bearing fault detection, ISO severity,
and anomaly detection (OneClassSVM) into a single coherent diagnostic
result with an evidence-strength rating and actionable recommendations.

The ``evidence_strength`` field is categorical (none/weak/moderate/strong)
and counts the findings of the analyses that ran, of which only the ISO zone
counts as one: "weak" in zone C, "moderate" in zone D, never "strong". Bearing
lines and anomaly labels are reported, not counted. It is never presented as a
probability and never names or confirms a fault type.
"""

import hashlib
import json
import logging
import pickle
from typing import Any, Literal, NamedTuple, Optional

import numpy as np
import pandas as pd
import scipy
import sklearn

from ..config import MODELS_DIR
from ..file_text import LABEL_CHARS, escape_file_text
from ..path_safety import ModelPaths, resolve_model_paths
from ..signal_processing import features as _features
from ..signal_processing.spectral import (
    amplitude_spectrum,
    compute_psd,
    compute_stft_spectrogram,
    resolve_envelope_band,
)
from ..signal_processing.features import (
    MODEL_SEGMENT_REMEDY,
    plan_segments,
    segment_features,
)
from ..signal_acquisition.repository import VALID_SIGNAL_UNITS, normalize_signal_unit
from ..signal_validation import (
    InvalidInputError,
    validate_rpm,
    validate_signal_and_fs,
)
from ..diagnostics.bearing_analyzer import (
    check_all_bearing_faults,
    check_bearing_faults_from_geometry,
    designation_with_geometry_message,
    incomplete_geometry_message,
)
from ..diagnostics.bearing_catalog import lookup_bearing
from ..diagnostics.bearing_claims import (
    UNKNOWN,
    claim_actions,
    pipeline_statement,
)
from ..diagnostics.iso20816 import assess_severity_with_axis
from .advisory import ACCEPTABLE_ZONES, NOT_COMPUTED, score_evidence_strength
from .anomaly_labels import health_label
from .statements import STATEMENTS, rates_text, shown_rate

logger = logging.getLogger(__name__)


def _refused_iso_block(signal_id: str, reason: str, remedy: str) -> dict:
    """Build the schema-level refused ISO severity block.

    Compatible with :class:`~predictive_maintenance_mcp.models.ISOSeverityRefusal`.
    The refusal lives in the result SCHEMA (status/reason/remedy fields), not
    in log prose an LLM client can lose.
    """
    return {
        "status": "refused",
        "signal_id": signal_id,
        "reason": reason,
        "remedy": remedy,
    }


def _bearing_check(
    status: str,
    reason_code: Optional[str] = None,
    reason: Optional[str] = None,
    remedy: Optional[str] = None,
) -> dict:
    """Build the ``bearing_check`` block (``models.BearingCheckOutcome``)."""
    return {
        "status": status,
        "reason_code": reason_code,
        "reason": reason,
        "remedy": remedy,
    }


def _not_in_catalog_check(bearing_id: str, rpm: float, signal_id: str) -> dict:
    """The check cannot run: the catalog has no geometry for *bearing_id*."""
    call = f"check_bearing_faults(signal_id={signal_id!r}, rpm={rpm:.10g}"
    return _bearing_check(
        "not_computed",
        reason_code="not_in_catalog",
        reason=(
            f"Bearing {bearing_id!r} is not in the bearing catalog, so its "
            f"characteristic frequencies (BPFO, BPFI, BSF, FTF) could not be "
            f"computed."
        ),
        remedy=(
            f"The bearing check of this diagnosis runs only for a designation "
            f"in the bearing catalog. search_bearing_catalog(bearing_id="
            f"{bearing_id!r}) lists the designations the catalog holds, "
            "in case the same bearing is listed there under an alias of this "
            "designation; never pass a different bearing's designation. Otherwise pass "
            "the geometry from the bearing manufacturer's data, never estimated, to "
            "diagnose_vibration (num_balls=..., ball_diameter_mm=..., "
            "pitch_diameter_mm=..., contact_angle_deg=...), or check "
            f"the bearing with {call}, num_balls=..., ball_diameter_mm=..., "
            f"pitch_diameter_mm=..., contact_angle_deg=...), taking the "
            f"geometry from the bearing manufacturer's data and never "
            f"estimating it, or with {call}, frequencies={{'BPFO': ..., "
            f"'BPFI': ..., 'BSF': ..., 'FTF': ...}}) giving its characteristic "
            f"frequencies in Hz."
        ),
    )


def _empty_envelope_band_check(bearing_id: Optional[str], fs: float) -> dict:
    """The check cannot run: its default envelope band is empty at *fs*.

    The band is 500 Hz up to just below Nyquist (``resolve_envelope_band``),
    so it is empty at fs <= 1002 Hz and reaches 500-5000 Hz only above
    10 kHz (10002 Hz): the numbers the remedy names, pinned by the tests.
    A ``bearing_id`` of None is the explicit-geometry route, whose reason
    names the geometry given instead of a designation.
    """
    return _bearing_check(
        "not_computed",
        reason_code="envelope_band_unusable",
        reason=(
            f"At fs={fs:g} Hz the envelope band of the bearing check, from "
            f"500 Hz to just below the Nyquist frequency ({fs / 2:g} Hz), "
            f"is empty, so no envelope spectrum could be computed for "
            + (
                "the bearing geometry given."
                if bearing_id is None
                else f"bearing {bearing_id!r}."
            )
        ),
        remedy=(
            "Re-acquire the signal at a higher sampling rate, then re-run the "
            "diagnosis. The envelope band of the bearing check runs from "
            "500 Hz to just below half the sampling rate: it is empty at "
            "1002 Hz or less, and it reaches its full width, 500 to 5000 Hz, "
            "only above 10 kHz."
        ),
    )


#: Fewest samples the bearing check's envelope band-pass filter runs on:
#: ``sosfiltfilt`` pads 27 samples (scipy's default padlen for the 4th-order
#: band) and needs a longer signal. Pinned against scipy by the tests.
_ENVELOPE_FILTER_MIN_SAMPLES = 28


def _refuse_signal_too_short_for_the_bearing_check(
    signal: np.ndarray, fs: float
) -> None:
    """Refuse, with the project's own message, a signal the filter cannot take.

    The filter's minimum only lets it run; the message says so, because a
    record that just meets it resolves the envelope spectrum far too coarsely
    for a meaningful check.

    Raises:
        InvalidInputError: If the signal has fewer samples than the filter needs.
    """
    n = len(signal)
    if n >= _ENVELOPE_FILTER_MIN_SAMPLES:
        return
    duration_s = n / fs
    raise InvalidInputError(
        f"The bearing check cannot run on this signal: its envelope band-pass "
        f"filter runs forward and backward and needs at least "
        f"{_ENVELOPE_FILTER_MIN_SAMPLES} samples, and the signal has {n}. "
        f"Meeting that minimum only lets the filter run; it does not make the "
        f"check meaningful. The envelope spectrum resolves frequencies only to "
        f"1 / duration ({1 / duration_s:.4g} Hz for this {duration_s:.4g} s "
        f"signal), while the characteristic bearing frequencies depend on "
        f"shaft speed and bearing geometry, so a meaningful check needs a "
        f"record many shaft revolutions long. Load or re-acquire a "
        f"longer record of the measurement, then re-run the diagnosis."
    )


def _unrunnable_bearing_check(
    bearing_id: str, fs: float, rpm: float, signal_id: str
) -> Optional[dict]:
    """The not-computed block when the check cannot run, else None.

    The sampling rate comes first: an empty envelope band blocks every route
    of the check, the geometry and frequency routes the catalog remedy names
    included, so re-acquiring is the first thing to fix.
    """
    try:
        resolve_envelope_band(fs)
    except ValueError:
        return _empty_envelope_band_check(bearing_id, fs)
    if lookup_bearing(bearing_id) is None:
        return _not_in_catalog_check(bearing_id, rpm, signal_id)
    return None


def _compute_fft_summary(
    signal: np.ndarray, fs: float, num_peaks: int = 10
) -> dict[str, Any]:
    """Compute FFT and return compact summary.

    The spectrum is ``spectral.amplitude_spectrum`` (Hamming, ``2|X|/N``),
    the same core ``analyze_fft`` and the asset ledger's 1x amplitude use.
    """
    freqs, mags = amplitude_spectrum(signal, fs)

    peak_idx = int(np.argmax(mags))
    peak_freq = float(freqs[peak_idx])
    peak_mag = float(mags[peak_idx])
    rms_spectral = float(np.sqrt(np.mean(mags**2)))

    # Top peaks
    order = np.argsort(mags)[::-1][:num_peaks]
    top_peaks = [
        {
            "frequency_hz": round(float(freqs[i]), 2),
            "magnitude": round(float(mags[i]), 6),
        }
        for i in np.sort(order)
    ]

    return {
        "peak_frequency_hz": round(peak_freq, 2),
        "peak_magnitude": round(peak_mag, 6),
        "rms_spectral": round(rms_spectral, 6),
        "num_bins": len(freqs),
        "top_peaks": top_peaks,
    }


# ---------------------------------------------------------------------------
# Saved anomaly models: the manifest, and the checks made before loading
# ---------------------------------------------------------------------------

#: The libraries whose versions a manifest records and a prediction compares.
MANIFEST_LIBRARIES = ("numpy", "scipy", "scikit-learn", "pandas")
_HASHED_PARTS = ("model", "scaler", "pca", "metadata")
_PICKLED_PARTS = ("model", "scaler", "pca")

EARLIER_VERSION = "earlier_version"
NOT_LOADABLE = "not_loadable"
HASH_MISMATCH = "hash_mismatch"
FEATURE_VERSION_MISMATCH = "feature_version_mismatch"


class SavedModelCheck(NamedTuple):
    """The outcome of the checks on a saved model's files, made without
    un-pickling anything."""

    #: None when every check passed, otherwise the first one that failed.
    problem: Optional[str]
    #: The parsed metadata and manifest, once they could be read.
    metadata: Optional[dict[str, Any]] = None
    manifest: Optional[dict[str, Any]] = None
    #: The bytes of the pickled files, exactly as hashed, when every check passed.
    artefacts: Optional[dict[str, bytes]] = None


class ModelNotLoadable(Exception):
    """A saved model passed every check but could not be un-pickled."""


def installed_library_versions() -> dict[str, str]:
    """The installed versions of the libraries a manifest records."""
    return {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
    }


def content_sha256(values: np.ndarray) -> str:
    """The SHA-256 of a signal's samples, as little-endian float64."""
    return hashlib.sha256(
        np.ascontiguousarray(values, dtype="<f8").tobytes()
    ).hexdigest()


def build_model_manifest(
    paths: ModelPaths,
    *,
    signal_unit: Optional[str],
    sampling_rates: list[float],
    segment_duration: float,
    overlap_ratio: float,
    training_signals: dict[str, list[dict[str, str]]],
) -> dict[str, Any]:
    """The manifest of a model whose model, scaler, PCA and metadata files were
    just written: the versions it was built with, what it was trained on, and
    the hash of each of those files.

    Args:
        paths: The model's paths; the four hashed files must exist.
        signal_unit: The unit every training signal declares.
        sampling_rates: The rates of the signals the model was fit on.
        segment_duration: The training segment duration in seconds.
        overlap_ratio: The training overlap ratio.
        training_signals: Each list of training signals, as entries with
            ``signal_id`` and ``content_sha256``.

    Returns:
        The manifest, ready to be written as JSON.
    """
    return {
        "manifest_version": 1,
        "library_versions": installed_library_versions(),
        "feature_version": _features.FEATURE_VERSION,
        "signal_unit": signal_unit,
        "sampling_rates": sorted({float(rate) for rate in sampling_rates}),
        "segmentation": {
            "segment_duration": segment_duration,
            "overlap_ratio": overlap_ratio,
        },
        "training_signals": training_signals,
        "artefact_sha256": {
            part: hashlib.sha256(getattr(paths, part).read_bytes()).hexdigest()
            for part in _HASHED_PARTS
        },
    }


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _well_formed(manifest: Any) -> bool:
    """Whether a parsed manifest holds every entry the checks read."""
    if not isinstance(manifest, dict):
        return False
    hashes = manifest.get("artefact_sha256")
    versions = manifest.get("library_versions")
    rates = manifest.get("sampling_rates")
    return (
        isinstance(hashes, dict)
        and all(isinstance(hashes.get(part), str) for part in _HASHED_PARTS)
        and isinstance(versions, dict)
        and all(isinstance(versions.get(lib), str) for lib in MANIFEST_LIBRARIES)
        and isinstance(rates, list)
        and bool(rates)
        and all(_is_number(rate) for rate in rates)
        and isinstance(manifest.get("signal_unit"), str)
        and isinstance(manifest.get("feature_version"), int)
        and not isinstance(manifest.get("feature_version"), bool)
    )


def check_saved_model(paths: ModelPaths) -> SavedModelCheck:
    """Check a saved model's files, in order, before anything is un-pickled.

    1. A model without a manifest was saved by an earlier version.
    2. Every file can be read, and the metadata and manifest parse. A
       truncated or corrupt model file still reads, so it fails the next check.
    3. The model, scaler, PCA and metadata files match the manifest's hashes.
    4. The model's feature version is the one this server computes.

    The model file itself is taken to exist: a missing one is a model that was
    not found, which each caller reports in its own way.

    Args:
        paths: The model's paths.

    Returns:
        The outcome; when every check passed it carries the hashed bytes the
        model must be un-pickled from.
    """
    if not paths.manifest.exists():
        return SavedModelCheck(EARLIER_VERSION)
    try:
        raw = {
            part: getattr(paths, part).read_bytes()
            for part in (*_HASHED_PARTS, "manifest")
        }
        metadata = json.loads(raw["metadata"])
        manifest = json.loads(raw["manifest"])
    except (OSError, ValueError):
        # ValueError covers JSON that does not parse and bytes that do not decode.
        return SavedModelCheck(NOT_LOADABLE)
    if not isinstance(metadata, dict) or not _well_formed(manifest):
        return SavedModelCheck(NOT_LOADABLE)
    hashes = manifest["artefact_sha256"]
    if any(
        hashlib.sha256(raw[part]).hexdigest() != hashes[part] for part in _HASHED_PARTS
    ):
        return SavedModelCheck(HASH_MISMATCH, metadata, manifest)
    if manifest["feature_version"] != _features.FEATURE_VERSION:
        return SavedModelCheck(FEATURE_VERSION_MISMATCH, metadata, manifest)
    return SavedModelCheck(
        None, metadata, manifest, {part: raw[part] for part in _PICKLED_PARTS}
    )


def load_checked_model(saved: SavedModelCheck) -> tuple[Any, Any, Any]:
    """Un-pickle the model, scaler and PCA of a model that passed every check,
    from the bytes that were hashed.

    Raises:
        ModelNotLoadable: If any of them cannot be un-pickled, for example
            under library versions other than the ones it was saved with.
    """
    try:
        model, scaler, pca = (
            pickle.loads(saved.artefacts[part]) for part in _PICKLED_PARTS
        )
    except Exception as exc:  # every failure of the un-pickling itself
        raise ModelNotLoadable(str(exc)) from exc
    return model, scaler, pca


def library_version_differences(
    manifest: dict[str, Any],
) -> Optional[dict[str, dict[str, str]]]:
    """The libraries whose installed version differs from the one the model was
    trained with, or None when every version matches."""
    trained = manifest["library_versions"]
    installed = installed_library_versions()
    differences = {
        library: {"trained": trained[library], "installed": installed[library]}
        for library in MANIFEST_LIBRARIES
        if trained[library] != installed[library]
    }
    return differences or None


_NOT_COMPUTED_REASONS = {
    EARLIER_VERSION: "diagnosis_anomaly_reason_earlier_version",
    NOT_LOADABLE: "diagnosis_anomaly_reason_not_loadable",
    HASH_MISMATCH: "diagnosis_anomaly_reason_hash_mismatch",
    FEATURE_VERSION_MISMATCH: "diagnosis_anomaly_reason_feature_version",
}


def _anomaly_not_computed(reason: str, remedy: str) -> dict:
    """The anomaly section of a model that gave no verdict, with why and what to do."""
    return {"status": NOT_COMPUTED, "reason": reason, "remedy": remedy}


def _model_not_computed(
    problem: str, model_name: str, manifest: Optional[dict[str, Any]]
) -> dict:
    """The not-computed section for a model a check refused."""
    values: dict[str, Any] = {"model_name": model_name}
    if problem == FEATURE_VERSION_MISMATCH and manifest is not None:
        values["model_feature_version"] = manifest["feature_version"]
        values["server_feature_version"] = _features.FEATURE_VERSION
    return _anomaly_not_computed(
        reason=STATEMENTS[_NOT_COMPUTED_REASONS[problem]].format(**values),
        remedy=STATEMENTS["diagnosis_anomaly_remedy_retrain"],
    )


def _shown_model_name(model_name: str) -> str:
    """The caller's name as a sentence may quote it: escaped, with its quotes
    escaped so it cannot close the quotation, and cut when it is long. A name
    the models folder can hold, unless it is that long, is unchanged."""
    text, cut = escape_file_text(model_name, cap=LABEL_CHARS)
    return text.replace("'", "\\'") + ("..." if cut else "")


def _unusable_model(reason_key: str, remedy_key: str, **values: Any) -> dict:
    """The not-computed section for a named model that cannot be used."""
    return _anomaly_not_computed(
        reason=STATEMENTS[reason_key].format(**values),
        remedy=STATEMENTS[remedy_key].format(**values),
    )


def _incompatible_signal(
    fs: float, signal_unit: Optional[str], manifest: dict[str, Any], model_name: str
) -> Optional[dict]:
    """The not-computed section for a signal whose rate or unit the model was
    not trained on, or None when both match.

    The rate comes first and is compared exactly with every training rate.
    """
    rates = [float(rate) for rate in manifest["sampling_rates"]]
    training_unit = manifest["signal_unit"]
    if float(fs) not in rates:
        return _unusable_model(
            "diagnosis_anomaly_reason_rate",
            "diagnosis_anomaly_remedy_rate",
            signal_rate=shown_rate(fs),
            model_name=model_name,
            training_rates=rates_text(rates),
        )
    if signal_unit is None:
        return _unusable_model(
            "diagnosis_anomaly_reason_no_unit",
            "diagnosis_anomaly_remedy_no_unit",
            model_name=model_name,
            training_unit=training_unit,
        )
    if signal_unit != training_unit:
        return _unusable_model(
            "diagnosis_anomaly_reason_other_unit",
            "diagnosis_anomaly_remedy_other_unit",
            signal_unit=signal_unit,
            model_name=model_name,
            training_unit=training_unit,
        )
    return None


def _run_anomaly_detection(
    signal: np.ndarray,
    fs: float,
    model_name: Optional[str],
    signal_unit: Optional[str],
) -> Optional[dict]:
    """Run anomaly detection with the saved model the caller names.

    Without a name no model file is read. A named model always gives a
    section. Before it is un-pickled, its files are checked against its
    manifest (:func:`check_saved_model`), then the signal's rate and unit
    against the ones it was trained on.

    Args:
        signal: 1D vibration signal.
        fs: Sampling frequency (Hz).
        model_name: Name prefix for the model's files; None or an empty string
            names no model.
        signal_unit: The signal's declared unit, normalized, or None when it
            declares none.

    Returns:
        None when no model is named. Otherwise a dict with anomaly_ratio,
        overall_health, anomaly_score, num_segments, or a not-computed section
        (``status``, ``reason``, ``remedy``) for the first of these that
        applies: no model has that name; it was saved by an earlier version,
        cannot be loaded, does not match its manifest or was built with
        another feature version; the signal's rate, then its unit, is not one
        the model was trained on; the signal is shorter than one of its
        segments; the check fails for another reason.
    """
    if not model_name:
        return None
    shown_name = _shown_model_name(model_name)
    try:
        # The name comes from the caller: an invalid one names no model, and
        # every path built from it stays inside the models folder.
        try:
            _model_paths = resolve_model_paths(MODELS_DIR, model_name)
            model_found = _model_paths.model.exists()
        except ValueError:
            model_found = False
        if not model_found:
            logger.info(f"Anomaly model '{shown_name}' not found.")
            return _unusable_model(
                "diagnosis_anomaly_reason_not_found",
                "diagnosis_anomaly_remedy_not_found",
                model_name=shown_name,
            )

        saved = check_saved_model(_model_paths)
        if saved.problem is not None:
            logger.info(f"Anomaly model '{model_name}' not used: {saved.problem}")
            return _model_not_computed(saved.problem, model_name, saved.manifest)
        incompatible = _incompatible_signal(
            fs, signal_unit, saved.manifest or {}, model_name
        )
        if incompatible is not None:
            logger.info(
                f"Anomaly model '{model_name}' not used: {incompatible['reason']}"
            )
            return incompatible
        try:
            model, scaler, pca = load_checked_model(saved)
        except ModelNotLoadable as exc:
            logger.warning(f"Anomaly model '{model_name}' could not be loaded: {exc}")
            return _model_not_computed(NOT_LOADABLE, model_name, saved.manifest)
        meta = saved.metadata or {}

        # Segment with the model's training parameters, by the rule every
        # anomaly consumer shares (one-sample minimum between segment starts).
        segment_duration = meta.get("segment_duration", 0.1)
        plan = plan_segments(
            fs,
            segment_duration,
            meta.get("overlap_ratio", 0.5),
            remedy=MODEL_SEGMENT_REMEDY,
        )

        if plan.length > len(signal):
            return _anomaly_not_computed(
                reason=STATEMENTS["diagnosis_anomaly_reason_short_record"].format(
                    n=len(signal),
                    segment_duration=segment_duration,
                    model_name=model_name,
                    fs=fs,
                ),
                remedy=STATEMENTS["diagnosis_anomaly_remedy_short_record"],
            )

        features_list = segment_features(signal, plan)

        X = pd.DataFrame(features_list).values
        X_scaled = scaler.transform(X)
        X_pca = pca.transform(X_scaled)

        predictions = model.predict(X_pca)
        anomaly_count = int(np.sum(predictions == -1))
        anomaly_ratio = float(anomaly_count / len(predictions))

        # Anomaly score (distance from decision boundary)
        anomaly_score = None
        if hasattr(model, "decision_function"):
            scores = model.decision_function(X_pca)
            anomaly_score = float(np.mean(scores))

        return {
            "anomaly_ratio": round(anomaly_ratio, 4),
            "anomaly_count": anomaly_count,
            "num_segments": len(predictions),
            "overall_health": health_label(anomaly_ratio),
            "anomaly_score": (
                round(anomaly_score, 4) if anomaly_score is not None else None
            ),
        }

    except Exception as e:
        logger.warning(f"Anomaly detection failed: {e}")
        return _unusable_model(
            "diagnosis_anomaly_reason_failed",
            "diagnosis_anomaly_remedy_failed",
            model_name=shown_name,
        )


def diagnose_vibration(
    signal: np.ndarray,
    fs: float,
    rpm: float,
    signal_id: str = "",
    bearing_id: Optional[str] = None,
    machine_group: Literal[1, 2] = 2,
    support_type: Literal["rigid", "flexible"] = "rigid",
    signal_unit: Optional[str] = None,
    anomaly_model_name: Optional[str] = None,
    unchecked_bearing: Optional[dict] = None,
    acquisition_eligibility: str = UNKNOWN,
    num_balls: Optional[int] = None,
    ball_diameter_mm: Optional[float] = None,
    pitch_diameter_mm: Optional[float] = None,
    contact_angle_deg: float = 0.0,
) -> dict:
    """Integrated vibration diagnosis pipeline.

    Runs:
    1. FFT analysis
    2. PSD (Welch method)
    3. STFT spectrogram (time-varying behavior)
    4. Bearing fault detection (if bearing_id provided; ``bearing_check``
       says whether it ran)
    5. ISO 20816-3 severity assessment (zone boundaries from
       ISO 10816-3:2009)
    6. Anomaly detection (only with the model named in anomaly_model_name)
    7. Synthesis into overall diagnosis

    The pipeline DEGRADES instead of failing when the ISO verdict cannot be
    produced honestly: with an undeclared signal unit, or a sampling rate
    that cannot cover the ISO evaluation band (Nyquist < 1 kHz), the
    ``iso_severity`` block becomes a structured refusal
    (``status: "refused"`` + ``reason`` + ``remedy``) while the spectral
    and bearing blocks still run. A named anomaly model also needs the
    declared unit. Units are never guessed from signal amplitude. The
    bearing check degrades the same way when it
    cannot run: a sampling rate that leaves the envelope band empty
    (fs <= 1002 Hz), a ``bearing_id`` the catalog lacks, or a caller's own
    ``unchecked_bearing``, gives ``bearing_faults`` None and a
    ``bearing_check`` with ``status: "not_computed"``, ``reason_code``,
    ``reason`` and ``remedy``, and the text and the recommendations say so.
    Corrupt input is the exception: a NaN or infinite sample, a non-finite
    or non-positive fs, or a shaft speed that is not a positive finite
    number invalidates every block, so the whole call raises before any
    block is computed. Anything else the bearing check refuses is raised
    too, never turned into a skipped bearing block: a fault frequency that
    rounds to zero at a fraction of 1 rpm, or a signal too short for the
    envelope filter (fewer than 28 samples). ``bearing_check`` is
    ``"not_requested"`` only without a ``bearing_id``, without a geometry and
    without an ``unchecked_bearing``.

    Args:
        signal: 1D vibration signal.
        fs: Sampling frequency (Hz).
        rpm: Machine operating speed (RPM), positive and finite.
        signal_id: Signal identifier for result labeling.
        bearing_id: Bearing designation for fault detection (optional).
        machine_group: ISO 20816-3 machine group — 1 (large, >300 kW) or
            2 (medium, 15-300 kW).
        support_type: Support type — 'rigid' or 'flexible'.
        signal_unit: DECLARED signal unit — 'g', 'm/s2', 'mm/s', or 'm/s'
            (aliases like 'm/s²' are normalized). None means undeclared:
            the ISO severity block is refused with a remedy naming
            ``load_signal(signal_unit=...)``.
        anomaly_model_name: Name of the trained anomaly model to use. None or
            an empty string names no model: none is read, and
            ``anomaly_detection`` is None. A named model that cannot be used
            gives a section with ``status: "not_computed"``.
        unchecked_bearing: A ``not_computed`` ``bearing_check`` block the
            caller determined without a ``bearing_id`` (the MCP tool's point
            that declares fault orders only). Reported, synthesized and
            recommended like the pipeline's own; ignored when ``bearing_id``
            is given.
        acquisition_eligibility: "known_inapplicable" when the signal's own
            companion metadata declares a generated signal without noise
            (the bearing claim is then withheld), else "unknown"; passed to
            the bearing check.
        num_balls: Number of rolling elements, for the explicit-geometry route.
            Pass it with ball_diameter_mm and pitch_diameter_mm, taken from the
            bearing manufacturer's data for this machine and never estimated.
            The geometry route and bearing_id are alternatives: passing both is
            refused.
        ball_diameter_mm: Ball or roller diameter Bd in mm (explicit-geometry
            route).
        pitch_diameter_mm: Pitch circle diameter Pd in mm (explicit-geometry
            route).
        contact_angle_deg: Contact angle in degrees (explicit-geometry route;
            default 0.0).

    Returns:
        Dict compatible with DiagnosisResult — ``iso_severity`` is either an
        assessed block (``status: "assessed"``) or a refusal
        (``status: "refused"``); ``bearing_check`` has ``status``
        ``"assessed"``, ``"not_requested"`` or ``"not_computed"``.

    Raises:
        ValueError: If signal_unit is provided but is not a recognized unit
            (caller misuse — distinct from the honest "undeclared" refusal),
            if fs or rpm is not a positive finite number, if any sample is
            NaN or infinite, or if the bearing check refuses its input (an
            expected frequency computed from rpm that rounds to zero, a
            signal too short for the envelope filter: ``InvalidInputError``).
    """
    # Validate a provided unit up front; None stays None (undeclared).
    declared_unit: Optional[str] = None
    if signal_unit is not None:
        declared_unit = normalize_signal_unit(signal_unit)
        if declared_unit is None:
            raise ValueError(
                f"Invalid signal_unit '{signal_unit}' — declare one of "
                f"{list(VALID_SIGNAL_UNITS)} ('g'/'m/s2' for acceleration, "
                f"'mm/s'/'m/s' for velocity), or omit it to get a structured "
                f"ISO refusal instead of a verdict."
            )

    # Corrupt input is refused here, not per block: the ISO block below turns
    # its ValueError into a refused block, so without this check a NaN
    # sample would still yield a "diagnosis". The
    # speed is checked unconditionally: without a bearing or a declared unit
    # no block looks at it, yet the synthesis still reads its 1x/2x lines.
    signal = validate_signal_and_fs(signal, fs)
    validate_rpm(rpm)

    # 1. FFT
    fft_summary = _compute_fft_summary(signal, fs)

    # 2. PSD
    psd_result = compute_psd(signal, fs, nperseg=min(1024, len(signal)))
    psd_summary = {
        "total_power": psd_result["total_power"],
        "top_peaks": psd_result["top_peaks"][:5],
        "freq_resolution": psd_result["frequency_resolution"],
    }

    # 3. STFT
    stft_result = compute_stft_spectrogram(signal, fs, nperseg=min(512, len(signal)))
    stft_summary = {
        "max_power_freq_hz": stft_result["max_power_freq_hz"],
        "max_power_time_s": stft_result["max_power_time_s"],
        "energy_per_band": stft_result["energy_per_band"],
        "num_time_bins": stft_result["num_time_bins"],
    }

    # 4. Bearing faults. A requested check runs, or bearing_check says why it
    # could not: bearing_faults=None alone reads as "no check requested".
    bearing_faults = None
    if any(p is not None for p in (num_balls, ball_diameter_mm, pitch_diameter_mm)):
        if num_balls is None or ball_diameter_mm is None or pitch_diameter_mm is None:
            raise ValueError(
                incomplete_geometry_message(
                    num_balls, ball_diameter_mm, pitch_diameter_mm
                )
            )
        if bearing_id:
            raise ValueError(
                designation_with_geometry_message(
                    bearing_id,
                    num_balls,
                    ball_diameter_mm,
                    pitch_diameter_mm,
                    contact_angle_deg,
                )
            )
        try:
            resolve_envelope_band(fs)
        except ValueError:
            bearing_check = _empty_envelope_band_check(None, fs)
        else:
            _refuse_signal_too_short_for_the_bearing_check(signal, fs)
            bearing_faults = check_bearing_faults_from_geometry(
                signal=signal,
                fs=fs,
                rpm=rpm,
                num_balls=num_balls,
                ball_diameter_mm=ball_diameter_mm,
                pitch_diameter_mm=pitch_diameter_mm,
                contact_angle_deg=contact_angle_deg,
                signal_id=signal_id,
                acquisition_eligibility=acquisition_eligibility,
            )
            bearing_check = _bearing_check("assessed")
    elif not bearing_id:
        bearing_check = unchecked_bearing or _bearing_check("not_requested")
    elif (
        unrunnable := _unrunnable_bearing_check(bearing_id, fs, rpm, signal_id)
    ) is not None:
        bearing_check = unrunnable
        logger.warning(f"Bearing analysis not computed: {unrunnable['reason']}")
    else:
        # The conditions the check cannot run under are handled above, so
        # what it raises now refuses the caller's own input (a fault frequency
        # that rounds to zero at a fraction of 1 rpm, or a signal too short
        # for the envelope filter, refused just below in the project's own
        # words): raised, never skipped.
        _refuse_signal_too_short_for_the_bearing_check(signal, fs)
        bearing_faults = check_all_bearing_faults(
            signal=signal,
            fs=fs,
            bearing_id=bearing_id,
            rpm=rpm,
            signal_id=signal_id,
            acquisition_eligibility=acquisition_eligibility,
        )
        bearing_check = _bearing_check("assessed")

    # 5. ISO severity — assessed only on a DECLARED unit and a sufficient
    # sampling rate; otherwise a schema-level refusal (the spectral and
    # bearing blocks above still run).
    if declared_unit is None:
        iso_result = _refused_iso_block(
            signal_id=signal_id,
            reason=(
                "Signal unit not declared — ISO 20816-3 severity requires "
                "knowing whether the signal is acceleration ('g'/'m/s2') or "
                "velocity ('mm/s'/'m/s'); units are never guessed from "
                "amplitude."
            ),
            remedy=(
                "Re-load the signal with load_signal(filepath=..., "
                "signal_unit='g'|'m/s2'|'mm/s'|'m/s') or add a 'signal_unit' "
                "field to the companion _metadata.json, then re-run the "
                "diagnosis."
            ),
        )
    else:
        try:
            iso_result = assess_severity_with_axis(
                signal=signal,
                fs=fs,
                machine_group=machine_group,
                support_type=support_type,
                signal_unit=declared_unit,
                operating_speed_rpm=rpm,
            )
            iso_result["signal_id"] = signal_id
            iso_result["status"] = "assessed"
        except ValueError as e:
            # E.g. Nyquist below the 1 kHz ISO evaluation band (U2 refusal).
            iso_result = _refused_iso_block(
                signal_id=signal_id,
                reason=str(e),
                remedy=(
                    "Resolve the condition in 'reason' — e.g. re-acquire the "
                    "signal at fs >= 2106 Hz so the full ISO 20816-3 "
                    "evaluation band (up to 1 kHz) is covered — then re-run "
                    "the diagnosis. The spectral/bearing/anomaly blocks in "
                    "this result are unaffected."
                ),
            )

    # 6. Anomaly detection, only with a model the caller names
    anomaly_result = _run_anomaly_detection(
        signal, fs, model_name=anomaly_model_name, signal_unit=declared_unit
    )

    # 7. Synthesis
    diagnosis_text, evidence_strength, recommendations = _synthesize_diagnosis(
        fft_summary=fft_summary,
        psd_summary=psd_summary,
        stft_summary=stft_summary,
        bearing_faults=bearing_faults,
        bearing_check=bearing_check,
        iso_severity=iso_result,
        anomaly=anomaly_result,
        rpm=rpm,
    )

    return {
        "signal_id": signal_id,
        "rpm": rpm,
        "bearing_id": bearing_id,
        "machine_group": machine_group,
        "support_type": support_type,
        "fft_summary": fft_summary,
        "psd_summary": psd_summary,
        "stft_summary": stft_summary,
        "bearing_faults": bearing_faults,
        "bearing_check": bearing_check,
        "iso_severity": iso_result,
        "anomaly_detection": anomaly_result,
        "overall_diagnosis": diagnosis_text,
        "evidence_strength": evidence_strength,
        "recommendations": recommendations,
    }


#: The window and readings statements of each shaft order.
_ORDER_LINE_KEYS = {
    1: ("diagnosis_shaft_order_window_1x", "diagnosis_shaft_order_readings_1x"),
    2: ("diagnosis_shaft_order_window_2x", "diagnosis_shaft_order_readings_2x"),
}


def _order_line_statement(order: int, ratio: float) -> str:
    """The measured-line sentence for a strongest line near *order* x shaft speed.

    The window it names matches the test in :func:`_synthesize_diagnosis`: the
    ratio lies strictly between 0.9 and 1.1, or 1.9 and 2.1. The readings list
    normal running first; every listed reading can put the strongest line at
    that order, and no source validates the order alone as a fault indicator.

    Args:
        order: 1 or 2.
        ratio: Frequency of the strongest line over the shaft frequency.
    """
    window_key, readings_key = _ORDER_LINE_KEYS[order]
    return STATEMENTS["diagnosis_shaft_order_line"].format(
        ratio=ratio,
        window=STATEMENTS[window_key],
        readings=STATEMENTS[readings_key],
        discrimination=STATEMENTS["diagnosis_shaft_order_discrimination"],
        repeat=STATEMENTS["diagnosis_shaft_order_repeat"],
    )


def _synthesize_diagnosis(
    fft_summary: dict,
    psd_summary: dict,
    stft_summary: dict,
    bearing_faults: Optional[dict],
    bearing_check: dict,
    iso_severity: dict,
    anomaly: Optional[dict],
    rpm: float,
) -> tuple[str, str, list[str]]:
    """Combine analysis results into diagnosis, evidence strength, and recommendations.

    Every sentence and action comes, by key, from :mod:`.statements` or from
    the bearing claim (:mod:`..diagnostics.bearing_claims`), and the evidence
    strength from :func:`.advisory.score_evidence_strength`, which owns the
    points and the grades. This function only decides which statements apply
    and in what order:

    - ISO severity: the zone line; zone C and zone D add their action (a zone
      outside A to C takes the zone D action), zones A and B none. A refused
      ISO block states why and recommends its remedy.
    - Shaft-order line: a strongest spectral line at 1x or 2x shaft speed is
      stated as a measurement with the readings it cannot distinguish, with
      no action.
    - Bearing claim: the claim's sentence and actions (confirmation, a
      comparison that treats every candidate alike, a reference, a repeat or
      acquisition step; never a replacement). A bearing check that was not
      computed (``bearing_check``) states why and recommends its remedy, as a
      refused ISO block does.
    - Anomaly model: its verdict line, and an action for "Faulty" or
      "Suspicious". A section that is not computed states why and recommends
      its remedy, as a refused ISO block does, with no verdict and no action.
    - The sentence that reports the grade says what it counts, that it is not
      a probability and that it identifies no fault type; the routine
      monitoring action applies when no other action does.
    """
    lines = []
    recommendations = []

    # ISO severity assessment (may be a schema-level refusal)
    if iso_severity.get("status") == "refused":
        lines.append(
            STATEMENTS["diagnosis_iso_refused"].format(reason=iso_severity["reason"])
        )
        recommendations.append(iso_severity["remedy"])
    else:
        zone = iso_severity["zone"]
        rms_vel = iso_severity["rms_velocity_mm_s"]
        # The severity word (Good/Acceptable/Unsatisfactory/Unacceptable) is
        # owned by iso20816._ZONE_INFO and arrives on the classification
        # result as ``severity_level``: render it instead of re-hardcoding
        # the four labels here (they silently drift otherwise).
        severity_word = iso_severity.get("severity_level", "")
        if severity_word:
            iso_line = STATEMENTS["diagnosis_iso_assessed"].format(
                zone=zone, severity=severity_word, rms_velocity=rms_vel
            )
        else:
            iso_line = STATEMENTS["diagnosis_iso_assessed_no_severity"].format(
                zone=zone, rms_velocity=rms_vel
            )
        lines.append(iso_line)

        if zone in ACCEPTABLE_ZONES:
            pass  # Good/Acceptable: no fault evidence, no recommendation.
        elif zone == "C":
            recommendations.append(STATEMENTS["diagnosis_action_zone_c"])
        else:  # Zone D, unacceptable (also the ladder's catch-all).
            recommendations.append(STATEMENTS["diagnosis_action_zone_d"])

    # FFT dominant frequency
    peak_f = fft_summary["peak_frequency_hz"]
    shaft_freq = rpm / 60.0
    lines.append(
        STATEMENTS["diagnosis_dominant_frequency"].format(
            peak_hz=peak_f, shaft_hz=shaft_freq
        )
    )

    # A strongest line at a shaft order is reported as a measurement, with the
    # windows the earlier fault sentences used. It adds no evidence point and
    # no recommendation: a shaft-rate line is expected on a rotating machine,
    # and the order alone does not separate normal running from the faults
    # and non-fault sources that share it.
    if shaft_freq > 0:
        ratio = peak_f / shaft_freq
        if 0.9 < ratio < 1.1:
            lines.append(_order_line_statement(1, ratio))
        elif 1.9 < ratio < 2.1:
            lines.append(_order_line_statement(2, ratio))

    if bearing_faults:
        lines.append(pipeline_statement(bearing_faults))
        recommendations.extend(claim_actions(bearing_faults))
    elif bearing_check["status"] == "not_computed":
        lines.append(
            STATEMENTS["diagnosis_bearing_not_computed"].format(
                reason=bearing_check["reason"]
            )
        )
        recommendations.append(bearing_check["remedy"])

    # Anomaly detection
    if anomaly and anomaly.get("status") == NOT_COMPUTED:
        lines.append(
            STATEMENTS["diagnosis_anomaly_not_computed"].format(
                reason=anomaly["reason"]
            )
        )
        recommendations.append(anomaly["remedy"])
    elif anomaly:
        health = anomaly["overall_health"]
        ratio = anomaly["anomaly_ratio"]
        lines.append(
            STATEMENTS["diagnosis_anomaly"].format(health=health, ratio_pct=ratio * 100)
        )
        if health == "Faulty":
            recommendations.append(STATEMENTS["diagnosis_action_anomaly_faulty"])
        elif health == "Suspicious":
            recommendations.append(STATEMENTS["diagnosis_action_anomaly_suspicious"])

    evidence_strength = score_evidence_strength(iso_severity, bearing_faults, anomaly)
    lines.append(
        STATEMENTS["diagnosis_evidence_strength"].format(strength=evidence_strength)
    )

    # Default recommendation if none generated
    if not recommendations:
        recommendations.append(STATEMENTS["diagnosis_action_default"])

    diagnosis_text = " ".join(lines)

    return diagnosis_text, evidence_strength, recommendations
