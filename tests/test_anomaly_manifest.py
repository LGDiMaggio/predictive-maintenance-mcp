"""Saved anomaly models carry a manifest that is checked before anything is loaded.

``train_anomaly_model`` writes, beside the model, scaler, PCA and metadata
files, a manifest with the library versions (NumPy, SciPy, scikit-learn and
pandas), the feature version, the unit, the sorted distinct training rates,
the segmentation, the training signals with content hashes and the hashes of
the four saved files. ``predict_anomalies``, the PCA report and the diagnosis
check it before un-pickling: a saved file that does not match its hash, a
feature version this server does not compute, a model file that is missing or
cannot be read, and metadata or manifest JSON that does not parse, or parses
without the entries the checks read, are refused,
or in the diagnosis reported as not computed, and nothing is un-pickled. A
library difference is reported and the prediction proceeds. A second training
under an existing name is refused unless ``overwrite=True`` is passed.

Every check that has to come before un-pickling runs under a spy that records
``pickle.load``, ``pickle.loads`` and ``pickle.Unpickler`` construction. The
expected texts are the approved wordings, held here independently of the
server. Everything runs in a sandbox on seeded synthetic signals (tones plus
Gaussian noise, unit g), with every by-value import of the model and report
directories patched, so nothing is read from or written to the checkout.

``unpickling_recorded``, ``write_manifest``, ``resave_manifest`` and
``copy_model`` are shared with the other anomaly test modules.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Optional
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd
import pytest
import scipy
import sklearn

from conftest import patch_data_dir
from predictive_maintenance_mcp import report_generator
from predictive_maintenance_mcp.decision_support import diagnosis_pipeline
from predictive_maintenance_mcp.decision_support.statements import STATEMENTS
from predictive_maintenance_mcp.mcp_tools import diagnostics_tools, report_tools
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository
from predictive_maintenance_mcp.signal_processing import features

FS = 10_000.0
OTHER_FS = 25_600.0
LIBRARIES = ("numpy", "scipy", "scikit-learn", "pandas")
ARTEFACTS = ("model", "scaler", "pca", "metadata")
SUFFIXES = {
    "model": "_model.pkl",
    "scaler": "_scaler.pkl",
    "pca": "_pca.pkl",
    "metadata": "_metadata.json",
    "manifest": "_manifest.json",
}

# The approved wordings.
NOT_LOADABLE = (
    "Model '{model_name}' is on disk but could not be loaded: its files may be "
    "incomplete, or it needs library versions other than the installed ones. Retrain "
    "it with train_anomaly_model on healthy signals from this machine, passing "
    "overwrite=True to replace it under the same name."
)
HASH_MISMATCH = (
    "The files of model '{model_name}' do not match the hashes in its manifest, so the "
    "model is not loaded. Retrain it with train_anomaly_model on healthy signals from "
    "this machine, passing overwrite=True to replace it under the same name."
)
FEATURE_VERSION_MISMATCH = (
    "Model '{model_name}' was built with feature version {model_feature_version}, and "
    "this server computes feature version {server_feature_version}, so its features "
    "would not match. Retrain it with train_anomaly_model on healthy signals from this "
    "machine, passing overwrite=True to replace it under the same name."
)
MODEL_EXISTS = (
    "A model named '{model_name}' already exists. Pass overwrite=True to replace it, "
    "or choose another model_name."
)
REPORT_NOT_COMPUTED = (
    "No anomaly-model verdict is available for this signal: {reason}. Without a "
    "verdict, this section says nothing about the machine's condition."
)
REASON_NOT_LOADABLE = "model '{model_name}' is on disk but could not be loaded"
REASON_HASH_MISMATCH = (
    "the files of model '{model_name}' do not match the hashes in its manifest"
)
REMEDY_RETRAIN = (
    "Retrain the model with train_anomaly_model on healthy signals from this machine, "
    "passing overwrite=True to replace it under the same name."
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def unpickling_recorded() -> Iterator[list[str]]:
    """Record every ``pickle.load``, ``pickle.loads`` and ``pickle.Unpickler``
    construction made while the block runs."""
    calls: list[str] = []
    real_load, real_loads, real_unpickler = pickle.load, pickle.loads, pickle.Unpickler

    def load(*args: Any, **kwargs: Any) -> Any:
        calls.append("pickle.load")
        return real_load(*args, **kwargs)

    def loads(*args: Any, **kwargs: Any) -> Any:
        calls.append("pickle.loads")
        return real_loads(*args, **kwargs)

    class Unpickler(real_unpickler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            calls.append("pickle.Unpickler")
            super().__init__(*args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pickle, "load", load)
        mp.setattr(pickle, "loads", loads)
        mp.setattr(pickle, "Unpickler", Unpickler)
        yield calls


def installed_versions() -> dict[str, str]:
    return {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
    }


def model_file(models_dir: Path, name: str, part: str) -> Path:
    return models_dir / f"{name}{SUFFIXES[part]}"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def content_sha256(values: np.ndarray) -> str:
    """The hash of a stored signal's samples, as little-endian float64."""
    return hashlib.sha256(
        np.ascontiguousarray(values, dtype="<f8").tobytes()
    ).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(
    models_dir: Path,
    name: str,
    *,
    signal_unit: str = "g",
    sampling_rates: tuple[float, ...] = (FS,),
    segment_duration: float = 0.1,
    overlap_ratio: float = 0.5,
) -> dict:
    """Write a manifest that matches a model's files as they are on disk, for a
    model a test builds by hand."""
    manifest = {
        "manifest_version": 1,
        "library_versions": installed_versions(),
        "feature_version": features.FEATURE_VERSION,
        "signal_unit": signal_unit,
        "sampling_rates": sorted(float(rate) for rate in sampling_rates),
        "segmentation": {
            "segment_duration": segment_duration,
            "overlap_ratio": overlap_ratio,
        },
        "training_signals": {"healthy": [], "fault": [], "healthy_validation": []},
        "artefact_sha256": {
            part: file_sha256(model_file(models_dir, name, part)) for part in ARTEFACTS
        },
    }
    model_file(models_dir, name, "manifest").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def copy_model(models_dir: Path, base: str, name: str, *, manifest: bool = True) -> str:
    """Copy *base*'s files to *name*; without its manifest when *manifest* is False,
    the way a model saved by an earlier version looks on disk."""
    parts = ARTEFACTS + (("manifest",) if manifest else ())
    for part in parts:
        model_file(models_dir, name, part).write_bytes(
            model_file(models_dir, base, part).read_bytes()
        )
    return name


def resave_manifest(models_dir: Path, name: str) -> None:
    """Rehash a copied model's files into its manifest, with the segmentation its
    metadata now records."""
    manifest = read_json(model_file(models_dir, name, "manifest"))
    metadata = read_json(model_file(models_dir, name, "metadata"))
    manifest["segmentation"] = {
        "segment_duration": metadata["segment_duration"],
        "overlap_ratio": metadata["overlap_ratio"],
    }
    manifest["artefact_sha256"] = {
        part: file_sha256(model_file(models_dir, name, part)) for part in ARTEFACTS
    }
    model_file(models_dir, name, "manifest").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def refusal_of(call: Callable[[], Any]) -> Optional[str]:
    """The message of the ValueError *call* raises, or None when it returns."""
    try:
        call()
    except ValueError as exc:
        return str(exc)
    return None


# ---------------------------------------------------------------------------
# Sandbox
# ---------------------------------------------------------------------------


def synthetic(seed: int, num_samples: int, fs: float = FS) -> np.ndarray:
    """Three tones with seeded phases plus seeded Gaussian noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(num_samples) / fs
    phases = rng.uniform(0, 2 * np.pi, 3)
    return (
        0.5 * np.sin(2 * np.pi * 25 * t + phases[0])
        + 0.2 * np.sin(2 * np.pi * 50 * t + phases[1])
        + 0.1 * np.sin(2 * np.pi * 1200 * t + phases[2])
        + 0.3 * rng.standard_normal(num_samples)
    )


def bursts(seed: int, num_samples: int) -> np.ndarray:
    """The synthetic record plus a 107 Hz train of decaying 3 kHz bursts."""
    x = synthetic(seed, num_samples)
    burst_t = np.arange(int(0.005 * FS)) / FS
    burst = 2.0 * np.exp(-burst_t / 0.001) * np.sin(2 * np.pi * 3000 * burst_t)
    for start in (np.arange(0, num_samples / FS, 1 / 107) * FS).astype(int):
        end = min(start + burst.size, x.size)
        x[start:end] += burst[: end - start]
    return x


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    """Module-wide sandbox for signals, models, reports and the ledger."""
    root = tmp_path_factory.mktemp("anomaly-manifest")
    dirs = {name: root / name for name in ("signals", "models", "reports", "ledger")}
    for path in dirs.values():
        path.mkdir()
    repo = get_repository()
    loaded: list[str] = []
    with pytest.MonkeyPatch.context() as mp:
        patch_data_dir(mp, dirs["signals"])
        mp.setenv("PMM_LEDGER_DIR", str(dirs["ledger"]))
        mp.setattr(diagnostics_tools, "MODELS_DIR", dirs["models"])
        mp.setattr(diagnosis_pipeline, "MODELS_DIR", dirs["models"])
        mp.setattr(report_tools, "MODELS_DIR", dirs["models"])
        mp.setattr(report_tools, "REPORTS_DIR", dirs["reports"])
        mp.setattr(report_generator, "REPORTS_DIR", dirs["reports"])

        def load(signal_id: str, values: np.ndarray, fs: float = FS) -> str:
            path = dirs["signals"] / f"{signal_id}.csv"
            pd.DataFrame(values).to_csv(path, index=False, header=False)
            repo.load_signal(
                path.name,
                signal_id=signal_id,
                sampling_rate=fs,
                signal_unit="g",
                overwrite=True,
            )
            loaded.append(signal_id)
            return signal_id

        yield SimpleNamespace(load=load, **dirs)
        for signal_id in loaded:
            repo.clear_signal(signal_id)


def train(**kwargs):
    return asyncio.run(diagnostics_tools.train_anomaly_model(ctx=AsyncMock(), **kwargs))


def predict(signal_id: str, model_name: str):
    return asyncio.run(
        diagnostics_tools.predict_anomalies(signal_id, model_name, ctx=AsyncMock())
    )


def pca_report(model_name: str, signal_id: str):
    return asyncio.run(
        report_tools.generate_pca_visualization_report(
            model_name, test_signal_ids=[signal_id], ctx=AsyncMock()
        )
    )


def diagnosis_block(values: np.ndarray, model_name: str) -> Optional[dict]:
    result = diagnosis_pipeline.diagnose_vibration(
        values, FS, rpm=1800, signal_unit="g", anomaly_model_name=model_name
    )
    return result["anomaly_detection"]


@pytest.fixture(scope="module")
def trained(sandbox):
    """A model tuned with a fault record and checked on a healthy record, and the
    probe every prediction reads."""
    healthy = [sandbox.load(f"mf_h{seed}", synthetic(seed, 20_000)) for seed in (1, 2)]
    fault = [sandbox.load("mf_f1", bursts(11, 20_000))]
    validation = [sandbox.load("mf_v1", synthetic(21, 10_000))]
    train(
        healthy_signal_ids=healthy,
        fault_signal_ids=fault,
        healthy_validation_ids=validation,
        model_name="mf_model",
    )
    probe_values = synthetic(40, 20_000)
    return SimpleNamespace(
        healthy=healthy,
        fault=fault,
        validation=validation,
        model="mf_model",
        probe=sandbox.load("mf_probe", probe_values),
        probe_values=probe_values,
    )


@pytest.fixture(scope="module")
def other(sandbox):
    """A second model, trained on other records, whose files are swapped in."""
    healthy = [sandbox.load(f"mf_o{seed}", synthetic(seed, 20_000)) for seed in (5, 6)]
    train(healthy_signal_ids=healthy, model_name="mf_other")
    return "mf_other"


# ---------------------------------------------------------------------------
# What the manifest records
# ---------------------------------------------------------------------------


class TestTheManifestRecords:
    def test_versions_unit_rates_segmentation_signals_and_file_hashes(
        self, sandbox, trained
    ):
        repo = get_repository()
        manifest = read_json(model_file(sandbox.models, trained.model, "manifest"))

        def signals(ids: list[str]) -> list[dict]:
            return [
                {
                    "signal_id": sid,
                    "content_sha256": content_sha256(repo.get_signal(sid)),
                }
                for sid in ids
            ]

        assert manifest["library_versions"] == installed_versions()
        assert set(manifest["library_versions"]) == set(LIBRARIES)
        assert manifest["feature_version"] == features.FEATURE_VERSION
        assert manifest["signal_unit"] == "g"
        assert manifest["sampling_rates"] == [FS]
        assert manifest["segmentation"] == {
            "segment_duration": 0.1,
            "overlap_ratio": 0.5,
        }
        assert manifest["training_signals"] == {
            "healthy": signals(trained.healthy),
            "fault": signals(trained.fault),
            "healthy_validation": signals(trained.validation),
        }
        assert manifest["artefact_sha256"] == {
            part: file_sha256(model_file(sandbox.models, trained.model, part))
            for part in ARTEFACTS
        }

    def test_the_rates_are_the_sorted_distinct_training_rates(self, sandbox):
        healthy = [
            sandbox.load("mf_r1", synthetic(31, 51_200, OTHER_FS), fs=OTHER_FS),
            sandbox.load("mf_r2", synthetic(32, 20_000)),
            sandbox.load("mf_r3", synthetic(33, 51_200, OTHER_FS), fs=OTHER_FS),
        ]
        train(healthy_signal_ids=healthy, model_name="mf_rates")
        manifest = read_json(model_file(sandbox.models, "mf_rates", "manifest"))
        assert manifest["sampling_rates"] == [FS, OTHER_FS]

    def test_the_metadata_records_the_library_versions(self, sandbox, trained):
        metadata = read_json(model_file(sandbox.models, trained.model, "metadata"))
        assert metadata["library_versions"] == installed_versions()


# ---------------------------------------------------------------------------
# The manifest is checked before anything is un-pickled
# ---------------------------------------------------------------------------


class TestTheManifestIsCheckedBeforeLoading:
    def test_a_swapped_model_file_is_refused(self, sandbox, trained, other):
        name = copy_model(sandbox.models, trained.model, "mf_swapped_model")
        model_file(sandbox.models, name, "model").write_bytes(
            model_file(sandbox.models, other, "model").read_bytes()
        )
        with unpickling_recorded() as calls:
            message = refusal_of(lambda: predict(trained.probe, name))
        assert message == HASH_MISMATCH.format(model_name=name)
        assert calls == []

    def test_a_swapped_metadata_file_is_refused(self, sandbox, trained, other):
        name = copy_model(sandbox.models, trained.model, "mf_swapped_metadata")
        model_file(sandbox.models, name, "metadata").write_bytes(
            model_file(sandbox.models, other, "metadata").read_bytes()
        )
        with unpickling_recorded() as calls:
            message = refusal_of(lambda: predict(trained.probe, name))
        assert message == HASH_MISMATCH.format(model_name=name)
        assert calls == []

    def test_the_pca_report_refuses_a_swapped_file(self, sandbox, trained, other):
        name = copy_model(sandbox.models, trained.model, "mf_swapped_pca")
        model_file(sandbox.models, name, "pca").write_bytes(
            model_file(sandbox.models, other, "pca").read_bytes()
        )
        with unpickling_recorded() as calls:
            message = refusal_of(lambda: pca_report(name, trained.probe))
        assert message == HASH_MISMATCH.format(model_name=name)
        assert calls == []

    def test_a_feature_version_change_is_refused(self, sandbox, trained, monkeypatch):
        trained_version = features.FEATURE_VERSION
        monkeypatch.setattr(features, "FEATURE_VERSION", trained_version + 1)
        with unpickling_recorded() as calls:
            message = refusal_of(lambda: predict(trained.probe, trained.model))
        assert message == FEATURE_VERSION_MISMATCH.format(
            model_name=trained.model,
            model_feature_version=trained_version,
            server_feature_version=trained_version + 1,
        )
        assert calls == []

    def test_the_hash_is_checked_before_the_rate(self, sandbox, trained, other):
        """A swapped file on a signal at another rate gives the hash refusal."""
        name = copy_model(sandbox.models, trained.model, "mf_swapped_rate")
        model_file(sandbox.models, name, "scaler").write_bytes(
            model_file(sandbox.models, other, "scaler").read_bytes()
        )
        probe = sandbox.load(
            "mf_probe_other_rate", synthetic(41, 51_200, OTHER_FS), fs=OTHER_FS
        )
        with unpickling_recorded() as calls:
            message = refusal_of(lambda: predict(probe, name))
        assert message == HASH_MISMATCH.format(model_name=name)
        assert calls == []

    def test_a_library_difference_is_reported_and_the_prediction_proceeds(
        self, sandbox, trained
    ):
        name = copy_model(sandbox.models, trained.model, "mf_libraries")
        path = model_file(sandbox.models, name, "manifest")
        manifest = read_json(path)
        manifest["library_versions"]["scikit-learn"] = "0.0.0"
        path.write_text(json.dumps(manifest), encoding="utf-8")

        changed = predict(trained.probe, name)
        unchanged = predict(trained.probe, trained.model)

        assert changed.library_version_differences == {
            "scikit-learn": {"trained": "0.0.0", "installed": sklearn.__version__}
        }
        assert unchanged.library_version_differences is None
        assert changed.num_segments == unchanged.num_segments
        assert changed.anomaly_count == unchanged.anomaly_count

    def test_control_the_spy_records_a_load(self, sandbox, trained):
        """The spy is not blind: a prediction that loads the model records it."""
        with unpickling_recorded() as calls:
            predict(trained.probe, trained.model)
        assert calls


# ---------------------------------------------------------------------------
# Replacing a model
# ---------------------------------------------------------------------------


class TestReplacingAModel:
    def test_a_second_training_under_the_same_name_is_refused(
        self, sandbox, trained, monkeypatch
    ):
        train(healthy_signal_ids=trained.healthy, model_name="mf_once")
        before = {
            part: model_file(sandbox.models, "mf_once", part).read_bytes()
            for part in (*ARTEFACTS, "manifest")
        }
        extracted: list[int] = []
        real = diagnostics_tools._segment_and_extract_features

        def recording(*args, **kwargs):
            extracted.append(1)
            return real(*args, **kwargs)

        monkeypatch.setattr(
            diagnostics_tools, "_segment_and_extract_features", recording
        )

        message = refusal_of(
            lambda: train(healthy_signal_ids=trained.validation, model_name="mf_once")
        )

        assert message == MODEL_EXISTS.format(model_name="mf_once")
        assert extracted == []
        assert {
            part: model_file(sandbox.models, "mf_once", part).read_bytes()
            for part in before
        } == before

    def test_overwrite_replaces_it(self, sandbox, trained):
        train(healthy_signal_ids=trained.healthy, model_name="mf_twice")
        train(
            healthy_signal_ids=trained.validation,
            model_name="mf_twice",
            overwrite=True,
        )
        manifest = read_json(model_file(sandbox.models, "mf_twice", "manifest"))
        assert [s["signal_id"] for s in manifest["training_signals"]["healthy"]] == (
            trained.validation
        )
        assert manifest["artefact_sha256"] == {
            part: file_sha256(model_file(sandbox.models, "mf_twice", part))
            for part in ARTEFACTS
        }


# ---------------------------------------------------------------------------
# Damaged and unloadable models
# ---------------------------------------------------------------------------


def _truncate_model(models_dir: Path, name: str) -> None:
    path = model_file(models_dir, name, "model")
    path.write_bytes(path.read_bytes()[:64])


def _corrupt_model(models_dir: Path, name: str) -> None:
    path = model_file(models_dir, name, "model")
    size = len(path.read_bytes())
    path.write_bytes(np.random.default_rng(7).bytes(size))


def _remove(part: str) -> Callable[[Path, str], None]:
    def damage(models_dir: Path, name: str) -> None:
        model_file(models_dir, name, part).unlink()

    return damage


def _unparsable(part: str) -> Callable[[Path, str], None]:
    def damage(models_dir: Path, name: str) -> None:
        model_file(models_dir, name, part).write_text("{not json", encoding="utf-8")

    return damage


def _written(part: str, value: Any) -> Callable[[Path, str], None]:
    """Write *value*, JSON that parses but has the wrong shape, as the file."""

    def damage(models_dir: Path, name: str) -> None:
        model_file(models_dir, name, part).write_text(
            json.dumps(value), encoding="utf-8"
        )

    return damage


def _manifest_changed(change: Callable[[dict], None]) -> Callable[[Path, str], None]:
    """Apply *change* to the parsed manifest and write it back; the four saved
    files and their hashes stay as they are."""

    def damage(models_dir: Path, name: str) -> None:
        path = model_file(models_dir, name, "manifest")
        manifest = read_json(path)
        change(manifest)
        path.write_text(json.dumps(manifest), encoding="utf-8")

    return damage


def _without_the_scaler_hash(manifest: dict) -> None:
    del manifest["artefact_sha256"]["scaler"]


def _with_a_numeric_unit(manifest: dict) -> None:
    manifest["signal_unit"] = 1


#: Each damage, the prediction refusal and the reason of the not-computed section.
DAMAGES = {
    "truncated_model": (_truncate_model, HASH_MISMATCH, REASON_HASH_MISMATCH),
    "corrupt_model": (_corrupt_model, HASH_MISMATCH, REASON_HASH_MISMATCH),
    "missing_scaler": (_remove("scaler"), NOT_LOADABLE, REASON_NOT_LOADABLE),
    "missing_pca": (_remove("pca"), NOT_LOADABLE, REASON_NOT_LOADABLE),
    "unparsable_metadata": (_unparsable("metadata"), NOT_LOADABLE, REASON_NOT_LOADABLE),
    "unparsable_manifest": (_unparsable("manifest"), NOT_LOADABLE, REASON_NOT_LOADABLE),
    "empty_manifest": (_written("manifest", {}), NOT_LOADABLE, REASON_NOT_LOADABLE),
    "metadata_not_an_object": (
        _written("metadata", []),
        NOT_LOADABLE,
        REASON_NOT_LOADABLE,
    ),
    "manifest_missing_a_hash": (
        _manifest_changed(_without_the_scaler_hash),
        NOT_LOADABLE,
        REASON_NOT_LOADABLE,
    ),
    "manifest_unit_not_a_string": (
        _manifest_changed(_with_a_numeric_unit),
        NOT_LOADABLE,
        REASON_NOT_LOADABLE,
    ),
}


def outcome_message(call: Callable[[], Any]) -> Optional[str]:
    """The message of the ValueError *call* raises, the type and message of any
    other exception it raises, or None when it returns."""
    try:
        call()
    except ValueError as exc:
        return str(exc)
    except Exception as exc:  # noqa: BLE001 - any other failure is a finding
        return f"{type(exc).__name__}: {exc}"
    return None


def _report_statements(
    monkeypatch, models_dir: Path, signal_id: str, model_name: str
) -> list[str]:
    monkeypatch.setattr(diagnosis_pipeline, "MODELS_DIR", models_dir)
    result = asyncio.run(
        report_tools.generate_diagnostic_report(
            signal_id,
            rpm=1800,
            formats=["html"],
            ctx=AsyncMock(),
            anomaly_model_name=model_name,
        )
    )
    return result["statements"]


class TestDamagedAndUnloadableModels:
    @pytest.mark.parametrize("damage", sorted(DAMAGES))
    def test_prediction_refuses_and_the_diagnosis_says_why(
        self, sandbox, trained, damage
    ):
        apply, refusal, reason = DAMAGES[damage]
        name = copy_model(sandbox.models, trained.model, f"mf_{damage}")
        apply(sandbox.models, name)

        with unpickling_recorded() as calls:
            message = refusal_of(lambda: predict(trained.probe, name))
            block = diagnosis_block(trained.probe_values, name)

        assert message == refusal.format(model_name=name)
        assert block == {
            "status": "not_computed",
            "reason": reason.format(model_name=name),
            "remedy": REMEDY_RETRAIN,
        }
        assert calls == []

    @pytest.mark.parametrize("damage", sorted(DAMAGES))
    def test_the_report_says_why_and_not_that_no_model_was_named(
        self, sandbox, trained, damage, tmp_path, monkeypatch
    ):
        apply, _, reason = DAMAGES[damage]
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        name = "bearing_health_model"
        for part in (*ARTEFACTS, "manifest"):
            model_file(models_dir, name, part).write_bytes(
                model_file(sandbox.models, trained.model, part).read_bytes()
            )
        apply(models_dir, name)

        with unpickling_recorded() as calls:
            statements = _report_statements(
                monkeypatch, models_dir, trained.probe, name
            )

        assert (
            REPORT_NOT_COMPUTED.format(reason=reason.format(model_name=name))
            in statements
        )
        assert STATEMENTS["report_anomaly_absent"] not in statements
        assert calls == []

    def test_an_unpickling_failure_after_every_check(
        self, sandbox, trained, monkeypatch
    ):
        """A failure inside the un-pickling itself, after every check passed,
        is the could-not-be-loaded refusal, never the library's own error text."""

        def failing(*args, **kwargs):
            raise OSError(2, "No such file or directory")

        monkeypatch.setattr(pickle, "loads", failing)
        monkeypatch.setattr(pickle, "load", failing)

        caught: Optional[BaseException] = None
        try:
            predict(trained.probe, trained.model)
        except Exception as exc:  # noqa: BLE001 - the type is what is checked
            caught = exc
        block = diagnosis_block(trained.probe_values, trained.model)

        assert isinstance(caught, ValueError)
        assert str(caught) == NOT_LOADABLE.format(model_name=trained.model)
        assert block == {
            "status": "not_computed",
            "reason": REASON_NOT_LOADABLE.format(model_name=trained.model),
            "remedy": REMEDY_RETRAIN,
        }


class TestDamagedModelsInThePcaReport:
    """The PCA report checks a model as predict_anomalies does, before anything
    is un-pickled, and refuses with the same texts."""

    @pytest.mark.parametrize("damage", sorted(DAMAGES))
    def test_the_pca_report_refuses_a_damaged_model(self, sandbox, trained, damage):
        apply, refusal, _ = DAMAGES[damage]
        name = copy_model(sandbox.models, trained.model, f"mf_pca_{damage}")
        apply(sandbox.models, name)

        with unpickling_recorded() as calls:
            message = outcome_message(lambda: pca_report(name, trained.probe))

        assert message == refusal.format(model_name=name)
        assert calls == []

    def test_an_unpickling_failure_in_the_pca_report(
        self, sandbox, trained, monkeypatch
    ):
        """A failure inside the un-pickling, after every check passed, is the
        could-not-be-loaded refusal, never the library's own error text."""

        def failing(*args, **kwargs):
            raise OSError(2, "No such file or directory")

        monkeypatch.setattr(pickle, "loads", failing)
        monkeypatch.setattr(pickle, "load", failing)

        message = outcome_message(lambda: pca_report(trained.model, trained.probe))

        assert message == NOT_LOADABLE.format(model_name=trained.model)

    def test_a_feature_version_change_in_the_pca_report(
        self, sandbox, trained, monkeypatch
    ):
        trained_version = features.FEATURE_VERSION
        monkeypatch.setattr(features, "FEATURE_VERSION", trained_version + 1)

        with unpickling_recorded() as calls:
            message = outcome_message(lambda: pca_report(trained.model, trained.probe))

        assert message == FEATURE_VERSION_MISMATCH.format(
            model_name=trained.model,
            model_feature_version=trained_version,
            server_feature_version=trained_version + 1,
        )
        assert calls == []
