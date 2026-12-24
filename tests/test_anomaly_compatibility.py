"""Anomaly models refuse signals they were not trained for, before anything is loaded.

``predict_anomalies`` and the PCA report refuse a signal whose stored sampling
rate or declared unit is missing or differs from the model's, and a model
saved by an earlier version, with the approved texts and before anything is
un-pickled. A model trained at several rates predicts at each of them, at the
signal's own rate. Training refuses an undeclared unit, and different units
across the healthy, fault and validation lists together, before any feature is
extracted. Prediction, the diagnosis and the PCA report count the same windows
for one compatible model and one signal.

Where the diagnosis cannot use the model it is given, its anomaly section is
marked as not computed, with a reason and a remedy: a model saved by an
earlier version, one that cannot be loaded, one whose files do not match its
manifest, one built with another feature version, and a record shorter than
one segment, in that order. Such a section adds no anomaly-driven action,
and the report carries its remedy in one recommendation entry.

The expected texts are the approved wordings, held here independently of the
server. Everything runs in a sandbox on seeded synthetic signals (tones plus
Gaussian noise), with every by-value import of the model and report
directories patched, so nothing is read from or written to the checkout.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd
import pytest
from mcp.server.mcpserver import MCPServer

from conftest import patch_data_dir
from predictive_maintenance_mcp import report_generator
from predictive_maintenance_mcp.decision_support import diagnosis_pipeline
from predictive_maintenance_mcp.decision_support.advisory import (
    build_baseline_comparison,
    score_evidence_strength,
)
from predictive_maintenance_mcp.decision_support.statements import STATEMENTS
from predictive_maintenance_mcp.mcp_tools import diagnostics_tools, report_tools
from predictive_maintenance_mcp.models import AnomalyPredictionResult
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository
from predictive_maintenance_mcp.signal_processing import features
from test_anomaly_manifest import (
    ARTEFACTS,
    copy_model,
    model_file,
    read_json,
    refusal_of,
    unpickling_recorded,
)

FS = 10_000.0
OTHER_FS = 25_600.0
UNTRAINED_FS = 20_000.0
DIAGNOSIS_MODEL = "bearing_health_model"

# The approved wordings.
NO_STORED_RATE = (
    "Signal '{signal_id}' has no stored sampling rate. Model '{model_name}' was "
    "trained at {training_rates}, and a prediction needs a signal at one of those "
    "rates. Re-load the signal with the rate it was actually recorded at, "
    "load_signal(filepath=..., sampling_rate=..., signal_unit=..., overwrite=True), "
    "passing its unit again because a re-load replaces the stored entry, or add a "
    "'sampling_rate' field to the companion _metadata.json."
)
UNTRAINED_RATE = (
    "Signal '{signal_id}' is stored at {signal_rate:g} Hz, but model '{model_name}' "
    "was trained at {training_rates}. Its features depend on the sampling rate, so a "
    "prediction at another rate is refused. Use a signal recorded at a training rate, "
    "or train a separate model with train_anomaly_model on healthy signals at "
    "{signal_rate:g} Hz under another model_name."
)
NO_DECLARED_UNIT = (
    "Signal '{signal_id}' declares no unit, and model '{model_name}' was trained on "
    "signals in '{training_unit}'. The unit is never guessed from amplitude. Declare "
    "the signal's actual unit with load_signal(filepath=..., sampling_rate=..., "
    "signal_unit='g'|'m/s2'|'mm/s'|'m/s', overwrite=True), passing its sampling rate "
    "again because a re-load replaces the stored entry, or a 'signal_unit' field in "
    "the companion _metadata.json."
)
OTHER_UNIT = (
    "Signal '{signal_id}' is in '{signal_unit}', but model '{model_name}' was trained "
    "on signals in '{training_unit}'. Its features depend on the unit, so a prediction "
    "across units is refused. Use another recording made in '{training_unit}', or "
    "train a separate model with train_anomaly_model on healthy signals in "
    "'{signal_unit}' under another model_name."
)
EARLIER_VERSION = (
    "Model '{model_name}' was saved by an earlier version: it has no manifest and "
    "records no unit, so it cannot be checked before loading. Retrain it with "
    "train_anomaly_model on healthy signals from this machine, passing overwrite=True "
    "to replace it under the same name."
)
TRAINING_UNIT_UNDECLARED = (
    "Signal '{signal_id}' declares no unit, so a model trained on it could not check "
    "the unit of the signals it is later used on. Declare its actual unit with "
    "load_signal(filepath=..., sampling_rate=..., signal_unit='g'|'m/s2'|'mm/s'|'m/s', "
    "overwrite=True), passing its sampling rate again because a re-load replaces the "
    "stored entry, or a 'signal_unit' field in the companion _metadata.json, then "
    "train again."
)
TRAINING_UNITS_DIFFER = (
    "The training signals declare different units: {first_signal} in '{first_unit}', "
    "{other_signal} in '{other_unit}'. A model is trained on one unit. Train on "
    "signals that declare the same unit."
)
REPORT_NOT_COMPUTED = (
    "No anomaly-model verdict is available for this signal: {reason}. Without a "
    "verdict, this section says nothing about the machine's condition."
)
DIAGNOSIS_NOT_COMPUTED = (
    "Anomaly detection was not computed: {reason}. Without a verdict, this check says "
    "nothing about the machine's condition."
)
REASON_SHORT_RECORD = (
    "the signal holds {n} samples, fewer than one {segment_duration}s segment of model "
    "'{model_name}' at {fs:g} Hz"
)
REASON_NOT_LOADABLE = "model '{model_name}' is on disk but could not be loaded"
REASON_EARLIER_VERSION = (
    "model '{model_name}' was saved by an earlier version and has no manifest"
)
REASON_HASH_MISMATCH = (
    "the files of model '{model_name}' do not match the hashes in its manifest"
)
REASON_FEATURE_VERSION = (
    "model '{model_name}' was built with feature version {model_feature_version}, and "
    "this server computes feature version {server_feature_version}"
)
REMEDY_SHORT_RECORD = (
    "Provide a recording at least one segment long, or retrain the model with a "
    "smaller segment_duration."
)
REMEDY_RETRAIN = (
    "Retrain the model with train_anomaly_model on healthy signals from this machine, "
    "passing overwrite=True to replace it under the same name."
)
DESCRIPTION_NOT_COMPUTED = (
    "The anomaly model gave no verdict for this signal, so it adds nothing to this "
    "assessment."
)


def rates_text(rates: list[float]) -> str:
    """Rates as the refusals name them: "A Hz", "A Hz and B Hz", "A Hz, B Hz and C Hz"."""
    parts = [f"{rate:g} Hz" for rate in rates]
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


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
    root = tmp_path_factory.mktemp("anomaly-compatibility")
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

        def load(
            signal_id: str,
            values: np.ndarray,
            fs: Optional[float] = FS,
            unit: Optional[str] = "g",
        ) -> str:
            path = dirs["signals"] / f"{signal_id}.csv"
            pd.DataFrame(values).to_csv(path, index=False, header=False)
            repo.load_signal(
                path.name,
                signal_id=signal_id,
                sampling_rate=fs,
                signal_unit=unit,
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


def pca_report(model_name: str, signal_id: str, duration=0.1, ratio=0.5):
    return asyncio.run(
        report_tools.generate_pca_visualization_report(
            model_name,
            test_signal_ids=[signal_id],
            segment_duration=duration,
            overlap_ratio=ratio,
            ctx=AsyncMock(),
        )
    )


def diagnose(signal_id: str, **named):
    return asyncio.run(
        diagnostics_tools.diagnose_vibration(AsyncMock(), signal_id, rpm=1800, **named)
    )


def report(signal_id: str, **named) -> dict:
    return asyncio.run(
        report_tools.generate_diagnostic_report(
            signal_id, rpm=1800, formats=["html"], ctx=AsyncMock(), **named
        )
    )


# ---------------------------------------------------------------------------
# Prediction and the PCA report: rate, unit, and models of an earlier version
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def models(sandbox):
    """A model trained at 10 kHz, one trained at 10 kHz and 25.6 kHz, and a copy of
    the first without its manifest."""
    single = [
        sandbox.load(f"cp_h{seed}", synthetic(seed, 20_000)) for seed in (1, 2, 3)
    ]
    train(healthy_signal_ids=single, model_name="cp_single")
    multi = [
        sandbox.load("cp_m1", synthetic(4, 20_000)),
        sandbox.load("cp_m2", synthetic(5, 51_200, OTHER_FS), fs=OTHER_FS),
    ]
    train(healthy_signal_ids=multi, model_name="cp_multi")
    copy_model(sandbox.models, "cp_single", "cp_legacy", manifest=False)
    return SimpleNamespace(single="cp_single", multi="cp_multi", legacy="cp_legacy")


@pytest.fixture(scope="module")
def probes(sandbox):
    return SimpleNamespace(
        good=sandbox.load("cp_good", synthetic(40, 20_000)),
        no_rate=sandbox.load("cp_no_rate", synthetic(41, 20_000), fs=None),
        other_rate=sandbox.load(
            "cp_other_rate", synthetic(42, 51_200, OTHER_FS), fs=OTHER_FS
        ),
        untrained_rate=sandbox.load(
            "cp_untrained_rate", synthetic(43, 40_000, UNTRAINED_FS), fs=UNTRAINED_FS
        ),
        no_unit=sandbox.load("cp_no_unit", synthetic(44, 20_000), unit=None),
        other_unit=sandbox.load("cp_other_unit", synthetic(45, 20_000), unit="mm/s"),
        other_rate_no_unit=sandbox.load(
            "cp_other_rate_no_unit",
            synthetic(46, 51_200, OTHER_FS),
            fs=OTHER_FS,
            unit=None,
        ),
    )


REFUSAL_CASES = (
    "no_stored_rate",
    "rate_not_trained_single_rate_model",
    "rate_not_trained_multi_rate_model",
    "no_declared_unit",
    "other_unit",
    "earlier_version",
    "earlier_version_before_unit",
    "rate_before_unit",
)


@pytest.fixture(scope="module")
def refusals(models, probes) -> dict[str, tuple[str, str, str]]:
    """Each case: the model, the signal and the exact refusal."""
    single_rates = rates_text([FS])
    multi_rates = rates_text([FS, OTHER_FS])
    return {
        "no_stored_rate": (
            models.single,
            probes.no_rate,
            NO_STORED_RATE.format(
                signal_id=probes.no_rate,
                model_name=models.single,
                training_rates=single_rates,
            ),
        ),
        "rate_not_trained_single_rate_model": (
            models.single,
            probes.other_rate,
            UNTRAINED_RATE.format(
                signal_id=probes.other_rate,
                signal_rate=OTHER_FS,
                model_name=models.single,
                training_rates=single_rates,
            ),
        ),
        "rate_not_trained_multi_rate_model": (
            models.multi,
            probes.untrained_rate,
            UNTRAINED_RATE.format(
                signal_id=probes.untrained_rate,
                signal_rate=UNTRAINED_FS,
                model_name=models.multi,
                training_rates=multi_rates,
            ),
        ),
        "no_declared_unit": (
            models.single,
            probes.no_unit,
            NO_DECLARED_UNIT.format(
                signal_id=probes.no_unit, model_name=models.single, training_unit="g"
            ),
        ),
        "other_unit": (
            models.single,
            probes.other_unit,
            OTHER_UNIT.format(
                signal_id=probes.other_unit,
                signal_unit="mm/s",
                model_name=models.single,
                training_unit="g",
            ),
        ),
        "earlier_version": (
            models.legacy,
            probes.good,
            EARLIER_VERSION.format(model_name=models.legacy),
        ),
        "earlier_version_before_unit": (
            models.legacy,
            probes.no_unit,
            EARLIER_VERSION.format(model_name=models.legacy),
        ),
        "rate_before_unit": (
            models.single,
            probes.other_rate_no_unit,
            UNTRAINED_RATE.format(
                signal_id=probes.other_rate_no_unit,
                signal_rate=OTHER_FS,
                model_name=models.single,
                training_rates=single_rates,
            ),
        ),
    }


class TestPredictionRefusesWhatTheModelWasNotTrainedFor:
    @pytest.mark.parametrize("case", REFUSAL_CASES)
    def test_predict_anomalies(self, refusals, case):
        model_name, signal_id, expected = refusals[case]
        with unpickling_recorded() as calls:
            message = refusal_of(lambda: predict(signal_id, model_name))
        assert message == expected
        assert calls == []

    @pytest.mark.parametrize("case", REFUSAL_CASES)
    def test_the_pca_report(self, refusals, case):
        model_name, signal_id, expected = refusals[case]
        with unpickling_recorded() as calls:
            message = refusal_of(lambda: pca_report(model_name, signal_id))
        assert message == expected
        assert calls == []


def accepted(call):
    """The result of *call*, or the message of the ValueError it raised."""
    try:
        return call()
    except ValueError as exc:
        return str(exc)


class TestAModelTrainedAtTwoRates:
    """51200 samples at 25.6 kHz are windows of 2560 samples every 1280: 39."""

    def test_predict_anomalies_scores_its_second_rate_at_that_rate(
        self, models, probes
    ):
        result = accepted(lambda: predict(probes.other_rate, models.multi))
        assert not isinstance(result, str), result
        assert result.num_segments == (51_200 - 2_560) // 1_280 + 1
        assert result.segment_duration_s == 0.1
        assert result.anomaly_ratio == result.anomaly_count / result.num_segments

    def test_the_pca_report_scores_its_second_rate_at_that_rate(self, models, probes):
        result = accepted(lambda: pca_report(models.multi, probes.other_rate))
        assert not isinstance(result, str), result
        assert result["summary"]["total_segments"] == (51_200 - 2_560) // 1_280 + 1


# ---------------------------------------------------------------------------
# Training: units, checked before any feature is extracted
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def unit_sets(sandbox):
    return SimpleNamespace(
        healthy=[
            sandbox.load(f"cp_u{seed}", synthetic(seed, 20_000)) for seed in (11, 12)
        ],
        fault=sandbox.load("cp_u_fault", bursts(13, 20_000)),
        validation=sandbox.load("cp_u_validation", synthetic(14, 10_000)),
        undeclared=sandbox.load("cp_u_undeclared", synthetic(15, 20_000), unit=None),
        healthy_mm_s=sandbox.load("cp_u_mm_s", synthetic(16, 20_000), unit="mm/s"),
        fault_mm_s=sandbox.load("cp_u_fault_mm_s", bursts(17, 20_000), unit="mm/s"),
    )


@pytest.fixture
def extracted(monkeypatch) -> list[str]:
    """Every signal whose windows the training extracts features from."""
    calls: list[str] = []
    real = diagnostics_tools._segment_and_extract_features

    def recording(*args, **kwargs):
        calls.append("extracted")
        return real(*args, **kwargs)

    monkeypatch.setattr(diagnostics_tools, "_segment_and_extract_features", recording)
    return calls


class TestTrainingUnits:
    @pytest.mark.parametrize(
        "role", ["healthy_signal_ids", "fault_signal_ids", "healthy_validation_ids"]
    )
    def test_an_undeclared_unit_is_refused_before_any_feature(
        self, sandbox, unit_sets, extracted, role
    ):
        lists = {
            "healthy_signal_ids": list(unit_sets.healthy),
            "fault_signal_ids": [unit_sets.fault],
            "healthy_validation_ids": [unit_sets.validation],
        }
        lists[role] = lists[role] + [unit_sets.undeclared]
        name = f"cp_undeclared_{role}"

        message = refusal_of(lambda: train(model_name=name, **lists))

        assert message == TRAINING_UNIT_UNDECLARED.format(
            signal_id=unit_sets.undeclared
        )
        assert extracted == []
        assert list(sandbox.models.glob(f"{name}_*")) == []

    def test_two_healthy_signals_in_different_units(
        self, sandbox, unit_sets, extracted
    ):
        first, other = unit_sets.healthy[0], unit_sets.healthy_mm_s
        message = refusal_of(
            lambda: train(healthy_signal_ids=[first, other], model_name="cp_two_units")
        )
        assert message == TRAINING_UNITS_DIFFER.format(
            first_signal=first, first_unit="g", other_signal=other, other_unit="mm/s"
        )
        assert extracted == []

    def test_a_fault_signal_in_another_unit_than_the_healthy_ones(
        self, sandbox, unit_sets, extracted
    ):
        message = refusal_of(
            lambda: train(
                healthy_signal_ids=unit_sets.healthy,
                fault_signal_ids=[unit_sets.fault_mm_s],
                model_name="cp_fault_unit",
            )
        )
        assert message == TRAINING_UNITS_DIFFER.format(
            first_signal=unit_sets.healthy[0],
            first_unit="g",
            other_signal=unit_sets.fault_mm_s,
            other_unit="mm/s",
        )
        assert extracted == []

    def test_one_declared_unit_is_recorded_with_rate_segmentation_and_version(
        self, sandbox, unit_sets
    ):
        train(healthy_signal_ids=unit_sets.healthy, model_name="cp_one_unit")
        metadata = read_json(model_file(sandbox.models, "cp_one_unit", "metadata"))
        assert (
            metadata.get("signal_unit"),
            metadata.get("sampling_rate"),
            metadata.get("segment_duration"),
            metadata.get("overlap_ratio"),
            metadata.get("feature_version"),
        ) == ("g", FS, 0.1, 0.5, features.FEATURE_VERSION)


# ---------------------------------------------------------------------------
# One compatible model, three consumers
# ---------------------------------------------------------------------------


class TestOneModelThreeConsumers:
    def test_window_and_anomaly_counts_agree(self, sandbox):
        """30000 samples in windows of 2500 every int(2500 * 0.7) = 1750: 16."""
        training = [
            sandbox.load(f"cp_agree_{seed}", synthetic(seed, 30_000))
            for seed in (21, 22, 23)
        ]
        train(
            healthy_signal_ids=training,
            segment_duration=0.25,
            overlap_ratio=0.3,
            model_name="cp_agree",
        )
        values = bursts(47, 30_000)
        probe = sandbox.load("cp_agree_probe", values)

        prediction = predict(probe, "cp_agree")
        block = diagnosis_pipeline.diagnose_vibration(
            values, FS, rpm=1800, signal_unit="g", anomaly_model_name="cp_agree"
        )["anomaly_detection"]
        summary = pca_report("cp_agree", probe, duration=0.25, ratio=0.3)["summary"]

        expected = (30_000 - 2_500) // 1_750 + 1
        assert (
            prediction.num_segments,
            block["num_segments"],
            summary["total_segments"],
        ) == (expected, expected, expected)
        assert (block["anomaly_count"], summary["total_anomalies"]) == (
            prediction.anomaly_count,
            prediction.anomaly_count,
        )


# ---------------------------------------------------------------------------
# The not-computed section of the diagnosis and the report
# ---------------------------------------------------------------------------


NOT_COMPUTED_CASES = (
    "earlier_version",
    "not_loadable",
    "hash_mismatch",
    "feature_version",
    "short_record",
    "short_record_and_earlier_version",
)


@pytest.fixture(scope="module")
def section_inputs(sandbox):
    """The model the variants copy, a long record and one shorter than a segment."""
    training = [
        sandbox.load(f"cp_s{seed}", synthetic(seed, 20_000)) for seed in (31, 32)
    ]
    train(healthy_signal_ids=training, model_name="cp_section")
    return SimpleNamespace(
        model="cp_section",
        long=sandbox.load("cp_long", synthetic(50, 20_000)),
        short=sandbox.load("cp_short", synthetic(51, 800)),
    )


def prepare(case, sandbox, inputs, models_dir: Path, monkeypatch):
    """Put the case's model in *models_dir* under the name the diagnosis is given;
    return the signal, the reason and the remedy the section gives."""
    keep_manifest = "earlier_version" not in case
    for part in (*ARTEFACTS, "manifest") if keep_manifest else ARTEFACTS:
        model_file(models_dir, DIAGNOSIS_MODEL, part).write_bytes(
            model_file(sandbox.models, inputs.model, part).read_bytes()
        )
    name = DIAGNOSIS_MODEL
    if case == "not_loadable":
        model_file(models_dir, name, "scaler").unlink()
    if case == "hash_mismatch":
        path = model_file(models_dir, name, "model")
        path.write_bytes(path.read_bytes()[:64])
    trained_version = features.FEATURE_VERSION
    if case == "feature_version":
        monkeypatch.setattr(features, "FEATURE_VERSION", trained_version + 1)
    reasons = {
        "earlier_version": REASON_EARLIER_VERSION.format(model_name=name),
        "not_loadable": REASON_NOT_LOADABLE.format(model_name=name),
        "hash_mismatch": REASON_HASH_MISMATCH.format(model_name=name),
        "feature_version": REASON_FEATURE_VERSION.format(
            model_name=name,
            model_feature_version=trained_version,
            server_feature_version=trained_version + 1,
        ),
        "short_record": REASON_SHORT_RECORD.format(
            n=800, segment_duration=0.1, model_name=name, fs=FS
        ),
        "short_record_and_earlier_version": REASON_EARLIER_VERSION.format(
            model_name=name
        ),
    }
    signal_id = inputs.short if case.startswith("short_record") else inputs.long
    remedy = REMEDY_SHORT_RECORD if case == "short_record" else REMEDY_RETRAIN
    return signal_id, reasons[case], remedy


class TestTheNotComputedSection:
    @pytest.mark.parametrize("case", NOT_COMPUTED_CASES)
    def test_the_diagnosis(self, sandbox, section_inputs, tmp_path, monkeypatch, case):
        models_dir, empty = tmp_path / "models", tmp_path / "empty"
        models_dir.mkdir()
        empty.mkdir()
        signal_id, reason, remedy = prepare(
            case, sandbox, section_inputs, models_dir, monkeypatch
        )
        monkeypatch.setattr(diagnosis_pipeline, "MODELS_DIR", models_dir)
        result = diagnose(signal_id, anomaly_model_name=DIAGNOSIS_MODEL)
        monkeypatch.setattr(diagnosis_pipeline, "MODELS_DIR", empty)
        absent = diagnose(signal_id)

        assert result.anomaly_detection == {
            "status": "not_computed",
            "reason": reason,
            "remedy": remedy,
        }
        assert DIAGNOSIS_NOT_COMPUTED.format(reason=reason) in result.overall_diagnosis
        assert result.recommendations.count(remedy) == 1
        for action in (
            STATEMENTS["diagnosis_action_anomaly_faulty"],
            STATEMENTS["diagnosis_action_anomaly_suspicious"],
        ):
            assert action not in result.recommendations
        assert absent.anomaly_detection is None
        assert result.evidence_strength == absent.evidence_strength

    @pytest.mark.parametrize("case", NOT_COMPUTED_CASES)
    def test_the_report(self, sandbox, section_inputs, tmp_path, monkeypatch, case):
        models_dir, empty = tmp_path / "models", tmp_path / "empty"
        models_dir.mkdir()
        empty.mkdir()
        signal_id, reason, remedy = prepare(
            case, sandbox, section_inputs, models_dir, monkeypatch
        )
        monkeypatch.setattr(diagnosis_pipeline, "MODELS_DIR", models_dir)
        result = report(signal_id, anomaly_model_name=DIAGNOSIS_MODEL)
        monkeypatch.setattr(diagnosis_pipeline, "MODELS_DIR", empty)
        absent = report(signal_id)

        assert REPORT_NOT_COMPUTED.format(reason=reason) in result["statements"]
        assert STATEMENTS["report_anomaly_absent"] not in result["statements"]
        entries = [r for r in result["recommendations"] if r["action"] == remedy]
        assert [entry["description"] for entry in entries] == [DESCRIPTION_NOT_COMPUTED]
        assert [r for r in result["recommendations"] if r["action"] != remedy] == [
            r
            for r in absent["recommendations"]
            if r["description"] != STATEMENTS["report_description_anomaly_absent"]
        ]
        assert result["verdict"] == absent["verdict"]
        assert result["evidence_strength"] == absent["evidence_strength"]

    def test_a_section_that_is_not_computed_adds_no_evidence_point(self):
        section = {"status": "not_computed", "reason": "r", "remedy": "m"}
        zone_c = {"status": "assessed", "zone": "C"}
        grade = outcome_of(lambda: score_evidence_strength(zone_c, None, section))
        assert grade == score_evidence_strength(zone_c, None, None)

    def test_a_section_that_is_not_computed_is_not_compared_with_a_baseline(self):
        section = {"status": "not_computed", "reason": "r", "remedy": "m"}
        verdict = {"anomaly_ratio": 0.2, "overall_health": "Suspicious"}
        refused = {"status": "refused", "reason": "r", "remedy": "m"}
        for now, then in ((section, verdict), (verdict, section)):
            comparison = outcome_of(
                lambda: build_baseline_comparison(
                    {"anomaly_detection": now, "iso_severity": refused},
                    {"anomaly_detection": then, "iso_severity": refused},
                )
            )
            assert isinstance(comparison, dict), comparison
            assert comparison["deltas"] == []


def outcome_of(call):
    """The result of *call*, or the exception it raised."""
    try:
        return call()
    except Exception as exc:  # noqa: BLE001 - the exception is the finding
        return exc


# ---------------------------------------------------------------------------
# What the label of a prediction says about the machine
# ---------------------------------------------------------------------------

LABEL_FIELD = (
    "A label of anomaly_ratio, the share of segments outside the pattern the model "
    "learned: 'Healthy' below 0.1, 'Suspicious' below 0.3, 'Faulty' from 0.3. The "
    "cut-offs are fixed, not calibrated to this model. The label does not identify a "
    "fault: a sound machine can get 'Suspicious' or 'Faulty' too, for example after a "
    "change of speed, load or sensor mounting, or with a model trained on another "
    "machine. 'Healthy' does not show that the machine is free of faults."
)
LABEL_IN_THE_TOOL = (
    "overall_health labels the share of segments outside the learned pattern at fixed "
    "cut-offs that are not calibrated to the model. Report it with that limit: it does "
    "not identify a fault, a sound machine can get 'Faulty' too, and 'Healthy' does "
    "not show that the machine is free of faults."
)
LABEL_IN_RETURNS = (
    "AnomalyPredictionResult with aggregate statistics and overall_health, a label of "
    "the anomaly ratio that does not identify a fault."
)


class TestTheLabelStatesItsLimit:
    def test_in_the_served_field_description(self):
        field = AnomalyPredictionResult.model_json_schema()["properties"]
        assert field["overall_health"]["description"] == LABEL_FIELD

    def test_in_the_served_tool_description_after_the_output_bound(self):
        server = MCPServer("test-anomaly-label")
        diagnostics_tools.register(server)
        (tool,) = [
            t
            for t in server._tool_manager._tools.values()
            if t.name == "predict_anomalies"
        ]
        text = " ".join(tool.description.split())

        bound = "never per-segment arrays, regardless of signal length."
        assert f"{bound} {LABEL_IN_THE_TOOL} Args:" in text
        assert f"Returns: {LABEL_IN_RETURNS} Raises:" in text
