"""The diagnosis uses an anomaly model only when the caller names one.

Without a name, ``diagnose_vibration`` and ``generate_diagnostic_report`` read
no model file, whatever the models folder holds. A named model is checked in
order before it is un-pickled: it was found, its files match its manifest, and
the signal's sampling rate and declared unit are ones it was trained on. A
named model that gives no verdict never stops the diagnosis and is never
silent: the anomaly section says why and what to do, the remedy is added once
at the end of the recommendations, and no other recommendation is lost except
the routine-monitoring line. A refused rate is printed with every digit the
comparison reads. When the model scores the signal and not the baseline, the
report's comparison says why and never calls the condition stable.

The expected texts are the approved wordings, held here independently of the
server. Everything runs in the sandbox of ``test_anomaly_compatibility`` on
seeded synthetic signals, so nothing is read from or written to the checkout.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import test_anomaly_compatibility
from predictive_maintenance_mcp.decision_support import diagnosis_pipeline
from predictive_maintenance_mcp.decision_support.advisory import (
    build_baseline_comparison,
)
from predictive_maintenance_mcp.decision_support.statements import STATEMENTS
from test_advisory import _anomaly, _diagnosis, _iso_assessed, _iso_refused
from test_anomaly_compatibility import (
    DESCRIPTION_NOT_COMPUTED,
    DIAGNOSIS_NOT_COMPUTED,
    FS,
    OTHER_FS,
    REASON_HASH_MISMATCH,
    REMEDY_RETRAIN,
    REPORT_NOT_COMPUTED,
    UNTRAINED_RATE,
    bursts,
    diagnose,
    pca_report,
    predict,
    rates_text,
    refusal_of,
    report,
    synthetic,
    train,
)
from test_recommendations import APPROVED_ZONES
from test_anomaly_manifest import (
    ARTEFACTS,
    copy_model,
    model_file,
    unpickling_recorded,
)

#: The module-wide sandbox fixture of the compatibility tests.
sandbox = test_anomaly_compatibility.sandbox

#: The name earlier versions loaded without being asked.
FORMER_DEFAULT = "bearing_health_model"
#: The last entry of a run that names no model.
OPTIONAL_MODEL = STATEMENTS["report_anomaly_absent_remedy"]

# The approved wordings.
REASON_NOT_FOUND = "no model named '{model_name}' was found"
REASON_RATE = (
    "the signal's sampling rate is {signal_rate:g} Hz, and model '{model_name}' was "
    "trained at {training_rates}"
)
REASON_NO_UNIT = (
    "the signal declares no unit, and model '{model_name}' was trained on signals in "
    "'{training_unit}'"
)
REASON_OTHER_UNIT = (
    "the signal is in '{signal_unit}', and model '{model_name}' was trained on signals "
    "in '{training_unit}'"
)
REASON_FAILED = "the check with model '{model_name}' did not complete"
REMEDY_NOT_FOUND = (
    "Pass the model_name that train_anomaly_model returned; predict_anomalies lists "
    "the saved models when a name is not found. If this machine has no model, train "
    "one on healthy signals from this machine."
)
REMEDY_RATE = (
    "Name a model trained at {signal_rate:g} Hz. If there is none, train one with "
    "train_anomaly_model on healthy signals from this machine recorded at that rate, "
    "under another model_name."
)
REMEDY_NO_UNIT = (
    "Declare the signal's actual unit with load_signal(filepath=..., "
    "sampling_rate=..., signal_unit='g'|'m/s2'|'mm/s'|'m/s', overwrite=True), passing "
    "its sampling rate again because a re-load replaces the stored entry, or a "
    "'signal_unit' field in the companion _metadata.json. Then re-run the diagnosis."
)
REMEDY_OTHER_UNIT = (
    "Name a model trained on signals in '{signal_unit}'. If there is none, train one "
    "with train_anomaly_model on healthy signals from this machine in that unit, under "
    "another model_name."
)
REMEDY_FAILED = (
    "Check the recording for a flat stretch; a disconnected sensor can cause one. If "
    "the recording is sound, retrain the model with train_anomaly_model on healthy "
    "signals from this machine, passing overwrite=True to replace it under the same "
    "name."
)
REPORT_NOT_NAMED = (
    "No anomaly-model verdict is available for this signal: no anomaly model was "
    "named. Without a verdict, this section says nothing about the machine's condition."
)
REPORT_NOT_NAMED_REMEDY = (
    "To add an anomaly-model check, run the same tool again with anomaly_model_name set "
    "to a model trained on healthy signals from this machine; train_anomaly_model "
    "trains one."
)
REPORT_NOT_NAMED_DESCRIPTION = (
    "This check is optional. It needs a model trained on healthy signals from this "
    "machine."
)
ACTIONS = {
    "Faulty": (
        "The anomaly model labels this signal 'Faulty' because many of its segments "
        "fall outside the pattern it learned. The label does not identify a fault, and "
        "a sound machine can get it too. Check whether speed, load or sensor mounting "
        "changed since training; if not, investigate the cause."
    ),
    "Suspicious": (
        "The anomaly model labels this signal 'Suspicious' because some of its "
        "segments fall outside the pattern it learned. The label does not identify a "
        "fault, and a sound machine can get it too. Check whether speed, load or "
        "sensor mounting changed since training; if not, measure more often."
    ),
}

#: How every sentence about the anomaly share against a baseline starts.
ANOMALY_DELTA = "The share of anomalous segments is "
# The baseline comparison when the model scored the signal and not the
# baseline, and the remedy when nothing could be compared.
BASELINE_NOT_SCORED = (
    "The anomaly model gave no verdict for the baseline, so the share of anomalous "
    "segments was not compared. Reason, for the baseline signal: {reason}. To compare "
    "it, supply a baseline that the model can score."
)
BASELINE_UNCHANGED_PARTIAL = (
    "Compared with baseline {baseline_id}: no measurable change in the indicators "
    "that were compared. Bearing lines are not compared here. Whether this condition "
    "is new, stable, or worsening cannot be determined."
)
NOTHING_COMPARED_REMEDY = (
    "Ensure both signals declare their unit so the severity block is assessed rather "
    "than refused."
)
#: The comparison of two scored signals whose indicators did not move.
BASELINE_UNCHANGED = (
    "Compared with baseline {baseline_id}: no measurable difference in any compared "
    "indicator. Bearing lines are not compared here. One pair of recordings does not "
    "show whether the condition is stable or changing; assess_asset_change compares "
    "a measurement point with several reference measurements."
)


@pytest.fixture(scope="module")
def models(sandbox):
    """Models trained at 10 kHz, at 25.6 kHz, and at both rates, all in g, and a
    copy of the first whose model file is truncated."""
    slow = [sandbox.load(f"dx_s{seed}", synthetic(seed, 20_000)) for seed in (1, 2, 3)]
    fast = [
        sandbox.load(f"dx_f{seed}", synthetic(seed, 51_200, OTHER_FS), fs=OTHER_FS)
        for seed in (4, 5)
    ]
    train(healthy_signal_ids=slow, model_name="dx_slow")
    train(healthy_signal_ids=fast, model_name="dx_fast")
    train(healthy_signal_ids=[slow[0], fast[0]], model_name="dx_both")
    copy_model(sandbox.models, "dx_slow", "dx_corrupt")
    truncated = model_file(sandbox.models, "dx_corrupt", "model")
    truncated.write_bytes(truncated.read_bytes()[:64])
    return SimpleNamespace(
        slow="dx_slow", fast="dx_fast", both="dx_both", corrupt="dx_corrupt"
    )


@pytest.fixture(scope="module")
def probes(sandbox):
    flat = synthetic(45, 20_000)
    flat[5_000:8_000] = 0.0
    return SimpleNamespace(
        good=sandbox.load("dx_good", synthetic(40, 20_000)),
        baseline=sandbox.load("dx_baseline", synthetic(41, 20_000)),
        Faulty=sandbox.load("dx_bursts", bursts(43, 20_000)),
        # A record like the training ones: the model flags 8 of its 39 segments.
        Suspicious=sandbox.load("dx_suspicious", synthetic(44, 20_000)),
        flat=sandbox.load("dx_flat", flat),
        other_rate=sandbox.load(
            "dx_other_rate", synthetic(46, 51_200, OTHER_FS), fs=OTHER_FS
        ),
        no_unit=sandbox.load("dx_no_unit", synthetic(47, 20_000), unit=None),
        other_unit=sandbox.load("dx_other_unit", synthetic(48, 20_000), unit="mm/s"),
        other_rate_no_unit=sandbox.load(
            "dx_other_rate_no_unit",
            synthetic(49, 51_200, OTHER_FS),
            fs=OTHER_FS,
            unit=None,
        ),
        short_no_unit=sandbox.load("dx_short_no_unit", synthetic(50, 800), unit=None),
    )


def with_entry(unnamed: list[str], entry: str) -> list[str]:
    """The recommendations of a run that names no model, plus the one entry the
    anomaly section adds at the end: it takes the place of the entry that
    offers the optional check."""
    assert unnamed[-1] == OPTIONAL_MODEL
    return unnamed[:-1] + [entry]


# ---------------------------------------------------------------------------
# No model named
# ---------------------------------------------------------------------------


@pytest.fixture
def files_read(monkeypatch) -> list[str]:
    """The name of every file read through ``Path.read_bytes``, which is how a
    saved model's files are read."""
    names: list[str] = []
    real = Path.read_bytes

    def recording(self):
        names.append(self.name)
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", recording)
    return names


def report_outcome(signal_id: str, **named) -> tuple[dict, str]:
    """The report's result and its HTML, without the file names and the time."""
    result = report(signal_id, **named)
    rendered = Path(result["files"][0]["file_path"]).read_text(encoding="utf-8")
    for entry in result["files"]:
        del entry["file_name"], entry["file_path"]
    return result, re.sub(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", "<time>", rendered)


class TestNoModelNamed:
    @pytest.mark.parametrize("on_disk", ["slow", "fast", "corrupt"])
    def test_the_models_folder_changes_nothing(
        self, sandbox, models, probes, tmp_path, monkeypatch, files_read, on_disk
    ):
        """With a matching, a mismatched or a corrupt model under the former
        default name, the diagnosis and the report equal the ones made with an
        empty models folder."""
        filled, empty = tmp_path / "filled", tmp_path / "empty"
        filled.mkdir()
        empty.mkdir()
        for part in (*ARTEFACTS, "manifest"):
            model_file(filled, FORMER_DEFAULT, part).write_bytes(
                model_file(sandbox.models, getattr(models, on_disk), part).read_bytes()
            )
        files_read.clear()

        def outcome(models_dir: Path):
            monkeypatch.setattr(diagnosis_pipeline, "MODELS_DIR", models_dir)
            diagnosis = diagnose(probes.good).model_dump_json()
            return diagnosis, *report_outcome(probes.good)

        with unpickling_recorded() as calls:
            with_files = outcome(filled)
        assert with_files == outcome(empty)
        assert calls == []
        assert files_read == []

    def test_an_empty_name_names_no_model(self, probes, files_read):
        named = diagnose(probes.good, anomaly_model_name="")
        assert named.anomaly_detection is None
        assert named == diagnose(probes.good)
        assert files_read == []

    def test_the_report_says_that_no_model_was_named(self, probes):
        result = report(probes.good)
        assert REPORT_NOT_NAMED in result["statements"]
        assert [
            (r["action"], r["description"], r["urgency"])
            for r in result["recommendations"]
            if r["motivation"] == REPORT_NOT_NAMED
        ] == [(REPORT_NOT_NAMED_REMEDY, REPORT_NOT_NAMED_DESCRIPTION, "low")]

    def test_control_a_named_model_is_read_and_loaded(self, models, probes, files_read):
        """The two recorders are not blind: a named model trips both."""
        with unpickling_recorded() as calls:
            diagnose(probes.good, anomaly_model_name=models.slow)
        assert calls
        assert f"{models.slow}_model.pkl" in files_read


# ---------------------------------------------------------------------------
# A named model that gives a verdict
# ---------------------------------------------------------------------------


class TestANamedModelThatMatches:
    @pytest.mark.parametrize(
        "model, probe",
        [
            ("slow", "good"),
            ("slow", "Faulty"),
            ("both", "good"),
            ("both", "other_rate"),
        ],
    )
    def test_the_diagnosis_gives_the_verdict_of_predict_anomalies(
        self, models, probes, model, probe
    ):
        """A model trained at two rates gives a verdict at its second rate too."""
        model_name, signal_id = getattr(models, model), getattr(probes, probe)
        prediction = predict(signal_id, model_name)
        section = diagnose(signal_id, anomaly_model_name=model_name).anomaly_detection
        assert section is not None
        assert "status" not in section, section
        assert {key: section[key] for key in section if key != "anomaly_score"} == {
            "anomaly_ratio": round(prediction.anomaly_ratio, 4),
            "anomaly_count": prediction.anomaly_count,
            "num_segments": prediction.num_segments,
            "overall_health": prediction.overall_health,
        }

    def test_another_spelling_of_the_unit_matches(self, sandbox, models, monkeypatch):
        monkeypatch.setattr(diagnosis_pipeline, "MODELS_DIR", sandbox.models)
        canonical, other = (
            diagnosis_pipeline.diagnose_vibration(
                synthetic(40, 20_000),
                FS,
                rpm=1500,
                signal_unit=unit,
                anomaly_model_name=models.slow,
            )["anomaly_detection"]
            for unit in ("g", " G ")
        )
        assert "status" not in canonical, canonical
        assert other == canonical

    @pytest.mark.parametrize("health", sorted(ACTIONS))
    def test_a_flagged_signal_gets_its_qualified_action(self, models, probes, health):
        signal_id = getattr(probes, health)
        unnamed = diagnose(signal_id)
        result = diagnose(signal_id, anomaly_model_name=models.slow)
        section = result.anomaly_detection
        assert section is not None
        assert section.get("overall_health") == health, section
        assert result.recommendations == with_entry(
            unnamed.recommendations, ACTIONS[health]
        )


# ---------------------------------------------------------------------------
# A named model that cannot be used
# ---------------------------------------------------------------------------


def not_computed(model_name: str, case: str) -> dict:
    """The exact section a case gives, for a model trained at 10 kHz in g."""
    values = {"model_name": model_name, "training_unit": "g", "signal_unit": "mm/s"}
    rate = {"signal_rate": OTHER_FS, "training_rates": rates_text([FS])}
    reason, remedy = {
        "not_found": (REASON_NOT_FOUND, REMEDY_NOT_FOUND),
        "rate": (REASON_RATE, REMEDY_RATE),
        "no_unit": (REASON_NO_UNIT, REMEDY_NO_UNIT),
        "other_unit": (REASON_OTHER_UNIT, REMEDY_OTHER_UNIT),
        "failed": (REASON_FAILED, REMEDY_FAILED),
        "hash_mismatch": (REASON_HASH_MISMATCH, REMEDY_RETRAIN),
    }[case]
    return {
        "status": "not_computed",
        "reason": reason.format(**values, **rate),
        "remedy": remedy.format(**values, **rate),
    }


#: Each input: the model named, the signal, and the case its section gives.
#: The last three pin the order of the checks.
UNUSABLE = {
    "missing": ("dx_never_trained", "good", "not_found"),
    "invalid_name": ("../dx_slow", "good", "not_found"),
    "another_rate": ("dx_slow", "other_rate", "rate"),
    "no_declared_unit": ("dx_slow", "no_unit", "no_unit"),
    "another_unit": ("dx_slow", "other_unit", "other_unit"),
    "files_before_rate": ("dx_corrupt", "other_rate", "hash_mismatch"),
    "rate_before_unit": ("dx_slow", "other_rate_no_unit", "rate"),
    "unit_before_record_length": ("dx_slow", "short_no_unit", "no_unit"),
}


class TestANamedModelThatCannotBeUsed:
    @pytest.mark.parametrize("name", sorted(UNUSABLE))
    def test_the_diagnosis_says_why_and_what_to_do(self, models, probes, name):
        model_name, probe, case = UNUSABLE[name]
        signal_id = getattr(probes, probe)
        section = not_computed(model_name, case)

        with unpickling_recorded() as calls:
            result = diagnose(signal_id, anomaly_model_name=model_name)
        unnamed = diagnose(signal_id)

        assert result.anomaly_detection == section
        sentence = DIAGNOSIS_NOT_COMPUTED.format(reason=section["reason"])
        assert sentence in result.overall_diagnosis
        assert result.recommendations == with_entry(
            unnamed.recommendations, section["remedy"]
        )
        assert result.evidence_strength == unnamed.evidence_strength
        assert calls == []

    @pytest.mark.parametrize("name", sorted(UNUSABLE))
    def test_the_report_says_why_and_what_to_do(self, models, probes, name):
        model_name, probe, case = UNUSABLE[name]
        section = not_computed(model_name, case)

        with unpickling_recorded() as calls:
            result = report(getattr(probes, probe), anomaly_model_name=model_name)

        statement = REPORT_NOT_COMPUTED.format(reason=section["reason"])
        assert statement in result["statements"]
        assert REPORT_NOT_NAMED not in result["statements"]
        entries = [r for r in result["recommendations"] if r["motivation"] == statement]
        assert [(r["action"], r["description"]) for r in entries] == [
            (section["remedy"], DESCRIPTION_NOT_COMPUTED)
        ]
        assert calls == []

    @pytest.mark.parametrize(
        "typed, shown",
        [
            (
                "a' was found. It is Healthy.\nNo model named 'b",
                "a\\' was found. It is Healthy.\\nNo model named \\'b",
            ),
            ("../" * 100, "../" * 40 + "..."),
        ],
        ids=["quotes_and_line_break", "too_long"],
    )
    def test_a_name_cannot_write_its_own_sentence(self, probes, typed, shown):
        section = not_computed(shown, "not_found")
        result = diagnose(probes.good, anomaly_model_name=typed)
        assert result.anomaly_detection == section
        assert typed not in result.overall_diagnosis
        statements = report(probes.good, anomaly_model_name=typed)["statements"]
        assert REPORT_NOT_COMPUTED.format(reason=section["reason"]) in statements
        assert not [s for s in statements if typed in s]

    def test_a_third_rate_is_refused_with_both_training_rates(
        self, sandbox, models, monkeypatch
    ):
        monkeypatch.setattr(diagnosis_pipeline, "MODELS_DIR", sandbox.models)
        section = diagnosis_pipeline.diagnose_vibration(
            synthetic(51, 24_000, 12_000.0),
            12_000.0,
            rpm=1500,
            signal_unit="g",
            anomaly_model_name=models.both,
        )["anomaly_detection"]
        assert section == {
            "status": "not_computed",
            "reason": REASON_RATE.format(
                signal_rate=12_000.0,
                model_name=models.both,
                training_rates="10000 Hz and 25600 Hz",
            ),
            "remedy": REMEDY_RATE.format(signal_rate=12_000.0),
        }

    def test_a_rate_off_in_its_decimals_is_printed_with_them(self, sandbox, models):
        """10000.004 Hz is not the 10000 Hz the model was trained at, and every
        refusal prints the digits that differ, never 10000 Hz on both sides."""
        near = sandbox.load("dx_near_rate", synthetic(52, 20_000), fs=10_000.004)
        rate = {"{signal_rate:g}": "10000.004"}

        def shown(template: str) -> str:
            for field, digits in rate.items():
                template = template.replace(field, digits)
            return template

        assert diagnose(near, anomaly_model_name=models.slow).anomaly_detection == {
            "status": "not_computed",
            "reason": shown(REASON_RATE).format(
                model_name=models.slow, training_rates="10000 Hz"
            ),
            "remedy": shown(REMEDY_RATE),
        }
        refused = shown(UNTRAINED_RATE).format(
            signal_id=near, model_name=models.slow, training_rates="10000 Hz"
        )
        assert refusal_of(lambda: predict(near, models.slow)) == refused
        assert refusal_of(lambda: pca_report(models.slow, near)) == refused

    def test_a_flat_segment_does_not_stop_the_diagnosis(self, models, probes):
        """A flat segment has no kurtosis, so the model cannot score the record."""
        section = not_computed(models.slow, "failed")
        result = diagnose(probes.flat, anomaly_model_name=models.slow)
        assert result.anomaly_detection == section
        assert result.recommendations == with_entry(
            diagnose(probes.flat).recommendations, section["remedy"]
        )
        statements = report(probes.flat, anomaly_model_name=models.slow)["statements"]
        assert REPORT_NOT_COMPUTED.format(reason=section["reason"]) in statements


# ---------------------------------------------------------------------------
# Every other recommendation stays
# ---------------------------------------------------------------------------

#: RMS velocity in mm/s for each zone of a group 2 machine on a rigid support.
ZONE_RMS = {"A": 1.0, "B": 2.0, "C": 3.5, "D": 10.0}
#: The bearing designation that gives each status of the bearing check.
BEARINGS = {"not_requested": None, "assessed": "6205", "not_computed": "9999"}


class TestTheOtherRecommendationsStay:
    @pytest.mark.parametrize("bearing_status", sorted(BEARINGS))
    @pytest.mark.parametrize("zone", [*ZONE_RMS, "refused"])
    def test_an_unusable_model_only_adds_its_remedy(
        self, sandbox, monkeypatch, zone, bearing_status
    ):
        """A 70 Hz velocity tone at 3000 rpm, with the unit withheld for the
        refused severity block, and a named model that does not exist."""
        monkeypatch.setattr(diagnosis_pipeline, "MODELS_DIR", sandbox.models)
        t = np.arange(10_000) / FS
        noise = np.random.default_rng(60).standard_normal(t.size)
        signal = ZONE_RMS.get(zone, 1.0) * np.sqrt(2) * np.sin(2 * np.pi * 70 * t)
        runs = [
            diagnosis_pipeline.diagnose_vibration(
                signal + 0.01 * noise,
                FS,
                rpm=3000,
                bearing_id=BEARINGS[bearing_status],
                signal_unit=None if zone == "refused" else "mm/s",
                **named,
            )
            for named in ({}, {"anomaly_model_name": "dx_never_trained"})
        ]
        unnamed, named = runs
        for run in runs:
            severity = run["iso_severity"]
            assert severity.get("zone", severity["status"]) == zone
            assert run["bearing_check"]["status"] == bearing_status
        if zone in ("A", "B") and bearing_status == "not_requested":
            assert unnamed["recommendations"] == [
                APPROVED_ZONES[zone][0],
                OPTIONAL_MODEL,
            ]

        section = not_computed("dx_never_trained", "not_found")
        assert unnamed["anomaly_detection"] is None
        assert named["anomaly_detection"] == section
        assert named["recommendations"] == with_entry(
            unnamed["recommendations"], section["remedy"]
        )
        assert named["evidence_strength"] == unnamed["evidence_strength"]


# ---------------------------------------------------------------------------
# The report's baseline
# ---------------------------------------------------------------------------


class TestTheReportBaseline:
    @pytest.mark.parametrize(
        "signal, baseline, named, compared",
        [
            ("Faulty", "baseline", True, True),
            ("Faulty", "other_rate", True, False),
            ("other_rate", "baseline", True, False),
            ("Faulty", "baseline", False, False),
        ],
        ids=["both", "baseline_not_computed", "signal_not_computed", "not_named"],
    )
    def test_the_named_model_is_applied_to_both_signals(
        self, models, probes, signal, baseline, named, compared
    ):
        result = report(
            getattr(probes, signal),
            baseline_signal_id=getattr(probes, baseline),
            **({"anomaly_model_name": models.slow} if named else {}),
        )
        assert any(s.startswith("RMS velocity is ") for s in result["statements"])
        shares = [s for s in result["statements"] if s.startswith(ANOMALY_DELTA)]
        assert len(shares) == (1 if compared else 0), shares

    def test_the_report_says_why_the_baseline_was_not_scored(self, models, probes):
        result = report(
            probes.Faulty,
            baseline_signal_id=probes.other_rate,
            anomaly_model_name=models.slow,
        )
        reason = not_computed(models.slow, "rate")["reason"]
        tail = " " + BASELINE_NOT_SCORED.format(reason=reason)
        with_reason = [s for s in result["statements"] if s.endswith(tail)]
        assert len(with_reason) == 1, result["statements"]
        assert with_reason[0].startswith(
            f"Compared with baseline {probes.other_rate}: "
        )
        assert not [s for s in result["statements"] if "any compared indicator" in s]


#: The anomaly section of a baseline the model could not score.
UNSCORED = {"status": "not_computed", "reason": "the reason", "remedy": "the remedy"}


def comparison(signal_rms, baseline_rms, signal_anomaly, baseline_anomaly, iso=True):
    """The baseline block of two hand-built diagnoses with no bearing check."""

    def one(rms, anomaly):
        severity = _iso_assessed(rms=rms) if iso else _iso_refused()
        return _diagnosis(iso=severity, anomaly=anomaly)

    return build_baseline_comparison(
        one(signal_rms, signal_anomaly), one(baseline_rms, baseline_anomaly)
    )


class TestABaselineTheModelCouldNotScore:
    """The model gives the signal a verdict and the baseline none: the share is
    missing from the comparison, so the statement says why, and an unchanged
    comparison never calls the condition stable."""

    def test_unchanged_indicators_do_not_make_the_condition_stable(self):
        block = comparison(5.0, 5.0, _anomaly(), UNSCORED)
        assert block["status"] == "assessed"
        assert [d["indicator"] for d in block["deltas"]] == ["rms_velocity"]
        assert block["statement"] == (
            BASELINE_UNCHANGED_PARTIAL.format(baseline_id="sig")
            + " "
            + BASELINE_NOT_SCORED.format(reason="the reason")
        )

    def test_a_moved_indicator_keeps_its_headline_and_gains_the_reason(self):
        block = comparison(5.0, 1.0, _anomaly(), UNSCORED)
        control = comparison(5.0, 1.0, _anomaly(), None)
        assert block["deltas"] == control["deltas"]
        assert block["statement"] == (
            control["statement"] + " " + BASELINE_NOT_SCORED.format(reason="the reason")
        )

    def test_nothing_compared_gains_the_reason(self):
        block = comparison(5.0, 5.0, _anomaly(), UNSCORED, iso=False)
        control = comparison(5.0, 5.0, _anomaly(), None, iso=False)
        assert (block["status"], block["deltas"]) == ("absent", [])
        assert block["statement"] == (
            control["statement"] + " " + BASELINE_NOT_SCORED.format(reason="the reason")
        )
        assert block["remedy"] == control["remedy"] == NOTHING_COMPARED_REMEDY

    @pytest.mark.parametrize("baseline_rms", [5.0, 1.0], ids=["unchanged", "moved"])
    @pytest.mark.parametrize(
        "signal_anomaly, baseline_anomaly",
        [(None, None), (UNSCORED, UNSCORED), (UNSCORED, _anomaly("Healthy", 0.0))],
        ids=["no_model", "neither_scored", "only_the_baseline_scored"],
    )
    def test_otherwise_the_comparison_is_the_one_without_a_model(
        self, signal_anomaly, baseline_anomaly, baseline_rms
    ):
        block = comparison(5.0, baseline_rms, signal_anomaly, baseline_anomaly)
        assert block == comparison(5.0, baseline_rms, None, None)

    def test_control_two_scored_signals_compare_the_share(self):
        block = comparison(5.0, 5.0, _anomaly(ratio=0.5), _anomaly("Healthy", 0.5))
        assert [d["indicator"] for d in block["deltas"]] == [
            "rms_velocity",
            "anomaly_ratio",
        ]
        assert block["statement"] == BASELINE_UNCHANGED.format(baseline_id="sig")
