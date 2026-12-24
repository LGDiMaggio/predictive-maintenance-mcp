"""Tests for the integrated diagnosis pipeline."""

import json
import pickle
import re

import numpy as np
import pytest

from _bearing_scenarios import AE5_RECORDINGS
from test_anomaly_in_diagnosis import not_computed
from test_anomaly_manifest import write_manifest
from test_bearing_specificity import FIRST_MEASUREMENT
from test_recommendations import APPROVED_ZONES
from predictive_maintenance_mcp.decision_support import diagnosis_pipeline
from predictive_maintenance_mcp.decision_support.diagnosis_pipeline import (
    _bearing_check,
    _synthesize_diagnosis,
    diagnose_vibration,
    _run_anomaly_detection,
)
from predictive_maintenance_mcp.signal_processing.features import (
    extract_time_domain_features as _extract_time_domain_features,
    plan_segments,
    segment_features,
)
from predictive_maintenance_mcp.diagnostics.bearing_analyzer import (
    check_all_bearing_faults,
)
from predictive_maintenance_mcp.decision_support.statements import STATEMENTS
from predictive_maintenance_mcp.signal_validation import InvalidInputError

#: The last entry of a diagnosis that names no anomaly model.
OPTIONAL_MODEL = STATEMENTS["report_anomaly_absent_remedy"]


@pytest.fixture
def healthy_signal():
    """Low-amplitude sine wave simulating healthy machine."""
    fs = 10000
    t = np.linspace(0, 1.0, fs, endpoint=False)
    # Small vibration at shaft frequency (25 Hz = 1500 RPM)
    signal = 0.01 * np.sin(2 * np.pi * 25 * t) + 0.001 * np.random.randn(fs)
    return signal, fs


@pytest.fixture
def faulty_signal():
    """High-amplitude signal with bearing fault modulation."""
    fs = 10000
    t = np.linspace(0, 1.0, fs, endpoint=False)
    # Shaft at 1500 RPM = 25 Hz
    shaft = 0.5 * np.sin(2 * np.pi * 25 * t)
    # Carrier at 3000 Hz modulated by BPFO (~107 Hz for 6205 at 1797 RPM)
    carrier = np.sin(2 * np.pi * 3000 * t)
    modulation = 1.0 + 0.8 * np.sin(2 * np.pi * 107 * t)
    bearing = carrier * modulation
    signal = shaft + 0.3 * bearing + 0.05 * np.random.randn(fs)
    return signal, fs


class TestDiagnoseVibration:
    def test_basic_diagnosis(self, healthy_signal):
        signal, fs = healthy_signal
        result = diagnose_vibration(
            signal=signal,
            fs=fs,
            rpm=1500,
            signal_id="healthy_test",
            machine_group=2,
            support_type="rigid",
            signal_unit="g",
        )

        assert result["signal_id"] == "healthy_test"
        assert result["rpm"] == 1500
        assert result["machine_group"] == 2
        assert result["support_type"] == "rigid"
        assert "fft_summary" in result
        assert "psd_summary" in result
        assert "stft_summary" in result
        assert "iso_severity" in result
        assert "overall_diagnosis" in result
        assert "evidence_strength" in result
        assert "confidence" not in result
        assert "recommendations" in result
        assert len(result["recommendations"]) > 0

    def test_diagnosis_with_bearing(self, faulty_signal):
        signal, fs = faulty_signal
        result = diagnose_vibration(
            signal=signal,
            fs=fs,
            rpm=1797,
            signal_id="faulty_test",
            bearing_id="6205",
            machine_group=2,
            support_type="rigid",
            signal_unit="g",
        )

        assert result["bearing_id"] == "6205"
        assert result["bearing_faults"] is not None
        assert len(result["bearing_faults"]["fault_checks"]) == 4

    def test_machine_class_parameter_removed(self, healthy_signal):
        """The invented machine_class I-IV vocabulary no longer exists."""
        signal, fs = healthy_signal
        with pytest.raises(TypeError):
            diagnose_vibration(
                signal=signal,
                fs=fs,
                rpm=1500,
                machine_class="II",
                signal_unit="g",
            )

    def test_diagnosis_without_bearing(self, healthy_signal):
        signal, fs = healthy_signal
        result = diagnose_vibration(
            signal=signal,
            fs=fs,
            rpm=1500,
            bearing_id=None,
            signal_unit="g",
        )
        assert result["bearing_faults"] is None
        assert result["bearing_check"] == {
            "status": "not_requested",
            "reason_code": None,
            "reason": None,
            "remedy": None,
        }
        assert "Bearing analysis" not in result["overall_diagnosis"]

    def test_unknown_bearing_id_is_a_check_not_computed_never_a_clean_one(
        self, healthy_signal
    ):
        """Issue #84: a designation the catalog lacks used to leave the
        result indistinguishable from "no bearing given", with "Continue
        routine monitoring" as the only recommendation."""
        signal, fs = healthy_signal
        result = diagnose_vibration(
            signal=signal,
            fs=fs,
            rpm=1500,
            signal_id="sig84",
            bearing_id="NONEXISTENT_999",
            signal_unit="g",
        )
        # Still degrades instead of raising, and bearing_faults keeps its
        # meaning: no check result exists.
        assert result["bearing_faults"] is None
        check = result["bearing_check"]
        assert check["status"] == "not_computed"
        assert check["reason_code"] == "not_in_catalog"
        assert "'NONEXISTENT_999' is not in the bearing catalog" in check["reason"]
        assert "search_bearing_catalog(bearing_id='NONEXISTENT_999')" in check["remedy"]
        assert "check_bearing_faults(signal_id='sig84', rpm=1500, num_balls=" in (
            check["remedy"]
        )
        assert "frequencies={'BPFO'" in check["remedy"]
        # The catalog is searched for the same bearing under an alias only,
        # and the explicit-geometry route of diagnose_vibration is named.
        alias = (
            "in case the same bearing is listed there under an alias of this "
            "designation; never pass a different bearing's designation."
        )
        assert alias in check["remedy"]
        assert "diagnose_vibration (num_balls=..." in check["remedy"]
        before = "in case the bearing is there under another one. Otherwise check "
        assert before not in check["remedy"]
        assert (
            f"Bearing analysis: not computed. {check['reason']}"
            in result["overall_diagnosis"]
        )
        assert "says nothing about the condition of the bearing" in (
            result["overall_diagnosis"]
        )
        assert check["remedy"] in result["recommendations"]

    def test_catalog_bearing_check_is_assessed(self, faulty_signal):
        signal, fs = faulty_signal
        result = diagnose_vibration(
            signal=signal, fs=fs, rpm=1797, bearing_id="6205", signal_unit="g"
        )
        assert result["bearing_faults"] is not None
        assert result["bearing_check"] == {
            "status": "assessed",
            "reason_code": None,
            "reason": None,
            "remedy": None,
        }
        assert "Bearing analysis: not computed" not in result["overall_diagnosis"]


class TestISOSeverityRefusal:
    """U5: the ISO block is refused (schema-level) instead of guessed/failed."""

    def _velocity_signal(self, rms_mm_s=4.0, freq=50.0, fs=10000):
        """Velocity signal with a given RMS in mm/s (the audit case: today's
        heuristic would guess RMS 4 > 0.5 as 'g' acceleration)."""
        t = np.linspace(0, 1.0, fs, endpoint=False)
        amp = rms_mm_s * np.sqrt(2)
        return amp * np.sin(2 * np.pi * freq * t), fs

    def test_undeclared_unit_refuses_iso_block(self, healthy_signal):
        """No unit → status='refused' with reason + remedy; other blocks run."""
        signal, fs = healthy_signal
        result = diagnose_vibration(
            signal,
            fs,
            rpm=1500,
            signal_id="no_unit",
            anomaly_model_name=None,
        )
        iso = result["iso_severity"]
        assert iso["status"] == "refused"
        assert "unit" in iso["reason"].lower()
        assert "load_signal" in iso["remedy"]
        assert "signal_unit=" in iso["remedy"]
        # Refusal carries no verdict fields
        assert "zone" not in iso
        # Other diagnosis blocks still ran
        assert "peak_frequency_hz" in result["fft_summary"]
        assert "total_power" in result["psd_summary"]
        assert "num_time_bins" in result["stft_summary"]
        # Remedy surfaces in the recommendations, refusal in the text
        assert any("load_signal" in r for r in result["recommendations"])
        assert "not assessed" in result["overall_diagnosis"]

    def test_no_heuristic_on_velocity_amplitude(self):
        """RMS 4 mm/s velocity signal: the old heuristic guessed 'g' and
        integrated it into a wrong-but-plausible zone. Now: refusal without a
        declared unit, correct verdict only WITH the declared unit."""
        signal, fs = self._velocity_signal(rms_mm_s=4.0)

        # Without declared unit → refused, no verdict at all
        result = diagnose_vibration(signal, fs, rpm=3000, anomaly_model_name=None)
        assert result["iso_severity"]["status"] == "refused"

        # With declared unit 'mm/s' → assessed without integration, zone C
        # (group 2 rigid: 2.8 < 4.0 <= 4.5)
        result2 = diagnose_vibration(
            signal,
            fs,
            rpm=3000,
            signal_unit="mm/s",
            anomaly_model_name=None,
        )
        iso2 = result2["iso_severity"]
        assert iso2["status"] == "assessed"
        assert iso2["unit_conversion_performed"] is False
        assert iso2["zone"] == "C"
        assert iso2["rms_velocity_mm_s"] == pytest.approx(4.0, rel=0.05)

    def test_declared_g_integrates_without_confirmation(self, healthy_signal):
        """Unit 'g' declared → acc→vel integration and verdict, no fake step."""
        signal, fs = healthy_signal
        result = diagnose_vibration(signal, fs, rpm=1500, signal_unit="g")
        iso = result["iso_severity"]
        assert iso["status"] == "assessed"
        assert iso["unit_conversion_performed"] is True
        assert iso["zone"] in ("A", "B", "C", "D")

    def test_nyquist_below_iso_band_refuses_iso_only(self):
        """fs too low for the ISO band (U2 ValueError) → refused ISO block,
        while spectral blocks still run."""
        fs = 1600  # Nyquist 800 Hz < 1000 Hz ISO band upper edge
        t = np.linspace(0, 1.0, fs, endpoint=False)
        signal = 0.5 * np.sin(2 * np.pi * 50 * t)
        result = diagnose_vibration(
            signal,
            fs,
            rpm=3000,
            signal_unit="g",
            anomaly_model_name=None,
        )
        iso = result["iso_severity"]
        assert iso["status"] == "refused"
        assert "Nyquist" in iso["reason"]
        assert "re-acquire" in iso["remedy"] or "fs >=" in iso["remedy"]
        assert "peak_frequency_hz" in result["fft_summary"]

    def test_invalid_unit_string_raises(self, healthy_signal):
        """A provided-but-unrecognized unit is caller misuse → ValueError."""
        signal, fs = healthy_signal
        with pytest.raises(ValueError, match="signal_unit"):
            diagnose_vibration(signal, fs, rpm=1500, signal_unit="furlongs")

    def test_assessed_block_has_status(self, healthy_signal):
        signal, fs = healthy_signal
        result = diagnose_vibration(signal, fs, rpm=1500, signal_unit="g")
        assert result["iso_severity"]["status"] == "assessed"


class TestNonFiniteInputRefused:
    """Issue #82: the pure pipeline refuses corrupt input outright.

    Before the guard a NaN sample produced a full diagnosis: the bearing block
    read "healthy" and the ISO block came back as Zone D with a NaN RMS. No
    block is valid on corrupt input, so the whole call raises instead of
    degrading block by block.
    """

    def test_nan_sample_with_bearing_raises(self, faulty_signal):
        signal, fs = faulty_signal
        signal = signal.copy()
        signal[100] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            diagnose_vibration(
                signal,
                fs,
                rpm=1797,
                bearing_id="6205",
                signal_unit="g",
                anomaly_model_name=None,
            )

    def test_infinite_sampling_rate_raises(self, healthy_signal):
        signal, _ = healthy_signal
        with pytest.raises(ValueError, match="fs must be positive"):
            diagnose_vibration(
                signal,
                np.inf,
                rpm=1500,
                signal_unit="g",
                anomaly_model_name=None,
            )


RPM_PHRASE = "rpm must be positive and finite"


class TestInvalidShaftSpeedRefused:
    """Issue #83: the pipeline refuses a shaft speed that is not positive and
    finite whatever else the call declares.

    Before the guard every combination below completed: the bearing block
    read "healthy" (or a fault, for inf) or was skipped, and the ISO block
    picked a band from the bad speed or was refused with a sampling-rate
    remedy. Without a bearing or a declared unit nothing else looks at the
    speed, so the pipeline's own check is the only guard.
    """

    @pytest.mark.parametrize(
        "rpm", [np.nan, 0.0, -5.0, np.inf], ids=["nan", "zero", "negative", "inf"]
    )
    @pytest.mark.parametrize(
        "bearing_id", ["6205", None], ids=["bearing", "no-bearing"]
    )
    @pytest.mark.parametrize("signal_unit", ["g", None], ids=["unit", "no-unit"])
    def test_invalid_speed_is_refused(
        self, faulty_signal, rpm, bearing_id, signal_unit
    ):
        signal, fs = faulty_signal
        with pytest.raises(ValueError, match=RPM_PHRASE):
            diagnose_vibration(
                signal,
                fs,
                rpm=rpm,
                bearing_id=bearing_id,
                signal_unit=signal_unit,
                anomaly_model_name=None,
            )

    def test_speed_is_refused_before_the_catalog_miss_skip(self, healthy_signal):
        signal, fs = healthy_signal
        with pytest.raises(ValueError, match=RPM_PHRASE):
            diagnose_vibration(
                signal,
                fs,
                rpm=0.0,
                bearing_id="NONEXISTENT_999",
                signal_unit="g",
                anomaly_model_name=None,
            )

    def test_tiny_speed_refusal_is_not_turned_into_a_skipped_bearing_block(
        self, faulty_signal
    ):
        """0.5 rpm passes the speed check but rounds the 6205's FTF to 0.0 Hz;
        the bearing check refuses it and the pipeline re-raises the refusal
        instead of reporting a diagnosis without its bearing section."""
        signal, fs = faulty_signal
        with pytest.raises(ValueError, match="expected FTF frequency must be positive"):
            diagnose_vibration(
                signal,
                fs,
                rpm=0.5,
                bearing_id="6205",
                signal_unit="g",
                anomaly_model_name=None,
            )


class TestFFTSummary:
    def test_fft_summary_structure(self, healthy_signal):
        signal, fs = healthy_signal
        result = diagnose_vibration(signal, fs, rpm=1500, signal_unit="g")
        fft = result["fft_summary"]
        assert "peak_frequency_hz" in fft
        assert "peak_magnitude" in fft
        assert "rms_spectral" in fft
        assert "top_peaks" in fft


class TestPSDSummary:
    def test_psd_summary_structure(self, healthy_signal):
        signal, fs = healthy_signal
        result = diagnose_vibration(signal, fs, rpm=1500, signal_unit="g")
        psd = result["psd_summary"]
        assert "total_power" in psd
        assert "top_peaks" in psd


class TestISOSeverity:
    def test_iso_severity_in_diagnosis(self, healthy_signal):
        signal, fs = healthy_signal
        result = diagnose_vibration(signal, fs, rpm=1500, signal_unit="g")
        iso = result["iso_severity"]
        assert "zone" in iso
        assert iso["zone"] in ("A", "B", "C", "D")
        assert "rms_velocity_mm_s" in iso


class TestRecommendations:
    def test_always_has_recommendations(self, healthy_signal):
        signal, fs = healthy_signal
        result = diagnose_vibration(signal, fs, rpm=1500, signal_unit="g")
        assert len(result["recommendations"]) >= 1

    def test_evidence_strength_vocabulary(self, healthy_signal):
        signal, fs = healthy_signal
        result = diagnose_vibration(signal, fs, rpm=1500, signal_unit="g")
        assert result["evidence_strength"] in ("none", "weak", "moderate", "strong")

    def test_quiet_machine_evidence_not_high(self, healthy_signal):
        """A very quiet machine must NOT get strong fault evidence.

        The old code derived 'confidence' from the severity score and
        returned 'high' for a machine with zero findings. The fixture's
        strongest line sits at 1x, which used to add a point ('weak'); it is
        now reported as a measurement and counts nothing.
        """
        signal, fs = healthy_signal
        result = diagnose_vibration(
            signal,
            fs,
            rpm=1500,
            signal_unit="g",
            anomaly_model_name=None,
        )
        assert result["iso_severity"]["zone"] == "A"
        assert result["evidence_strength"] == "none"

    def test_quiet_machine_no_findings_evidence_none(self):
        """Quiet machine with no shaft signature → no fault evidence at all."""
        fs = 10000
        rpm = 1500  # shaft = 25 Hz; dominant peak at 60 Hz is 2.4x — no match
        t = np.linspace(0, 1.0, fs, endpoint=False)
        signal = 0.01 * np.sin(2 * np.pi * 60 * t)
        result = diagnose_vibration(
            signal,
            fs,
            rpm=rpm,
            signal_unit="g",
            anomaly_model_name=None,
        )
        assert result["iso_severity"]["zone"] == "A"
        assert result["evidence_strength"] == "none"


class TestAnomalyDetection:
    def test_a_named_model_that_does_not_exist_is_not_computed(self, healthy_signal):
        """A named model never gives None, not even a missing one."""
        signal, fs = healthy_signal
        result = _run_anomaly_detection(
            signal, fs, model_name="nonexistent_model", signal_unit="g"
        )
        assert result == not_computed("nonexistent_model", "not_found")

    def test_anomaly_in_diagnosis_result(self, healthy_signal):
        """Without a named model the result carries anomaly_detection as None."""
        signal, fs = healthy_signal
        result = diagnose_vibration(signal, fs, rpm=1500, signal_unit="g")
        assert result["anomaly_detection"] is None

    def test_with_a_trained_model(self, healthy_signal, tmp_path, monkeypatch):
        """With a model on disk (built here, never the checkout's), the block
        is computed on the model's segmentation: 1 s at 10 kHz in 0.1 s
        segments with overlap 0.5 is 19 segments."""
        import pandas as pd
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import OneClassSVM

        signal, fs = healthy_signal
        rows = pd.DataFrame(
            segment_features(signal, plan_segments(fs, 0.1, 0.5))
        ).values
        scaler = StandardScaler().fit(rows)
        pca = PCA(n_components=0.95).fit(scaler.transform(rows))
        model = OneClassSVM(nu=0.1, gamma="scale").fit(
            pca.transform(scaler.transform(rows))
        )
        for part, value in (("model", model), ("scaler", scaler), ("pca", pca)):
            with open(tmp_path / f"sandbox_model_{part}.pkl", "wb") as handle:
                pickle.dump(value, handle)
        (tmp_path / "sandbox_model_metadata.json").write_text(
            json.dumps({"segment_duration": 0.1, "overlap_ratio": 0.5}),
            encoding="utf-8",
        )
        write_manifest(tmp_path, "sandbox_model", sampling_rates=(fs,))
        monkeypatch.setattr(diagnosis_pipeline, "MODELS_DIR", tmp_path)

        result = _run_anomaly_detection(
            signal, fs, model_name="sandbox_model", signal_unit="g"
        )

        assert result is not None
        assert "status" not in result, result
        assert result["num_segments"] == 19
        assert result["anomaly_ratio"] == round(result["anomaly_count"] / 19, 4)
        assert result["overall_health"] in ("Healthy", "Suspicious", "Faulty")


class TestFeatureExtraction:
    def test_17_features(self):
        """Feature extractor should return 17 features."""
        segment = np.random.randn(1000)
        features = _extract_time_domain_features(segment)
        assert len(features) == 17
        expected_keys = {
            "mean",
            "std",
            "var",
            "rms",
            "kurtosis",
            "skewness",
            "crest_factor",
            "entropy",
            "zero_crossing_rate",
        }
        assert expected_keys.issubset(set(features.keys()))

    def test_features_deterministic(self):
        """Same input should give same features."""
        np.random.seed(42)
        segment = np.random.randn(500)
        f1 = _extract_time_domain_features(segment)
        f2 = _extract_time_domain_features(segment)
        for k in f1:
            assert f1[k] == pytest.approx(f2[k])


class TestSynthesisEdgeCases:
    def _make_signal(self, rms, freq, fs=10000):
        t = np.linspace(0, 1.0, fs, endpoint=False)
        amp = rms * np.sqrt(2)
        return amp * np.sin(2 * np.pi * freq * t), fs

    def test_zone_b_diagnosis(self):
        """Zone B alone is not corroborated fault evidence."""
        signal, fs = self._make_signal(2.0, 50)
        result = diagnose_vibration(signal, fs, rpm=3000, signal_unit="mm/s")
        assert result["iso_severity"]["zone"] == "B"

    def test_zone_d_puts_the_stop_to_the_responsible_person_first(self):
        """Zone D raises the decision to stop; it gives no instruction."""
        signal, fs = self._make_signal(10.0, 50)
        result = diagnose_vibration(signal, fs, rpm=3000, signal_unit="mm/s")
        assert result["iso_severity"]["zone"] == "D"
        assert result["recommendations"][0] == APPROVED_ZONES["D"][0]

    def test_unknown_bearing_keeps_the_zone_d_action_and_adds_the_remedy(self):
        """Issue #84: the bearing check that did not run takes nothing away
        from the severity verdict, which stands on its own evidence."""
        signal, fs = self._make_signal(10.0, 70)  # 70 Hz is not 1x/2x of 50 Hz
        result = diagnose_vibration(
            signal,
            fs,
            rpm=3000,
            bearing_id="9999",
            signal_unit="mm/s",
            anomaly_model_name=None,
        )
        assert result["iso_severity"]["zone"] == "D"
        assert result["recommendations"][0] == APPROVED_ZONES["D"][0]
        assert result["recommendations"][1] == result["bearing_check"]["remedy"]
        assert result["evidence_strength"] == "moderate"  # zone D +2.0 only

    def test_zone_d_alone_not_strong_evidence(self):
        """Severity alone (even zone D) must never reach 'strong' evidence.

        Elevated broadband vibration is one finding, and no other analysis
        adds a point.
        """
        signal, fs = self._make_signal(10.0, 70)  # 70 Hz ≠ 1x/2x of 50 Hz shaft
        result = diagnose_vibration(
            signal,
            fs,
            rpm=3000,
            signal_unit="mm/s",
            anomaly_model_name=None,
        )
        assert result["iso_severity"]["zone"] == "D"
        assert result["evidence_strength"] != "strong"

    def test_evidence_strength_description_states_what_severity_alone_grades(self):
        """The output-schema description and the grading agree: severity alone
        grades 'weak' at zone C and 'moderate' at zone D, never 'strong'."""
        from predictive_maintenance_mcp.models import DiagnosisResult

        description = DiagnosisResult.model_fields["evidence_strength"].description
        assert (
            "Severity alone grades it 'weak' (zone C) or 'moderate' (zone D), "
            "never 'strong'."
        ) in description
        assert "never rests on severity alone" not in description

        graded = {}
        for rms in (3.5, 10.0):  # zone C and zone D for group 2, rigid
            signal, fs = self._make_signal(rms, 70)  # 70 Hz is not 1x/2x of 50 Hz
            result = diagnose_vibration(
                signal,
                fs,
                rpm=3000,
                signal_unit="mm/s",
                anomaly_model_name=None,
            )
            assert result["bearing_faults"] is None
            assert result["anomaly_detection"] is None
            graded[result["iso_severity"]["zone"]] = result["evidence_strength"]
        assert graded == {"C": "weak", "D": "moderate"}

    def test_1x_strongest_line_is_a_measurement_not_unbalance(self):
        """A strongest line at 1x is stated as a measurement: no fault, no
        evidence point, no balance check (it used to say 'possible
        unbalance', count 1.0 and recommend 'Check rotor balance.')."""
        fs = 10000
        rpm = 3000  # shaft = 50 Hz
        t = np.linspace(0, 1.0, fs, endpoint=False)
        signal = 0.01 * np.sin(2 * np.pi * 50 * t)
        result = diagnose_vibration(
            signal, fs, rpm=rpm, signal_unit="g", anomaly_model_name=NO_MODEL
        )
        peak_f = result["fft_summary"]["peak_frequency_hz"]
        assert abs(peak_f - 50) < 5
        text = result["overall_diagnosis"]
        assert "(within 10 % of 1x)" in text
        assert "possible unbalance" not in text
        assert result["evidence_strength"] == "none"
        assert result["recommendations"] == [
            APPROVED_ZONES["A"][0],
            OPTIONAL_MODEL,
        ]

    def test_2x_strongest_line_is_a_measurement_not_misalignment(self):
        """A strongest line at 2x is stated as a measurement: no fault, no
        evidence point, no alignment check."""
        fs = 10000
        rpm = 3000  # shaft = 50 Hz, 2x = 100 Hz
        t = np.linspace(0, 1.0, fs, endpoint=False)
        # Make 100 Hz dominant
        signal = 0.001 * np.sin(2 * np.pi * 50 * t) + 0.01 * np.sin(2 * np.pi * 100 * t)
        result = diagnose_vibration(
            signal, fs, rpm=rpm, signal_unit="g", anomaly_model_name=NO_MODEL
        )
        peak_f = result["fft_summary"]["peak_frequency_hz"]
        assert abs(peak_f - 100) < 5
        text = result["overall_diagnosis"]
        assert "(within 5 % of 2x)" in text
        assert "possible misalignment" not in text
        assert result["evidence_strength"] == "none"
        assert "Check alignment and coupling condition." not in (
            result["recommendations"]
        )


class TestBearingCheckEnvelopeBand:
    """A catalog bearing whose default envelope band (500 Hz up to just below
    Nyquist) is empty at this sampling rate: the check cannot run, and the
    result says so instead of dropping it."""

    def _signal(self, fs):
        t = np.arange(int(fs)) / fs
        return 0.1 * np.sin(2 * np.pi * 50 * t)

    def test_fs_at_the_limit_reports_the_check_not_computed(self):
        fs = 1002.0  # Nyquist 501 Hz: band 500..500 Hz, empty
        result = diagnose_vibration(
            self._signal(fs), fs, rpm=1797, bearing_id="6205", signal_unit="g"
        )
        assert result["bearing_faults"] is None
        check = result["bearing_check"]
        assert check["status"] == "not_computed"
        assert check["reason_code"] == "envelope_band_unusable"
        assert "At fs=1002 Hz" in check["reason"]
        assert "'6205'" in check["reason"]
        assert "it is empty at 1002 Hz or less" in check["remedy"]
        assert f"Bearing analysis: not computed. {check['reason']}" in (
            result["overall_diagnosis"]
        )
        assert check["remedy"] in result["recommendations"]

    def test_fs_just_above_the_limit_runs_the_check(self):
        """Pins the 1002 Hz the remedy names: one step above it, it runs."""
        fs = 1004.0  # Nyquist 502 Hz: band 500..501 Hz
        result = diagnose_vibration(
            self._signal(fs), fs, rpm=1797, bearing_id="6205", signal_unit="g"
        )
        assert result["bearing_check"]["status"] == "assessed"
        assert result["bearing_faults"] is not None

    def test_full_band_width_starts_above_10_khz_as_the_remedy_says(self):
        """Pins the remedy's "500 to 5000 Hz, only above 10 kHz"."""
        from predictive_maintenance_mcp.signal_processing.spectral import (
            resolve_envelope_band,
        )

        assert resolve_envelope_band(10000.0)[1] < 5000.0
        assert resolve_envelope_band(10002.0) == (500.0, 5000.0)

    def test_unknown_bearing_at_a_low_rate_names_the_sampling_rate_first(self):
        """Both conditions fail: the empty band blocks every route of the
        check, the geometry and frequency routes included, so re-acquiring
        is the first thing to fix."""
        fs = 1000.0
        result = diagnose_vibration(
            self._signal(fs), fs, rpm=1797, bearing_id="9999", signal_unit="g"
        )
        assert result["bearing_check"]["reason_code"] == "envelope_band_unusable"

    @pytest.mark.parametrize("n", [20, 27])
    def test_signal_too_short_for_the_envelope_filter_is_refused(self, n):
        """Raised, never dropped: the silent skip this replaced also hid it.
        The refusal is the project's own sentence, not scipy's, and it keeps
        the filter's minimum apart from what a meaningful check needs. The
        same signal without a bearing is diagnosed as before."""
        fs = 10000.0
        short = self._signal(fs)[:n]
        with pytest.raises(InvalidInputError) as exc_info:
            diagnose_vibration(short, fs, rpm=1797, bearing_id="6205", signal_unit="g")
        message = str(exc_info.value)
        assert f"needs at least 28 samples, and the signal has {n}" in message
        assert "only lets the filter run; it does not make the check meaningful" in (
            message
        )
        assert "resolves frequencies only to 1 / duration" in message
        assert (
            "the characteristic bearing frequencies depend on shaft speed and "
            "bearing geometry" in message
        )
        assert "re-acquire a longer record" in message
        assert "padlen" not in message
        result = diagnose_vibration(short, fs, rpm=1797, signal_unit="g")
        assert result["bearing_check"]["status"] == "not_requested"

    def test_28_samples_reach_the_bearing_check(self):
        """Pins the 28 the refusal names against scipy's filter: one sample
        more than the refused 27, the check runs."""
        fs = 10000.0
        result = diagnose_vibration(
            self._signal(fs)[:28], fs, rpm=1797, bearing_id="6205", signal_unit="g"
        )
        assert result["bearing_check"]["status"] == "assessed"


class TestUncheckedBearing:
    """A caller-determined not-computed outcome (the MCP tool's point with
    fault orders only) is stated like the pipeline's own."""

    _CHECK = {
        "status": "not_computed",
        "reason_code": "fault_orders_not_supported",
        "reason": "The measurement point declares fault_orders without a ...",
        "remedy": "Bearing block not computed: ... check_bearing_faults(...)",
    }

    def test_is_reported_in_the_text_and_adds_its_remedy(self, healthy_signal):
        signal, fs = healthy_signal
        result = diagnose_vibration(
            signal,
            fs,
            rpm=1797,  # the 25 Hz peak is neither 1x nor 2x: no shaft action
            signal_unit="g",
            anomaly_model_name=None,
            unchecked_bearing=dict(self._CHECK),
        )
        # Not computed without a designation: a check was requested (by the
        # point's fault orders), so it is never "not_requested".
        assert result["bearing_id"] is None
        assert result["bearing_check"] == self._CHECK
        text = result["overall_diagnosis"]
        assert f"Bearing analysis: not computed. {self._CHECK['reason']}" in text
        assert text.index("Bearing analysis") < text.index(
            "Combined evidence across the analyses that ran"
        )
        assert result["recommendations"] == [
            APPROVED_ZONES["A"][0],
            self._CHECK["remedy"],
            OPTIONAL_MODEL,
        ]

    def test_is_ignored_when_a_bearing_is_given(self, faulty_signal):
        signal, fs = faulty_signal
        result = diagnose_vibration(
            signal,
            fs,
            rpm=1797,
            bearing_id="6205",
            signal_unit="g",
            unchecked_bearing=dict(self._CHECK),
        )
        assert result["bearing_check"]["status"] == "assessed"


#: 6205 BPFO at 1800 RPM (CWRU geometry): 3.5848 x 30 Hz. Matches the value
#: used by the golden fixtures (tests/_golden_signals.py).
BPFO_6205_1800 = 107.54

#: No anomaly model: the bearing claim is the only bearing-related finding.
NO_MODEL = None

#: The refused ISO block of a diagnosis without a declared unit.
REFUSED_ISO = {
    "status": "refused",
    "signal_id": "s",
    "reason": "Signal unit not declared.",
    "remedy": "Declare the unit.",
}


def _bpfo_carrier(seconds: float, fs: int = 10000) -> np.ndarray:
    """3 kHz carrier AM-modulated at BPFO + 2nd + 3rd harmonic, plus noise.

    Modulation stays strictly positive (min 0.2), so the Hilbert envelope
    recovers BPFO with two harmonics (the legacy grade is "high"). At 1 s and
    10 kHz the cage line (11.95 Hz +/- 5 %) cannot be tested and BPFO is
    9 x FTF, so the outer-race indication is qualified; at 10 s the cage line
    is tested and nothing qualifies it.
    """
    t = np.arange(int(seconds * fs)) / fs
    f = BPFO_6205_1800
    modulation = (
        1.0
        + 0.40 * np.sin(2 * np.pi * f * t)
        + 0.25 * np.sin(2 * np.pi * 2 * f * t)
        + 0.15 * np.sin(2 * np.pi * 3 * f * t)
    )
    rng = np.random.default_rng(123)
    return np.sin(2 * np.pi * 3000.0 * t) * modulation + 0.02 * rng.standard_normal(
        t.size
    )


def _bearing_actions(result: dict) -> list[str]:
    return [r for r in result["recommendations"] if r.startswith("Bearing ")]


class TestEvidenceStrengthUpperBranches:
    """What a bearing finding does to the grade of _synthesize_diagnosis:
    nothing, alone or beside the other results.

    The diagnoses use an undeclared unit so the ISO block is REFUSED
    (contributes NO points), except the last, which adds a zone C verdict. A
    bearing finding and an anomaly label are reported, not counted, whatever
    the legacy grade of the finding's checks: the finding used to add 1.0, and
    before that a "high" grade 2.0. A strongest line at 1x or 2x of the shaft
    speed counts nothing either: it used to add 1.0. The strong branch (>=3.0)
    has no input that reaches it.
    """

    RPM = 1800  # shaft = 30 Hz

    def _with_shaft_line(self) -> np.ndarray:
        # Dominant shaft component at 1x (30 Hz) so the FFT peak lands on the
        # shaft frequency, on top of the modulated bearing carrier.
        t = np.arange(10000) / 10000
        return 1.5 * np.sin(2 * np.pi * 30.0 * t) + _bpfo_carrier(1.0)

    def _bearing_blocks(self) -> dict:
        """A diagnosis whose only finding is the qualified bearing claim."""
        return diagnose_vibration(
            _bpfo_carrier(1.0),
            10000,
            rpm=self.RPM,
            signal_id="blocks",
            bearing_id="6205",
            anomaly_model_name=NO_MODEL,
        )

    def _resynthesize(self, blocks: dict, iso: dict, anomaly: dict) -> str:
        _, strength, _ = _synthesize_diagnosis(
            fft_summary=blocks["fft_summary"],
            psd_summary=blocks["psd_summary"],
            stft_summary=blocks["stft_summary"],
            bearing_faults=blocks["bearing_faults"],
            bearing_check=blocks["bearing_check"],
            iso_severity=iso,
            anomaly=anomaly,
            rpm=self.RPM,
        )
        return strength

    def test_a_bearing_finding_alone_is_none(self):
        """The carrier dominates the FFT (no 1x/2x shaft match), the unit is
        undeclared (ISO refused), and no anomaly model exists: the ONLY finding
        is the bearing claim, qualified on this 1 s record, and it is not
        counted. It was graded 'weak' while the claim added a point."""
        result = diagnose_vibration(
            _bpfo_carrier(1.0),
            10000,
            rpm=self.RPM,
            signal_id="finding_alone",
            bearing_id="6205",
            anomaly_model_name=NO_MODEL,
        )

        assert result["iso_severity"]["status"] == "refused"  # no ISO points
        bearing = result["bearing_faults"]
        assert "high" in {c["evidence_strength"] for c in bearing["fault_checks"]}
        assert bearing["claim"]["conditions"] == ["cage_comb_not_excluded"]
        assert result["evidence_strength"] == "none"

    def test_a_1x_line_beside_a_bearing_finding_stays_none(self):
        """Neither counts: the strongest line at 1x is reported as a
        measurement, the bearing finding with its claim. This record was graded
        'moderate' while both added a point, and 'weak' while the finding
        did."""
        result = diagnose_vibration(
            self._with_shaft_line(),
            10000,
            rpm=self.RPM,
            signal_id="finding_with_1x",
            bearing_id="6205",
            anomaly_model_name=NO_MODEL,
        )

        assert result["iso_severity"]["status"] == "refused"  # no ISO points
        assert abs(result["fft_summary"]["peak_frequency_hz"] - 30.0) < 5
        assert "(within 10 % of 1x)" in result["overall_diagnosis"]
        assert result["bearing_faults"]["claim"]["level"] == "qualified"
        assert result["evidence_strength"] == "none"

    def test_a_faulty_label_beside_a_bearing_finding_stays_none(self):
        """A bearing finding and an anomaly model that flags the signal as
        faulty, the ISO block still refused: both are reported, neither is
        counted. The grade was 'weak' while the finding added a point."""
        blocks = self._bearing_blocks()

        assert blocks["iso_severity"]["status"] == "refused"
        strength = self._resynthesize(
            blocks,
            blocks["iso_severity"],
            {"overall_health": "Faulty", "anomaly_ratio": 0.5},
        )

        assert strength == "none"

    def test_zone_c_beside_a_bearing_finding_and_a_faulty_label_is_weak(self):
        """Only the ISO zone C verdict counts (+1.0): the bearing finding and
        the faulty label add nothing. The grade was 'moderate' while the
        finding added a point."""
        blocks = self._bearing_blocks()
        zone_c = {
            "status": "assessed",
            "zone": "C",
            "rms_velocity_mm_s": 5.0,
            "severity_level": "Unsatisfactory",
        }

        strength = self._resynthesize(
            blocks, zone_c, {"overall_health": "Faulty", "anomaly_ratio": 0.5}
        )

        assert strength == "weak"


class TestBearingClaimInTheDiagnosis:
    """The bearing sentence and the bearing actions follow the check's claim,
    which adds no evidence point; the grade counts the ISO zone only."""

    @staticmethod
    def _synthesize(bearing_faults, iso=None, rpm=1800.0):
        """Synthesis with only the bearing (and optionally ISO) contributing:
        the dominant FFT peak at 3 kHz is no shaft order, no anomaly model."""
        return _synthesize_diagnosis(
            fft_summary={"peak_frequency_hz": 3000.0},
            psd_summary={},
            stft_summary={},
            bearing_faults=bearing_faults,
            bearing_check=_bearing_check("assessed"),
            iso_severity=iso or REFUSED_ISO,
            anomaly=None,
            rpm=rpm,
        )

    def test_a_single_record_claim_is_stated_with_a_confirmation_step(self):
        """10 s: the cage line is tested and only the one record qualifies BPFO.
        The legacy grade "high" used to add two points and "plan replacement"."""
        result = diagnose_vibration(
            _bpfo_carrier(10.0),
            10000,
            rpm=1800,
            signal_id="e",
            bearing_id="6205",
            anomaly_model_name=NO_MODEL,
        )
        bearing = result["bearing_faults"]
        text = result["overall_diagnosis"]

        assert bearing["claim"]["conditions"] == ["single_record"]
        assert bearing["most_likely_fault"] is None
        assert [c["fault_type"] for c in bearing["candidates"]] == ["BPFO"]
        assert "high" in {c["evidence_strength"] for c in bearing["fault_checks"]}
        assert f"Bearing analysis: {bearing['overall_assessment']}" in text
        assert (
            "Bearing analysis: The envelope evidence of this single spectrum is "
            "consistent with an outer-race defect, but also with another periodic "
            "source" in text
        )
        assert (
            "These lines show that a frequency is present. They do not show a fault: "
            "a bearing or machine in good condition can have them too. Judging the "
            "condition takes more than this record, such as a comparison with an "
            "earlier measurement of the same point, taken when it was in good "
            "condition and under comparable conditions, or other independent "
            "evidence. The line test assumes the record's background is random "
            "measurement noise, which this single acquisition does not verify; the "
            "result is not a confirmed fault."
        ) in text
        assert _bearing_actions(result) == [
            "Bearing 6205: confirm the single-spectrum indication by comparison with a "
            "comparable earlier measurement or an independently established reference "
            "of the same point, or with other independent evidence. "
            + FIRST_MEASUREMENT
        ]
        # The ISO block is refused and the claim is not counted (it was "weak").
        assert result["evidence_strength"] == "none"
        assert text.endswith(
            "Combined evidence across the analyses that ran: none. It counts "
            "findings, and only the ISO severity zone counts as one: bearing lines "
            "and anomaly labels are reported, not counted. It is not a probability "
            "and does not identify or confirm a fault type, and 'none' does not "
            "mean good condition."
        )
        for removed in (
            "Bearing faults detected:",
            "Most likely",
            "plan replacement",
            "Fault evidence strength",
        ):
            assert removed not in text + " ".join(result["recommendations"])

    def test_several_types_lists_both_candidates_and_inspects_both_alike(self):
        """AE4: combined outer- and inner-race defects at -10 dB."""
        from _bearing_scenarios import DEFECT_SEED, FREQUENCIES_6205, RPM_6205, defect

        signal = defect(
            "combined",
            np.random.default_rng((DEFECT_SEED, 42, 0)),
            12000.0,
            10.0,
            FREQUENCIES_6205,
            RPM_6205 / 60.0,
            -10.0,
        )
        result = diagnose_vibration(
            signal,
            12000.0,
            rpm=RPM_6205,
            bearing_id="6205",
            anomaly_model_name=NO_MODEL,
        )
        bearing = result["bearing_faults"]
        text = result["overall_diagnosis"]

        assert bearing["outcome"] == "several_types"
        assert bearing["most_likely_fault"] is None
        assert "none is singled out" in text
        for candidate in bearing["candidates"]:
            assert f"({candidate['level_db']:.1f} dB)" in text
        assert "the outer-race line (BPFO)" in text
        assert "the inner-race line (BPFI)" in text
        assert "most likely" not in text.lower()
        assert _bearing_actions(result) == [
            "Bearing 6205: compare with a comparable earlier measurement or an "
            "independently established reference of the same point, treating the "
            "outer race and the inner race as equal candidates. " + FIRST_MEASUREMENT
        ]
        assert "inspect" not in _bearing_actions(result)[0].lower()
        assert not [r for r in result["recommendations"] if "replac" in r.lower()]

    @pytest.mark.parametrize("recording", AE5_RECORDINGS)
    def test_an_inconclusive_check_counts_nothing_and_asks_for_a_repeat(
        self, recording
    ):
        """AE5: a line in the BPFI window (on the MFPT baseline, at twice the
        mains frequency) with no corroborating line."""
        from predictive_maintenance_mcp.diagnostics.bearing_analyzer import (
            check_frequency_set,
        )

        signal, fs, frequencies, rpm = recording()
        check = check_frequency_set(signal, fs, frequencies, rpm)
        text, strength, recommendations = self._synthesize(check, rpm=rpm)

        assert check["outcome"] == "inconclusive"
        assert check["claim"]["conditions"] == ["inconclusive"]
        assert (
            "Bearing analysis: The significance-tested evidence is inconclusive and "
            "does not support a unique fault type." in text
        )
        assert strength == "none"
        assert recommendations == [
            REFUSED_ISO["remedy"],
            "Bearing check: repeat the measurement, or compare it with a "
            "comparable earlier measurement.",
            OPTIONAL_MODEL,
        ]

    def test_no_indication_never_reads_as_healthy(self):
        """golden_noise: seeded noise, no defect by construction."""
        from _golden_signals import FS as GOLDEN_FS
        from _golden_signals import golden_signals

        result = diagnose_vibration(
            golden_signals()["golden_noise"],
            GOLDEN_FS,
            rpm=1800,
            bearing_id="6205",
            anomaly_model_name=NO_MODEL,
        )
        text = result["overall_diagnosis"]

        assert result["bearing_faults"]["claim"]["conditions"] == ["no_indication"]
        assert result["bearing_faults"]["most_likely_fault"] is None
        assert (
            "Bearing analysis: No eligible line at a tested characteristic frequency "
            "stands above the local noise floor in this record and band. This is not "
            "evidence that the bearing is free of defects." in text
        )
        assert "healthy" not in text.lower()
        assert _bearing_actions(result) == []
        assert result["evidence_strength"] == "none"

    def test_the_zone_d_action_stays_beside_single_spectrum_evidence(self):
        """AE11: the same envelope evidence with an ISO zone D velocity, on a
        claim that one record qualifies (single_record)."""
        bearing = check_all_bearing_faults(_bpfo_carrier(10.0), 10000, "6205", 1800)
        zone_d = {
            "status": "assessed",
            "zone": "D",
            "rms_velocity_mm_s": 12.0,
            "severity_level": "Unacceptable",
        }

        text, strength, recommendations = self._synthesize(bearing, iso=zone_d)

        assert bearing["claim"]["level"] == "qualified"
        assert bearing["claim"]["conditions"] == ["single_record"]
        assert (
            "consistent with an outer-race defect, but also with another periodic source"
            in text
        )
        assert recommendations == [
            APPROVED_ZONES["D"][0],
            "Bearing 6205: confirm the single-spectrum indication by comparison with a "
            "comparable earlier measurement or an independently established reference "
            "of the same point, or with other independent evidence. "
            + FIRST_MEASUREMENT,
            OPTIONAL_MODEL,
        ]
        # Zone D +2.0; the bearing claim is not counted (it was "strong").
        assert strength == "moderate"
        offending = re.compile(r"replace bearing|plan replacement", re.IGNORECASE)
        assert not [s for s in [text, *recommendations] if offending.search(s)]
