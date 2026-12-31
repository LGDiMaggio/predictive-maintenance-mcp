"""Tests for MCP diagnostics tools (ISO 13374 Blocks 3-4).

Since U8 every diagnostics tool takes signal_id as its only signal handle:
signals are loaded once via the repository and referenced by id.
"""

import json
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import AsyncMock

from mcp import Client
from mcp.server.mcpserver import MCPServer

from predictive_maintenance_mcp.asset_ledger.store import (
    EVENT_MEASUREMENT_POINT_DECLARED,
    LedgerStore,
    make_event,
)
from predictive_maintenance_mcp.config import get_ledger_dir
from predictive_maintenance_mcp.decision_support.diagnosis_pipeline import (
    diagnose_vibration as run_diagnosis_pipeline,
)
from predictive_maintenance_mcp.decision_support.statements import STATEMENTS
from predictive_maintenance_mcp.mcp_tools.diagnostics_tools import register
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mcp():
    server = MCPServer("test-diagnostics")
    register(server)
    return server


@pytest.fixture
def tools(mcp):
    return {t.name: t.fn for t in mcp._tool_manager._tools.values()}


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Temp directory with synthetic signals for diagnostics testing."""
    signals_dir = tmp_path / "data" / "signals"
    signals_dir.mkdir(parents=True)

    fs = 10000
    t = np.linspace(0, 2.0, 2 * fs, endpoint=False)

    # Normal signal: low-level broadband noise
    normal = 0.05 * np.random.randn(len(t))
    pd.DataFrame(normal).to_csv(signals_dir / "normal.csv", index=False, header=False)
    with open(signals_dir / "normal_metadata.json", "w") as f:
        json.dump({"sampling_rate": fs, "signal_unit": "g"}, f)

    # Signal with known velocity RMS (for ISO 20816-3 testing)
    # Generate a signal that, when integrated, produces ~5 mm/s RMS velocity
    freq = 50.0  # Hz
    amplitude = 0.5  # g
    accel = amplitude * np.sin(2 * np.pi * freq * t)
    pd.DataFrame(accel).to_csv(signals_dir / "iso_test.csv", index=False, header=False)
    with open(signals_dir / "iso_test_metadata.json", "w") as f:
        json.dump({"sampling_rate": fs, "signal_unit": "g"}, f)

    # Patch directories (diagnostics_tools now only holds MODELS_DIR and
    # RESOURCES_DIR — DATA_DIR/REPORTS_DIR/CACHE_DIR imports were dead and
    # removed in the U9b naming/import sweep).
    monkeypatch.setattr("predictive_maintenance_mcp.config.DATA_DIR", signals_dir)
    monkeypatch.setattr(
        "predictive_maintenance_mcp.signal_acquisition.loaders.DATA_DIR", signals_dir
    )
    monkeypatch.setattr(
        "predictive_maintenance_mcp.signal_acquisition.repository.DATA_DIR", signals_dir
    )

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    # Every by-value import of the model directory, so a diagnosis never
    # loads a model from the checkout.
    for module in (
        "predictive_maintenance_mcp.mcp_tools.diagnostics_tools",
        "predictive_maintenance_mcp.decision_support.diagnosis_pipeline",
        "predictive_maintenance_mcp.mcp_tools.report_tools",
    ):
        monkeypatch.setattr(f"{module}.MODELS_DIR", models_dir)

    resources_dir = tmp_path / "resources"
    resources_dir.mkdir()
    (resources_dir / "machine_manuals").mkdir()
    monkeypatch.setattr(
        "predictive_maintenance_mcp.mcp_tools.diagnostics_tools.RESOURCES_DIR",
        resources_dir,
    )

    return signals_dir


@pytest.fixture
def mock_ctx():
    ctx = AsyncMock()
    ctx.info = AsyncMock()
    ctx.warning = AsyncMock()
    return ctx


@pytest.fixture
def repo(data_dir):
    """Repository with the diagnostics signals loaded; cleaned afterwards."""
    repo = get_repository()
    repo.clear_all()
    repo.load_signal("normal.csv")  # metadata: fs=10000, unit 'g'
    repo.load_signal("iso_test.csv")  # metadata: fs=10000, unit 'g'
    yield repo
    repo.clear_all()


# ---------------------------------------------------------------------------
# ISO 20816 evaluation
# ---------------------------------------------------------------------------


class TestAssessSeverity:
    """Tests for the unified assess_severity tool (U9 merge)."""

    @pytest.mark.asyncio
    async def test_signal_route_returns_result(self, tools, repo, mock_ctx):
        result = await tools["assess_severity"](
            ctx=mock_ctx,
            signal_id="iso_test",
            machine_group=2,
            support_type="rigid",
        )
        assert result is not None
        assert result.status == "assessed"
        assert result.zone in ("A", "B", "C", "D")

    @pytest.mark.asyncio
    async def test_rms_route_returns_result(self, tools, repo, mock_ctx):
        result = await tools["assess_severity"](
            ctx=mock_ctx,
            rms_velocity_mm_s=3.0,
            machine_group=2,
            support_type="rigid",
        )
        assert result.zone == "C"  # 2.8 < 3.0 <= 4.5 (group 2 rigid)
        assert result.alert_level == "alarm"
        assert result.signal_id is None

    def test_old_tool_names_gone(self, tools):
        """Clean cut: the four absorbed severity/alert tools are gone."""
        for old in (
            "evaluate_iso_20816",
            "assess_vibration_severity",
            "check_vibration_alert",
            "check_custom_vibration_alert",
        ):
            assert old not in tools


# ---------------------------------------------------------------------------
# Bearing diagnostics
# ---------------------------------------------------------------------------


class TestBearingTools:
    """Tests for bearing fault detection tools."""

    @pytest.mark.asyncio
    async def test_get_bearing_catalog(self, tools, data_dir, mock_ctx):
        if "get_bearing_catalog" not in tools:
            pytest.skip("get_bearing_catalog not registered")
        result = await tools["get_bearing_catalog"](ctx=mock_ctx)
        assert result is not None

    @pytest.mark.asyncio
    async def test_calculate_bearing_frequencies(self, tools, data_dir, mock_ctx):
        if "calculate_bearing_frequencies" not in tools:
            pytest.skip("calculate_bearing_frequencies not registered")
        result = await tools["calculate_bearing_frequencies"](
            ctx=mock_ctx, bearing_id="6205", rpm=1800.0
        )
        assert result is not None

    @pytest.mark.asyncio
    async def test_check_bearing_faults_catalog_route(self, tools, data_dir, mock_ctx):
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        repo = get_repository()
        repo.load_signal("normal.csv", signal_id="bearing_test", sampling_rate=10000)
        try:
            result = await tools["check_bearing_faults"](
                ctx=mock_ctx,
                signal_id="bearing_test",
                bearing_id="6205",
                rpm=1800.0,
            )
            assert result is not None
            assert result.source  # catalog source echoed
        finally:
            repo.clear_all()


class TestBearingEvidenceOverTheWire:
    """The evidence fields reach the structured output of both bearing tools.

    End to end through the registered tools and an MCP client, so a field an
    explicit constructor forgets, or one a model drops, fails here.
    """

    #: Per-check and summary fields the evidence layer adds.
    CHECK_FIELDS = (
        "state",
        "state_reason",
        "line_frequency_hz",
        "line_peak_hz",
        "line_amplitude",
        "level_db",
        "threshold_db",
        "line_test",
        "corroboration",
        "shared_with",
    )
    SUMMARY_FIELDS = (
        "outcome",
        "outcome_reason",
        "next_step",
        "candidates",
        "evidence_policy",
        "claim",
    )

    @pytest.fixture
    def outer_race_signal(self, data_dir):
        """A seeded 6205 outer-race defect at -10 dB SNR, 12 kHz, 10 s."""
        from _bearing_scenarios import (
            DEFECT_SEED,
            FREQUENCIES_6205,
            RPM_6205,
            defect,
        )

        fs = 12000
        signal = defect(
            "outer",
            np.random.default_rng((DEFECT_SEED, 500)),
            fs,
            10.0,
            FREQUENCIES_6205,
            RPM_6205 / 60.0,
            -10.0,
        )
        pd.DataFrame(signal).to_csv(
            data_dir / "outer_race.csv", index=False, header=False
        )
        with open(data_dir / "outer_race_metadata.json", "w") as f:
            json.dump({"sampling_rate": fs, "signal_unit": "g"}, f)
        repo = get_repository()
        repo.clear_all()
        repo.load_signal("outer_race.csv", signal_id="outer_race")
        yield "outer_race"
        repo.clear_all()

    def _assert_evidence(self, summary: dict) -> None:
        for field in self.SUMMARY_FIELDS:
            assert summary.get(field) is not None, f"summary field {field} missing"
        assert summary["outcome"] == "indicated"
        assert [c["fault_type"] for c in summary["candidates"]] == ["BPFO"]
        assert summary["evidence_policy"]["false_alarm_probability_per_check"] == 0.01
        checks = {c["fault_type"]: c for c in summary["fault_checks"]}
        for check in checks.values():
            missing = [f for f in self.CHECK_FIELDS if f not in check]
            assert not missing, f"{check['fault_type']}: {missing} missing"
        bpfo = checks["BPFO"]
        assert bpfo["state"] == "supported"
        assert bpfo["line_test"]["reference_bins"] >= 16
        assert any(c["counted"] for c in bpfo["corroboration"])
        # A 10 s record tests the cage line and holds no inner-race defect,
        # so only the one record qualifies the indication; the companion
        # declares no generator, so the acquisition is unknown.
        assert summary["claim"] == {
            "level": "qualified",
            "conditions": ["single_record"],
            "limitations": [],
            "acquisition_eligibility": "unknown",
            "basis": "significance_tested",
            "policy_version": 3,
            "condition_evidence": "not_assessed",
        }
        assert summary["most_likely_fault"] is None
        assert summary["most_likely_fault_canonical"] is None

    @pytest.mark.asyncio
    async def test_check_bearing_faults_returns_every_evidence_field(
        self, mcp, outer_race_signal
    ):
        async with Client(mcp, mode="legacy") as client:
            result = await client.call_tool(
                "check_bearing_faults",
                {"signal_id": outer_race_signal, "bearing_id": "6205", "rpm": 1797.0},
                read_timeout_seconds=60,
            )

        assert not result.is_error
        self._assert_evidence(result.structured_content)

    @pytest.mark.asyncio
    async def test_diagnose_vibration_returns_every_evidence_field(
        self, mcp, outer_race_signal
    ):
        async with Client(mcp, mode="legacy") as client:
            result = await client.call_tool(
                "diagnose_vibration",
                {"signal_id": outer_race_signal, "bearing_id": "6205", "rpm": 1797.0},
                read_timeout_seconds=60,
            )

        assert not result.is_error
        self._assert_evidence(result.structured_content["bearing_faults"])

    @pytest.mark.asyncio
    async def test_explicit_frequency_route_returns_the_evidence_fields(
        self, mcp, outer_race_signal
    ):
        """The declared-frequency route reaches the same fields, BSF tested
        at twice the declared ball spin frequency."""
        from _bearing_scenarios import FREQUENCIES_6205

        async with Client(mcp, mode="legacy") as client:
            result = await client.call_tool(
                "check_bearing_faults",
                {
                    "signal_id": outer_race_signal,
                    "frequencies": FREQUENCIES_6205,
                    "rpm": 1797.0,
                },
                read_timeout_seconds=60,
            )

        assert not result.is_error
        self._assert_evidence(result.structured_content)
        bsf = next(
            c
            for c in result.structured_content["fault_checks"]
            if c["fault_type"] == "BSF"
        )
        assert bsf["line_frequency_hz"] == pytest.approx(
            2 * FREQUENCIES_6205["BSF"], abs=1e-3
        )


class TestBearingClaimAcquisitionEligibility:
    """The claim's acquisition eligibility comes from the analyzed signal's
    own stored companion metadata, never from a tool argument: only a
    companion that declares a generated signal with noise_level 0 makes it
    known_inapplicable, which withholds the claim."""

    GENERATED_WITHOUT_NOISE = (
        "The signal's companion metadata declares a generated signal with an "
        "additive noise level of 0; the line test assumes a recording with "
        "measurement noise, so no bearing fault type is assessed."
    )

    @pytest.fixture
    def store(self, data_dir, monkeypatch):
        """generate_test_signal writes its signal and companion to data_dir."""
        monkeypatch.setattr(
            "predictive_maintenance_mcp.mcp_tools.acquisition_tools.DATA_DIR", data_dir
        )
        repo = get_repository()
        repo.clear_all()
        yield repo
        repo.clear_all()

    async def _generated(self, noise_level: float) -> str:
        from predictive_maintenance_mcp.mcp_tools.acquisition_tools import (
            generate_test_signal,
        )

        info = await generate_test_signal(
            signal_type="bearing_fault",
            duration=2.0,
            sampling_rate=10000.0,
            noise_level=noise_level,
            random_seed=7,
        )
        assert info.source_metadata["generator"] == "generate_test_signal"
        assert info.source_metadata["noise_level"] == noise_level
        return info.signal_id

    #: The three expected-frequency routes of check_bearing_faults; each passes
    #: the companion's eligibility at its own call site.
    ROUTES = {
        "bearing_id": {"bearing_id": "6205"},
        "frequencies": {
            "frequencies": {"BPFO": 107.36, "BPFI": 162.19, "BSF": 70.58, "FTF": 11.93}
        },
        "geometry": {
            "num_balls": 9,
            "ball_diameter_mm": 7.94,
            "pitch_diameter_mm": 39.04,
        },
    }

    async def _claim(self, tools, mock_ctx, signal_id: str, route: str = "bearing_id"):
        return await tools["check_bearing_faults"](
            ctx=mock_ctx, signal_id=signal_id, rpm=1800.0, **self.ROUTES[route]
        )

    @pytest.mark.parametrize("route", sorted(ROUTES))
    @pytest.mark.asyncio
    async def test_a_noiseless_generated_signal_withholds_the_claim(
        self, tools, store, mock_ctx, route
    ):
        result = await self._claim(
            tools, mock_ctx, await self._generated(0.0), route=route
        )

        assert result.claim.acquisition_eligibility == "known_inapplicable"
        assert result.claim.level == "withheld"
        assert result.claim.conditions == ["generated_without_noise"]
        assert result.most_likely_fault is None
        assert result.most_likely_fault_canonical is None
        assert result.overall_assessment == self.GENERATED_WITHOUT_NOISE

    @pytest.mark.asyncio
    async def test_a_generated_signal_with_noise_is_unknown(
        self, tools, store, mock_ctx
    ):
        result = await self._claim(tools, mock_ctx, await self._generated(0.1))

        assert result.claim.acquisition_eligibility == "unknown"
        assert "generated_without_noise" not in result.claim.conditions

    @pytest.mark.asyncio
    async def test_a_signal_without_companion_is_unknown(
        self, tools, data_dir, store, mock_ctx
    ):
        signal = np.random.default_rng(11).standard_normal(20000)
        pd.DataFrame(signal).to_csv(data_dir / "bare.csv", index=False, header=False)
        store.load_signal("bare.csv", signal_id="bare", sampling_rate=10000)

        result = await self._claim(tools, mock_ctx, "bare")

        assert result.claim.acquisition_eligibility == "unknown"

    @pytest.mark.asyncio
    async def test_diagnose_vibration_carries_the_claim_of_the_companion(
        self, tools, store, mock_ctx
    ):
        signal_id = await self._generated(0.0)

        result = await tools["diagnose_vibration"](
            ctx=mock_ctx, signal_id=signal_id, rpm=1800.0, bearing_id="6205"
        )

        claim = result.bearing_faults.claim
        assert claim.acquisition_eligibility == "known_inapplicable"
        assert claim.conditions == ["generated_without_noise"]
        assert f"Bearing analysis: {self.GENERATED_WITHOUT_NOISE}" in (
            result.overall_diagnosis
        )
        assert not [r for r in result.recommendations if r.startswith("Bearing 6205")]

    def test_no_tool_takes_the_eligibility_as_an_argument(self, tools):
        import inspect

        for name in ("check_bearing_faults", "diagnose_vibration"):
            parameters = inspect.signature(tools[name]).parameters
            assert "acquisition_eligibility" not in parameters, name

    def test_check_description_ties_the_named_type_to_the_claim(self, tools):
        """The model-facing description no longer promises a most likely
        fault for every check: no check sets it from claim policy 3."""
        doc = " ".join((tools["check_bearing_faults"].__doc__ or "").split())

        assert "most likely fault (+ canonical form)" not in doc
        assert (
            "most_likely_fault and its canonical form, which no check sets from "
            "claim policy 3 (4 under controlled_union_v1)"
        ) in doc

    @pytest.mark.asyncio
    async def test_a_check_that_did_not_run_carries_no_claim(
        self, tools, data_dir, store, mock_ctx
    ):
        """not_computed (a designation outside the catalog) and
        not_requested (no bearing at all) have no bearing block to claim on."""
        signal = np.random.default_rng(12).standard_normal(20000)
        pd.DataFrame(signal).to_csv(data_dir / "plain.csv", index=False, header=False)
        store.load_signal("plain.csv", signal_id="plain", sampling_rate=10000)

        not_computed = await tools["diagnose_vibration"](
            ctx=mock_ctx, signal_id="plain", rpm=1800.0, bearing_id="9999"
        )
        not_requested = await tools["diagnose_vibration"](
            ctx=mock_ctx, signal_id="plain", rpm=1800.0
        )

        assert not_computed.bearing_check.status == "not_computed"
        assert not_requested.bearing_check.status == "not_requested"
        for result in (not_computed, not_requested):
            assert result.bearing_faults is None
            assert "claim" not in result.bearing_check.model_dump()


# ---------------------------------------------------------------------------
# Anomaly detection (train + predict)
# ---------------------------------------------------------------------------


class TestAnomalyDetection:
    """Tests for train_anomaly_model and predict_anomalies tools."""

    @pytest.fixture
    def training_signals(self, data_dir, repo):
        """Create training signal files and load them as a BATCH (U8)."""
        fs = 10000
        files = []
        for i in range(5):
            t = np.linspace(0, 1.0, fs, endpoint=False)
            sig = 0.05 * np.random.default_rng(100 + i).standard_normal(len(t))
            pd.DataFrame(sig).to_csv(
                data_dir / f"train_{i}.csv", index=False, header=False
            )
            with open(data_dir / f"train_{i}_metadata.json", "w") as f:
                json.dump({"sampling_rate": fs, "signal_unit": "g"}, f)
            files.append(f"train_{i}.csv")
        infos = repo.load_signals(files)
        return [info["signal_id"] for info in infos]

    @pytest.mark.asyncio
    async def test_train_and_predict(self, tools, data_dir, mock_ctx, training_signals):
        if "train_anomaly_model" not in tools:
            pytest.skip("train_anomaly_model not registered")

        # Train
        train_result = await tools["train_anomaly_model"](
            healthy_signal_ids=training_signals,
            model_name="test_model",
            segment_duration=0.5,
            ctx=mock_ctx,
        )
        assert train_result is not None
        # U9 loop closure: the result echoes the name to pass to predict.
        assert train_result.model_name == "test_model"

        # Predict
        if "predict_anomalies" not in tools:
            pytest.skip("predict_anomalies not registered")

        predict_result = await tools["predict_anomalies"](
            signal_id="train_0",
            model_name="test_model",
            ctx=mock_ctx,
        )
        assert predict_result is not None


# ---------------------------------------------------------------------------
# Integrated diagnosis
# ---------------------------------------------------------------------------


class TestDiagnoseVibration:
    """Tests for diagnose_vibration tool."""

    @pytest.mark.asyncio
    async def test_full_diagnosis(self, tools, data_dir, mock_ctx):
        if "diagnose_vibration" not in tools:
            pytest.skip("diagnose_vibration not registered")

        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        repo = get_repository()
        repo.load_signal("normal.csv", signal_id="diag_test", sampling_rate=10000)
        try:
            result = await tools["diagnose_vibration"](
                ctx=mock_ctx,
                signal_id="diag_test",
                rpm=1800.0,
            )
            assert result is not None
        finally:
            repo.clear_all()


# ---------------------------------------------------------------------------
# Extended ISO 20816 tests
# ---------------------------------------------------------------------------


class TestAssessSeverityExtended:
    """Additional coverage for assess_severity (signal route)."""

    @pytest.mark.asyncio
    async def test_zone_classification_is_valid(self, tools, repo, mock_ctx):
        """Zone must be one of A/B/C/D."""
        result = await tools["assess_severity"](
            ctx=mock_ctx,
            signal_id="iso_test",
            machine_group=2,
            support_type="rigid",
        )
        assert result.zone in ("A", "B", "C", "D")
        assert result.rms_velocity_mm_s > 0

    @pytest.mark.asyncio
    async def test_flexible_support(self, tools, repo, mock_ctx):
        """Flexible support uses different zone boundaries."""
        result = await tools["assess_severity"](
            ctx=mock_ctx,
            signal_id="iso_test",
            machine_group=2,
            support_type="flexible",
        )
        assert result.zone in ("A", "B", "C", "D")
        # Flexible boundaries are larger than rigid: AB=2.3 vs 1.4
        assert result.boundaries["AB"] == 2.3

    @pytest.mark.asyncio
    async def test_group1_rigid(self, tools, repo, mock_ctx):
        """Group 1 rigid machines use different thresholds."""
        result = await tools["assess_severity"](
            ctx=mock_ctx,
            signal_id="iso_test",
            machine_group=1,
            support_type="rigid",
        )
        assert result.machine_group == 1
        assert result.boundaries["AB"] == 2.3

    @pytest.mark.asyncio
    async def test_group1_flexible(self, tools, repo, mock_ctx):
        """Group 1 flexible machines."""
        result = await tools["assess_severity"](
            ctx=mock_ctx,
            signal_id="iso_test",
            machine_group=1,
            support_type="flexible",
        )
        assert result.boundaries["AB"] == 3.5

    @pytest.mark.asyncio
    async def test_unit_declared_at_load_time(self, tools, data_dir, repo, mock_ctx):
        """The unit declared via load_signal(signal_unit=...) drives the
        evaluation (the tool itself no longer takes a unit parameter)."""
        fs = 10000
        t = np.linspace(0, 2.0, 2 * fs, endpoint=False)
        sig = 0.5 * np.sin(2 * np.pi * 50 * t)
        pd.DataFrame(sig).to_csv(data_dir / "load_unit.csv", index=False, header=False)
        repo.load_signal("load_unit.csv", sampling_rate=fs, signal_unit="g")

        result = await tools["assess_severity"](
            ctx=mock_ctx,
            signal_id="load_unit",
            machine_group=2,
            support_type="rigid",
        )
        assert result.rms_velocity_mm_s > 0

    @pytest.mark.asyncio
    async def test_velocity_signal_mm_s(self, tools, data_dir, repo, mock_ctx):
        """Signal already in mm/s should skip conversion."""
        # Create a velocity signal in mm/s
        fs = 10000
        t = np.linspace(0, 2.0, 2 * fs, endpoint=False)
        vel_signal = 3.0 * np.sin(2 * np.pi * 50 * t)  # ~2.12 mm/s RMS
        pd.DataFrame(vel_signal).to_csv(
            data_dir / "vel_signal.csv", index=False, header=False
        )
        with open(data_dir / "vel_signal_metadata.json", "w") as f:
            json.dump({"sampling_rate": fs, "signal_unit": "mm/s"}, f)
        repo.load_signal("vel_signal.csv")

        result = await tools["assess_severity"](
            ctx=mock_ctx,
            signal_id="vel_signal",
            machine_group=2,
            support_type="rigid",
        )
        assert result.rms_velocity_mm_s > 0
        # For a 3.0 mm/s amplitude sine, RMS ~ 2.12
        assert result.zone in ("A", "B", "C", "D")

    @pytest.mark.asyncio
    async def test_signal_not_loaded_raises(self, tools, repo, mock_ctx):
        """Unknown signal_id → standard error naming load_signal."""
        with pytest.raises(ValueError, match="load_signal"):
            await tools["assess_severity"](
                ctx=mock_ctx,
                signal_id="nonexistent",
                machine_group=2,
                support_type="rigid",
            )

    @pytest.mark.asyncio
    async def test_operating_speed_rpm_low(self, tools, repo, mock_ctx):
        """Low RPM should use 2-1000 Hz frequency range."""
        result = await tools["assess_severity"](
            ctx=mock_ctx,
            signal_id="iso_test",
            machine_group=2,
            support_type="rigid",
            rpm=400.0,
        )
        assert result.operating_speed_rpm == 400.0
        assert "2-1000" in result.frequency_range

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rpm",
        [0.0, -5.0, float("nan"), float("inf")],
        ids=["zero", "negative", "nan", "inf"],
    )
    @pytest.mark.parametrize(
        "route",
        [{"signal_id": "iso_test"}, {"rms_velocity_mm_s": 3.0}],
        ids=["signal", "direct-rms"],
    )
    async def test_invalid_operating_speed_is_refused_on_both_routes(
        self, tools, repo, mock_ctx, route, rpm
    ):
        """Issue #83: a given speed must be positive and finite; on the
        direct-RMS route it is only echoed, but an echoed speed must be real.
        The refusal says the parameter can be omitted."""
        with pytest.raises(ValueError) as exc_info:
            await tools["assess_severity"](ctx=mock_ctx, rpm=rpm, **route)

        msg = str(exc_info.value)
        assert "rpm must be positive and finite" in msg
        assert "the rpm parameter" in msg
        assert "omit rpm" in msg

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reading",
        [float("nan"), float("inf"), float("-inf")],
        ids=["nan", "inf", "-inf"],
    )
    @pytest.mark.parametrize(
        "thresholds",
        [None, {"warning": 1.0, "alarm": 2.0, "danger": 3.0}],
        ids=["iso-table", "custom-thresholds"],
    )
    async def test_non_finite_direct_reading_is_refused(
        self, tools, repo, mock_ctx, reading, thresholds
    ):
        """A NaN or infinite direct reading is refused before any zone is
        graded; it used to fall through the zone ladder to Zone D."""
        with pytest.raises(ValueError) as exc_info:
            await tools["assess_severity"](
                ctx=mock_ctx, rms_velocity_mm_s=reading, thresholds=thresholds
            )

        assert str(exc_info.value) == (
            f"rms_velocity_mm_s must be a finite number, got {reading!r} (from "
            "the rms_velocity_mm_s parameter). Pass the measured broadband RMS "
            "velocity in mm/s, or pass signal_id instead to assess a stored "
            "recording."
        )

    @pytest.mark.asyncio
    async def test_zero_and_negative_direct_readings_keep_their_outcomes(
        self, tools, repo, mock_ctx
    ):
        """0 mm/s is a valid reading (Zone A); a negative one keeps the zone
        engine's own refusal."""
        zero = await tools["assess_severity"](ctx=mock_ctx, rms_velocity_mm_s=0.0)
        assert zero.zone == "A"
        assert zero.rms_velocity_mm_s == 0.0

        with pytest.raises(ValueError, match="rms_velocity_mm_s must be >= 0"):
            await tools["assess_severity"](ctx=mock_ctx, rms_velocity_mm_s=-1.0)

    @pytest.mark.asyncio
    async def test_omitted_operating_speed_is_unchanged(self, tools, repo, mock_ctx):
        signal_route = await tools["assess_severity"](
            ctx=mock_ctx, signal_id="iso_test"
        )
        rms_route = await tools["assess_severity"](ctx=mock_ctx, rms_velocity_mm_s=3.0)
        assert signal_route.operating_speed_rpm is None
        assert "10-1000" in signal_route.frequency_range
        assert rms_route.operating_speed_rpm is None

    @pytest.mark.asyncio
    async def test_route_misuse_is_reported_before_the_speed(
        self, tools, repo, mock_ctx
    ):
        with pytest.raises(ValueError, match="exactly one of signal_id"):
            await tools["assess_severity"](ctx=mock_ctx, rpm=0.0)

    @pytest.mark.asyncio
    async def test_stored_signal_without_rate_raises(
        self, tools, data_dir, repo, mock_ctx
    ):
        """Signal stored without a rate → structured error, no silent 10 kHz."""
        fs = 10000
        t = np.linspace(0, 1.0, fs, endpoint=False)
        sig = 0.1 * np.random.randn(len(t))
        pd.DataFrame(sig).to_csv(data_dir / "no_meta.csv", index=False, header=False)
        repo.load_signal("no_meta.csv")  # no metadata → no rate

        with pytest.raises(ValueError, match="No sampling rate"):
            await tools["assess_severity"](
                ctx=mock_ctx,
                signal_id="no_meta",
            )

    @pytest.mark.asyncio
    async def test_undeclared_unit_raises(self, tools, data_dir, repo, mock_ctx):
        """Rate known but unit undeclared → structured error naming the fix
        (no RMS-based 'HYPOTHESIS ... PROCEEDING' guess)."""
        fs = 10000
        t = np.linspace(0, 1.0, fs, endpoint=False)
        # RMS ~4 (the amplitude the old heuristic guessed as 'g')
        sig = 4.0 * np.sqrt(2) * np.sin(2 * np.pi * 50 * t)
        pd.DataFrame(sig).to_csv(data_dir / "no_unit.csv", index=False, header=False)
        with open(data_dir / "no_unit_metadata.json", "w") as f:
            json.dump({"sampling_rate": fs}, f)  # rate but NO signal_unit
        repo.load_signal("no_unit.csv")

        with pytest.raises(ValueError, match="unit not declared"):
            await tools["assess_severity"](
                ctx=mock_ctx,
                signal_id="no_unit",
            )

    @pytest.mark.asyncio
    async def test_velocity_declared_unit_no_integration(
        self, tools, data_dir, repo, mock_ctx
    ):
        """mm/s declared → severity without acc→vel integration, correct zone."""
        fs = 10000
        t = np.linspace(0, 2.0, 2 * fs, endpoint=False)
        # RMS = 4.0 mm/s → Group 2 rigid: zone C (2.8 < 4.0 <= 4.5)
        vel = 4.0 * np.sqrt(2) * np.sin(2 * np.pi * 50 * t)
        pd.DataFrame(vel).to_csv(data_dir / "vel4.csv", index=False, header=False)
        with open(data_dir / "vel4_metadata.json", "w") as f:
            json.dump({"sampling_rate": fs, "signal_unit": "mm/s"}, f)
        repo.load_signal("vel4.csv")

        result = await tools["assess_severity"](
            ctx=mock_ctx,
            signal_id="vel4",
            machine_group=2,
            support_type="rigid",
        )
        assert result.zone == "C"
        assert result.rms_velocity_mm_s == pytest.approx(4.0, rel=0.05)
        assert "CONVERTED" not in result.zone_description


# ---------------------------------------------------------------------------
# Extended bearing diagnostics tests
# ---------------------------------------------------------------------------


class TestBearingToolsExtended:
    """Extended tests for the unified check_bearing_faults tool."""

    @pytest.mark.asyncio
    async def test_single_frequency_check_via_frequencies_route(
        self, tools, data_dir, mock_ctx
    ):
        """The former single-fault check is the frequencies route with one
        labeled entry."""
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        repo = get_repository()
        repo.load_signal("normal.csv", signal_id="peak_test", sampling_rate=10000)
        try:
            result = await tools["check_bearing_faults"](
                ctx=mock_ctx,
                signal_id="peak_test",
                frequencies={"BPFO": 107.5},
                rpm=1800.0,
            )
            assert len(result.fault_checks) == 1
            check = result.fault_checks[0]
            assert check.fault_type == "BPFO"
            assert check.fault_type_canonical == "outer_race"
        finally:
            repo.clear_all()

    @pytest.mark.asyncio
    async def test_catalog_route_returns_summary(self, tools, data_dir, mock_ctx):
        """Catalog route returns a BearingFaultsSummary with all 4 checks."""
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        repo = get_repository()
        repo.load_signal("normal.csv", signal_id="faults_all", sampling_rate=10000)
        try:
            result = await tools["check_bearing_faults"](
                ctx=mock_ctx,
                signal_id="faults_all",
                bearing_id="6205",
                rpm=1800.0,
            )
            # Should have 4 fault checks (BPFO, BPFI, BSF, FTF)
            assert len(result.fault_checks) == 4
            fault_types = {fc.fault_type for fc in result.fault_checks}
            assert fault_types == {"BPFO", "BPFI", "BSF", "FTF"}
            canonical = {fc.fault_type_canonical for fc in result.fault_checks}
            assert canonical == {"outer_race", "inner_race", "ball", "cage"}
            assert result.bearing_id == "6205"
            assert result.rpm == 1800.0
            assert result.source  # catalog entries carry a source citation
        finally:
            repo.clear_all()

    @pytest.mark.asyncio
    async def test_designation_with_prefix(self, tools, data_dir, mock_ctx):
        """Manufacturer-prefixed designations resolve via the catalog
        (former lookup_bearing_and_compute_tool path)."""
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        repo = get_repository()
        repo.load_signal("normal.csv", signal_id="lookup_test", sampling_rate=10000)
        try:
            result = await tools["check_bearing_faults"](
                ctx=mock_ctx,
                bearing_id="SKF 6205-2RS",
                rpm=1800.0,
                signal_id="lookup_test",
            )
            assert result is not None
            assert len(result.fault_checks) == 4
        finally:
            repo.clear_all()

    @pytest.mark.asyncio
    async def test_unknown_bearing_raises(self, tools, data_dir, mock_ctx):
        """Unknown bearing ID should raise ValueError."""
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        repo = get_repository()
        repo.load_signal("normal.csv", signal_id="unknown_brg", sampling_rate=10000)
        try:
            with pytest.raises((ValueError, KeyError)):
                await tools["check_bearing_faults"](
                    ctx=mock_ctx,
                    signal_id="unknown_brg",
                    bearing_id="NONEXISTENT_999",
                    rpm=1800.0,
                )
        finally:
            repo.clear_all()

    def test_old_bearing_tool_names_gone(self, tools):
        """Clean cut: the three absorbed bearing tools are gone."""
        for old in (
            "check_bearing_fault_peak_tool",
            "check_bearing_faults_direct",
            "lookup_bearing_and_compute_tool",
        ):
            assert old not in tools


#: The tool-entry refusal names the parameter the caller passed.
TOOL_RPM_REFUSAL = r"rpm must be positive and finite.*the rpm parameter"
GEOMETRY_6205 = {"num_balls": 9, "ball_diameter_mm": 7.94, "pitch_diameter_mm": 39.04}


class TestShaftSpeedRefusedAtBearingTools:
    """Issue #83: the bearing tools refuse a speed that is not positive and
    finite at entry, in the caller's vocabulary, after the route checks and
    before any signal or catalog lookup."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "route",
        [
            {"bearing_id": "6205"},
            {"frequencies": {"GMF": 800.0}},
            GEOMETRY_6205,
        ],
        ids=["catalog", "frequencies", "geometry"],
    )
    @pytest.mark.parametrize(
        "rpm", [0.0, float("nan"), float("inf")], ids=["zero", "nan", "inf"]
    )
    async def test_every_route_refuses_the_speed(
        self, tools, repo, mock_ctx, route, rpm
    ):
        with pytest.raises(ValueError, match=TOOL_RPM_REFUSAL):
            await tools["check_bearing_faults"](
                ctx=mock_ctx, signal_id="normal", rpm=rpm, **route
            )

    @pytest.mark.asyncio
    async def test_frequencies_route_with_a_valid_speed_is_unchanged(
        self, tools, repo, mock_ctx
    ):
        result = await tools["check_bearing_faults"](
            ctx=mock_ctx, signal_id="normal", frequencies={"GMF": 800.0}, rpm=1500.0
        )
        assert result.rpm == 1500.0
        assert result.shaft_frequency_hz == pytest.approx(25.0)
        assert [c.fault_type for c in result.fault_checks] == ["GMF"]

    @pytest.mark.asyncio
    async def test_route_shape_is_reported_before_the_speed(
        self, tools, repo, mock_ctx
    ):
        with pytest.raises(ValueError, match="Incomplete bearing geometry"):
            await tools["check_bearing_faults"](
                ctx=mock_ctx, signal_id="normal", rpm=0.0, num_balls=9
            )
        with pytest.raises(ValueError, match="exactly ONE"):
            await tools["check_bearing_faults"](
                ctx=mock_ctx, signal_id="normal", rpm=0.0
            )

    @pytest.mark.asyncio
    async def test_geometry_route_names_the_computed_frequencies(
        self, tools, repo, mock_ctx
    ):
        """A NaN geometry is refused in terms of what the caller passed."""
        with pytest.raises(ValueError) as excinfo:
            await tools["check_bearing_faults"](
                ctx=mock_ctx,
                signal_id="normal",
                rpm=1797.0,
                num_balls=9,
                ball_diameter_mm=float("nan"),
                pitch_diameter_mm=39.04,
            )
        message = str(excinfo.value)
        assert message.startswith(
            "the frequency set computed from this geometry and rpm contains "
            "non-positive or non-finite values"
        )
        assert "'FTF': nan" in message

    @pytest.mark.asyncio
    async def test_speed_is_reported_before_an_unloaded_signal(
        self, tools, repo, mock_ctx
    ):
        with pytest.raises(ValueError, match=TOOL_RPM_REFUSAL):
            await tools["check_bearing_faults"](
                ctx=mock_ctx, signal_id="__not_loaded__", rpm=0.0, bearing_id="6205"
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rpm", [0.0, float("nan")], ids=["zero", "nan"])
    async def test_calculator_refuses_the_speed(self, tools, rpm):
        with pytest.raises(ValueError, match=TOOL_RPM_REFUSAL):
            await tools["calculate_bearing_characteristic_frequencies"](
                rpm=rpm, **GEOMETRY_6205
            )

    @pytest.mark.asyncio
    async def test_calculator_default_and_valid_speed_are_unchanged(self, tools):
        default = await tools["calculate_bearing_characteristic_frequencies"](
            **GEOMETRY_6205
        )
        explicit = await tools["calculate_bearing_characteristic_frequencies"](
            rpm=1797, **GEOMETRY_6205
        )
        assert default["shaft_freq_hz"] == pytest.approx(25.0)
        assert explicit["BPFO"] == pytest.approx(107.36, abs=0.01)


# ---------------------------------------------------------------------------
# Extended anomaly detection tests
# ---------------------------------------------------------------------------


class TestAnomalyDetectionExtended:
    """Additional coverage for anomaly detection tools."""

    @pytest.fixture
    def training_signals(self, data_dir, repo):
        """Create training signal files and load them as a BATCH (U8)."""
        fs = 10000
        files = []
        for i in range(5):
            t = np.linspace(0, 1.0, fs, endpoint=False)
            sig = 0.05 * np.random.default_rng(100 + i).standard_normal(len(t))
            pd.DataFrame(sig).to_csv(
                data_dir / f"train_{i}.csv", index=False, header=False
            )
            with open(data_dir / f"train_{i}_metadata.json", "w") as f:
                json.dump({"sampling_rate": fs, "signal_unit": "g"}, f)
            files.append(f"train_{i}.csv")
        infos = repo.load_signals(files)
        return [info["signal_id"] for info in infos]

    @pytest.fixture
    def fault_signals(self, data_dir, repo):
        """Create fault signal files (higher amplitude) and load them."""
        fs = 10000
        files = []
        for i in range(3):
            t = np.linspace(0, 1.0, fs, endpoint=False)
            # Much higher amplitude + periodic component to simulate fault
            sig = 2.0 * np.random.default_rng(200 + i).standard_normal(
                len(t)
            ) + 5.0 * np.sin(2 * np.pi * 100 * t)
            pd.DataFrame(sig).to_csv(
                data_dir / f"fault_{i}.csv", index=False, header=False
            )
            with open(data_dir / f"fault_{i}_metadata.json", "w") as f:
                json.dump({"sampling_rate": fs, "signal_unit": "g"}, f)
            files.append(f"fault_{i}.csv")
        infos = repo.load_signals(files)
        return [info["signal_id"] for info in infos]

    @pytest.mark.asyncio
    async def test_train_lof_model(self, tools, data_dir, mock_ctx, training_signals):
        """Train with LocalOutlierFactor model type."""
        if "train_anomaly_model" not in tools:
            pytest.skip("train_anomaly_model not registered")

        result = await tools["train_anomaly_model"](
            healthy_signal_ids=training_signals,
            model_name="lof_model",
            segment_duration=0.5,
            model_type="LocalOutlierFactor",
            ctx=mock_ctx,
        )
        assert result is not None
        assert result.model_type == "LocalOutlierFactor"

    @pytest.mark.asyncio
    async def test_train_invalid_model_type(
        self, tools, data_dir, mock_ctx, training_signals
    ):
        """Invalid model type should raise ValueError."""
        if "train_anomaly_model" not in tools:
            pytest.skip("train_anomaly_model not registered")

        with pytest.raises(ValueError, match="Unknown model_type"):
            await tools["train_anomaly_model"](
                healthy_signal_ids=training_signals,
                model_name="bad_model",
                segment_duration=0.5,
                model_type="InvalidModel",
                ctx=mock_ctx,
            )

    @pytest.mark.asyncio
    async def test_train_unloaded_ids_fail_fast(self, tools, data_dir, repo, mock_ctx):
        """Training with an unloaded signal_id raises the standard error —
        no silent skipping that would train a misleading model."""
        if "train_anomaly_model" not in tools:
            pytest.skip("train_anomaly_model not registered")

        with pytest.raises(ValueError, match="load_signal"):
            await tools["train_anomaly_model"](
                healthy_signal_ids=["__not_loaded__"],
                model_name="never_written",
                ctx=mock_ctx,
            )

    @pytest.mark.asyncio
    async def test_predict_missing_model(self, tools, data_dir, repo, mock_ctx):
        """Predicting with non-existent model should raise FileNotFoundError."""
        if "predict_anomalies" not in tools:
            pytest.skip("predict_anomalies not registered")

        with pytest.raises(FileNotFoundError, match="models on disk"):
            await tools["predict_anomalies"](
                signal_id="normal",
                model_name="nonexistent_model",
                ctx=mock_ctx,
            )

    @pytest.mark.asyncio
    async def test_predict_missing_signal(
        self, tools, data_dir, mock_ctx, training_signals
    ):
        """Predicting on an unloaded signal_id should raise the standard error."""
        if "train_anomaly_model" not in tools or "predict_anomalies" not in tools:
            pytest.skip("tools not registered")

        # Train first
        await tools["train_anomaly_model"](
            healthy_signal_ids=training_signals,
            model_name="pred_test_model",
            segment_duration=0.5,
            ctx=mock_ctx,
        )

        with pytest.raises(ValueError, match="load_signal"):
            await tools["predict_anomalies"](
                signal_id="missing_signal",
                model_name="pred_test_model",
                ctx=mock_ctx,
            )

    @pytest.mark.asyncio
    async def test_train_semi_supervised_svm(
        self, tools, data_dir, mock_ctx, training_signals, fault_signals
    ):
        """Semi-supervised SVM training with fault signals for hyperparameter tuning."""
        if "train_anomaly_model" not in tools:
            pytest.skip("train_anomaly_model not registered")

        result = await tools["train_anomaly_model"](
            healthy_signal_ids=training_signals,
            fault_signal_ids=fault_signals,
            model_name="semi_svm",
            segment_duration=0.5,
            model_type="OneClassSVM",
            ctx=mock_ctx,
        )
        assert result is not None
        assert result.validation_accuracy is not None

    @pytest.mark.asyncio
    async def test_train_semi_supervised_lof(
        self, tools, data_dir, mock_ctx, training_signals, fault_signals
    ):
        """Semi-supervised LOF training with fault signals."""
        if "train_anomaly_model" not in tools:
            pytest.skip("train_anomaly_model not registered")

        result = await tools["train_anomaly_model"](
            healthy_signal_ids=training_signals,
            fault_signal_ids=fault_signals,
            model_name="semi_lof",
            segment_duration=0.5,
            model_type="LocalOutlierFactor",
            ctx=mock_ctx,
        )
        assert result is not None
        assert result.model_type == "LocalOutlierFactor"

    @pytest.mark.asyncio
    async def test_predict_health_assessment(
        self, tools, data_dir, mock_ctx, training_signals
    ):
        """Predict on healthy signal should give 'Healthy' or 'Suspicious' health."""
        if "train_anomaly_model" not in tools or "predict_anomalies" not in tools:
            pytest.skip("tools not registered")

        await tools["train_anomaly_model"](
            healthy_signal_ids=training_signals,
            model_name="health_model",
            segment_duration=0.5,
            ctx=mock_ctx,
        )
        result = await tools["predict_anomalies"](
            signal_id="train_0",
            model_name="health_model",
            ctx=mock_ctx,
        )
        assert result.overall_health in ("Healthy", "Suspicious", "Faulty")
        # The invented per-prediction "confidence" label was removed.
        assert not hasattr(result, "confidence")
        assert result.num_segments > 0
        assert 0 <= result.anomaly_ratio <= 1.0
        # U9 bounded output: no per-segment arrays, name echoed, worst
        # segments capped at 10.
        assert result.model_name == "health_model"
        assert not hasattr(result, "predictions")
        assert not hasattr(result, "anomaly_scores")
        assert len(result.worst_segments) <= 10
        if result.score_percentiles is not None:
            assert set(result.score_percentiles) == {"p5", "p25", "p50", "p75", "p95"}


# ---------------------------------------------------------------------------
# Documentation / manual tools
# ---------------------------------------------------------------------------


class TestDocumentationTools:
    """Tests for list_machine_manuals, read_manual_excerpt, extract_manual_specs."""

    @pytest.mark.asyncio
    async def test_list_machine_manuals_empty(self, tools, data_dir, mock_ctx):
        """Listing manuals in empty directory returns empty list."""
        if "list_machine_manuals" not in tools:
            pytest.skip("list_machine_manuals not registered")

        result = await tools["list_machine_manuals"](ctx=mock_ctx)
        assert result == []

    @pytest.mark.asyncio
    async def test_list_machine_manuals_with_txt(
        self, tools, data_dir, mock_ctx, tmp_path
    ):
        """Text file manuals should appear in the listing."""
        if "list_machine_manuals" not in tools:
            pytest.skip("list_machine_manuals not registered")

        # Write a .txt manual to the resources/machine_manuals dir
        manuals_dir = tmp_path / "resources" / "machine_manuals"
        manuals_dir.mkdir(parents=True, exist_ok=True)
        (manuals_dir / "test_manual.txt").write_text(
            "Bearing 6205 installed on drive end.", encoding="utf-8"
        )

        result = await tools["list_machine_manuals"](ctx=mock_ctx)
        filenames = [m["filename"] for m in result]
        assert "test_manual.txt" in filenames

    @pytest.mark.asyncio
    async def test_read_manual_excerpt_txt(self, tools, data_dir, mock_ctx, tmp_path):
        """Reading a .txt manual should return its content."""
        if "read_manual_excerpt" not in tools:
            pytest.skip("read_manual_excerpt not registered")

        manuals_dir = tmp_path / "resources" / "machine_manuals"
        manuals_dir.mkdir(parents=True, exist_ok=True)
        manual_content = (
            "Bearing: SKF 6205-2RS\nOperating speed: 1800 RPM\nPower: 15 kW"
        )
        (manuals_dir / "pump_manual.txt").write_text(manual_content, encoding="utf-8")

        result = await tools["read_manual_excerpt"](
            ctx=mock_ctx,
            file_name="pump_manual.txt",
        )
        assert "SKF 6205-2RS" in result
        assert "1800 RPM" in result

    @pytest.mark.asyncio
    async def test_read_manual_excerpt_missing(self, tools, data_dir, mock_ctx):
        """Reading non-existent manual should raise FileNotFoundError."""
        if "read_manual_excerpt" not in tools:
            pytest.skip("read_manual_excerpt not registered")

        with pytest.raises(FileNotFoundError):
            await tools["read_manual_excerpt"](
                ctx=mock_ctx,
                file_name="nonexistent_manual.pdf",
            )

    @pytest.mark.asyncio
    async def test_extract_manual_specs_missing(self, tools, data_dir, mock_ctx):
        """Extracting specs from non-existent manual should raise FileNotFoundError."""
        if "extract_manual_specs" not in tools:
            pytest.skip("extract_manual_specs not registered")

        with pytest.raises(FileNotFoundError):
            await tools["extract_manual_specs"](
                ctx=mock_ctx,
                file_name="nonexistent.pdf",
            )


# ---------------------------------------------------------------------------
# Bearing catalog tools
# ---------------------------------------------------------------------------


class TestBearingCatalogTools:
    """Tests for search_bearing_catalog and calculate_bearing_characteristic_frequencies."""

    @pytest.mark.asyncio
    async def test_search_bearing_catalog_known(self, tools, data_dir, mock_ctx):
        """Search for a known bearing (6205) should return specs."""
        if "search_bearing_catalog" not in tools:
            pytest.skip("search_bearing_catalog not registered")

        result = await tools["search_bearing_catalog"](
            ctx=mock_ctx,
            bearing_id="6205",
        )
        # Should find bearing 6205 in the verified JSON catalog
        assert isinstance(result, dict)
        assert result["num_balls"] == 9
        assert result["ball_diameter_mm"] > 0
        assert result["source"]  # mandatory source citation

    @pytest.mark.asyncio
    async def test_search_bearing_catalog_unknown(self, tools, data_dir, mock_ctx):
        """Search for a non-existent bearing returns a TYPED miss result
        (U6 error contract), never a dict with an 'error' key."""
        from predictive_maintenance_mcp.models import BearingCatalogMiss

        if "search_bearing_catalog" not in tools:
            pytest.skip("search_bearing_catalog not registered")

        result = await tools["search_bearing_catalog"](
            ctx=mock_ctx,
            bearing_id="ZZZZZ999",
        )
        assert isinstance(result, BearingCatalogMiss)
        assert result.status == "not_found"
        assert result.suggestion

    @pytest.mark.asyncio
    async def test_search_bearing_catalog_with_prefix(self, tools, data_dir, mock_ctx):
        """Searching with manufacturer prefix (e.g. 'SKF 6205-2RS') should strip it."""
        if "search_bearing_catalog" not in tools:
            pytest.skip("search_bearing_catalog not registered")

        result = await tools["search_bearing_catalog"](
            ctx=mock_ctx,
            bearing_id="SKF 6205-2RS",
        )
        assert isinstance(result, dict)
        assert result["num_balls"] == 9

    @pytest.mark.asyncio
    async def test_calculate_bearing_frequencies_tool(self, tools, data_dir, mock_ctx):
        """Calculate frequencies for CWRU-documented 6205 geometry at 1797 RPM."""
        if "calculate_bearing_characteristic_frequencies" not in tools:
            pytest.skip("calculate_bearing_characteristic_frequencies not registered")

        result = await tools["calculate_bearing_characteristic_frequencies"](
            ctx=mock_ctx,
            num_balls=9,
            ball_diameter_mm=7.94,
            pitch_diameter_mm=39.04,
            contact_angle_deg=0.0,
            rpm=1797.0,
        )
        assert "BPFO" in result
        assert "BPFI" in result
        assert "BSF" in result
        assert "FTF" in result
        # CWRU publishes BPFO = 3.5848 x shaft speed -> 107.36 Hz at 1797 RPM
        assert result["BPFO"] == pytest.approx(107.36, rel=0.005)
        assert result["BPFI"] > result["BPFO"]  # BPFI > BPFO always


# ---------------------------------------------------------------------------
# Diagnose vibration with bearing
# ---------------------------------------------------------------------------


class TestDiagnoseVibrationExtended:
    """Extended tests for diagnose_vibration tool."""

    @pytest.mark.asyncio
    async def test_diagnosis_with_bearing(self, tools, data_dir, mock_ctx):
        """Full diagnosis including bearing fault detection."""
        if "diagnose_vibration" not in tools:
            pytest.skip("diagnose_vibration not registered")

        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        repo = get_repository()
        repo.load_signal("normal.csv", signal_id="diag_brg", sampling_rate=10000)
        try:
            result = await tools["diagnose_vibration"](
                ctx=mock_ctx,
                signal_id="diag_brg",
                rpm=1800.0,
                bearing_id="6205",
            )
            assert result is not None
            assert result.bearing_faults is not None
            assert result.iso_severity is not None
            assert result.evidence_strength in ("none", "weak", "moderate", "strong")
            assert not hasattr(result, "confidence")
        finally:
            repo.clear_all()

    @pytest.mark.asyncio
    async def test_issue_84_unknown_bearing_id_is_reported_not_computed(
        self, tools, data_dir, mock_ctx
    ):
        """The issue's reproduction: a 0.1 g, 50 Hz sine at 10 kHz and a
        designation the catalog lacks. The result used to read as a clean
        bearing result ("Fault evidence strength: none." and only "Continue
        routine monitoring") although no bearing check ran."""
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        fs = 10000.0
        t = np.arange(int(fs)) / fs
        (data_dir / "s.csv").write_text(
            "\n".join(f"{v:.6f}" for v in 0.1 * np.sin(2 * np.pi * 50 * t))
        )
        repo = get_repository()
        repo.load_signal("s.csv", signal_id="s", sampling_rate=fs, signal_unit="g")
        try:
            result = await tools["diagnose_vibration"](
                ctx=mock_ctx, signal_id="s", rpm=1797.0, bearing_id="9999"
            )
        finally:
            repo.clear_all()

        assert result.bearing_id == "9999"
        assert result.parameter_sources["bearing_id"] == "explicit"
        assert result.bearing_faults is None
        check = result.bearing_check
        assert check.status == "not_computed"
        assert check.reason_code == "not_in_catalog"
        assert check.reason.startswith("Bearing '9999' is not in the bearing catalog")
        assert "check_bearing_faults(signal_id='s', rpm=1797, num_balls=" in (
            check.remedy
        )
        # The catalog is searched for the same bearing under an alias only,
        # and the explicit-geometry route of diagnose_vibration is named.
        alias = (
            "in case the same bearing is listed there under an alias of this "
            "designation; never pass a different bearing's designation."
        )
        assert alias in check.remedy
        assert "diagnose_vibration (num_balls=..." in check.remedy
        before = "in case the bearing is there under another one. Otherwise check "
        assert before not in check.remedy
        # The text says so before it counts the evidence, and the remedy
        # stands right after the entry of the ISO zone.
        text = result.overall_diagnosis
        assert f"Bearing analysis: not computed. {check.reason}" in text
        assert text.index("Bearing analysis") < text.index(
            "Combined evidence across the analyses that ran"
        )
        assert result.iso_severity.zone == "B"
        assert result.recommendations == [
            "Continue regular vibration monitoring.",
            check.remedy,
            STATEMENTS["report_anomaly_absent_remedy"],
        ]
        assert result.model_dump()["bearing_check"]["status"] == "not_computed"

    @pytest.mark.asyncio
    async def test_signal_too_short_for_the_bearing_check_is_refused_in_plain_words(
        self, tools, data_dir, mock_ctx
    ):
        """A 20-sample signal with a catalog bearing: refused with the
        project's own sentence and remedy, never scipy's padlen text."""
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        fs = 10000.0
        t = np.arange(20) / fs
        (data_dir / "tiny.csv").write_text(
            "\n".join(f"{v:.6f}" for v in 0.1 * np.sin(2 * np.pi * 50 * t))
        )
        repo = get_repository()
        repo.load_signal(
            "tiny.csv", signal_id="tiny", sampling_rate=fs, signal_unit="g"
        )
        try:
            with pytest.raises(ValueError) as exc_info:
                await tools["diagnose_vibration"](
                    ctx=mock_ctx, signal_id="tiny", rpm=1797.0, bearing_id="6205"
                )
        finally:
            repo.clear_all()
        message = str(exc_info.value)
        assert "needs at least 28 samples, and the signal has 20" in message
        assert "padlen" not in message

    @pytest.mark.asyncio
    async def test_diagnosis_missing_signal(self, tools, data_dir, mock_ctx):
        """Diagnosis on non-existent signal_id should raise."""
        if "diagnose_vibration" not in tools:
            pytest.skip("diagnose_vibration not registered")

        with pytest.raises((KeyError, ValueError)):
            await tools["diagnose_vibration"](
                ctx=mock_ctx,
                signal_id="nonexistent_signal_id",
                rpm=1800.0,
            )


# ---------------------------------------------------------------------------
# Assess vibration severity extended
# ---------------------------------------------------------------------------


class TestAssessSeverityUnitsExtended:
    """Unit/rate discipline tests for assess_severity (signal route)."""

    @pytest.mark.asyncio
    async def test_group1_boundaries(self, tools, data_dir, mock_ctx):
        """machine_group=1 uses the large-machine boundaries (A/B at 2.3 mm/s)."""
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        repo = get_repository()
        repo.load_signal("iso_test.csv", signal_id="class_test", sampling_rate=10000)
        try:
            result = await tools["assess_severity"](
                ctx=mock_ctx,
                signal_id="class_test",
                machine_group=1,
                support_type="rigid",
            )
            assert result is not None
            assert result.zone in ("A", "B", "C", "D")
            assert result.machine_group == 1
            assert result.support_type == "rigid"
            assert result.boundaries["AB"] == 2.3
            assert "10816-3:2009" in result.threshold_provenance
        finally:
            repo.clear_all()

    @pytest.mark.asyncio
    async def test_machine_class_parameter_removed(self, tools, data_dir, mock_ctx):
        """The invented machine_class vocabulary is gone from the tool."""
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        repo = get_repository()
        repo.load_signal("iso_test.csv", signal_id="class_test", sampling_rate=10000)
        try:
            with pytest.raises(TypeError):
                await tools["assess_severity"](
                    ctx=mock_ctx,
                    signal_id="class_test",
                    machine_class="III",
                )
        finally:
            repo.clear_all()

    @pytest.mark.asyncio
    async def test_signal_without_metadata_sampling_rate(
        self, tools, data_dir, mock_ctx
    ):
        """Signal with no metadata and no explicit sampling_rate should raise."""
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        # Create a signal file with NO companion metadata
        fs = 10000
        t = np.linspace(0, 1.0, fs, endpoint=False)
        sig = 0.1 * np.random.randn(len(t))
        pd.DataFrame(sig).to_csv(data_dir / "no_meta_sr.csv", index=False, header=False)
        # Deliberately do NOT create no_meta_sr_metadata.json

        repo = get_repository()
        try:
            repo.load_signal("no_meta_sr.csv", signal_id="no_sr_test")
            with pytest.raises((ValueError, TypeError)):
                await tools["assess_severity"](
                    ctx=mock_ctx,
                    signal_id="no_sr_test",
                )
        finally:
            repo.clear_all()

    @pytest.mark.asyncio
    async def test_undeclared_unit_refused_names_load_signal(
        self, tools, data_dir, mock_ctx
    ):
        """Severity on a stored signal without a declared unit → structured
        error naming load_signal(signal_unit=...) — never a silent 'g'."""
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        fs = 10000
        t = np.linspace(0, 1.0, fs, endpoint=False)
        sig = 4.0 * np.sqrt(2) * np.sin(2 * np.pi * 50 * t)  # RMS ~4
        pd.DataFrame(sig).to_csv(
            data_dir / "no_unit_sev.csv", index=False, header=False
        )
        # No metadata → unit undeclared

        repo = get_repository()
        try:
            repo.load_signal(
                "no_unit_sev.csv", signal_id="no_unit_sev", sampling_rate=fs
            )
            with pytest.raises(ValueError, match=r"load_signal.*signal_unit="):
                await tools["assess_severity"](
                    ctx=mock_ctx,
                    signal_id="no_unit_sev",
                )
        finally:
            repo.clear_all()

    @pytest.mark.asyncio
    async def test_metadata_unit_g_assessed_without_confirmation(
        self, tools, data_dir, mock_ctx
    ):
        """Unit 'g' from _metadata.json → acc→vel integration and a verdict,
        no fake confirmation step."""
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        repo = get_repository()
        try:
            repo.load_signal("iso_test.csv", signal_id="meta_g")  # metadata: fs + 'g'
            result = await tools["assess_severity"](
                ctx=mock_ctx,
                signal_id="meta_g",
            )
            assert result.status == "assessed"
            assert result.zone in ("A", "B", "C", "D")
            assert result.unit_conversion_performed is True
        finally:
            repo.clear_all()


class TestDiagnoseVibrationRefusedISO:
    """diagnose_vibration degrades: refused ISO block, other blocks run."""

    @pytest.mark.asyncio
    async def test_diagnosis_without_unit_iso_refused(self, tools, data_dir, mock_ctx):
        from predictive_maintenance_mcp.models import ISOSeverityRefusal
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        fs = 10000
        t = np.linspace(0, 1.0, fs, endpoint=False)
        sig = 0.5 * np.sin(2 * np.pi * 50 * t)
        pd.DataFrame(sig).to_csv(
            data_dir / "diag_no_unit.csv", index=False, header=False
        )
        # No metadata → unit undeclared

        repo = get_repository()
        try:
            repo.load_signal(
                "diag_no_unit.csv", signal_id="diag_no_unit", sampling_rate=fs
            )
            result = await tools["diagnose_vibration"](
                ctx=mock_ctx,
                signal_id="diag_no_unit",
                rpm=1800.0,
                bearing_id="6205",
            )
            # ISO block is a schema-level refusal
            assert isinstance(result.iso_severity, ISOSeverityRefusal)
            assert result.iso_severity.status == "refused"
            assert "load_signal" in result.iso_severity.remedy
            # The other blocks still ran
            assert result.fft_summary
            assert result.psd_summary
            assert result.bearing_faults is not None
            assert result.evidence_strength in ("none", "weak", "moderate", "strong")
        finally:
            repo.clear_all()

    @pytest.mark.asyncio
    async def test_diagnosis_nyquist_too_low_iso_refused(
        self, tools, data_dir, mock_ctx
    ):
        """fs < 2 kHz (Nyquist below the ISO band, U2 refusal) → ISO block
        refused with reason, while the diagnosis itself succeeds."""
        from predictive_maintenance_mcp.models import ISOSeverityRefusal
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        fs = 1600
        t = np.linspace(0, 1.0, fs, endpoint=False)
        sig = 0.5 * np.sin(2 * np.pi * 50 * t)
        pd.DataFrame(sig).to_csv(
            data_dir / "diag_low_fs.csv", index=False, header=False
        )
        with open(data_dir / "diag_low_fs_metadata.json", "w") as f:
            json.dump({"sampling_rate": fs, "signal_unit": "g"}, f)

        repo = get_repository()
        try:
            repo.load_signal("diag_low_fs.csv", signal_id="diag_low_fs")
            result = await tools["diagnose_vibration"](
                ctx=mock_ctx,
                signal_id="diag_low_fs",
                rpm=1800.0,
            )
            assert isinstance(result.iso_severity, ISOSeverityRefusal)
            assert "Nyquist" in result.iso_severity.reason
            assert result.fft_summary
        finally:
            repo.clear_all()

    @pytest.mark.asyncio
    async def test_diagnosis_with_declared_unit_assessed(
        self, tools, data_dir, mock_ctx
    ):
        """Declared unit → assessed ISO block (status discriminator present)."""
        from predictive_maintenance_mcp.models import VibrationSeverityResult
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        repo = get_repository()
        try:
            repo.load_signal("normal.csv", signal_id="diag_ok")  # metadata: fs + 'g'
            result = await tools["diagnose_vibration"](
                ctx=mock_ctx,
                signal_id="diag_ok",
                rpm=1800.0,
            )
            assert isinstance(result.iso_severity, VibrationSeverityResult)
            assert result.iso_severity.status == "assessed"
            assert result.iso_severity.zone in ("A", "B", "C", "D")
        finally:
            repo.clear_all()


# ---------------------------------------------------------------------------
# diagnose_vibration: the declared context as default (asset ledger U9)
# ---------------------------------------------------------------------------

LEDGER_ASSET = "P-101"
LEDGER_POINT = "motor_de_h"
LEDGER_ACQUIRED_AT = "2026-08-20T13:42:00+02:00"

#: The four keys ``parameter_sources`` always carries.
PARAMETER_KEYS = {"rpm", "bearing_id", "machine_group", "support_type"}


def _write_identified_signal(data_dir: Path, name: str, *, rpm=None) -> None:
    """A 1 s noise CSV whose companion declares a measurement identity
    (asset P-101, point motor_de_h) and, optionally, the measurement's rpm."""
    fs = 10000
    sig = 0.05 * np.random.default_rng(7).standard_normal(fs)
    pd.DataFrame(sig).to_csv(data_dir / f"{name}.csv", index=False, header=False)
    measurement = {
        "asset_id": LEDGER_ASSET,
        "measurement_point_id": LEDGER_POINT,
        "acquired_at": LEDGER_ACQUIRED_AT,
        "direction": "horizontal",
    }
    if rpm is not None:
        measurement["rpm"] = rpm
    with open(data_dir / f"{name}_metadata.json", "w") as f:
        json.dump(
            {"sampling_rate": fs, "signal_unit": "g", "measurement": measurement}, f
        )


def _declare_point(**overrides) -> None:
    """Append a ``measurement_point_declared`` event for P-101/motor_de_h
    (payload contract: the store module docstring). Defaults differ from
    the tool's historical defaults on purpose, so a value that came from
    the point is distinguishable from one that came from nowhere."""
    payload = {
        "measurement_point_id": LEDGER_POINT,
        "declaration_version": 1,
        "bearing_id": "6205",
        "fault_orders": None,
        "machine_group": 1,
        "support_type": "flexible",
        "machine_power_kw": None,
        "expected_signal_unit": "g",
        "expected_sensor_id": None,
        "expected_direction": "horizontal",
        "nominal_rpm": 1800.0,
        "declared_by": "test",
        "note": None,
        "changed": [],
    }
    payload.update(overrides)
    LedgerStore(get_ledger_dir()).append(
        LEDGER_ASSET,
        make_event(EVENT_MEASUREMENT_POINT_DECLARED, LEDGER_ASSET, payload),
    )


class TestDiagnoseVibrationPointContext:
    """diagnose_vibration reads rpm, bearing, group and support from the
    declared context when the call omits them; an explicit argument wins;
    the result reports where every value came from."""

    @pytest.mark.asyncio
    async def test_explicit_rpm_without_identity_is_unchanged(
        self, tools, repo, mock_ctx
    ):
        """A signal loaded without identity + explicit rpm: the pre-U9
        result (the pipeline run with the historical defaults), with
        parameter_sources saying explicit / none / default."""
        result = await tools["diagnose_vibration"](
            ctx=mock_ctx, signal_id="normal", rpm=1800.0
        )
        expected = run_diagnosis_pipeline(
            signal=repo.get_signal("normal"),
            fs=10000.0,
            rpm=1800.0,
            signal_id="normal",
            signal_unit="g",
        )
        assert result.rpm == 1800.0
        assert result.bearing_id is None
        assert result.machine_group == 2
        assert result.support_type == "rigid"
        assert result.fft_summary == expected["fft_summary"]
        assert result.psd_summary == expected["psd_summary"]
        assert result.iso_severity.status == "assessed"
        assert result.iso_severity.zone == expected["iso_severity"]["zone"]
        assert result.overall_diagnosis == expected["overall_diagnosis"]
        assert result.recommendations == expected["recommendations"]
        assert result.evidence_strength == expected["evidence_strength"]
        assert result.parameter_sources == {
            "rpm": "explicit",
            "bearing_id": "none",
            "machine_group": "default",
            "support_type": "default",
        }
        assert result.bearing_check.status == "not_requested"
        assert result.bearing_check.reason is None

    @pytest.mark.asyncio
    async def test_all_explicit_arguments_are_reported_explicit(
        self, tools, repo, mock_ctx
    ):
        result = await tools["diagnose_vibration"](
            ctx=mock_ctx,
            signal_id="normal",
            rpm=1800.0,
            bearing_id="6205",
            machine_group=1,
            support_type="flexible",
        )
        assert (result.rpm, result.bearing_id) == (1800.0, "6205")
        assert (result.machine_group, result.support_type) == (1, "flexible")
        assert result.bearing_faults is not None
        assert result.bearing_faults.bearing_id == "6205"
        assert result.bearing_check.status == "assessed"
        assert result.parameter_sources == {key: "explicit" for key in PARAMETER_KEYS}

    @pytest.mark.asyncio
    async def test_measurement_and_point_supply_the_defaults(
        self, tools, data_dir, repo, mock_ctx
    ):
        """Identity with rpm 1500 + a declared point (6205, group 1,
        flexible, nominal 1800): the call without arguments takes the rpm
        from the measurement and everything else from the point."""
        _write_identified_signal(data_dir, "m_ctx", rpm=1500)
        repo.load_signal("m_ctx.csv")
        _declare_point()

        result = await tools["diagnose_vibration"](ctx=mock_ctx, signal_id="m_ctx")

        assert result.rpm == 1500.0  # the measurement's own rpm, not nominal_rpm
        assert result.bearing_id == "6205"
        assert result.machine_group == 1
        assert result.support_type == "flexible"
        assert result.bearing_faults is not None
        assert result.bearing_faults.bearing_id == "6205"
        assert result.bearing_faults.rpm == 1500.0
        assert result.parameter_sources == {
            "rpm": "measurement",
            "bearing_id": "point",
            "machine_group": "point",
            "support_type": "point",
        }

    @pytest.mark.asyncio
    async def test_point_nominal_rpm_when_the_measurement_declares_none(
        self, tools, data_dir, repo, mock_ctx
    ):
        _write_identified_signal(data_dir, "m_nominal")  # no rpm declared
        repo.load_signal("m_nominal.csv")
        _declare_point(nominal_rpm=1800.0)

        result = await tools["diagnose_vibration"](ctx=mock_ctx, signal_id="m_nominal")

        assert result.rpm == 1800.0
        assert result.parameter_sources["rpm"] == "point"
        assert result.bearing_faults is not None
        assert result.bearing_faults.rpm == 1800.0

    @pytest.mark.asyncio
    async def test_explicit_arguments_win_over_the_point(
        self, tools, data_dir, repo, mock_ctx
    ):
        """Point at 1800 rpm / 6205 / group 1 / flexible; explicit 1500 /
        6203 / group 2 / rigid: the explicit values are used and reported."""
        _write_identified_signal(data_dir, "m_explicit")  # no rpm declared
        repo.load_signal("m_explicit.csv")
        _declare_point(nominal_rpm=1800.0)

        result = await tools["diagnose_vibration"](
            ctx=mock_ctx,
            signal_id="m_explicit",
            rpm=1500.0,
            bearing_id="6203",
            machine_group=2,
            support_type="rigid",
        )

        assert result.rpm == 1500.0
        assert result.bearing_id == "6203"
        assert result.bearing_faults is not None
        assert result.bearing_faults.bearing_id == "6203"
        assert result.bearing_faults.rpm == 1500.0
        assert (result.machine_group, result.support_type) == (2, "rigid")
        assert result.parameter_sources == {key: "explicit" for key in PARAMETER_KEYS}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("point_declared", [False, True])
    async def test_rpm_with_no_source_is_refused_naming_the_three_remedies(
        self, tools, data_dir, repo, mock_ctx, point_declared
    ):
        """No explicit rpm, no rpm in the measurement, no nominal_rpm on the
        point (declared without one, or never declared): refused, never
        defaulted, and the message names all three ways out."""
        _write_identified_signal(data_dir, "m_norpm")
        repo.load_signal("m_norpm.csv")
        if point_declared:
            _declare_point(nominal_rpm=None)

        with pytest.raises(ValueError) as exc_info:
            await tools["diagnose_vibration"](ctx=mock_ctx, signal_id="m_norpm")

        msg = str(exc_info.value)
        assert "rpm=" in msg
        assert '"measurement"' in msg
        assert "nominal_rpm" in msg
        assert "declare_measurement_point" in msg

    @pytest.mark.asyncio
    async def test_rpm_without_identity_and_without_argument_is_refused(
        self, tools, repo, mock_ctx
    ):
        """A signal loaded without identity has no declared layer at all:
        the same refusal, so the caller learns the three remedies."""
        with pytest.raises(ValueError) as exc_info:
            await tools["diagnose_vibration"](ctx=mock_ctx, signal_id="normal")

        msg = str(exc_info.value)
        assert "rpm=" in msg
        assert '"measurement"' in msg
        assert "declare_measurement_point" in msg

    @pytest.mark.asyncio
    async def test_point_without_group_and_support_uses_historical_defaults(
        self, tools, data_dir, repo, mock_ctx
    ):
        _write_identified_signal(data_dir, "m_default", rpm=1500)
        repo.load_signal("m_default.csv")
        _declare_point(machine_group=None, support_type=None)

        result = await tools["diagnose_vibration"](ctx=mock_ctx, signal_id="m_default")

        assert (result.machine_group, result.support_type) == (2, "rigid")
        assert result.parameter_sources == {
            "rpm": "measurement",
            "bearing_id": "point",
            "machine_group": "default",
            "support_type": "default",
        }

    @pytest.mark.asyncio
    async def test_point_with_fault_orders_only_reports_the_unsupported_block(
        self, tools, data_dir, repo, mock_ctx
    ):
        """A point declared with fault_orders and no bearing_id: no bearing
        block, and the result SAYS why (never a silent skip) and how to
        check the orders outside this tool."""
        _write_identified_signal(data_dir, "m_orders", rpm=1500)
        repo.load_signal("m_orders.csv")
        _declare_point(bearing_id=None, fault_orders={"BPFO": 3.585, "BPFI": 5.415})

        result = await tools["diagnose_vibration"](ctx=mock_ctx, signal_id="m_orders")

        assert result.bearing_faults is None
        assert result.bearing_id is None
        assert result.parameter_sources["bearing_id"] == "not_supported_fault_orders"
        assert result.parameter_sources["rpm"] == "measurement"
        reason = "not supported by diagnose_vibration in this stage"
        assert reason in result.overall_diagnosis
        assert "fault_orders" in result.overall_diagnosis
        remedies = [r for r in result.recommendations if reason in r]
        assert len(remedies) == 1
        assert "check_bearing_faults(" in remedies[0]
        assert "frequencies=" in remedies[0]
        expected_bpfo_hz = round(3.585 * 1500 / 60.0, 2)
        assert f"'BPFO': {expected_bpfo_hz}" in remedies[0]
        # The structured block says the same: a check that did not run,
        # stated before the evidence count, with its remedy among the
        # recommendations as for the other not-computed reasons.
        assert result.bearing_check.status == "not_computed"
        assert result.bearing_check.reason_code == "fault_orders_not_supported"
        assert reason in result.bearing_check.reason
        assert result.bearing_check.remedy == remedies[0]
        text = result.overall_diagnosis
        assert f"Bearing analysis: not computed. {result.bearing_check.reason}" in text
        assert text.index("Bearing analysis") < text.index(
            "Combined evidence across the analyses that ran"
        )

    @pytest.mark.asyncio
    async def test_point_declared_bearing_not_in_the_catalog_is_not_computed(
        self, tools, data_dir, repo, mock_ctx
    ):
        """Issue #84 through the declared context: the point names a
        designation the catalog lacks; the result says the check did not
        run, exactly as for an explicit one."""
        _write_identified_signal(data_dir, "m_unknown", rpm=1500)
        repo.load_signal("m_unknown.csv")
        _declare_point(bearing_id="9999")

        result = await tools["diagnose_vibration"](ctx=mock_ctx, signal_id="m_unknown")

        assert result.bearing_id == "9999"
        assert result.parameter_sources["bearing_id"] == "point"
        assert result.bearing_faults is None
        assert result.bearing_check.status == "not_computed"
        assert result.bearing_check.reason_code == "not_in_catalog"
        assert "Bearing analysis: not computed." in result.overall_diagnosis
        assert result.bearing_check.remedy in result.recommendations

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rpm", [0.0, float("nan")], ids=["zero", "nan"])
    async def test_invalid_explicit_rpm_is_refused_not_replaced_by_the_declared_one(
        self, tools, data_dir, repo, mock_ctx, rpm
    ):
        """Issue #83: an explicit speed that is not positive and finite is
        refused even though the measurement declares a valid one; it is never
        swapped for the declared speed."""
        _write_identified_signal(data_dir, "m_bad_rpm", rpm=1500)
        repo.load_signal("m_bad_rpm.csv")
        _declare_point()

        with pytest.raises(ValueError) as exc_info:
            await tools["diagnose_vibration"](
                ctx=mock_ctx, signal_id="m_bad_rpm", rpm=rpm
            )

        msg = str(exc_info.value)
        assert "rpm must be positive and finite" in msg
        assert "omit rpm" in msg

    @pytest.mark.asyncio
    async def test_invalid_explicit_rpm_is_not_relabelled_as_declared_context(
        self, tools, data_dir, repo, mock_ctx
    ):
        """A bad explicit speed and a malformed point declaration: the speed
        the caller passed is reported, not the declared-context problem."""
        _write_identified_signal(data_dir, "m_both_bad")
        repo.load_signal("m_both_bad.csv")
        _declare_point(nominal_rpm=-5.0)

        with pytest.raises(ValueError) as exc_info:
            await tools["diagnose_vibration"](
                ctx=mock_ctx, signal_id="m_both_bad", rpm=float("nan")
            )

        msg = str(exc_info.value)
        assert "rpm must be positive and finite" in msg
        assert "declared context" not in msg

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rpm", [0.0, float("nan")], ids=["zero", "nan"])
    async def test_fault_orders_point_with_invalid_rpm_is_refused(
        self, tools, data_dir, repo, mock_ctx, rpm
    ):
        """The fault-orders recommendation would otherwise be built from the
        bad speed (a check_bearing_faults call with 0 Hz frequencies)."""
        _write_identified_signal(data_dir, "m_orders_bad", rpm=1500)
        repo.load_signal("m_orders_bad.csv")
        _declare_point(bearing_id=None, fault_orders={"BPFO": 3.585})

        with pytest.raises(ValueError, match="rpm must be positive and finite"):
            await tools["diagnose_vibration"](
                ctx=mock_ctx, signal_id="m_orders_bad", rpm=rpm
            )

    @pytest.mark.asyncio
    async def test_tiny_rpm_with_a_catalog_bearing_is_refused(
        self, tools, repo, mock_ctx
    ):
        """0.5 rpm rounds the 6205's FTF to 0.0 Hz: refused, not a diagnosis
        without its bearing section."""
        with pytest.raises(ValueError, match="expected FTF frequency must be positive"):
            await tools["diagnose_vibration"](
                ctx=mock_ctx, signal_id="normal", rpm=0.5, bearing_id="6205"
            )

    @pytest.mark.asyncio
    async def test_unreadable_ledger_counts_as_no_point_context(
        self, tools, data_dir, repo, mock_ctx, ledger_dir, package_caplog
    ):
        """A ledger the store cannot read (a directory where the asset's
        file should be) is logged and treated as "no point context": the
        diagnosis runs on the measurement's rpm and the historical defaults."""
        _write_identified_signal(data_dir, "m_broken", rpm=1500)
        repo.load_signal("m_broken.csv")
        (ledger_dir / f"{LEDGER_ASSET}.jsonl").mkdir(parents=True)

        result = await tools["diagnose_vibration"](ctx=mock_ctx, signal_id="m_broken")

        assert result.rpm == 1500.0
        assert result.parameter_sources == {
            "rpm": "measurement",
            "bearing_id": "none",
            "machine_group": "default",
            "support_type": "default",
        }
        assert any(
            "Point context" in record.getMessage() and record.levelname == "WARNING"
            for record in package_caplog.records
        )


# ---------------------------------------------------------------------------
# RAG / documentation search
# ---------------------------------------------------------------------------


class TestSearchDocumentation:
    """Tests for search_documentation tool."""

    @pytest.mark.asyncio
    async def test_search_empty_resources(self, tools, data_dir, mock_ctx):
        """Search with no documents should return empty results."""
        if "search_documentation" not in tools:
            pytest.skip("search_documentation not registered")

        result = await tools["search_documentation"](
            ctx=mock_ctx,
            query="bearing 6205",
        )
        assert result is not None
        assert "results" in result
        # Empty resources dir -> empty results or note about no documents
        assert isinstance(result["results"], list)
