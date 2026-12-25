"""Tests for MCP prognostics tools (ISO 13374 Block 5).

Covers the honest-prognosis contract:
- estimate_rul works on multi-measurement series only and refuses a
  single recording/point;
- flat series produce a typed "no degradation trend" outcome, never a
  RUL number;
- the trend/onset tools are within-recording screening and echo the
  (truncated) feature series.
"""

import json
import re
import tracemalloc

import pytest
import numpy as np
import pandas as pd
from unittest.mock import AsyncMock

from mcp.server.mcpserver import MCPServer

from predictive_maintenance_mcp.mcp_tools import prognostics_tools
from predictive_maintenance_mcp.mcp_tools.prognostics_tools import register
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository
from predictive_maintenance_mcp.models import (
    RULEstimationResult,
    TrendAnalysisResult,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mcp():
    server = MCPServer("test-prognostics")
    register(server)
    return server


@pytest.fixture
def tools(mcp):
    return {t.name: t.fn for t in mcp._tool_manager._tools.values()}


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Temp directory with synthetic signals for prognostics testing."""
    signals_dir = tmp_path / "data" / "signals"
    signals_dir.mkdir(parents=True)

    fs = 10000
    n_samples = 2 * fs  # 2 seconds

    # Stationary signal (constant RMS)
    rng = np.random.default_rng(42)
    stationary = 0.1 * rng.standard_normal(n_samples)
    pd.DataFrame(stationary).to_csv(
        signals_dir / "stationary.csv",
        index=False,
        header=False,
    )
    with open(signals_dir / "stationary_metadata.json", "w") as f:
        json.dump({"sampling_rate": fs}, f)

    # Degrading signal — amplitude ramps up linearly across the signal
    t = np.arange(n_samples, dtype=float)
    envelope = 0.05 + 0.5 * (t / n_samples)
    degrading = envelope * rng.standard_normal(n_samples)
    pd.DataFrame(degrading).to_csv(
        signals_dir / "degrading.csv",
        index=False,
        header=False,
    )
    with open(signals_dir / "degrading_metadata.json", "w") as f:
        json.dump({"sampling_rate": fs}, f)

    # Patch DATA_DIR
    monkeypatch.setattr("predictive_maintenance_mcp.config.DATA_DIR", signals_dir)
    monkeypatch.setattr(
        "predictive_maintenance_mcp.signal_acquisition.loaders.DATA_DIR", signals_dir
    )
    monkeypatch.setattr(
        "predictive_maintenance_mcp.signal_acquisition.repository.DATA_DIR", signals_dir
    )

    return signals_dir


@pytest.fixture
def repo(data_dir):
    """Repository with the screening signals loaded; cleaned afterwards."""
    repo = get_repository()
    repo.clear_all()
    repo.load_signal("stationary.csv")  # metadata: fs=10000
    repo.load_signal("degrading.csv")
    yield repo
    repo.clear_all()


@pytest.fixture
def measurement_signals(tmp_path):
    """Load 4 recordings with increasing RMS into the signal repository.

    Simulates one recording per measurement session over time.
    Yields the list of signal_ids; cleans the repository afterwards.
    """
    repo = get_repository()
    rng = np.random.default_rng(7)
    fs = 10000
    signal_ids = []
    for i, scale in enumerate([0.1, 0.35, 0.6, 0.85]):
        data = scale * rng.standard_normal(fs)
        path = tmp_path / f"u4_rul_measurement_{i}.csv"
        pd.DataFrame(data).to_csv(path, index=False, header=False)
        sid = f"u4_measurement_{i}"
        repo.load_signal(str(path), signal_id=sid, sampling_rate=fs)
        signal_ids.append(sid)
    yield signal_ids
    for sid in signal_ids:
        repo.clear_signal(sid)


@pytest.fixture
def mock_ctx():
    ctx = AsyncMock()
    ctx.info = AsyncMock()
    ctx.warning = AsyncMock()
    return ctx


# ---------------------------------------------------------------------------
# estimate_rul — refusal paths
# ---------------------------------------------------------------------------


class TestEstimateRULRefusals:
    """estimate_rul must refuse anything that is not a multi-measure series."""

    @pytest.mark.asyncio
    async def test_single_point_rejected(self, tools, mock_ctx):
        """A single measurement cannot show a degradation trend."""
        with pytest.raises(ValueError) as exc:
            await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=4.5,
                feature_values=[3.2],
                timestamps=[0.0],
            )
        msg = str(exc.value)
        assert "analyze_signal_trend" in msg
        assert "measurement" in msg.lower()

    @pytest.mark.asyncio
    async def test_single_signal_id_rejected(self, tools, mock_ctx):
        """One recording is one measurement — refused before loading it."""
        with pytest.raises(ValueError) as exc:
            await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=4.5,
                signal_ids=["one_recording"],
                timestamps=[0.0],
            )
        msg = str(exc.value)
        assert "analyze_signal_trend" in msg
        assert "single recording" in msg.lower() or "measurement" in msg.lower()

    @pytest.mark.asyncio
    async def test_two_points_rejected(self, tools, mock_ctx):
        with pytest.raises(ValueError, match="at least 3"):
            await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=4.5,
                feature_values=[1.0, 2.0],
                timestamps=[0.0, 1.0],
            )

    @pytest.mark.asyncio
    async def test_both_input_routes_rejected(self, tools, mock_ctx):
        with pytest.raises(ValueError, match="exactly one"):
            await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=4.5,
                feature_values=[1.0, 2.0, 3.0],
                signal_ids=["a", "b", "c"],
                timestamps=[0.0, 1.0, 2.0],
            )

    @pytest.mark.asyncio
    async def test_neither_input_route_rejected(self, tools, mock_ctx):
        with pytest.raises(ValueError, match="exactly one"):
            await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=4.5,
                timestamps=[0.0, 1.0, 2.0],
            )

    @pytest.mark.asyncio
    async def test_timestamps_length_mismatch(self, tools, mock_ctx):
        with pytest.raises(ValueError, match="timestamp"):
            await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=4.5,
                feature_values=[1.0, 2.0, 3.0],
                timestamps=[0.0, 1.0],
            )

    @pytest.mark.asyncio
    async def test_non_increasing_timestamps(self, tools, mock_ctx):
        with pytest.raises(ValueError, match="strictly increasing"):
            await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=4.5,
                feature_values=[1.0, 2.0, 3.0],
                timestamps=[0.0, 2.0, 2.0],
            )

    @pytest.mark.asyncio
    async def test_unknown_method_rejected(self, tools, mock_ctx):
        """Weibull was removed — it is not a silent alias for anything."""
        with pytest.raises(ValueError, match="Unknown method"):
            await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=4.5,
                feature_values=[1.0, 2.0, 3.0],
                timestamps=[0.0, 1.0, 2.0],
                method="weibull",
            )

    @pytest.mark.asyncio
    async def test_unknown_signal_id_actionable_error(self, tools, mock_ctx):
        with pytest.raises(ValueError, match="load_signal"):
            await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=4.5,
                signal_ids=["ghost_1", "ghost_2", "ghost_3"],
                timestamps=[0.0, 1.0, 2.0],
            )

    @pytest.mark.asyncio
    async def test_confidence_input_rejected(self, tools, mock_ctx):
        """No tool accepts a caller-dictated confidence."""
        with pytest.raises(TypeError):
            await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=4.5,
                feature_values=[1.0, 2.0, 3.0],
                timestamps=[0.0, 1.0, 2.0],
                confidence=0.9,
            )


# ---------------------------------------------------------------------------
# estimate_rul — outcomes
# ---------------------------------------------------------------------------


class TestEstimateRULOutcomes:
    """estimate_rul outcomes on valid multi-measure series."""

    @pytest.mark.asyncio
    async def test_increasing_series_estimates_rul(self, tools, mock_ctx):
        """10 rising RMS measurements over 30 days → RUL with horizon."""
        timestamps = [float(d) for d in range(0, 30, 3)]  # 10 points, 0..27 days
        values = [1.0 + 0.1 * d for d in timestamps]  # reaches 4.5 at d=35
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=4.5,
            feature_values=values,
            timestamps=timestamps,
            time_unit="days",
        )
        assert isinstance(result, RULEstimationResult)
        assert result.status == "estimated"
        assert result.method == "linear"
        assert result.num_measurements == 10
        assert result.time_unit == "days"
        assert result.observation_horizon == pytest.approx(27.0)
        # Crossing at day 35, last measurement day 27 → RUL 8 days.
        assert result.rul == pytest.approx(8.0, abs=0.5)
        assert result.fit_r_squared is not None and result.fit_r_squared > 0.99
        assert result.trend_p_value is not None and result.trend_p_value < 0.01
        assert result.estimated_rate == pytest.approx(0.1, abs=0.01)
        # Renamed field: no invented confidence anywhere in the output.
        assert not hasattr(result, "confidence")
        assert "confidence" not in result.model_dump_json().lower()

    @pytest.mark.asyncio
    async def test_flat_series_no_degradation_trend(self, tools, mock_ctx):
        """A flat series gets a typed outcome, not a RUL number."""
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=4.5,
            feature_values=[2.0] * 8,
            timestamps=[float(i) for i in range(8)],
        )
        assert isinstance(result, RULEstimationResult)
        assert result.status == "no_degradation_trend"
        assert result.rul is None
        assert result.trend_p_value is None
        assert "could not be computed" in result.message
        assert "every value is 2" in result.message
        assert "no trend conclusion can be drawn from this test" in result.message

    @pytest.mark.asyncio
    async def test_noisy_stable_series_no_trend(self, tools, mock_ctx):
        rng = np.random.default_rng(11)
        values = (2.0 + rng.normal(0, 0.05, 12)).tolist()
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=4.5,
            feature_values=values,
            timestamps=[float(i) for i in range(12)],
        )
        assert result.status == "no_degradation_trend"
        assert result.rul is None

    @pytest.mark.asyncio
    async def test_threshold_already_exceeded(self, tools, mock_ctx):
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=4.5,
            feature_values=[3.0, 4.0, 5.0],
            timestamps=[0.0, 1.0, 2.0],
        )
        assert result.status == "threshold_already_exceeded"
        assert result.rul is None
        assert "Inspect" in result.message

    @pytest.mark.asyncio
    async def test_decreasing_series_no_trend(self, tools, mock_ctx):
        """Indicator moving away from the threshold is not degradation."""
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=10.0,
            feature_values=[5.0 - 0.3 * i for i in range(10)],
            timestamps=[float(i) for i in range(10)],
        )
        assert result.status == "no_degradation_trend"
        assert result.rul is None

    @pytest.mark.asyncio
    async def test_extrapolation_caution_in_message(self, tools, mock_ctx):
        """RUL far beyond the observed horizon must carry a caution."""
        timestamps = [0.0, 1.0, 2.0, 3.0, 4.0]
        values = [1.0 + 0.01 * t for t in timestamps]
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=2.0,
            feature_values=values,
            timestamps=timestamps,
        )
        # slope significant (perfect line), crossing at t=100 → RUL 96 ≫ horizon 4
        assert result.status == "estimated"
        assert "Caution" in result.message

    @pytest.mark.asyncio
    async def test_kalman_method(self, tools, mock_ctx):
        """Kalman on uniform series exposes interval + heuristic, honestly named."""
        timestamps = [float(i) for i in range(12)]
        values = [1.0 + 0.2 * t for t in timestamps]
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=6.0,
            feature_values=values,
            timestamps=timestamps,
            method="kalman",
        )
        assert result.status == "estimated"
        assert result.method == "kalman"
        assert result.rul is not None and result.rul > 0
        assert result.rul_interval_95 is not None
        assert result.rul_interval_95[0] <= result.rul <= result.rul_interval_95[1]
        assert result.precision_heuristic is not None
        assert 0.0 <= result.precision_heuristic <= 1.0
        assert result.fit_r_squared is None  # no OLS fit in the Kalman path

    @pytest.mark.asyncio
    async def test_kalman_requires_uniform_spacing(self, tools, mock_ctx):
        with pytest.raises(ValueError, match="uniform"):
            await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=6.0,
                feature_values=[1.0, 1.5, 2.5, 4.0],
                timestamps=[0.0, 1.0, 5.0, 20.0],
                method="kalman",
            )

    @pytest.mark.asyncio
    async def test_exponential_method(self, tools, mock_ctx):
        import math

        timestamps = [float(t) for t in range(10)]
        values = [0.5 * math.exp(0.2 * t) for t in timestamps]
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=0.5 * math.exp(0.2 * 15),
            feature_values=values,
            timestamps=timestamps,
            method="exponential",
        )
        assert result.status == "estimated"
        assert result.method == "exponential"
        # Crossing at t=15, last at t=9 → RUL ≈ 6.
        assert result.rul == pytest.approx(6.0, abs=0.5)
        assert result.fit_r_squared is not None and result.fit_r_squared > 0.99

    @pytest.mark.asyncio
    async def test_signal_ids_route(self, tools, mock_ctx, measurement_signals):
        """Multiple stored recordings + timestamps form a valid series."""
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=2.0,
            signal_ids=measurement_signals,
            timestamps=[0.0, 10.0, 20.0, 30.0],
            feature_name="rms",
            time_unit="days",
        )
        assert isinstance(result, RULEstimationResult)
        assert result.status == "estimated"
        assert result.num_measurements == 4
        assert result.observation_horizon == pytest.approx(30.0)
        assert result.rul is not None and result.rul > 0
        assert result.fit_r_squared is not None


# ---------------------------------------------------------------------------
# estimate_rul — model-implied crossings and outcomes the models disagree on
# ---------------------------------------------------------------------------

CROSSED_VALUES = [6.0, 7.1, 8.0, 9.2, 10.4, 9.7]
CROSSED_TIMESTAMPS = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
CROSSED_THRESHOLD = 10.0

FORBIDDEN_HEALTH_CLAIMS = (
    "appears stable",
    "stable over",
    "healthy outcome",
    "no remaining life",
)


def _fitted_at_last(values, timestamps, log=False):
    """The fitted curve's value at the last timestamp, computed with numpy."""
    y = np.log(values) if log else np.asarray(values)
    slope, intercept = np.polyfit(timestamps, y, 1)
    fitted = intercept + slope * timestamps[-1]
    return float(np.exp(fitted)) if log else float(fitted)


class TestModelImpliedThresholdCrossing:
    """The fit or filter at/past the threshold while the latest measurement is below it."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["linear", "exponential", "kalman"])
    async def test_released_counterexample_is_a_model_crossing(
        self, tools, mock_ctx, method
    ):
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=CROSSED_THRESHOLD,
            feature_values=CROSSED_VALUES,
            timestamps=CROSSED_TIMESTAMPS,
            method=method,
        )
        assert result.current_value == 9.7 < result.failure_threshold
        assert result.trend_p_value is not None and result.trend_p_value < 0.01
        assert result.status == "model_threshold_crossed"
        assert result.rul is None
        assert result.rul_interval_95 is None and result.precision_heuristic is None
        assert result.modelled_current_value >= CROSSED_THRESHOLD
        message = result.message
        assert "not an observed exceedance" in message
        assert "not a confirmed component failure" in message
        assert "does not reach" not in message
        assert "collecting" not in message
        assert "9.7" in message and f"{result.modelled_current_value:g}" in message
        assert not any(claim in message for claim in FORBIDDEN_HEALTH_CLAIMS)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method, log", [("linear", False), ("exponential", True)])
    async def test_modelled_value_is_the_fitted_curve_at_the_last_measurement(
        self, tools, mock_ctx, method, log
    ):
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=CROSSED_THRESHOLD,
            feature_values=CROSSED_VALUES,
            timestamps=CROSSED_TIMESTAMPS,
            method=method,
        )
        expected = _fitted_at_last(CROSSED_VALUES, CROSSED_TIMESTAMPS, log=log)
        assert result.modelled_current_value == pytest.approx(expected, abs=1e-6)

    @pytest.mark.asyncio
    async def test_kalman_modelled_value_is_the_filtered_level(self, tools, mock_ctx):
        from predictive_maintenance_mcp.prognostics.kalman_rul import (
            kalman_degradation_state,
        )

        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=CROSSED_THRESHOLD,
            feature_values=CROSSED_VALUES,
            timestamps=CROSSED_TIMESTAMPS,
            method="kalman",
        )
        state = kalman_degradation_state(CROSSED_VALUES, sampling_interval=1.0)
        assert result.modelled_current_value == pytest.approx(
            state["final_level"], abs=1e-6
        )
        assert result.fit_r_squared is None

    @pytest.mark.asyncio
    async def test_kalman_crossing_discloses_the_time_unit(self, tools, mock_ctx):
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=CROSSED_THRESHOLD,
            feature_values=CROSSED_VALUES,
            timestamps=CROSSED_TIMESTAMPS,
            method="kalman",
        )
        assert result.status == "model_threshold_crossed"
        assert "change with the time unit chosen for the timestamps" in result.message
        assert "Compare with method='linear'" in result.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["linear", "exponential"])
    async def test_fitted_crossings_carry_no_kalman_note(self, tools, mock_ctx, method):
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=CROSSED_THRESHOLD,
            feature_values=CROSSED_VALUES,
            timestamps=CROSSED_TIMESTAMPS,
            method=method,
        )
        assert "time unit" not in result.message

    @pytest.mark.asyncio
    async def test_small_scale_modelled_value_stays_at_or_above_the_threshold(
        self, tools, mock_ctx
    ):
        """The reported model value keeps its significant digits on any scale."""
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=1.02e-06,
            feature_values=[v * 1e-7 for v in CROSSED_VALUES],
            timestamps=CROSSED_TIMESTAMPS,
        )
        assert result.status == "model_threshold_crossed"
        assert result.modelled_current_value >= result.failure_threshold
        expected = _fitted_at_last(
            [v * 1e-7 for v in CROSSED_VALUES], CROSSED_TIMESTAMPS
        )
        assert result.modelled_current_value == pytest.approx(expected, rel=1e-5)

    @pytest.mark.asyncio
    async def test_observed_exceedance_keeps_its_own_status(self, tools, mock_ctx):
        """The latest measurement at or above the threshold is not a model estimate."""
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=CROSSED_THRESHOLD,
            feature_values=CROSSED_VALUES[:-1] + [10.2],
            timestamps=CROSSED_TIMESTAMPS,
        )
        assert result.status == "threshold_already_exceeded"
        assert result.modelled_current_value is None
        assert "Inspect the machine now." in result.message
        assert "not an observed component failure" in result.message
        assert not any(claim in result.message for claim in FORBIDDEN_HEALTH_CLAIMS)

    @pytest.mark.asyncio
    async def test_kalman_rate_not_rising(self, tools, mock_ctx):
        """Significant OLS rise, but the filter's rate at the end is negative."""
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=20.0,
            feature_values=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 6.0, 4.0],
            timestamps=[float(i) for i in range(10)],
            method="kalman",
        )
        assert result.trend_p_value is not None and result.trend_p_value < 0.05
        assert result.status == "model_not_rising"
        assert result.rul is None and result.modelled_current_value is None
        assert "Kalman filter's rate estimate" in result.message
        assert "change with the time unit chosen for the timestamps" in result.message
        assert "method='linear'" in result.message
        assert not any(claim in result.message for claim in FORBIDDEN_HEALTH_CLAIMS)

    @pytest.mark.asyncio
    async def test_exponential_curve_not_rising(self, tools, mock_ctx):
        """Significant linear rise, but the log-linear fit slopes down (a near-zero reading)."""
        values = [1.0, 5.0, 5.0, 2.0, 2.0, 8.0, 0.001, 15.0, 20.0]
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=50.0,
            feature_values=values,
            timestamps=[float(i) for i in range(len(values))],
            method="exponential",
        )
        assert result.trend_p_value is not None and result.trend_p_value < 0.05
        assert result.status == "model_not_rising"
        assert "fitted exponential curve does not rise" in result.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["linear", "exponential", "kalman"])
    async def test_estimated_results_carry_no_model_value(
        self, tools, mock_ctx, method
    ):
        timestamps = [float(i) for i in range(12)]
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=6.0,
            feature_values=[1.0 + 0.2 * t for t in timestamps],
            timestamps=timestamps,
            method=method,
        )
        assert result.status == "estimated"
        assert result.modelled_current_value is None


class TestEstimateRULWording:
    """Messages state what the test supports and keep the threshold apart from failure."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "values",
        [
            pytest.param([2.0] * 8, id="slope_test_not_computable"),
            pytest.param([1.0, 3.0, 4.4], id="not_significant"),
            pytest.param([5.0 - 0.3 * i for i in range(10)], id="significant_decrease"),
        ],
    )
    async def test_no_trend_outcomes_claim_nothing_about_health(
        self, tools, mock_ctx, values
    ):
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=10.0,
            feature_values=values,
            timestamps=[float(i) for i in range(len(values))],
        )
        assert result.status == "no_degradation_trend"
        message = result.message
        assert not any(claim in message for claim in FORBIDDEN_HEALTH_CLAIMS), message
        assert "does not show that the machine is stable or healthy" in message
        assert message.startswith("No time to the threshold is estimated:")

    @pytest.mark.asyncio
    async def test_not_significant_states_the_test_and_its_power(self, tools, mock_ctx):
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=4.5,
            feature_values=[1.0, 3.0, 4.4],
            timestamps=[0.0, 24.0, 48.0],
        )
        assert "no statistically significant increasing trend at the 0.05 level" in (
            result.message
        )
        assert "slope p-value = 0.0646" in result.message
        assert "can miss a real trend" in result.message

    @pytest.mark.asyncio
    async def test_decrease_names_the_rising_assumption(self, tools, mock_ctx):
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=10.0,
            feature_values=[5.0 - 0.3 * i for i in range(10)],
            timestamps=[float(i) for i in range(10)],
        )
        assert "statistically significant decreasing trend" in result.message
        assert "assumes an indicator that rises toward its threshold" in result.message

    @pytest.mark.asyncio
    async def test_estimate_is_time_to_the_threshold_not_to_failure(
        self, tools, mock_ctx
    ):
        timestamps = [float(d) for d in range(0, 30, 3)]
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=4.5,
            feature_values=[1.0 + 0.1 * d for d in timestamps],
            timestamps=timestamps,
            time_unit="days",
        )
        assert result.status == "estimated"
        assert result.message.startswith(
            "Estimated time for the indicator to reach the threshold supplied in this "
            "call (failure_threshold = 4.5): "
        )
        assert "not a predicted component failure" in result.message
        assert not any(claim in result.message for claim in FORBIDDEN_HEALTH_CLAIMS)

    @pytest.mark.asyncio
    async def test_kalman_estimate_discloses_its_interval_and_unit_dependence(
        self, tools, mock_ctx
    ):
        timestamps = [float(i) for i in range(12)]
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=6.0,
            feature_values=[1.0 + 0.2 * t for t in timestamps],
            timestamps=timestamps,
            method="kalman",
        )
        assert "empirical coverage is not validated" in result.message
        assert "time unit" in result.message and "value scale" in result.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["linear", "exponential"])
    async def test_other_estimates_carry_no_kalman_disclosure(
        self, tools, mock_ctx, method
    ):
        timestamps = [float(i) for i in range(12)]
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=6.0,
            feature_values=[1.0 + 0.2 * t for t in timestamps],
            timestamps=timestamps,
            method=method,
        )
        assert result.status == "estimated"
        assert "Kalman" not in result.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "values, threshold, method, status",
        [
            pytest.param(
                CROSSED_VALUES, 10.0, "linear", "model_threshold_crossed", id="crossed"
            ),
            pytest.param(
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 6.0, 4.0],
                20.0,
                "kalman",
                "model_not_rising",
                id="not_rising",
            ),
            pytest.param(
                [5.0 - 0.3 * i for i in range(10)],
                10.0,
                "linear",
                "no_degradation_trend",
                id="decreasing",
            ),
            pytest.param(
                CROSSED_VALUES[:-1] + [10.2],
                10.0,
                "linear",
                "threshold_already_exceeded",
                id="exceeded",
            ),
            pytest.param(
                [1.0 + 0.2 * i for i in range(12)],
                6.0,
                "linear",
                "estimated",
                id="estimated",
            ),
        ],
    )
    async def test_threshold_is_named_as_supplied_in_the_call(
        self, tools, mock_ctx, values, threshold, method, status
    ):
        """The threshold is a value of this call, shown with its value, never 'you set'."""
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=threshold,
            feature_values=values,
            timestamps=[float(i) for i in range(len(values))],
            method=method,
        )
        assert result.status == status
        assert (
            f"the threshold supplied in this call (failure_threshold = {threshold:g})"
            in (result.message)
        )
        assert "you set" not in result.message
        assert "most recent" not in result.message

    def test_status_vocabulary_and_descriptions(self):
        """The schema names every outcome and carries no health claim."""
        schema = RULEstimationResult.model_json_schema()
        status = schema["properties"]["status"]
        assert set(status["enum"]) == {
            "estimated",
            "no_degradation_trend",
            "model_threshold_crossed",
            "model_not_rising",
            "threshold_already_exceeded",
        }
        assert "healthy" not in status["description"]
        threshold = schema["properties"]["failure_threshold"]["description"]
        assert "not an observed component failure" in threshold
        interval = schema["properties"]["rul_interval_95"]["description"]
        assert "coverage is not validated" in interval


class TestEstimateRULNonFiniteInputs:
    """NaN and infinity are refused with the index and a remedy, never computed on."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    async def test_non_finite_value_refused(self, tools, mock_ctx, bad):
        with pytest.raises(ValueError) as exc:
            await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=4.5,
                feature_values=[1.0, bad, 1.4, 1.6],
                timestamps=[0.0, 24.0, 48.0, 72.0],
            )
        message = str(exc.value)
        assert "feature_values contains 1 non-finite sample(s)" in message
        assert "first at sample index 1" in message
        assert "ask the user whether to remove that measurement" in message
        assert "do not drop or fill it in on your own" in message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    async def test_non_finite_timestamp_refused(self, tools, mock_ctx, bad):
        with pytest.raises(ValueError) as exc:
            await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=4.5,
                feature_values=[1.0, 1.2, 1.4, 1.6],
                timestamps=[0.0, bad, 48.0, 72.0],
            )
        message = str(exc.value)
        assert "timestamps contains 1 non-finite sample(s)" in message
        assert "first at sample index 1" in message
        assert "finite number in hours" in message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    async def test_non_finite_threshold_refused(self, tools, mock_ctx, bad):
        with pytest.raises(ValueError) as exc:
            await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=bad,
                feature_values=[1.0, 1.2, 1.4, 1.6],
                timestamps=[0.0, 24.0, 48.0, 72.0],
            )
        assert f"failure_threshold is {bad!r}, not a finite number" in str(exc.value)

    @pytest.mark.asyncio
    async def test_non_finite_signal_feature_refused(self, tools, mock_ctx, tmp_path):
        """A recording whose feature is undefined is refused, naming the recording."""
        repo = get_repository()
        ids = []
        rng = np.random.default_rng(3)
        for i in range(3):
            data = np.zeros(1000) if i == 1 else 0.1 * rng.standard_normal(1000)
            path = tmp_path / f"nonfinite_{i}.csv"
            pd.DataFrame(data).to_csv(path, index=False, header=False)
            sid = f"nonfinite_{i}"
            repo.load_signal(str(path), signal_id=sid, sampling_rate=1000)
            ids.append(sid)
        try:
            with pytest.raises(ValueError) as exc:
                await tools["estimate_rul"](
                    ctx=mock_ctx,
                    failure_threshold=4.5,
                    signal_ids=ids,
                    timestamps=[0.0, 1.0, 2.0],
                    feature_name="kurtosis",
                )
            assert (
                "of signal 'nonfinite_1' (measurement at index 1, counting from 0)"
                in (str(exc.value))
            )
            assert "not a finite number" in str(exc.value)
        finally:
            for sid in ids:
                repo.clear_signal(sid)


class TestExponentialNeedsPositiveValues:
    """No measurement is dropped to make the log-linear fit possible."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", [0.0, -1.0])
    async def test_non_positive_measurement_refused(self, tools, mock_ctx, bad):
        with pytest.raises(ValueError) as exc:
            await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=4.0,
                feature_values=[0.5, bad, 1.0, 2.0, 3.0],
                timestamps=[0.0, 1.0, 2.0, 3.0, 4.0],
                method="exponential",
            )
        message = str(exc.value)
        assert f"measurement at index 1 (counting from 0) is {bad:g}" in message
        assert "No measurement is dropped" in message
        assert "method='linear'" in message

    @pytest.mark.asyncio
    async def test_observed_exceedance_comes_before_the_positivity_rule(
        self, tools, mock_ctx
    ):
        """No fit runs when the latest measurement is already past the threshold."""
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=10.0,
            feature_values=[0.0, 3.0, 8.0, 12.0],
            timestamps=[0.0, 1.0, 2.0, 3.0],
            method="exponential",
        )
        assert result.status == "threshold_already_exceeded"

    @pytest.mark.asyncio
    async def test_linear_still_accepts_non_positive_values(self, tools, mock_ctx):
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=4.0,
            feature_values=[-1.0, 0.0, 1.0, 2.0, 3.0],
            timestamps=[0.0, 1.0, 2.0, 3.0, 4.0],
        )
        assert result.status == "estimated"
        assert result.rul == pytest.approx(1.0)


class TestEstimateRULKeepsTheEstimatorsNumbers:
    """The tool's estimates are the public estimators' estimates, unit spacing or not."""

    KALMAN_VALUES = [1.0 + 0.2 * i for i in range(12)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "step, rul, interval, heuristic, rate",
        [
            # Captured from the code before the outcome mapping was added; any
            # change here moves every Kalman estimate.
            (1.0, 14.0312, [0.0, 35.4604], 0.2208, 0.199554),
            (24.0, 336.0016, [0.0, 21255.0912], 0.0, 0.008333),
        ],
    )
    async def test_kalman_estimate_numbers(
        self, tools, mock_ctx, step, rul, interval, heuristic, rate
    ):
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=6.0,
            feature_values=self.KALMAN_VALUES,
            timestamps=[step * i for i in range(12)],
            method="kalman",
        )
        assert result.status == "estimated"
        assert result.rul == rul
        assert result.rul_interval_95 == interval
        assert result.precision_heuristic == heuristic
        assert result.estimated_rate == rate

    @pytest.mark.asyncio
    async def test_kalman_estimate_depends_on_time_unit_and_its_interval_on_scale(
        self, tools, mock_ctx
    ):
        """The two dependences the Kalman disclosure states."""

        async def kalman(values, threshold, step):
            return await tools["estimate_rul"](
                ctx=mock_ctx,
                failure_threshold=threshold,
                feature_values=values,
                timestamps=[step * i for i in range(12)],
                method="kalman",
            )

        days = await kalman(self.KALMAN_VALUES, 6.0, 1.0)
        hours = await kalman(self.KALMAN_VALUES, 6.0, 24.0)
        scaled = await kalman([1000.0 * v for v in self.KALMAN_VALUES], 6000.0, 1.0)
        assert hours.rul / 24.0 != pytest.approx(days.rul, rel=1e-3)
        assert scaled.rul == days.rul
        assert scaled.rul_interval_95 != days.rul_interval_95

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "method, values, threshold",
        [
            ("linear", [1.0 + 0.2 * i for i in range(12)], 6.0),
            ("linear", CROSSED_VALUES + [10.1, 10.2], 10.5),
            ("exponential", [0.5 * 1.2**i for i in range(10)], 20.0),
            ("exponential", CROSSED_VALUES, 10.0),
            ("kalman", [1.0 + 0.2 * i for i in range(12)], 6.0),
            ("kalman", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 6.0, 4.0], 20.0),
        ],
    )
    async def test_estimated_exactly_when_the_public_estimator_estimates(
        self, tools, mock_ctx, method, values, threshold
    ):
        from predictive_maintenance_mcp.prognostics import (
            estimate_rul_exponential,
            estimate_rul_kalman,
            estimate_rul_linear,
        )

        timestamps = [float(i) for i in range(len(values))]
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=threshold,
            feature_values=values,
            timestamps=timestamps,
            method=method,
        )
        if method == "kalman":
            expected = estimate_rul_kalman(values, threshold, sampling_interval=1.0)
        elif method == "linear":
            expected = estimate_rul_linear(values, timestamps, threshold)
        else:
            expected = estimate_rul_exponential(values, timestamps, threshold)
        assert (result.status == "estimated") == (expected is not None)
        if expected is not None:
            assert result.rul == round(expected["rul"], 4)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("spread, refused", [(0.09, False), (0.11, True)])
    async def test_kalman_spacing_tolerance(self, tools, mock_ctx, spread, refused):
        """Intervals alternate around 1 so that (max - min) / mean equals spread."""
        steps = [1.0 + spread / 2 if i % 2 else 1.0 - spread / 2 for i in range(11)]
        timestamps = [0.0]
        for s in steps:
            timestamps.append(timestamps[-1] + s)
        call = tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=6.0,
            feature_values=self.KALMAN_VALUES,
            timestamps=timestamps,
            method="kalman",
        )
        if refused:
            with pytest.raises(ValueError, match="uniformly spaced"):
                await call
        else:
            assert (await call).method == "kalman"

    @pytest.mark.asyncio
    async def test_kalman_level_past_the_threshold_wins_over_a_falling_rate(
        self, tools, mock_ctx
    ):
        values = [5.0, 6.0, 7.0, 8.0, 9.0, 10.5, 10.4, 10.3, 10.2, 10.1, 10.0, 9.9]
        result = await tools["estimate_rul"](
            ctx=mock_ctx,
            failure_threshold=10.0,
            feature_values=values,
            timestamps=[float(i) for i in range(len(values))],
            method="kalman",
        )
        assert result.status == "model_threshold_crossed"
        assert result.rul is None
        assert "projects no crossing" not in result.message


# ---------------------------------------------------------------------------
# analyze_signal_trend (within-recording screening)
# ---------------------------------------------------------------------------


class TestAnalyzeSignalTrend:
    """Tests for the analyze_signal_trend screening tool (signal_id handle)."""

    @pytest.mark.asyncio
    async def test_degrading_shows_increasing(self, tools, repo, mock_ctx):
        result = await tools["analyze_signal_trend"](
            ctx=mock_ctx,
            signal_id="degrading",
            feature_name="rms",
            segment_duration=0.1,
            overlap_ratio=0.5,
        )
        assert isinstance(result, TrendAnalysisResult)
        assert result.feature_name == "rms"
        assert result.trend_direction == "increasing"
        assert result.slope > 0
        assert result.p_value is not None and result.p_value < 0.05
        assert result.num_segments > 0
        assert result.analysis_scope == "within_recording_screening"

    @pytest.mark.asyncio
    async def test_stationary_shows_stable(self, tools, repo, mock_ctx):
        result = await tools["analyze_signal_trend"](
            ctx=mock_ctx,
            signal_id="stationary",
            feature_name="rms",
            segment_duration=0.1,
            overlap_ratio=0.5,
        )
        assert isinstance(result, TrendAnalysisResult)
        assert result.trend_direction == "stable"

    @pytest.mark.asyncio
    async def test_returns_feature_series(self, tools, repo, mock_ctx):
        """The screening tool echoes the per-segment series for follow-up."""
        result = await tools["analyze_signal_trend"](
            ctx=mock_ctx,
            signal_id="degrading",
            feature_name="rms",
            segment_duration=0.1,
            overlap_ratio=0.5,
        )
        assert len(result.feature_series) > 0
        assert len(result.feature_series) == len(result.segment_times_s)
        assert result.series_truncated is False
        # Times are within the 2-second recording.
        assert all(0.0 <= t <= 2.0 for t in result.segment_times_s)

    @pytest.mark.asyncio
    async def test_series_truncated_to_cap(self, tools, repo, mock_ctx):
        """Long recordings are subsampled to at most 50 echoed points."""
        result = await tools["analyze_signal_trend"](
            ctx=mock_ctx,
            signal_id="degrading",
            feature_name="rms",
            segment_duration=0.05,
            overlap_ratio=0.5,
        )
        assert result.num_segments > 50
        assert len(result.feature_series) <= 50
        assert result.series_truncated is True

    def test_stable_is_described_as_a_test_outcome_only(self):
        schema = TrendAnalysisResult.model_json_schema()
        direction = schema["properties"]["trend_direction"]["description"]
        assert "could not be computed" in direction
        assert "does not show that the recording is stationary" in direction
        assert "screen whether a recording is stationary" not in schema["description"]

    @pytest.mark.asyncio
    async def test_signal_not_loaded_names_remedy(self, tools, repo, mock_ctx):
        """Unknown signal_id → standard error naming load_signal/list_signals."""
        with pytest.raises(ValueError) as exc:
            await tools["analyze_signal_trend"](
                ctx=mock_ctx,
                signal_id="nonexistent",
            )
        msg = str(exc.value)
        assert "load_signal" in msg
        assert "list_signals" in msg


# ---------------------------------------------------------------------------
# Degradation onset (merged into analyze_signal_trend in U9)
# ---------------------------------------------------------------------------


class TestDegradationOnsetMerged:
    """Onset detection now lives inside analyze_signal_trend (U9 merge)."""

    def test_old_onset_tool_gone(self, tools):
        assert "detect_signal_degradation_onset" not in tools

    @pytest.mark.asyncio
    async def test_degrading_detects_onset(self, tools, repo, mock_ctx):
        result = await tools["analyze_signal_trend"](
            ctx=mock_ctx,
            signal_id="degrading",
            feature_name="rms",
            onset_threshold_sigma=2.0,
            segment_duration=0.1,
            overlap_ratio=0.5,
        )
        assert isinstance(result, TrendAnalysisResult)
        assert result.feature_name == "rms"
        assert result.onset_detected is True
        assert result.onset_segment_index is not None
        assert result.num_segments > 0
        # Onset can never be flagged inside the baseline window.
        assert result.onset_segment_index >= result.baseline_segments
        assert result.baseline_segments == result.num_segments // 2
        # Onset time maps to the segment center within the recording.
        assert result.onset_time_s is not None
        assert 0.0 <= result.onset_time_s <= 2.0

    @pytest.mark.asyncio
    async def test_stationary_no_onset(self, tools, repo, mock_ctx):
        result = await tools["analyze_signal_trend"](
            ctx=mock_ctx,
            signal_id="stationary",
            feature_name="rms",
            onset_threshold_sigma=3.0,
            segment_duration=0.1,
            overlap_ratio=0.5,
        )
        assert result.onset_detected is False
        assert result.onset_segment_index is None
        assert result.onset_time_s is None

    @pytest.mark.asyncio
    async def test_custom_threshold_sigma(self, tools, repo, mock_ctx):
        result = await tools["analyze_signal_trend"](
            ctx=mock_ctx,
            signal_id="degrading",
            feature_name="rms",
            onset_threshold_sigma=10.0,
            segment_duration=0.1,
            overlap_ratio=0.5,
        )
        assert result.onset_threshold_sigma == 10.0


class TestAnalyzeSignalTrendBounds:
    """Parameters that would multiply the work or make onset meaningless are refused."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("overlap", [1.0, 0.95, 0.91, 0.999, -0.1, float("nan")])
    async def test_overlap_outside_bounds_refused(self, tools, repo, mock_ctx, overlap):
        with pytest.raises(ValueError) as exc:
            await tools["analyze_signal_trend"](
                ctx=mock_ctx, signal_id="stationary", overlap_ratio=overlap
            )
        assert f"overlap_ratio must be from 0 to 0.9, got {overlap!r}." in str(
            exc.value
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("overlap", [0.0, 0.9])
    async def test_overlap_at_the_bounds_accepted(self, tools, repo, mock_ctx, overlap):
        result = await tools["analyze_signal_trend"](
            ctx=mock_ctx, signal_id="stationary", overlap_ratio=overlap
        )
        assert result.num_segments > 0

    @pytest.mark.asyncio
    async def test_largest_overlap_bounds_the_segment_count(
        self, tools, repo, mock_ctx
    ):
        """At 0.9 a 1000-sample segment advances by about a tenth of its length."""
        result = await tools["analyze_signal_trend"](
            ctx=mock_ctx, signal_id="stationary", overlap_ratio=0.9
        )
        samples, segment_samples = 20000, 1000
        assert result.num_segments <= 10 * (samples // segment_samples)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sigma", [0.0, -1.0, float("nan"), float("inf")])
    async def test_onset_sigma_must_be_positive_and_finite(
        self, tools, repo, mock_ctx, sigma
    ):
        with pytest.raises(ValueError) as exc:
            await tools["analyze_signal_trend"](
                ctx=mock_ctx, signal_id="stationary", onset_threshold_sigma=sigma
            )
        assert "onset_threshold_sigma must be positive and finite" in str(exc.value)


class TestAnalyzeSignalTrendSegmentLimit:
    """A call that needs more than MAX_TREND_SEGMENTS segments is refused
    before a segment is cut; every call below the limit runs as before."""

    @pytest.fixture
    def stored(self, tmp_path):
        """Store a synthetic recording of n samples at fs under an id."""
        repo = get_repository()
        ids = []

        def store(signal_id, n, fs=10000, seed=3):
            path = tmp_path / f"{signal_id}.npy"
            np.save(path, np.random.default_rng(seed).standard_normal(n))
            repo.load_signal(
                str(path), signal_id=signal_id, sampling_rate=fs, overwrite=True
            )
            ids.append(signal_id)
            return signal_id

        yield store
        for signal_id in ids:
            repo.clear_signal(signal_id)

    @pytest.fixture
    def features(self, monkeypatch):
        """Record the length of every segment whose features are computed.
        RMS only, so a call at the real limit stays fast."""
        calls = []

        def rms_only(segment):
            calls.append(len(segment))
            return {"rms": float(np.sqrt(np.mean(np.square(segment))))}

        monkeypatch.setattr(prognostics_tools, "extract_time_domain_features", rms_only)
        return calls

    def test_the_limit_is_twenty_thousand(self):
        assert prognostics_tools.MAX_TREND_SEGMENTS == 20_000

    def test_the_description_states_the_limit(self):
        doc = " ".join(prognostics_tools.analyze_signal_trend.__doc__.split())
        assert (
            f"A call can use at most {prognostics_tools.MAX_TREND_SEGMENTS} segments. "
            "One that needs more is refused, and the message names a "
            "segment_duration that fits."
        ) in doc

    @pytest.mark.parametrize("n", [0, 1, 9, 10, 11, 999, 1000, 1001, 4097])
    @pytest.mark.parametrize("length", [1, 2, 3, 7, 10, 64, 1000])
    @pytest.mark.parametrize("overlap", [0.0, 0.1, 0.25, 0.5, 0.75, 0.9])
    def test_the_count_is_the_number_of_segments_cut(self, n, length, overlap):
        """The overlap arithmetic, against the segment starts the series has
        always been cut at."""
        hop = max(int(length * (1 - overlap)), 1)
        assert prognostics_tools._segment_count(n, length, hop) == len(
            range(0, n - length + 1, hop)
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "n, duration, overlap",
        [
            (200_000, 0.001, 0.0),  # 10-sample segments, hop 10
            (200_010, 0.002, 0.5),  # 20-sample segments, hop 10
            (20_000, 0.0001, 0.0),  # 1-sample segments, hop 1
        ],
    )
    async def test_exactly_the_limit_is_computed(
        self, tools, mock_ctx, stored, features, n, duration, overlap
    ):
        stored("at_limit", n)
        result = await tools["analyze_signal_trend"](
            ctx=mock_ctx,
            signal_id="at_limit",
            segment_duration=duration,
            overlap_ratio=overlap,
        )
        assert result.num_segments == 20_000
        assert len(features) == 20_000
        assert set(features) == {round(duration * 10000)}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "n, duration, overlap, remedy",
        [
            (200_010, 0.001, 0.0, "Use segment_duration=0.0011 or longer."),
            (
                200_020,
                0.002,
                0.5,
                "Use segment_duration=0.0021 or longer, or a smaller overlap_ratio.",
            ),
            (20_001, 0.0001, 0.0, "Use segment_duration=0.0002 or longer."),
        ],
    )
    async def test_one_segment_over_the_limit_is_refused_before_any_is_cut(
        self, tools, mock_ctx, stored, features, n, duration, overlap, remedy
    ):
        """A smaller overlap_ratio is suggested only when the overlap is above
        zero: at zero there is no overlap left to reduce."""
        stored("over", n)
        with pytest.raises(ValueError) as exc:
            await tools["analyze_signal_trend"](
                ctx=mock_ctx,
                signal_id="over",
                segment_duration=duration,
                overlap_ratio=overlap,
            )
        assert str(exc.value) == (
            "These settings cut 'over' into 20001 segments; the limit is 20000. "
            + remedy
        )
        assert features == []

    @pytest.mark.asyncio
    async def test_a_refused_call_cuts_no_segment_list(
        self, tools, mock_ctx, stored, features
    ):
        """200010 one-sample segments: the refusal comes before the list of
        segment starts, which alone would take megabytes."""
        stored("many", 200_010)
        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match="into 200010 segments"):
                await tools["analyze_signal_trend"](
                    ctx=mock_ctx,
                    signal_id="many",
                    segment_duration=0.0001,
                    overlap_ratio=0.0,
                )
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak < 1024 * 1024
        assert features == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fs", [10000, 48000])
    @pytest.mark.parametrize("n", [350, 517, 1000, 4096])
    @pytest.mark.parametrize("overlap", [0.0, 0.25, 0.5, 0.9])
    @pytest.mark.parametrize("duration", [0.0001, 0.0003, 0.0007, 0.002])
    async def test_the_named_duration_is_the_shortest_that_fits(
        self, tools, mock_ctx, stored, monkeypatch, fs, n, overlap, duration
    ):
        """With a limit of 50: refused exactly when the series would be cut
        into more than 50 segments; the named value and longer ones run, the
        value printed for one sample less does not. At 48 kHz a printed value
        can lose a sample (7 samples print as 0.000145833 s, read back as 6),
        so the named value is checked as printed."""
        monkeypatch.setattr(prognostics_tools, "MAX_TREND_SEGMENTS", 50)
        stored("small", n, fs=fs)
        trend = tools["analyze_signal_trend"]
        length = int(duration * fs)
        expected = len(range(0, n - length + 1, max(int(length * (1 - overlap)), 1)))

        async def call(seconds):
            return await trend(
                ctx=mock_ctx,
                signal_id="small",
                segment_duration=seconds,
                overlap_ratio=overlap,
            )

        if expected <= 50:
            assert (await call(duration)).num_segments == expected
            return
        with pytest.raises(ValueError) as exc:
            await call(duration)
        message = str(exc.value)
        assert f"into {expected} segments; the limit is 50." in message
        assert ("or a smaller overlap_ratio." in message) == (overlap > 0)
        assert message.endswith(" or longer.") == (overlap == 0)
        fits = float(re.search(r"segment_duration=(\S+) or longer", message)[1])
        assert 1 <= (await call(fits)).num_segments <= 50
        assert 1 <= (await call(fits * 1.5)).num_segments <= 50
        shorter = float(f"{(round(fits * fs) - 1) / fs:g}")
        with pytest.raises(ValueError, match="the limit is 50"):
            await call(shorter)


# ---------------------------------------------------------------------------
# forecast_asset_indicator (forecast PR 1, U4)
# ---------------------------------------------------------------------------


def _hourly_series(n=200, seed=5, hours_ago=1):
    from datetime import datetime, timedelta, timezone

    end = datetime.now(timezone.utc).replace(
        minute=0, second=0, microsecond=0
    ) - timedelta(hours=hours_ago)
    rng = np.random.default_rng(seed)
    instants = [
        (end - timedelta(hours=n - 1 - i)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for i in range(n)
    ]
    values = [float(v) for v in np.round(np.cumsum(rng.normal(0, 0.2, n)) + 4.0, 6)]
    return instants, values


class TestForecastAssetIndicator:
    BASE = dict(indicator="velocity RMS", unit="mm/s", resolution="1h")

    @pytest.mark.asyncio
    async def test_forecast_result(self, tools, mock_ctx):
        """Covers AE1."""
        from predictive_maintenance_mcp.models import IndicatorForecastResult

        obs, vals = _hourly_series(300)
        result = await tools["forecast_asset_indicator"](
            ctx=mock_ctx, observed_at=obs, values=vals, horizon_steps=24, **self.BASE
        )
        assert isinstance(result, IndicatorForecastResult)
        assert result.status == "forecast"
        assert len(result.p10) == len(result.p50) == len(result.p90) == 24
        assert all(p == float(f"{vals[-1]:.6g}") for p in result.p50)
        assert result.backend == "naive"
        assert result.provenance.effective_declaration.aggregation == "mean"
        assert result.interpretation.startswith("A projection of the indicator")

    @pytest.mark.asyncio
    async def test_insufficient_history_is_typed(self, tools, mock_ctx):
        """Covers AE3."""
        obs, vals = _hourly_series(8)
        result = await tools["forecast_asset_indicator"](
            ctx=mock_ctx, observed_at=obs, values=vals, horizon_steps=6, **self.BASE
        )
        assert result.status == "insufficient_history"
        assert result.reason_code == "too_few_difference_pairs"
        assert (result.available, result.required) == (7, 10)
        assert result.p50 is None and result.method_note is None

    @pytest.mark.asyncio
    async def test_horizon_remedy_can_be_run_as_given(self, tools, mock_ctx):
        obs, vals = _hourly_series(30)
        first = await tools["forecast_asset_indicator"](
            ctx=mock_ctx, observed_at=obs, values=vals, horizon_steps=40, **self.BASE
        )
        assert first.reason_code == "horizon_exceeds_history"
        second = await tools["forecast_asset_indicator"](
            ctx=mock_ctx,
            observed_at=obs,
            values=vals,
            horizon_steps=first.max_supported_horizon_steps,
            **self.BASE,
        )
        assert second.status == "forecast"

    @pytest.mark.asyncio
    async def test_resolution_remedy_example_works(self, tools, mock_ctx):
        obs, vals = _hourly_series(48)
        with pytest.raises(ValueError, match="'10min' or '1h'"):
            await tools["forecast_asset_indicator"](
                ctx=mock_ctx,
                observed_at=obs,
                values=vals,
                horizon_steps=6,
                indicator="velocity RMS",
                unit="mm/s",
                resolution="1hr",
            )
        result = await tools["forecast_asset_indicator"](
            ctx=mock_ctx, observed_at=obs, values=vals, horizon_steps=6, **self.BASE
        )
        assert result.status == "forecast"

    @pytest.mark.asyncio
    async def test_seasonal_naive(self, tools, mock_ctx):
        obs, _ = _hourly_series(96)
        rng = np.random.default_rng(1)
        base = np.sin(2 * np.pi * np.arange(24) / 24) * 3 + 20
        vals = [float(v) for v in np.tile(base, 4) + rng.normal(0, 0.2, 96)]
        result = await tools["forecast_asset_indicator"](
            ctx=mock_ctx,
            observed_at=obs,
            values=vals,
            horizon_steps=24,
            backend="seasonal_naive",
            season_length_steps=24,
            **self.BASE,
        )
        assert result.status == "forecast"
        assert result.history.difference_lag == 24
        assert result.method_note.startswith("Seasonal naive reference")

    @pytest.mark.asyncio
    async def test_same_call_twice_is_deterministic(self, tools, mock_ctx):
        obs, vals = _hourly_series(120)
        a = await tools["forecast_asset_indicator"](
            ctx=mock_ctx, observed_at=obs, values=vals, horizon_steps=12, **self.BASE
        )
        b = await tools["forecast_asset_indicator"](
            ctx=mock_ctx, observed_at=obs, values=vals, horizon_steps=12, **self.BASE
        )
        assert a.p10 == b.p10 and a.p90 == b.p90
        assert a.provenance.input_digest == b.provenance.input_digest


def test_tool_description_states_the_limits_the_code_enforces():
    """The description hard-codes the caps; this keeps it in step with them."""
    from predictive_maintenance_mcp.mcp_tools.prognostics_tools import (
        forecast_asset_indicator,
    )
    from predictive_maintenance_mcp.prognostics import indicator_series as s
    from predictive_maintenance_mcp.prognostics import reference_forecast as rf

    doc = " ".join(forecast_asset_indicator.__doc__.split())
    assert f"strictly increasing; at most {s.MAX_INPUT_POINTS}." in doc
    assert f"may span at most {s.MAX_GRID_BINS} bins." in doc
    assert f"Steps to project, 1 to {s.MAX_HORIZON_STEPS}." in doc
    assert f"longer than {s.MAX_HORIZON_DURATION.days} days is refused" in doc
    assert f"Grid step of at most {s.MAX_HORIZON_DURATION.days} days" in doc
    assert f"at least {rf.MIN_DIFFERENCE_PAIRS} difference pairs" in doc
    assert rf.MIN_SEASONS_COVERED == 2 and "also needs two full seasons" in doc
    from predictive_maintenance_mcp.prognostics.indicator_forecast import (
        MAX_RESULT_BYTES,
    )

    assert (
        f"server's conservative {MAX_RESULT_BYTES:,}-byte serialized-output "
        f"limit is refused. When possible, the refusal suggests" in doc
    )


def test_server_instructions_carry_the_projection_section():
    """The model-facing guard against reading a projection as a prognosis."""
    from predictive_maintenance_mcp.prognostics.indicator_forecast import INTERPRETATION
    from predictive_maintenance_mcp.server import mcp as server

    text = " ".join(server.instructions.split())
    assert "Indicator projection (not a prognosis):" in text
    disclaimer = "not a fault detection, a failure probability or a remaining-useful-life estimate"
    assert disclaimer in text and disclaimer in INTERPRETATION
    assert "never pass them to estimate_rul or assess_severity" in text
