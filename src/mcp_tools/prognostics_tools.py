"""MCP tools for prognostic assessment (ISO 13374 Block 5).

Exposes RUL estimation on multi-measurement series, plus a within-recording
trend + onset screening tool.

Honest-prognosis contract:
- ``estimate_rul`` requires a series of measurements taken over time
  (explicit values or multiple stored signals, each with a timestamp).
  It refuses a single recording/point: segmenting seconds of stationary
  signal yields noise, not a degradation trend.
- ``analyze_signal_trend`` (trend + onset, unified in U9) is a
  within-recording SCREENING tool. It looks at seconds of data inside
  one recording and cannot produce a prognosis.
- ``forecast_asset_indicator`` projects one caller-supplied indicator
  series with a statistical reference method or, where an operator has
  installed it, the optional Chronos-2 model. It is a projection of the
  indicator, not a prognosis, and shares nothing with the RUL path.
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

import json
import logging
import math
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Awaitable, Callable, Literal, NamedTuple, Optional

import numpy as np
from mcp.server.mcpserver import MCPServer, Context
from mcp.server.mcpserver.tools import Tool

from ..signal_processing.features import extract_time_domain_features
from ..signal_acquisition.repository import get_repository
from ._utils import refusal_boundary, resolve_signal
from ..prognostics import analyze_trend, detect_degradation_onset
from ..prognostics.kalman_rul import (
    kalman_degradation_state,
    kalman_rul_from_state,
    kalman_threshold_outcome,
)
from ..prognostics.rul_estimator import (
    fit_exponential_degradation,
    fit_linear_degradation,
    fit_threshold_outcome,
    validate_positive_for_exponential,
)
from ..prognostics import indicator_forecast
from ..prognostics.indicator_forecast import (
    forecast_indicator,
    forecast_indicator_chronos2,
)
from ..signal_validation import (
    InvalidInputError,
    validate_finite_samples,
    validate_positive_finite,
)
from ..models import (
    ForecastAggregation,
    ForecastBackend,
    IndicatorForecastResult,
    RULEstimationResult,
    RULMeasurement,
    TrendAnalysisResult,
)

logger = logging.getLogger(__name__)

# Maximum points echoed back in TrendAnalysisResult.feature_series.
MAX_SERIES_POINTS = 50

# Significance level for the degradation-trend gate in estimate_rul.
TREND_ALPHA = 0.05

# Maximum relative spread of measurement intervals tolerated by the
# Kalman method (which assumes uniform sampling).
KALMAN_MAX_SPACING_SPREAD = 0.10

# Largest segment overlap analyze_signal_trend accepts. Nearer 1 a segment
# advances by a few samples, so the work grows with the sample count rather
# than with the number of segment lengths in the recording.
MAX_OVERLAP_RATIO = 0.9

#: The most segments one analyze_signal_trend call computes. A call that
#: needs more is refused before a segment is cut: each segment costs a full
#: feature extraction, and the call blocks the server until it ends. Owner
#: decision PR1-D1, option 1; it can be raised later, never lowered.
MAX_TREND_SEGMENTS = 20_000


class _MethodWording(NamedTuple):
    """How estimate_rul messages name one method's model."""

    places: str  # subject of "places the indicator at <value>"
    extrapolates: str  # object of "This extrapolates <...>"
    # Why the model projects no crossing. None for linear: its fit is the slope
    # test's own regression (same values, same timestamps), and that test calls
    # a trend increasing only when the slope is positive, so a series that
    # reaches the linear fit always gives a rising line.
    not_rising: Optional[str] = None


_FITTED_LINE = "the fitted linear trend"
_FITTED_CURVE = "the fitted exponential curve"
_WORDING = {
    "linear": _MethodWording(_FITTED_LINE, _FITTED_LINE),
    "exponential": _MethodWording(
        _FITTED_CURVE, _FITTED_CURVE, f"{_FITTED_CURVE} does not rise"
    ),
    "kalman": _MethodWording(
        "the Kalman filter's level estimate",
        "the Kalman filter's estimated level and rate",
        "the Kalman filter's rate estimate at the latest measurement is not positive",
    ),
}

_NOT_HEALTH = "This does not show that the machine is stable or healthy"

# The Kalman filter's gains depend on the spacing of the timestamps, so its
# outcomes without an estimate carry this note as the estimate's message does.
_KALMAN_OUTCOME_NOTE = (
    "The Kalman filter's level and rate can change with the time unit chosen for "
    "the timestamps, so this outcome can change with it too."
)


class _ModelOutcome(NamedTuple):
    """Where the requested model places the indicator at the latest measurement."""

    modelled: float  # fitted curve or filtered level at the last timestamp
    crossed: bool  # modelled at or above the threshold
    rising: bool  # the model's rate at the latest measurement is positive
    fit_r_squared: Optional[float]  # None for kalman, which fits no curve
    rul: Optional[float]  # time to the threshold, when rising and not crossed
    extra: dict  # method-specific result fields of an estimate


_MULTI_MEASURE_ERROR = (
    "RUL estimation requires repeated measurements over time — got {n} "
    "measurement(s). A single recording (or single point) cannot show a "
    "degradation trend: provide at least 3 measurements of the same machine "
    "taken at different times (feature_values + timestamps, or one signal_id "
    "per measurement session + timestamps). For screening WITHIN a single "
    "recording use analyze_signal_trend instead."
)

_FIRST_AT_OR_ABOVE = (
    "estimate_rul assumes an indicator that rises toward failure_threshold, "
    "but the first measurement ({first}) is already at or above the threshold "
    "supplied in this call (failure_threshold = {threshold}), so the series is "
    "refused and no time to the threshold is estimated. {latest} "
    "This can mean that the indicator falls as the condition worsens, which "
    "estimate_rul does not support, that the threshold does not suit this "
    "indicator or its unit, or that the indicator was already at or above the "
    "limit when the series began. The threshold is an indicator limit, not an "
    "observed component failure. Ask the user which way the indicator moves as "
    "the condition worsens and whether the threshold is given in the "
    "indicator's unit; do not negate, shift or reorder the values to get past "
    "this check."
)
_LATEST_AT_OR_ABOVE = (
    "The latest measurement ({last}) is also at or above the threshold."
)
_LATEST_BELOW = "The latest measurement ({last}) is below the threshold."

_UNITS_DIFFER = (
    "The recordings in signal_ids declare different units: '{a}' (index {i}) "
    "declares {va}, but '{b}' (index {j}) declares {vb}. estimate_rul converts "
    "no units, so their {feature} values cannot form one series. Ask the "
    "user which unit each recording was taken in: pass recordings declared in "
    "one unit, or reload a recording whose unit was declared wrongly with its "
    "correct signal_unit. Do not convert, drop or reorder recordings on your "
    "own."
)
_ASSETS_DIFFER = (
    "The recordings in signal_ids are declared for different assets: '{a}' "
    "(index {i}) for asset '{va}', but '{b}' (index {j}) for asset '{vb}'. A "
    "series for estimate_rul must hold repeated measurements of one machine. "
    "Ask the user which recordings belong to the series and pass only those; "
    "do not drop or reorder recordings on your own."
)
_POINTS_DIFFER = (
    "The recordings in signal_ids are declared for different measurement "
    "points: '{a}' (index {i}) for point '{va}', but '{b}' (index {j}) for point "
    "'{vb}'. A series for estimate_rul must hold repeated measurements at one "
    "measurement point. Ask the user which recordings belong to the series and "
    "pass only those; do not drop or reorder recordings on your own."
)
_DIRECTIONS_DIFFER = (
    "The recordings in signal_ids are declared with different measurement "
    "directions: '{a}' (index {i}) declares {va}, but '{b}' (index {j}) "
    "declares {vb}. Another direction is another measurement point, so their "
    "values cannot form one series. Ask the user which recordings belong to "
    "the series and pass only those; do not drop or reorder recordings on your "
    "own."
)
_ORDER_DISAGREES = (
    "The declared acquisition times of the recordings in signal_ids do not "
    "follow the order of timestamps: '{b}' (index {j}) was acquired at {vb}, "
    "which is not later than '{a}' (index {i}), acquired at {va}, while "
    "timestamps place it later. Ask the user which is right, the timestamps or "
    "the acquisition times the recordings declare; do not reorder the series "
    "or change either on your own."
)


class _Recording(NamedTuple):
    """What one stored recording declares about itself (None when undeclared)."""

    signal_id: str
    unit: Optional[str]
    asset: Optional[str]
    point: Optional[str]
    direction: Optional[str]
    acquired_at: Optional[str]


_DECLARED_FIELDS = (
    ("unit", _UNITS_DIFFER),
    ("asset", _ASSETS_DIFFER),
    ("point", _POINTS_DIFFER),
    ("direction", _DIRECTIONS_DIFFER),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _segment_geometry(
    sampling_rate: float, segment_duration: float, overlap_ratio: float
) -> tuple[int, int]:
    """Samples per segment and per hop, as the series is cut."""
    segment_length = int(segment_duration * sampling_rate)
    return segment_length, _hop_length(segment_length, overlap_ratio)


def _hop_length(segment_length: int, overlap_ratio: float) -> int:
    """Samples from one segment start to the next: at least one."""
    return max(int(segment_length * (1 - overlap_ratio)), 1)


def _segment_count(n_samples: int, segment_length: int, hop_length: int) -> int:
    """The number of segments the series is cut into, without cutting it."""
    if segment_length < 1 or n_samples < segment_length:
        return 0
    return (n_samples - segment_length) // hop_length + 1


def _fitting_segment_duration(
    n_samples: int, sampling_rate: float, overlap_ratio: float
) -> float:
    """The shortest segment_duration, as the refusal prints it, that cuts
    the series into at most MAX_TREND_SEGMENTS segments at this overlap.

    The count never grows with the segment length, so the shortest length
    is found by bisection. The printed value is checked through the same
    arithmetic as the call, since rounding it could lose a sample.
    """

    def count(length: int) -> int:
        return _segment_count(n_samples, length, _hop_length(length, overlap_ratio))

    low, high = 1, n_samples
    while low < high:
        middle = (low + high) // 2
        if count(middle) <= MAX_TREND_SEGMENTS:
            high = middle
        else:
            low = middle + 1
    for length in range(low, n_samples + 1):
        printed = float(f"{length / sampling_rate:g}")
        fits = _segment_count(
            n_samples, *_segment_geometry(sampling_rate, printed, overlap_ratio)
        )
        if 1 <= fits <= MAX_TREND_SEGMENTS:
            return printed
    # Not reached at this limit: every length from the shortest that fits to
    # the whole series fits, and printing moves a length by far fewer samples.
    return n_samples / sampling_rate  # pragma: no cover


def _extract_feature_series(
    signal_data: np.ndarray,
    feature_name: str,
    sampling_rate: float,
    segment_duration: float,
    overlap_ratio: float,
) -> tuple[list[float], list[float]]:
    """Segment a signal array and return (feature values, segment center times in s)."""
    segment_length, hop_length = _segment_geometry(
        sampling_rate, segment_duration, overlap_ratio
    )

    if segment_length < 1:
        raise ValueError("segment_duration * sampling_rate must be >= 1")

    starts = list(range(0, len(signal_data) - segment_length + 1, hop_length))
    if not starts:
        raise ValueError(
            f"Signal too short ({len(signal_data)} samples) for "
            f"segment_duration={segment_duration}s at {sampling_rate} Hz"
        )

    feature_values: list[float] = []
    segment_times: list[float] = []
    for start in starts:
        seg = signal_data[start : start + segment_length]
        feats = extract_time_domain_features(seg)
        if feature_name not in feats:
            available = ", ".join(sorted(feats.keys()))
            raise ValueError(
                f"Unknown feature '{feature_name}'. Available: {available}"
            )
        feature_values.append(float(feats[feature_name]))
        segment_times.append((start + segment_length / 2.0) / sampling_rate)

    return feature_values, segment_times


def _truncate_series(
    values: list[float], times: list[float], max_points: int = MAX_SERIES_POINTS
) -> tuple[list[float], list[float], bool]:
    """Evenly subsample a series down to *max_points* for output echoing."""
    if len(values) <= max_points:
        return values, times, False
    idx = np.unique(np.linspace(0, len(values) - 1, max_points).round().astype(int))
    return (
        [round(values[i], 6) for i in idx],
        [round(times[i], 4) for i in idx],
        True,
    )


def _recordings(signal_ids: list[str]) -> list[_Recording]:
    """Read what each stored recording declares, without reducing any of them."""
    repo = get_repository()
    recordings: list[_Recording] = []
    for sid in signal_ids:
        try:
            info = repo.get_signal_info(sid)
        except KeyError as exc:
            # Standard repository not-found message (available ids,
            # eviction explanation, load_signal/list_signals remedy).
            raise ValueError(str(exc.args[0])) from None
        declared = info.get("measurement") or {}
        recordings.append(
            _Recording(
                signal_id=sid,
                unit=info.get("signal_unit"),
                asset=declared.get("asset_id"),
                point=declared.get("measurement_point_id"),
                direction=declared.get("direction"),
                acquired_at=declared.get("acquired_at"),
            )
        )
    return recordings


def _first_disagreement(declared: list[Optional[str]]) -> Optional[tuple[int, int]]:
    """Indexes of the first declared value and of the first later one that differs."""
    reference: Optional[int] = None
    for index, value in enumerate(declared):
        if value is None:
            continue
        if reference is None:
            reference = index
        elif value != declared[reference]:
            return reference, index
    return None


def _check_recordings(recordings: list[_Recording], feature_name: str) -> None:
    """Refuse recordings that cannot form one series, on what they declare."""
    ids = [r.signal_id for r in recordings]
    for field, template in _DECLARED_FIELDS:
        declared = [getattr(r, field) for r in recordings]
        pair = _first_disagreement(declared)
        if pair is not None:
            i, j = pair
            raise ValueError(
                template.format(
                    a=ids[i],
                    i=i,
                    va=declared[i],
                    b=ids[j],
                    j=j,
                    vb=declared[j],
                    feature=feature_name,
                )
            )
    # Timestamps are strictly increasing, so each declared acquisition must be
    # strictly later than the previous recording that declares one. Stored
    # instants are timezone-aware UTC.
    previous: Optional[tuple[int, str]] = None
    for index, recording in enumerate(recordings):
        if recording.acquired_at is None:
            continue
        if previous is not None:
            earlier_index, earlier = previous
            if datetime.fromisoformat(recording.acquired_at) <= datetime.fromisoformat(
                earlier
            ):
                raise ValueError(
                    _ORDER_DISAGREES.format(
                        a=ids[earlier_index],
                        i=earlier_index,
                        va=earlier,
                        b=ids[index],
                        j=index,
                        vb=recording.acquired_at,
                    )
                )
        previous = (index, recording.acquired_at)


def _first_at_or_above_message(values: list[float], failure_threshold: float) -> str:
    """The refusal of a series whose first measurement is at or above the threshold.

    The latest measurement is stated apart from the first, so the refusal never
    reads as a current exceedance when the latest value is below the threshold.
    It is printed exactly when six significant digits would show it equal to a
    threshold it differs from.
    """
    last = values[-1]
    shown = f"{last:g}"
    if last != failure_threshold and shown == f"{failure_threshold:g}":
        shown = repr(last)
    latest = (
        _LATEST_AT_OR_ABOVE if last >= failure_threshold else _LATEST_BELOW
    ).format(last=shown)
    return _FIRST_AT_OR_ABOVE.format(
        first=f"{values[0]:g}", threshold=f"{failure_threshold:g}", latest=latest
    )


def _measurement_series_from_signals(
    signal_ids: list[str], feature_name: str
) -> list[float]:
    """Reduce each stored signal to one scalar feature value (one per measurement)."""
    repo = get_repository()
    values: list[float] = []
    for sid in signal_ids:
        try:
            arr = repo.get_signal(sid)
        except KeyError as exc:
            # Standard repository not-found message (available ids,
            # eviction explanation, load_signal/list_signals remedy).
            raise ValueError(str(exc.args[0])) from None
        feats = extract_time_domain_features(np.asarray(arr, dtype=float))
        if feature_name not in feats:
            available_feats = ", ".join(sorted(feats.keys()))
            raise ValueError(
                f"Unknown feature '{feature_name}'. Available: {available_feats}"
            )
        value = float(feats[feature_name])
        if not math.isfinite(value):
            raise ValueError(
                f"The {feature_name} of signal '{sid}' (measurement at index "
                f"{len(values)}, counting from 0) is {value!r}, not a finite "
                "number. Check that recording, or "
                "choose a feature_name that is defined for it."
            )
        values.append(value)
    return values


def _no_trend_message(
    values: list[float],
    p_value: Optional[float],
    direction: str,
    horizon: float,
    time_unit: str,
    failure_threshold: float,
) -> str:
    """What the slope test supports when it does not license an estimate."""
    n = len(values)
    if p_value is None:
        cause = (
            f"every value is {values[0]:g}"
            if all(v == values[0] for v in values)
            else "the regression is numerically degenerate"
        )
        return (
            "No time to the threshold is estimated: the slope test could not be "
            f"computed on these {n} measurements ({cause}), so no trend conclusion "
            f"can be drawn from this test. {_NOT_HEALTH}. Re-run estimate_rul as the "
            "series grows."
        )
    if direction == "decreasing":
        return (
            "No time to the threshold is estimated: the measurements show a "
            f"statistically significant decreasing trend (slope p-value = "
            f"{p_value:.3g}), away from the threshold supplied in this call "
            f"(failure_threshold = {failure_threshold:g}), and "
            "estimate_rul assumes an indicator that rises toward its threshold. "
            f"{_NOT_HEALTH}."
        )
    return (
        "No time to the threshold is estimated: the slope test finds no "
        "statistically significant increasing trend at the "
        f"{TREND_ALPHA:g} level (slope p-value = {p_value:.3g}) over {n} "
        f"measurements spanning {horizon:g} {time_unit}. {_NOT_HEALTH}; with "
        "few or noisy measurements the test can miss a real trend. Re-run "
        "estimate_rul as the series grows."
    )


def _model_outcome(
    method: str, values: list[float], t: list[float], failure_threshold: float
) -> _ModelOutcome:
    """Fit or filter the series with *method* and place it against the threshold.

    Whether the model has crossed and whether it rises come from the same
    outcome functions the public estimators use (``fit_threshold_outcome``,
    ``kalman_threshold_outcome``), so the tool and the estimators decide
    alike and every estimate keeps the estimators' numbers.
    """
    if method == "kalman":
        dts = np.diff(t)
        mean_dt = float(np.mean(dts))
        spread = float((np.max(dts) - np.min(dts)) / mean_dt)
        if spread > KALMAN_MAX_SPACING_SPREAD:
            raise ValueError(
                "The kalman method assumes uniformly spaced measurements, "
                f"but the intervals vary by {spread * 100:.0f}% — use "
                "method='linear' or 'exponential', or resample the series "
                "to a regular interval."
            )
        state = kalman_degradation_state(values, sampling_interval=mean_dt)
        decision = kalman_threshold_outcome(state, failure_threshold)
        estimate = kalman_rul_from_state(state, failure_threshold)
        extra = {}
        if estimate is not None:
            extra = {
                "rul_interval_95": [round(x, 4) for x in estimate["rul_interval_95"]],
                "precision_heuristic": round(estimate["precision_heuristic"], 4),
                "estimated_rate": round(estimate["estimated_rate"], 6),
            }
        return _ModelOutcome(
            modelled=state["final_level"],
            crossed=decision.crossed,
            rising=decision.rising,
            fit_r_squared=None,
            rul=None if estimate is None else float(estimate["rul"]),
            extra=extra,
        )

    fit_series = (
        fit_linear_degradation if method == "linear" else fit_exponential_degradation
    )
    fit = fit_series(values, t, failure_threshold)
    decision = fit_threshold_outcome(fit, failure_threshold)
    estimated = decision.estimable
    return _ModelOutcome(
        modelled=fit["fitted_last_value"],
        crossed=decision.crossed,
        rising=decision.rising,
        fit_r_squared=fit["fit_r_squared"],
        rul=float(fit["time_to_crossing"]) if estimated else None,
        extra=(
            {"estimated_rate": round(fit["slope"], 6)}
            if estimated and method == "linear"
            else {}
        ),
    )


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


async def estimate_rul(
    ctx: Context,
    failure_threshold: float,
    timestamps: list[float],
    feature_values: Optional[list[float]] = None,
    signal_ids: Optional[list[str]] = None,
    feature_name: str = "rms",
    method: Literal["linear", "exponential", "kalman"] = "linear",
    time_unit: str = "hours",
) -> RULEstimationResult:
    """Estimate Remaining Useful Life from repeated measurements over time.

    RUL is only physically meaningful when fitted on a degradation trend
    across MULTIPLE measurements of the same machine taken at different
    times (days/weeks/months apart). This tool refuses a single
    recording or single point — for within-recording screening use
    analyze_signal_trend instead.

    Two mutually exclusive input routes (both need `timestamps`, one
    entry per measurement, strictly increasing, in `time_unit`):
    1. `feature_values`: the degradation indicator already measured
       externally (e.g. RMS velocity trended by a data collector).
    2. `signal_ids`: one stored signal per measurement session (loaded
       via load_signal); each recording is reduced to a single
       `feature_name` value, computed over the whole stored recording in
       its declared unit, with no unit conversion and no frequency band.
       The series is refused when its recordings declare different
       units, assets, measurement points or measurement directions, or when their declared
       acquisition times (acquired_at) do not follow the order of
       `timestamps`. Only declared values are compared, so an accepted
       series is not thereby shown to come from one asset or point, or
       in acquisition order.

    The degradation indicator is assumed to RISE toward
    `failure_threshold`, a limit the caller sets; reaching it is not an
    observed component failure. A series whose first measurement is
    already at or above failure_threshold is refused, because no time to
    the threshold can be estimated for an indicator assumed to rise
    toward it. A statistically significant increasing trend (slope
    p-value < 0.05) is required before any RUL is computed. Every value,
    timestamp and the threshold must be finite numbers, and the
    exponential method needs every value to be positive whenever it
    fits; such input is refused, never dropped.

    Outcomes (status): 'estimated' (time to the threshold computed);
    'no_degradation_trend' (the slope test found no significant
    increasing trend, or could not be computed; nothing about the
    machine's health follows); 'model_threshold_crossed' (the latest
    measurement is below the threshold, but the fitted model places the
    indicator at or above it: a model estimate, not an observed
    exceedance); 'model_not_rising' (a significant rise, but the
    requested model's rate at the latest measurement is not positive);
    'threshold_already_exceeded' (the latest measurement is at or above
    the threshold).

    Args:
        ctx: MCP context. Unused — see this module's docstring on logging.
        failure_threshold: Indicator limit, in the same units as the
            feature values; reaching it is not an observed component
            failure. No default is imposed. An ISO 20816-3 zone C/D
            boundary, as assess_severity reports it for the machine's
            group and support (boundary values from ISO 10816-3:2009), is
            a threshold only for values comparable with that assessment:
            velocity RMS over its evaluation band, measured under
            comparable conditions. The whole-recording feature of the
            signal_ids route is not band-limited, so a zone boundary is
            not a threshold for it.
        timestamps: Measurement times in `time_unit`, strictly
            increasing (e.g. hours since first measurement).
        feature_values: Indicator values, one per measurement
            (mutually exclusive with signal_ids).
        signal_ids: Stored signal IDs, one per measurement session
            (mutually exclusive with feature_values).
        feature_name: Time-domain feature used to reduce each signal
            (default: "rms"). Ignored for feature_values input, where
            the result reports feature_name as None.
        method: "linear" (default), "exponential", or "kalman"
            (kalman needs approximately uniform measurement spacing; its
            estimate can change with the time unit, and its interval has
            no validated coverage).
        time_unit: Label for the time axis; RUL and
            observation_horizon are expressed in this unit.

    Returns:
        RULEstimationResult with status, rul and extrapolation_ratio
        (only when estimated), modelled_current_value (only when
        model_threshold_crossed), fit_r_squared (goodness of fit, NOT a
        confidence), observation_horizon, measurements (signal_ids route
        only: each recording's signal_id, value and declared unit), and
        a plain-language message.
    """
    # --- Input route validation -----------------------------------
    if method not in ("linear", "exponential", "kalman"):
        raise ValueError(
            f"Unknown method '{method}' — use 'linear', 'exponential', " "or 'kalman'."
        )

    if (feature_values is None) == (signal_ids is None):
        raise ValueError(
            "Provide exactly one of feature_values or signal_ids — "
            "feature_values for externally measured indicator values, "
            "signal_ids for stored measurement recordings."
        )

    n = len(feature_values if feature_values is not None else signal_ids)
    if n < 3:
        raise ValueError(_MULTI_MEASURE_ERROR.format(n=n))

    if not math.isfinite(failure_threshold):
        raise ValueError(
            f"failure_threshold is {failure_threshold!r}, not a finite number. "
            "Give the indicator limit as a finite number in the indicator's units."
        )

    # Timestamps first: they are cheap to check, while the signal_ids route
    # reduces every stored recording before its values can be checked.
    if len(timestamps) != n:
        raise ValueError(
            f"Got {n} measurements but {len(timestamps)} timestamps — "
            "provide one timestamp per measurement."
        )
    t = [float(x) for x in timestamps]
    validate_finite_samples(
        t,
        source="timestamps",
        remedy=f"give each measurement's time as a finite number in {time_unit}",
    )
    if any(b <= a for a, b in zip(t, t[1:])):
        raise ValueError(
            "timestamps must be strictly increasing — sort the "
            "measurements chronologically and remove duplicates."
        )

    recordings: Optional[list[_Recording]] = None
    if feature_values is not None:
        values = [float(v) for v in feature_values]
        validate_finite_samples(
            values,
            source="feature_values",
            remedy=(
                "ask the user whether to remove that measurement and its "
                "timestamp or to supply the value actually measured; do not drop "
                "or fill it in on your own"
            ),
        )
    else:
        assert signal_ids is not None
        recordings = _recordings(signal_ids)
        _check_recordings(recordings, feature_name)
        values = _measurement_series_from_signals(signal_ids, feature_name)

    if values[0] >= failure_threshold:
        raise ValueError(_first_at_or_above_message(values, failure_threshold))

    horizon = t[-1] - t[0]
    current_value = values[-1]

    logger.info(
        f"Estimating RUL ({method}) from {n} measurements spanning "
        f"{horizon:g} {time_unit} ..."
    )

    common = dict(
        method=method,
        feature_name=None if recordings is None else feature_name,
        num_measurements=n,
        observation_horizon=round(horizon, 6),
        time_unit=time_unit,
        failure_threshold=failure_threshold,
        current_value=round(current_value, 6),
        measurements=(
            None
            if recordings is None
            else [
                RULMeasurement(
                    signal_id=r.signal_id, value=round(v, 6), signal_unit=r.unit
                )
                for r, v in zip(recordings, values)
            ]
        ),
    )

    # --- Gate 1: already at/above the failure threshold -----------
    if current_value >= failure_threshold:
        return RULEstimationResult(
            status="threshold_already_exceeded",
            trend_p_value=None,
            message=(
                f"The latest measurement ({current_value:g}) is at or above the "
                f"threshold supplied in this call (failure_threshold = "
                f"{failure_threshold:g}). "
                "The threshold is an indicator limit, not an observed component "
                "failure, and no time to it is estimated. Inspect the machine now."
            ),
            **common,
        )

    # The observed exceedance above needs no model; every series that reaches
    # a fit must be usable by it whole.
    if method == "exponential":
        validate_positive_for_exponential(values)

    # --- Gate 2: statistically significant increasing trend -------
    trend = analyze_trend(values, timestamps=t, significance_level=TREND_ALPHA)
    p_value = trend["p_value"]

    if trend["trend_direction"] != "increasing":
        return RULEstimationResult(
            status="no_degradation_trend",
            trend_p_value=p_value,
            fit_r_squared=round(trend["r_squared"], 4),
            message=_no_trend_message(
                values,
                p_value,
                trend["trend_direction"],
                horizon,
                time_unit,
                failure_threshold,
            ),
            **common,
        )

    # --- Fit the requested degradation model ----------------------
    outcome = _model_outcome(method, values, t, failure_threshold)
    wording = _WORDING[method]
    fit_r2 = (
        round(outcome.fit_r_squared, 4) if outcome.fit_r_squared is not None else None
    )
    if outcome.crossed:
        # Unrounded: a fixed number of decimals could print a small-scale
        # value below the threshold it is reported to have reached.
        modelled = outcome.modelled
        message = (
            f"The latest measurement ({current_value:g}) is below the "
            f"threshold supplied in this call (failure_threshold = "
            f"{failure_threshold:g}), but "
            f"{wording.places} places the indicator at {modelled:g} at "
            "the time of that measurement, at or above the threshold. This is "
            "a model estimate, not an observed exceedance and not a confirmed "
            "component failure, so no time to the threshold is estimated. "
            "Review the latest measurements and the machine's condition now "
            "rather than waiting for further measurements."
        )
        if method == "kalman":
            message += f" {_KALMAN_OUTCOME_NOTE} Compare with method='linear'."
        return RULEstimationResult(
            status="model_threshold_crossed",
            trend_p_value=p_value,
            fit_r_squared=fit_r2,
            modelled_current_value=modelled,
            message=message,
            **common,
        )
    if not outcome.rising:
        if wording.not_rising is None:
            raise RuntimeError(
                f"estimate_rul has no wording for a {method} model that does not rise: "
                "its fit is the slope test's own regression, so it rises whenever "
                "that test passes"
            )
        follow_up = "Compare with method='linear' and review the latest measurements."
        if method == "kalman":
            follow_up = f"{_KALMAN_OUTCOME_NOTE} {follow_up}"
        return RULEstimationResult(
            status="model_not_rising",
            trend_p_value=p_value,
            fit_r_squared=fit_r2,
            message=(
                "The slope test finds a statistically significant increasing "
                f"trend (slope p-value = {p_value:.3g}), but "
                f"{wording.not_rising}, so the model projects no crossing "
                "of the threshold supplied in this call (failure_threshold = "
                f"{failure_threshold:g}) and no time to the threshold is "
                "estimated. The trend test and the model disagree. "
                f"{follow_up}"
            ),
            **common,
        )

    rul = outcome.rul
    message = (
        "Estimated time for the indicator to reach the threshold supplied in this call "
        f"(failure_threshold = {failure_threshold:g}): {rul:g} {time_unit} after "
        f"the latest measurement, from {n} "
        f"measurements spanning {horizon:g} {time_unit}. This extrapolates "
        f"{wording.extrapolates}; reaching the threshold is not a "
        "predicted component failure. Treat it as planning input, not a guarantee."
    )
    if rul > horizon:
        message += (
            f" Caution: the estimate extends {rul / horizon:.1f}x beyond "
            "the observation horizon, so its reliability is low."
        )
    if method == "kalman":
        message += (
            " The Kalman estimate can change with the time unit chosen for the "
            "timestamps, and its interval (rul_interval_95) with both the time "
            "unit and the value scale; the interval's empirical coverage is not "
            "validated."
        )

    return RULEstimationResult(
        status="estimated",
        trend_p_value=p_value,
        rul=round(rul, 4),
        extrapolation_ratio=float(f"{rul / horizon:.6g}"),
        fit_r_squared=fit_r2,
        message=message,
        **common,
        **outcome.extra,
    )


async def analyze_signal_trend(
    ctx: Context,
    signal_id: str,
    feature_name: str = "rms",
    segment_duration: float = 0.1,
    overlap_ratio: float = 0.5,
    onset_threshold_sigma: float = 3.0,
) -> TrendAnalysisResult:
    """Within-recording screening: feature trend + degradation onset.

    THE unified screening tool: feature trend AND degradation
    onset in one call. Segments a single recording
    (seconds of data), extracts the requested feature per segment,
    tests whether the per-segment values show a statistically
    significant trend (slope p < 0.05), and detects the first segment
    AFTER the baseline window (first half of the series) whose value
    exceeds baseline mean + onset_threshold_sigma standard deviations.
    Onset inside the baseline window cannot be detected (the baseline
    defines "normal"). Requires the signal loaded via load_signal()
    first; the sampling rate comes from the stored signal metadata.

    This is a SCREENING tool, not a prognosis: a trend inside seconds
    of signal describes that recording, not how long the machine will
    live, and 'stable' means only that no significant slope was found,
    not that the recording is stationary. For Remaining Useful Life,
    collect repeated measurements over days/weeks (one recording per
    session) and pass them to estimate_rul — this tool returns the
    per-segment feature series so each recording can be reduced to one
    measurement point.

    Args:
        ctx: MCP context. Unused — see this module's docstring on logging.
        signal_id: ID of the stored signal (from load_signal).
        feature_name: Time-domain feature to analyze (default: "rms").
        segment_duration: Duration of each segment in seconds. A call can
            use at most 20000 segments. One that needs more is refused, and
            the message names a segment_duration that fits.
        overlap_ratio: Overlap between segments, from 0 to 0.9
            (default: 0.5).
        onset_threshold_sigma: Baseline standard deviations above the
            baseline mean that trigger onset detection, a finite number
            greater than 0 (default: 3.0).

    Returns:
        TrendAnalysisResult with slope, direction (p-value based),
        fit quality, the (truncated) per-segment feature series, and
        the onset-detection outcome (onset_detected,
        onset_segment_index, onset_time_s, baseline_segments).

    Raises:
        ValueError: If overlap_ratio or onset_threshold_sigma is out of
            bounds, the signal_id is not loaded, the stored signal has no
            sampling rate, or the settings need more than
            MAX_TREND_SEGMENTS segments.
    """
    if not 0.0 <= overlap_ratio <= MAX_OVERLAP_RATIO:
        raise ValueError(
            f"overlap_ratio must be from 0 to {MAX_OVERLAP_RATIO:g}, got "
            f"{overlap_ratio!r}. Above {MAX_OVERLAP_RATIO:g}, successive segments "
            "are nearly identical and the computation multiplies; use the default "
            f"0.5 or a value from 0 to {MAX_OVERLAP_RATIO:g}."
        )
    validate_positive_finite(
        onset_threshold_sigma,
        name="onset_threshold_sigma",
        remedy=(
            "pass the number of baseline standard deviations above the baseline "
            "mean that marks an onset, for example the default 3.0"
        ),
    )
    signal_data, info = resolve_signal(signal_id)
    sr = info.sampling_rate
    # Counted, not cut: a refused call allocates no segment and computes
    # no feature.
    count = _segment_count(
        len(signal_data), *_segment_geometry(sr, segment_duration, overlap_ratio)
    )
    if count > MAX_TREND_SEGMENTS:
        fits = _fitting_segment_duration(len(signal_data), sr, overlap_ratio)
        # A smaller overlap_ratio is suggested only when there is overlap to
        # reduce: at zero it cannot lower the count.
        other = ", or a smaller overlap_ratio" if overlap_ratio > 0 else ""
        raise ValueError(
            f"These settings cut '{signal_id}' into {count} segments; the limit is "
            f"{MAX_TREND_SEGMENTS}. Use segment_duration={fits:g} or longer{other}."
        )
    logger.info(
        f"Screening within-recording trend of '{feature_name}' in " f"'{signal_id}' ..."
    )

    feature_series, segment_times = _extract_feature_series(
        signal_data,
        feature_name,
        sr,
        segment_duration,
        overlap_ratio,
    )
    logger.info(f"Extracted {len(feature_series)} segments, fitting trend ...")

    trend = analyze_trend(feature_series, timestamps=segment_times)
    series_out, times_out, truncated = _truncate_series(feature_series, segment_times)

    # Onset detection (merged detect_signal_degradation_onset): scan only
    # AFTER the baseline window — the baseline defines "normal".
    onset_index = detect_degradation_onset(feature_series, onset_threshold_sigma)
    onset_time_s = (
        round(segment_times[onset_index], 4) if onset_index is not None else None
    )

    return TrendAnalysisResult(
        feature_name=feature_name,
        slope=trend["slope"],
        intercept=trend["intercept"],
        r_squared=trend["r_squared"],
        trend_direction=trend["trend_direction"],
        p_value=trend["p_value"],
        num_segments=len(feature_series),
        analysis_scope="within_recording_screening",
        feature_series=series_out,
        segment_times_s=times_out,
        series_truncated=truncated,
        onset_detected=onset_index is not None,
        onset_segment_index=onset_index,
        onset_time_s=onset_time_s,
        onset_threshold_sigma=onset_threshold_sigma,
        baseline_segments=len(feature_series) // 2,
    )


async def forecast_asset_indicator(
    ctx: Context,
    observed_at: list[str],
    values: list[Optional[float]],
    indicator: str,
    unit: str,
    resolution: str,
    horizon_steps: int,
    backend: ForecastBackend = "naive",
    aggregation: ForecastAggregation = "mean",
    season_length_steps: Optional[int] = None,
) -> IndicatorForecastResult:
    """Project one condition indicator's future values from its own history.

    Takes an indicator series the caller already has, for example velocity
    RMS from a data collector or a bearing temperature exported from a
    historian, and projects it forward on a regular UTC grid with a
    statistical reference method or, where an operator has installed it,
    the Chronos-2 forecasting model, returning P10, P50 and P90 per step. It
    reads nothing the server holds, no signal_id and no asset history: only
    the series passed in the call. The result is a projection of the
    indicator, not a fault detection, a failure probability or a
    remaining-useful-life estimate. Do not pass its values to estimate_rul
    or assess_severity.

    Args:
        ctx: MCP context. Unused: see this module's docstring on logging.
        observed_at: ISO 8601 instants, one per value, each with 'Z' or a
            UTC offset (for example '2026-10-24T08:00:00Z'), strictly
            increasing; at most 2048. An instant before 1971 or more than
            one day after the server clock is refused. A missing
            observation is expressed by omitting its instant and its value,
            never by null, zero or an interpolated value.
        values: The indicator's measured values, one finite number per
            instant. The schema accepts null only so that the server can
            refuse it with an explanation.
        indicator: What the values measure, for example 'velocity RMS'.
        unit: The unit recorded at the source, for example 'mm/s' or
            'degC'. Never inferred: ask the user when it is unknown.
        resolution: Grid step of at most 30 days, a whole number followed
            by s, min, h, d or w, for example '10min' or '1h'. Bins are
            aligned to the Unix epoch in UTC, so '1d' bins are UTC days and
            '1w' bins start on Thursdays; the series may span at most
            100000 bins.
        horizon_steps: Steps to project, 1 to 256. A horizon longer than
            30 days is refused as a call error; a horizon longer than the
            observed history span (last instant minus first instant)
            returns insufficient_history with the largest supported
            horizon.
        backend: 'naive' (default; repeats the last observed bin),
            'seasonal_naive' (repeats the same phase of the declared season)
            or 'chronos2' (the optional Chronos-2 model; available only where
            an operator has installed and configured it, otherwise refused
            with a remedy). With 'chronos2' the history needs at least 64
            observed bins within its most recent 2,048 bins, horizon_steps is
            at most 144, older bins are not used by the model, and the result
            carries the reference backend's P10, P50 and P90 at the
            forecast's anchor steps; season_length_steps, when given, selects
            the seasonal_naive reference. The first 'chronos2' call in a
            server process may be refused while the model loads; call again
            as the refusal says.
        aggregation: How several values in one bin combine: 'mean'
            (default), 'median', 'max' or 'last'.
        season_length_steps: Season in grid steps as the user states it,
            required for 'seasonal_naive' (for example 24 when the user
            says the pattern repeats daily at '1h') and never inferred;
            omit it for 'naive'.

    Returns:
        IndicatorForecastResult with status 'forecast' (quantiles per step,
        anchor steps with absolute times, warnings, history counts,
        provenance and fixed interpretation texts) or
        'insufficient_history' (reason_code, available and required
        amounts, max_supported_horizon_steps and a remedy). Quote
        interpretation, method_note and interval_note when reporting a
        projection. The history needs at least 10 difference pairs;
        seasonal naive also needs two full seasons. With 'chronos2', a call
        whose reference cannot be computed is refused rather than answered
        without its reference anchors. A call whose band is too
        narrow to report at the level of its values is refused, with a
        remedy. A forecast result exceeding the server's conservative
        32,000-byte serialized-output limit is refused. When possible, the
        refusal suggests a shorter horizon that has been recomputed and
        checked to fit.
    """
    from .. import __version__  # lazy: the package imports this module

    now = datetime.now(timezone.utc)

    async def project(steps: int) -> IndicatorForecastResult:
        call: dict[str, Any] = dict(
            observed_at=observed_at,
            values=values,
            indicator=indicator,
            unit=unit,
            resolution=resolution,
            horizon_steps=steps,
            aggregation=aggregation,
            season_length_steps=season_length_steps,
            now=now,
            server_version=__version__,
        )
        if backend == "chronos2":
            # The model runs in the backend's own worker thread; awaiting it
            # keeps the event loop free for every other call.
            payload = await forecast_indicator_chronos2(**call)
        else:
            payload = forecast_indicator(backend=backend, **call)
        return IndicatorForecastResult.model_validate(payload)

    result = await project(horizon_steps)
    await _refuse_oversized_result(result, horizon_steps, project)
    return result


#: Room for the server metadata newer protocol versions add to a tool result:
#: from the 2026-07-28 handshake on, a ``_meta`` serverInfo block naming the
#: server and its version (about 92 bytes for this server). Counted so that no
#: protocol version receives a result above the budget.
RESULT_METADATA_ALLOWANCE = 256

#: Room kept when naming a shorter horizon, for what a later call of the same
#: request adds as the server clock moves on: a stale_history warning in its
#: longest form and longer step counts (at most 470 bytes measured, even 900
#: years later at a one-second grid). Without it the named horizon, which sits
#: within one step of the budget, would be refused again once a bin boundary
#: passes.
RETRY_RESERVE = 512


@lru_cache(maxsize=1)
def _forecast_tool() -> Tool:
    """The forecast tool as MCPServer registers it, for its result conversion."""
    return Tool.from_function(forecast_asset_indicator)


def call_tool_result_bytes(result: IndicatorForecastResult) -> int:
    """Bytes of the CallToolResult that MCPServer builds for this result.

    The installed SDK's own conversion builds it: the structured content and
    a JSON text copy, indented up to mcp 2.3 and compact from 2.4.0. The SDK
    then writes it, without null fields, in two encodings: pydantic's on
    stdio, SSE and the legacy HTTP transport, and the standard library's on
    the modern HTTP transport, which escapes every non-ASCII character and
    writes floats in Python's form. The larger of the two is returned.
    """
    call = _forecast_tool().fn_metadata.convert_result(result)
    pydantic_form = call.model_dump_json(by_alias=True, exclude_none=True)
    stdlib_form = json.dumps(
        call.model_dump(mode="json", by_alias=True, exclude_none=True),
        separators=(",", ":"),
    )
    return max(len(pydantic_form.encode()), len(stdlib_form.encode()))


def client_result_bytes(result: IndicatorForecastResult) -> int:
    """Most bytes a client receives for this result, on any protocol version.

    The CallToolResult plus RESULT_METADATA_ALLOWANCE. The JSON-RPC envelope
    around it, whose size depends on the client's request id, is not counted.
    """
    return call_tool_result_bytes(result) + RESULT_METADATA_ALLOWANCE


async def _refuse_oversized_result(
    result: IndicatorForecastResult,
    horizon_steps: int,
    project: Callable[[int], Awaitable[IndicatorForecastResult]],
) -> None:
    """Refuse a result over MAX_RESULT_BYTES, naming a horizon checked to fit.

    The shorter horizon is found by recomputing and measuring the result for
    each candidate, so the one named has itself been measured, with
    RETRY_RESERVE to spare; nothing is shortened or dropped from the
    requested result to make it fit. Every candidate is a forecast: a shorter
    horizon passes the sufficiency and precision checks the requested one
    passed. With the chronos2 backend each candidate is a new inference in
    the backend's worker, awaited without blocking the event loop.

    The binary search finds the longest horizon that fits only when the size
    grows with the horizon, which is not guaranteed: the isolated_origin
    warning is carried only up to the number of empty bins before the last
    observed bin, the stale_history text is longer while every projected step
    is past, and the anchors move with the horizon. The size can fall across
    such a horizon, so the horizon named is checked to fit but can be a few
    steps shorter than the longest that does; the refusal never claims it is
    the longest. For the same reason, when none of the horizons the search
    measured fits, a horizon it skipped still can, so that refusal says only
    that no shorter horizon was verified to fit.

    Raises:
        InvalidInputError: When the result exceeds the budget.
    """
    budget = indicator_forecast.MAX_RESULT_BYTES
    size = client_result_bytes(result)
    if size <= budget:
        return
    fit: Optional[tuple[int, int]] = None
    low, high = 1, horizon_steps - 1
    while low <= high:
        steps = (low + high) // 2
        steps_size = client_result_bytes(await project(steps))
        if steps_size <= budget - RETRY_RESERVE:
            fit, low = (steps, steps_size), steps + 1
        else:
            high = steps - 1
    problem = (
        f"The result for horizon_steps {horizon_steps} has a conservative "
        f"serialized size of {size:,} bytes, over the server's {budget:,}-byte "
        f"output-size limit. The size is an upper bound for the result across "
        f"the serializations the server supports, so a particular transport may "
        f"carry fewer bytes for it. Its size depends on the number of forecast "
        f"steps, the digits needed to represent the quantile bands, and the length "
        f"of the indicator and unit labels repeated in the response."
    )
    kept = (
        "No quantile values are truncated, further rounded or omitted to fit "
        "the limit."
    )
    if fit is None:
        raise InvalidInputError(
            f"{problem} No shorter horizon was verified to fit within the "
            f"output-size limit for these inputs. If the indicator or unit labels "
            f"are long, shorten them before retrying. {kept}"
        )
    raise InvalidInputError(
        f"{problem} Call again with horizon_steps of {fit[0]}: that result was "
        f"recomputed and checked to fit, at a conservative size of {fit[1]:,} "
        f"bytes. {kept}"
    )


def register(mcp: MCPServer) -> None:
    """Register prognostics MCP tools on *mcp*."""
    mcp.tool()(refusal_boundary(estimate_rul))
    mcp.tool()(refusal_boundary(analyze_signal_trend))
    mcp.tool()(refusal_boundary(forecast_asset_indicator))
