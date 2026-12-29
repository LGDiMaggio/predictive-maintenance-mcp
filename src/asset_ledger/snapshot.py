"""
ISO 13374 Block 3 — State Detection (asset ledger: derived health snapshot).

A health snapshot is the DERIVED view of one measurement: time-domain
indicators, the amplitude at the shaft frequency (1x), the bearing evidence
at the expected fault frequencies and the ISO 20816-3 severity, computed
from the signal, the declared measurement identity and the declared context
of the measurement point. It is composed from the pure engines of the
codebase (never from the diagnosis pipeline, which runs an unversioned
anomaly model and writes work-order prose) and it is PARTIAL whenever the
context is: every absent block carries a ``{reason, remedy}`` entry under
``missing`` instead of a silent default.

Lineage. Two snapshots are comparable only when their ``processing_id`` is
identical: ``health_snapshot/<ALGORITHM_VERSION>+<hash of the policy
parameters>``. ``ALGORITHM_VERSION`` is bumped BY HAND whenever a change
along the indicator paths (``signal_processing/features.py``,
``signal_processing/spectral.py``, ``diagnostics/bearing_analyzer.py``,
``diagnostics/bearing_evidence.py``, ``diagnostics/iso20816.py``) can
change the numbers; the golden tripwire
``tests/fixtures/asset_snapshot_golden.json`` goes red on such a change
without a bump. Data-dependent values (the envelope band resolved from the
sampling rate, the number of samples) live in the informative ``effective``
block, outside the key, so lineages never fragment by file. Package and
library versions are provenance, not key. The two keys
``envelope_line_amplitude`` and ``envelope_line_reading`` of a bearing label
were added without a version step, because no number recorded before
changes: a snapshot recorded before them simply does not hold them, and
since a snapshot id is never written twice an earlier measurement keeps that
snapshot without them. A further snapshot of an earlier measurement holds
them like any new snapshot: re-processing writes one when the measurement
has none for the current lineage and the current declared context (after a
change of that context, for instance), and so does a load with a corrected
declaration. The earlier snapshot stays. A 1x amplitude that no bin of the
spectrum covers is an absent block, also without a version step, because no
measured number changes: a snapshot recorded before holds it as amplitude 0.0
with ``bins_searched`` 0, which :func:`unread_one_x_reason` recognises.

Context digest. ``context_digest`` hashes the RESOLVED inputs of the
snapshot (rpm and its source, bearing or fault orders, machine group and
support, power, unit, raw format, sampling rate, direction): correcting the
rpm in the companion yields a new snapshot, re-declaring the point with a
different note does not.

Pure module: numpy, the signal-processing and diagnostics engines, the
measurement vocabularies and the shared signal validator only. No
repository, no ``models.py``, no MCP, no file I/O, no randomness, no wall
clock (the platform provenance is overridable for tests).
"""

import hashlib
import json
import logging
import math
import platform
from typing import Any, Callable, Mapping, NamedTuple, Optional, Sequence, Union

import numpy as np
import scipy

from ..diagnostics.bearing_analyzer import check_all_bearing_faults, check_frequency_set
from ..diagnostics.bearing_catalog import compute_fault_frequencies
from ..diagnostics.bearing_evidence import (
    CHECK_FALSE_ALARM_PROBABILITY,
    CORROBORATION_FALSE_ALARM_PROBABILITY,
    CORROBORATION_RULE_ANY_LINE,
    Hypothesis,
    validate_corroboration_rule,
)
from ..diagnostics.iso20816 import assess_severity_raw
from ..signal_acquisition.import_config import is_raw_declaration
from ..signal_acquisition.measurement import VALID_DIRECTIONS
from ..signal_processing.features import extract_time_domain_features
from ..signal_processing.spectral import (
    HANN_WINDOW,
    LINE_INTERPOLATED,
    amplitude_near_frequency,
    amplitude_spectrum,
    envelope_amplitude_scale,
    envelope_spectrum_arrays,
    estimate_lines,
    resolve_envelope_band,
    select_leading_segment,
)
from ..signal_validation import (
    InvalidInputError,
    validate_finite_samples,
    validate_sampling_rate,
)

__all__ = [
    "ALGORITHM_VERSION",
    "PROCESSING_FAMILY",
    "BEARING_LABELS",
    "SNAPSHOT_PROVENANCE_KEYS",
    "SNAPSHOT_BLOCKS",
    "ENVELOPE_BAND_DEFAULT",
    "SnapshotPolicy",
    "policy_params",
    "processing_id",
    "resolve_context",
    "context_digest",
    "collect_provenance",
    "expected_frequencies",
    "compute_health_snapshot",
    "snapshot_id",
    "VIEW_BLOCKER_CODES",
    "recorded_locations",
    "snapshot_blocker",
]

logger = logging.getLogger(__name__)

#: Hand-bumped whenever the numbers of ANY snapshot block can change
#: (see the module docstring). Part of ``processing_id``. History:
#: 1, the tolerance match of the bearing fault frequencies; 2, the
#: significance-tested bearing evidence of ``diagnostics.bearing_evidence``,
#: with the rolling element tested at 2 x BSF.
ALGORITHM_VERSION = 2

#: Prefix of every ``processing_id`` emitted by this module.
PROCESSING_FAMILY = "health_snapshot"

#: Bearing fault labels of the catalog route, in canonical order.
BEARING_LABELS: tuple[str, ...] = ("BPFO", "BPFI", "BSF", "FTF")

#: Keys of the provenance block: what the numbers were computed with. The
#: relevant subset of ``benchmarks/cwru/runner.py::PROVENANCE_KEYS`` (no
#: ``date``, no ``git_describe``: a snapshot is timestamped by the ledger
#: event that records it, and the code is versioned by ``pipeline_version``).
SNAPSHOT_PROVENANCE_KEYS: frozenset[str] = frozenset(
    {"platform", "python_version", "numpy_version", "scipy_version", "pipeline_version"}
)

#: The optional blocks; each one absent has an entry in ``missing``.
SNAPSHOT_BLOCKS: tuple[str, ...] = ("one_x", "bearing", "iso")

#: Policy value meaning "the fs-aware default band of
#: :func:`~..signal_processing.spectral.resolve_envelope_band`".
ENVELOPE_BAND_DEFAULT = "default"

#: The ``envelope_line_reading`` of a line amplitude that was interpolated
#: between frequency bins. Any other reading holds the amplitude of the
#: largest bin, which for a single line can be up to 15 % below the line;
#: a tested window that holds no bin has no reading and amplitude 0.
ENVELOPE_LINE_INTERPOLATED = LINE_INTERPOLATED

#: Length of every identifier derived here: the first 16 hex of a SHA-256.
_ID_HEX_CHARS = 16

#: Remedy shared by the blocks that need a shaft speed.
_RPM_REMEDY = (
    'declare "rpm" in the "measurement" object of the companion and re-load the '
    "file, or declare nominal_rpm for the measurement point via "
    "declare_measurement_point and re-process"
)

#: Remedy of a 1x amplitude that no bin of the spectrum covers.
_UNREAD_ONE_X_REMEDY = (
    "check the declared shaft speed and the sampling rate, which must be above "
    "twice the shaft frequency; if both are right, analyze_fft with a longer "
    "segment_duration can read the line when the recording is longer than one "
    "second, but the asset history does not store that value: re-loading or "
    "re-processing does not add it"
)

#: Remedy for a computed fault frequency the analyzers refuse, keyed by where
#: the shaft speed came from. Re-processing reuses the recorded declaration,
#: so a speed from the companion is corrected only by re-loading the file.
_FAULT_FREQUENCY_REMEDY = {
    "measurement": (
        'check that "rpm" in the "measurement" object of the companion is the '
        "measured shaft speed in revolutions per minute and re-load the file, "
        "and that the point's bearing_id or fault_orders is right "
        "(declare_measurement_point)"
    ),
    "point": (
        "check that the point's nominal_rpm is the measured shaft speed in "
        "revolutions per minute and that its bearing_id or fault_orders is "
        "right, then re-declare it via declare_measurement_point and re-process"
    ),
}


class SnapshotPolicy(NamedTuple):
    """Parameters that DEFINE the snapshot algorithm (the lineage key).

    Only what changes the numbers independently of the data belongs here;
    values resolved from the signal (band edges from fs, sample counts) are
    reported in the snapshot's ``effective`` block instead. The false-alarm
    probabilities of the bearing line test are fixed by
    ``diagnostics.bearing_evidence``, not set here; :func:`policy_params`
    records them, so they enter the lineage key too.

    Attributes:
        tolerance_pct: Frequency tolerance (percent) of the bearing fault
            matching and of the envelope-amplitude window per label.
        num_harmonics: Harmonics (2x, 3x, ...) checked per fault label.
        envelope_band_policy: ``"default"`` for the fs-aware default band,
            or an explicit ``(low_hz, high_hz)`` tuple honoured verbatim.
        fft_segment_s: Leading segment (seconds) the 1x amplitude spectrum
            is computed on, or ``None`` for the whole signal.
        one_x_tolerance_pct: Half-width (percent of the shaft frequency) of
            the window the 1x amplitude is searched in.
        corroboration_rule: The bearing corroboration rule: the released
            ``any_line``, or the experimental ``controlled_union_v1``, which
            forms a lineage of its own that no assessment of the released
            rule reads. A server older than this option does not know the
            rule and can select a lineage of it as the most recent one, so
            keep snapshots of this rule out of any ledger such a server reads.
    """

    tolerance_pct: float = 5.0
    num_harmonics: int = 3
    envelope_band_policy: Union[str, tuple[float, float]] = ENVELOPE_BAND_DEFAULT
    fft_segment_s: Optional[float] = 1.0
    one_x_tolerance_pct: float = 5.0
    corroboration_rule: str = CORROBORATION_RULE_ANY_LINE


def _canonical_json(payload: Any) -> str:
    """Canonical JSON: sorted keys, compact, ASCII, no NaN/Infinity."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=True,
    )


def _short_digest(payload: Any) -> str:
    """First 16 hex digits of the SHA-256 of the canonical JSON of *payload*."""
    encoded = _canonical_json(payload).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()[:_ID_HEX_CHARS]


def _positive_number(name: str, value: object) -> float:
    """Return *value* as a float, refusing bools, non-numbers, NaN, <= 0."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}.")
    return float(value)


def _finite_or_none(value: float) -> Optional[float]:
    """JSON cannot carry NaN or Infinity: a non-finite indicator becomes None."""
    number = float(value)
    return number if math.isfinite(number) else None


def policy_params(policy: SnapshotPolicy) -> dict[str, Any]:
    """Validate *policy* and return its canonical, JSON-ready parameters.

    The returned dict is what ``processing_id`` hashes and what the
    snapshot records under ``processing.params``; every value has one
    canonical representation (floats for the percentages, the segment and
    the probabilities, an int for the harmonics, ``"default"`` or
    ``[low, high]`` for the band), so equal policies always hash equal. It
    adds the bearing line test's two false-alarm probabilities, per check
    and per corroborating line, which the evidence module fixes. The released
    corroboration rule adds no key, so every recorded ``processing_id`` stays
    current; another rule is named, which gives it its own lineage.

    Raises:
        ValueError: If *policy* is not a :class:`SnapshotPolicy` or one of
            its fields is out of range.
    """
    if not isinstance(policy, SnapshotPolicy):
        raise ValueError(
            f"policy must be a SnapshotPolicy, got {type(policy).__name__}."
        )
    harmonics = policy.num_harmonics
    if isinstance(harmonics, bool) or not isinstance(harmonics, int) or harmonics < 0:
        raise ValueError(
            f"num_harmonics must be a non-negative integer, got {harmonics!r}."
        )
    band = policy.envelope_band_policy
    band_param: Union[str, list[float]]
    if isinstance(band, str):
        if band != ENVELOPE_BAND_DEFAULT:
            raise ValueError(
                f"envelope_band_policy must be {ENVELOPE_BAND_DEFAULT!r} or an "
                f"explicit (low_hz, high_hz) tuple, got {band!r}."
            )
        band_param = ENVELOPE_BAND_DEFAULT
    else:
        if not isinstance(band, (tuple, list)) or len(band) != 2:
            raise ValueError(
                f"envelope_band_policy must be {ENVELOPE_BAND_DEFAULT!r} or an "
                f"explicit (low_hz, high_hz) tuple, got {band!r}."
            )
        low = _positive_number("envelope_band_policy low edge", band[0])
        high = _positive_number("envelope_band_policy high edge", band[1])
        if high <= low:
            raise ValueError(
                f"envelope_band_policy high edge {high:g} Hz must exceed the low "
                f"edge {low:g} Hz."
            )
        band_param = [low, high]
    segment = policy.fft_segment_s
    segment_param = (
        None if segment is None else _positive_number("fft_segment_s", segment)
    )
    validate_corroboration_rule(policy.corroboration_rule)
    params: dict[str, Any] = {
        "tolerance_pct": _positive_number("tolerance_pct", policy.tolerance_pct),
        "num_harmonics": harmonics,
        "envelope_band_policy": band_param,
        "fft_segment_s": segment_param,
        "one_x_tolerance_pct": _positive_number(
            "one_x_tolerance_pct", policy.one_x_tolerance_pct
        ),
        "false_alarm_probability_per_check": float(CHECK_FALSE_ALARM_PROBABILITY),
        "false_alarm_probability_per_corroborating_line": float(
            CORROBORATION_FALSE_ALARM_PROBABILITY
        ),
    }
    if policy.corroboration_rule != CORROBORATION_RULE_ANY_LINE:
        params["corroboration_rule"] = policy.corroboration_rule
    return params


def processing_id(policy: Optional[SnapshotPolicy] = None) -> str:
    """Lineage key: ``health_snapshot/<ALGORITHM_VERSION>+<policy hash>``.

    Args:
        policy: The snapshot policy; ``None`` means the defaults (resolved
            at call time, so a changed default changes the id).

    Returns:
        The processing id string. Snapshots are comparable only when their
        ids are identical.
    """
    resolved = SnapshotPolicy() if policy is None else policy
    return f"{PROCESSING_FAMILY}/{ALGORITHM_VERSION}+{_short_digest(policy_params(resolved))}"


def _normalize_fault_orders(value: object) -> Optional[dict[str, float]]:
    """Canonical ``{label: order}`` of a declared fault-order mapping.

    Orders are multiples of the shaft frequency (BPFO of a 6205 is about
    3.58), so they scale with the rpm of every measurement. ``None`` and an
    empty mapping both mean "not declared".

    Raises:
        ValueError: If *value* is not a mapping of non-empty string labels
            to positive finite numbers.
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(
            f"fault_orders must be a mapping {{label: order}} such as "
            f"{{'BPFO': 3.58}}, got {type(value).__name__}."
        )
    if not value:
        return None
    orders: dict[str, float] = {}
    for label, order in value.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError(
                f"fault_orders label {label!r} must be a non-empty string."
            )
        orders[label] = _positive_number(f"fault_orders[{label!r}]", order)
    return orders


def resolve_context(
    declaration: Mapping[str, Any], point: Optional[Mapping[str, Any]]
) -> dict[str, Any]:
    """Resolve the diagnostic context of one measurement.

    Precedence (the plan's "parametri diagnostici"): the measurement
    declaration wins for the rpm, the measurement point supplies the
    nominal rpm as fallback and everything mechanical (bearing designation
    or fault orders, machine group, support type, rated power); the unit is
    the DECLARED one, never guessed; nothing here has a silent default.

    Args:
        declaration: Effective declaration of the measurement: the
            normalized identity block (``rpm``, ``direction``, ...) plus
            ``signal_unit``, ``sampling_rate`` and ``raw_format`` as stored
            on the signal. Absent keys read as "not declared".
        point: Latest declaration of the measurement point (``nominal_rpm``,
            ``bearing_id``, ``fault_orders``, ``machine_group``,
            ``support_type``, ``machine_power_kw``, ...), or ``None`` when
            the point was never declared.

    Returns:
        Dict with ``rpm`` (float or None), ``rpm_source``
        (``"measurement"``, ``"point"`` or None), ``bearing_id``,
        ``fault_orders`` (canonical mapping or None), ``machine_group``,
        ``support_type``, ``machine_power_kw``, ``signal_unit`` and
        ``direction``.

    Raises:
        ValueError: If a declared value is malformed (non-positive rpm, a
            direction outside the vocabulary, a bad fault-order mapping):
            these are caller bugs, since every declaration was validated at
            its own boundary before reaching the ledger.
    """
    point_ctx: Mapping[str, Any] = point if point is not None else {}

    rpm: Optional[float]
    rpm_source: Optional[str]
    if declaration.get("rpm") is not None:
        rpm, rpm_source = _positive_number("rpm", declaration["rpm"]), "measurement"
    elif point_ctx.get("nominal_rpm") is not None:
        rpm = _positive_number("nominal_rpm", point_ctx["nominal_rpm"])
        rpm_source = "point"
    else:
        rpm, rpm_source = None, None

    direction = declaration.get("direction")
    if direction is not None and direction not in VALID_DIRECTIONS:
        raise ValueError(
            f"direction {direction!r} is outside the declared vocabulary "
            f"{list(VALID_DIRECTIONS)}; normalize it at the declaration boundary."
        )

    bearing_id = point_ctx.get("bearing_id")
    if bearing_id is not None and (not isinstance(bearing_id, str) or not bearing_id):
        raise ValueError(f"bearing_id must be a non-empty string, got {bearing_id!r}.")

    power = point_ctx.get("machine_power_kw")
    return {
        "rpm": rpm,
        "rpm_source": rpm_source,
        "bearing_id": bearing_id,
        "fault_orders": _normalize_fault_orders(point_ctx.get("fault_orders")),
        "machine_group": point_ctx.get("machine_group"),
        "support_type": point_ctx.get("support_type"),
        "machine_power_kw": None if power is None else float(power),
        "signal_unit": declaration.get("signal_unit"),
        "direction": direction,
    }


def context_digest(context: Mapping[str, Any], declaration: Mapping[str, Any]) -> str:
    """Short hash of the RESOLVED inputs the snapshot numbers depend on.

    Rpm value and source, bearing designation or fault orders, machine
    group, support type, rated power, declared unit, effective raw format,
    sampling rate and direction. A point re-declared with only a different
    note keeps the digest; an rpm corrected in the companion changes it.

    Args:
        context: Output of :func:`resolve_context`.
        declaration: The effective declaration (read for ``raw_format`` and
            ``sampling_rate``).

    Returns:
        16 lowercase hex characters.
    """
    sampling_rate = declaration.get("sampling_rate")
    payload = {
        "rpm": context.get("rpm"),
        "rpm_source": context.get("rpm_source"),
        "bearing_id": context.get("bearing_id"),
        "fault_orders": context.get("fault_orders"),
        "machine_group": context.get("machine_group"),
        "support_type": context.get("support_type"),
        "machine_power_kw": context.get("machine_power_kw"),
        "signal_unit": context.get("signal_unit"),
        "raw_format": declaration.get("raw_format"),
        "sampling_rate": None if sampling_rate is None else float(sampling_rate),
        "direction": context.get("direction"),
    }
    import_format = declaration.get("import_format")
    if import_format is not None:
        # Only an imported channel carries it, so every other digest is
        # unchanged; its samples digest makes a corrected sensitivity a new
        # context.
        payload["import_format"] = import_format
    return _short_digest(payload)


def _package_version() -> str:
    """The server version, imported lazily (see ``advisory._build_provenance``:
    the package ``__init__`` imports the server, which imports this chain)."""
    from .. import __version__

    return str(__version__)


def collect_provenance(overrides: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """Collect what the snapshot was computed with, deterministically overridable.

    Mirrors ``benchmarks/cwru/runner.py::collect_provenance``: every value
    that varies between machines is produced lazily and can be pinned, so
    golden tests never depend on the host. Provenance is recorded, never
    part of the lineage key.

    Args:
        overrides: Values to use verbatim; keys must be a subset of
            :data:`SNAPSHOT_PROVENANCE_KEYS`.

    Returns:
        A dict with exactly :data:`SNAPSHOT_PROVENANCE_KEYS`.

    Raises:
        ValueError: On an unknown override key (fail closed: a misspelled
            override silently ignored would leave a varying value in a
            fixture a test believed pinned).
    """
    resolved = dict(overrides or {})
    unknown = sorted(set(resolved) - SNAPSHOT_PROVENANCE_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown provenance override key(s) {unknown} — valid keys are "
            f"{sorted(SNAPSHOT_PROVENANCE_KEYS)}. Fix the caller."
        )
    producers: dict[str, Callable[[], str]] = {
        "platform": platform.platform,
        "python_version": platform.python_version,
        "numpy_version": lambda: str(np.__version__),
        "scipy_version": lambda: str(scipy.__version__),
        "pipeline_version": _package_version,
    }
    return {
        key: str(resolved[key]) if key in resolved else producer()
        for key, producer in producers.items()
    }


def expected_frequencies(
    rpm: float,
    *,
    bearing_id: Optional[str] = None,
    fault_orders: Optional[Mapping[str, float]] = None,
) -> dict[str, Any]:
    """Shaft frequency and expected fault frequencies for *rpm*.

    THE single place of the ledger where rpm becomes Hz: the 1x target and
    every bearing frequency. A catalog designation takes precedence and
    goes through :func:`compute_fault_frequencies` (which also returns the
    shaft frequency); declared orders are multiplied by the shaft frequency;
    with neither, only the shaft frequency is returned.

    Args:
        rpm: Resolved shaft speed (rpm), > 0.
        bearing_id: Catalog designation, or ``None``.
        fault_orders: ``{label: order}`` multiples of the shaft frequency,
            used only when *bearing_id* is ``None``.

    Returns:
        Dict with ``shaft_hz``, ``source`` (``"catalog"``,
        ``"fault_orders"`` or ``None``), ``bearing_id`` (catalog route only),
        ``frequencies`` (``{label: hz}`` or ``None``) and ``catalog_source``
        (the catalog entry's citation, catalog route only).

    Raises:
        ValueError: If *bearing_id* is not in the catalog. The declared
            orders are NOT used as a silent fallback: a designation that
            does not resolve is a declaration to fix, not to work around.
    """
    if bearing_id is not None:
        freq_data = compute_fault_frequencies(bearing_id, rpm)
        if freq_data is None:
            raise ValueError(
                f"Bearing '{bearing_id}' not found in the catalog — check the "
                f"designation (search_bearing_catalog) and re-declare the "
                f"measurement point, or declare fault_orders instead of a "
                f"designation."
            )
        return {
            "shaft_hz": float(freq_data["shaft_freq_hz"]),
            "source": "catalog",
            "bearing_id": bearing_id,
            "frequencies": {label: float(freq_data[label]) for label in BEARING_LABELS},
            "catalog_source": (freq_data.get("bearing_info") or {}).get("source"),
        }
    shaft_hz = rpm / 60.0
    if fault_orders:
        return {
            "shaft_hz": shaft_hz,
            "source": "fault_orders",
            "bearing_id": None,
            "frequencies": {
                label: float(order) * shaft_hz for label, order in fault_orders.items()
            },
            "catalog_source": None,
        }
    return {
        "shaft_hz": shaft_hz,
        "source": None,
        "bearing_id": None,
        "frequencies": None,
        "catalog_source": None,
    }


def _missing(reason: str, remedy: str) -> dict[str, str]:
    """A ``missing`` entry (the ``reason``/``remedy`` shape of the ISO refusal)."""
    return {"reason": reason, "remedy": remedy}


def unread_one_x_reason(one_x: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Why a 1x block holds no measured amplitude, or None when it holds one.

    Nothing was read when no bin of the spectrum lies in the window around the
    shaft frequency: ``bins_searched`` is 0, and the amplitude 0.0 beside it is
    not a measurement. An amplitude of 0.0 read from a bin is one.

    Args:
        one_x: The output of :func:`amplitude_near_frequency` for the shaft
            frequency, or the ``one_x`` block of a recorded snapshot; None
            for an absent block, whose reason is in ``missing``.
    """
    if not isinstance(one_x, Mapping) or one_x.get("bins_searched") != 0:
        return None
    return (
        f"1x amplitude not read: no bin of the spectrum lies within "
        f"{one_x['tolerance_pct']:g}% of the shaft frequency "
        f"({one_x['target_hz']:g} Hz)"
    )


def _envelope_line(
    env_freqs: np.ndarray,
    env_mags: np.ndarray,
    num_samples: int,
    fs: float,
    peak_hz: Optional[float],
) -> tuple[float, Optional[str]]:
    """The envelope line at one bin, as an amplitude of the signal.

    The bin is the one :func:`amplitude_near_frequency` found: the strongest
    of the tested window. It is read alone with :func:`estimate_lines`, the
    way the baseline comparison of the bearing check reads a line, so the
    value of a label does not depend on which other labels are tested.

    Args:
        env_freqs: Frequencies of the envelope spectrum (Hz).
        env_mags: Its magnitudes, as :func:`envelope_spectrum_arrays` gives
            them.
        num_samples: Number of samples of the record the spectrum is of.
        fs: Sampling frequency (Hz).
        peak_hz: Frequency of the strongest bin of the tested window, a
            value of *env_freqs* itself, or None when the window holds no
            bin.

    Returns:
        The amplitude of the envelope oscillation in the unit of the signal
        and the estimator's word for the reading (``SpectralLine.status``):
        interpolated between frequency bins when the estimator can, else the
        amplitude of the bin in that unit, for a single line a lower bound.
        ``(0.0, None)`` when the window holds no bin: nothing was read.
    """
    if peak_hz is None:
        return 0.0, None
    peak = int(np.flatnonzero(env_freqs == peak_hz)[0])
    (line,) = estimate_lines(
        env_mags,
        np.asarray([peak], dtype=int),
        num_samples,
        fs / num_samples,
        HANN_WINDOW,
        envelope_amplitude_scale(num_samples),
    )
    return float(line.amplitude), line.status


def _bearing_block(
    signal: np.ndarray,
    fs: float,
    rpm: float,
    targets: Mapping[str, Any],
    band: tuple[float, float],
    policy: SnapshotPolicy,
) -> dict[str, Any]:
    """Bearing evidence per label: analyzer verdict + envelope amplitude.

    The verdict comes from the same analyzers ``check_bearing_faults`` uses
    (catalog route: :func:`check_all_bearing_faults`; declared orders:
    :func:`check_frequency_set`), with the state, line frequency and level
    the evidence layer tested. The envelope amplitude of every label is read
    with :func:`amplitude_near_frequency` at the line tested (2 x BSF for
    the rolling element) in the same window, on the SAME envelope spectrum
    the analyzer tested, so it exists for every label in every snapshot,
    detected or not, and measures the line the state describes. It is the
    largest bin of that window on the scale of the spectrum, which grows
    with the number of samples. Beside it, ``envelope_line_amplitude`` is the
    same bin read as a line (:func:`_envelope_line`): the amplitude of the
    envelope oscillation in the unit of the signal, with
    ``envelope_line_reading`` saying how it was read.

    Raises:
        ValueError: From the analyzers (empty or non-positive frequencies).
            An expected frequency they refuse as not positive and finite
            (one rounded to 0.0 Hz at a fraction of 1 rpm) is an
            ``InvalidInputError``.
    """
    frequencies: Mapping[str, float] = targets["frequencies"]
    if targets["source"] == "catalog":
        summary = check_all_bearing_faults(
            signal,
            fs,
            bearing_id=targets["bearing_id"],
            rpm=rpm,
            tolerance_pct=policy.tolerance_pct,
            envelope_freq_range=band,
            num_harmonics=policy.num_harmonics,
            corroboration_rule=policy.corroboration_rule,
        )
    else:
        summary = check_frequency_set(
            signal,
            fs,
            frequencies=dict(frequencies),
            rpm=rpm,
            tolerance_pct=policy.tolerance_pct,
            envelope_freq_range=band,
            num_harmonics=policy.num_harmonics,
            corroboration_rule=policy.corroboration_rule,
        )

    env_freqs, env_mags = envelope_spectrum_arrays(signal, fs, band)
    labels: dict[str, dict[str, Any]] = {}
    for check in summary["fault_checks"]:
        label = check["fault_type"]
        expected_hz = float(frequencies[label])
        # The unrounded frequency the evidence layer searched around.
        line_hz = Hypothesis(label, expected_hz, check["fault_type_canonical"]).line_hz
        envelope = amplitude_near_frequency(
            env_freqs, env_mags, line_hz, policy.tolerance_pct
        )
        line_amplitude, line_reading = _envelope_line(
            env_freqs, env_mags, int(signal.size), fs, envelope["frequency_hz"]
        )
        labels[label] = {
            "expected_hz": expected_hz,
            "line_frequency_hz": check["line_frequency_hz"],
            "state": check["state"],
            "level_db": check["level_db"],
            "detected": bool(check["detected"]),
            "evidence_strength": check["evidence_strength"],
            "magnitude": check["magnitude"],
            "deviation_pct": check["deviation_pct"],
            "harmonics_detected": [dict(h) for h in check["harmonics_detected"]],
            "envelope_amplitude": float(envelope["amplitude"]),
            "envelope_peak_hz": envelope["frequency_hz"],
            "envelope_line_amplitude": line_amplitude,
            "envelope_line_reading": line_reading,
        }
    return {
        "source": targets["source"],
        "bearing_id": targets["bearing_id"],
        "shaft_hz": float(targets["shaft_hz"]),
        "catalog_source": targets["catalog_source"],
        "labels": labels,
    }


def compute_health_snapshot(
    signal: np.ndarray,
    fs: float,
    *,
    declaration: Mapping[str, Any],
    point: Optional[Mapping[str, Any]] = None,
    policy: Optional[SnapshotPolicy] = None,
    provenance_overrides: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Compute the derived health snapshot of one measurement.

    Composition rules:

    * ``indicators`` always: rms, peak (``max(|max|, |min|)``), crest
      factor and kurtosis from :func:`extract_time_domain_features`, in the
      DECLARED unit (no conversion here; ``unit`` may be ``None``).
    * ``one_x`` only with a resolved rpm and a bin of the spectrum in the
      window: the largest amplitude within
      ``one_x_tolerance_pct`` of the shaft frequency on the amplitude
      spectrum of the leading ``fft_segment_s`` seconds (the same spectrum
      ``analyze_fft`` reports by default, in the same convention: a
      sinusoid of amplitude ``A`` reads about ``0.54 x A``, the Hamming
      coherent gain left uncorrected on purpose so the value equals the
      tool's peak magnitude; only the trend of the number matters).
    * ``bearing`` only with a resolved rpm AND a catalog designation or
      declared fault orders; per label the analyzer verdict plus the
      envelope amplitude at the line tested (twice the ball spin frequency
      for the rolling element): the largest bin of the tested window as the
      envelope spectrum gives it (``envelope_amplitude``, which grows with
      the number of samples) and that bin read as a line
      (``envelope_line_amplitude``, the amplitude of the envelope
      oscillation in the declared unit, with ``envelope_line_reading``).
    * ``iso`` only when the unit, the machine group and the support type
      are all declared, via :func:`assess_severity_raw`; the block records
      the DECLARED direction (never the ``"vertical"`` default of the older
      model).
    * Every absent block has ``missing[block] = {reason, remedy}``; a
      ``ValueError`` of the ISO engine or of the bearing catalog becomes
      such an entry, never an exception.

    Args:
        signal: 1-D waveform (at least 3 samples), in the declared unit.
        fs: Sampling frequency (Hz), the rate the numbers are computed at.
        declaration: Effective declaration of the measurement (see
            :func:`resolve_context`).
        point: Latest declaration of the measurement point, or ``None``.
        policy: Snapshot policy; ``None`` means ``SnapshotPolicy()`` resolved
            at call time (so a changed default is visible to the golden
            tripwire, which a definition-time default would hide).
        provenance_overrides: See :func:`collect_provenance`.

    Returns:
        The snapshot dict (the caller adds ``snapshot_id`` and
        ``measurement_id``)::

            {
              "processing": {"processing_id", "algorithm_version", "params",
                             "effective": {"envelope_band_hz",
                                           "fft_segment_samples",
                                           "num_samples", "sampling_rate"},
                             "provenance"},
              "context_digest": str,
              "context": {...},          # resolve_context output
              "indicators": {"rms", "peak", "crest_factor", "kurtosis", "unit"},
              "one_x": {"target_hz", "amplitude", "frequency_hz",
                        "tolerance_pct", "bins_searched", "unit"} | None,
              "bearing": {"source", "bearing_id", "shaft_hz",
                          "catalog_source", "labels": {label: {...}}} | None,
              "iso": {"velocity_rms_mm_s", "zone", "machine_group",
                      "support_type", "direction", "operating_speed_rpm",
                      "machine_power_kw", "frequency_range",
                      "boundaries"} | None,
              "missing": {block: {"reason", "remedy"}},
            }

    Raises:
        ValueError: If the signal is unusable (shape, length, a NaN,
            infinite or non-numeric sample), *fs* is not a finite number
            above zero, the policy is out of range, or a declared value is
            malformed (see :func:`resolve_context`). These are caller bugs;
            a context that is merely incomplete never raises.
    """
    signal = np.asarray(signal)
    if signal.ndim != 1 or signal.size < 3:
        raise ValueError(
            f"compute_health_snapshot needs a 1-D signal of at least 3 samples, "
            f"got shape {signal.shape}."
        )
    signal = validate_finite_samples(signal, source="compute_health_snapshot signal")
    # Checked, not converted: the numbers are computed at fs exactly as given.
    validate_sampling_rate(fs, name="fs")
    resolved_policy = SnapshotPolicy() if policy is None else policy
    params = policy_params(resolved_policy)
    context = resolve_context(declaration, point)
    digest = context_digest(context, {**declaration, "sampling_rate": float(fs)})
    missing: dict[str, dict[str, str]] = {}

    # Effective (data-dependent) values: informative, outside the lineage key.
    band_policy = params["envelope_band_policy"]
    requested_band = (
        None
        if band_policy == ENVELOPE_BAND_DEFAULT
        else (float(band_policy[0]), float(band_policy[1]))
    )
    band: Optional[tuple[float, float]]
    band_problem: Optional[str] = None
    try:
        band = resolve_envelope_band(fs, requested_band)
    except ValueError as exc:
        band, band_problem = None, str(exc)
    segment = select_leading_segment(signal, fs, resolved_policy.fft_segment_s)
    effective = {
        "envelope_band_hz": None if band is None else [band[0], band[1]],
        "fft_segment_samples": int(len(segment)),
        "num_samples": int(signal.size),
        "sampling_rate": float(fs),
    }

    # Indicators: always, in the declared unit.
    features = extract_time_domain_features(signal)
    unit = context["signal_unit"]
    indicators: dict[str, Any] = {
        "rms": _finite_or_none(features["rms"]),
        "peak": _finite_or_none(max(abs(features["max"]), abs(features["min"]))),
        "crest_factor": _finite_or_none(features["crest_factor"]),
        "kurtosis": _finite_or_none(features["kurtosis"]),
        "unit": unit,
    }

    # 1x and bearing: only with a shaft speed.
    one_x: Optional[dict[str, Any]] = None
    bearing: Optional[dict[str, Any]] = None
    rpm = context["rpm"]
    if rpm is None:
        reason = (
            "rpm not declared: neither the measurement nor the measurement point "
            "declares a shaft speed"
        )
        missing["one_x"] = _missing(reason, _RPM_REMEDY)
        missing["bearing"] = _missing(reason, _RPM_REMEDY)
    else:
        catalog_problem: Optional[str] = None
        try:
            targets = expected_frequencies(
                rpm,
                bearing_id=context["bearing_id"],
                fault_orders=context["fault_orders"],
            )
        except ValueError as exc:
            catalog_problem = str(exc)
            targets = expected_frequencies(rpm)

        freqs, mags = amplitude_spectrum(segment, fs)
        one_x = amplitude_near_frequency(
            freqs, mags, targets["shaft_hz"], resolved_policy.one_x_tolerance_pct
        )
        unread = unread_one_x_reason(one_x)
        if unread is None:
            one_x["unit"] = unit
        else:
            one_x = None
            missing["one_x"] = _missing(unread, _UNREAD_ONE_X_REMEDY)

        if catalog_problem is not None:
            missing["bearing"] = _missing(
                catalog_problem,
                "re-declare the measurement point via declare_measurement_point "
                "with a catalog designation (search_bearing_catalog) or with "
                "fault_orders",
            )
        elif targets["frequencies"] is None:
            missing["bearing"] = _missing(
                "no bearing declared for the measurement point",
                "declare bearing_id (catalog designation) or fault_orders "
                "(BPFO/BPFI/BSF/FTF as multiples of the shaft frequency) via "
                "declare_measurement_point and re-process",
            )
        elif band is None:
            missing["bearing"] = _missing(
                f"envelope band unusable at fs={fs:g} Hz: {band_problem}",
                "re-acquire at a higher sampling rate or set an explicit "
                "envelope_band_policy in the snapshot policy",
            )
        else:
            try:
                bearing = _bearing_block(
                    signal, fs, rpm, targets, band, resolved_policy
                )
            except InvalidInputError as exc:
                # A computed fault frequency the analyzers refuse: the
                # declared speed is as likely the cause as the bearing.
                missing["bearing"] = _missing(
                    str(exc), _FAULT_FREQUENCY_REMEDY[context["rpm_source"]]
                )
            except ValueError as exc:
                missing["bearing"] = _missing(
                    str(exc),
                    "fix the declared bearing_id or fault_orders via "
                    "declare_measurement_point and re-process",
                )

    # ISO severity: only with unit, group and support declared.
    iso: Optional[dict[str, Any]] = None
    group = context["machine_group"]
    support = context["support_type"]
    if unit is None:
        missing["iso"] = _missing(
            "signal unit not declared",
            'declare "signal_unit" in the companion (or load_signal(signal_unit=...)) '
            "and re-load the file",
        )
    elif group is None or support is None:
        missing["iso"] = _missing(
            "machine group / support type not declared for the measurement point",
            "declare machine_group (1 or 2) and support_type ('rigid' or "
            "'flexible') via declare_measurement_point and re-process",
        )
    else:
        try:
            raw = assess_severity_raw(
                signal,
                fs,
                machine_group=group,
                support_type=support,
                signal_unit=unit,
                operating_speed_rpm=rpm,
                machine_power_kw=context["machine_power_kw"],
            )
        except ValueError as exc:
            missing["iso"] = _missing(
                str(exc),
                "re-declare the measurement point via declare_measurement_point "
                "or re-acquire the signal as the reason says",
            )
        else:
            iso = {
                "velocity_rms_mm_s": float(raw["rms_velocity_mm_s"]),
                "zone": raw["zone"],
                "machine_group": raw["machine_group"],
                "support_type": raw["support_type"],
                "direction": context["direction"],
                "operating_speed_rpm": rpm,
                "machine_power_kw": context["machine_power_kw"],
                "frequency_range": raw["frequency_range"],
                "boundaries": dict(raw["boundaries"]),
            }

    if missing:
        logger.debug("Partial health snapshot: missing %s", sorted(missing))

    return {
        "processing": {
            "processing_id": processing_id(resolved_policy),
            "algorithm_version": ALGORITHM_VERSION,
            "params": params,
            "effective": effective,
            "provenance": collect_provenance(provenance_overrides),
        },
        "context_digest": digest,
        "context": context,
        "indicators": indicators,
        "one_x": one_x,
        "bearing": bearing,
        "iso": iso,
        "missing": missing,
    }


def snapshot_id(measurement_id: str, processing_id: str, context_digest: str) -> str:
    """Deterministic identity of a snapshot: measurement, lineage, context.

    Re-processing the same measurement with the same lineage and the same
    resolved context produces the same id, so the ledger absorbs a retry;
    a corrected rpm or a bumped algorithm produces a new one, and the old
    snapshot stays.

    Args:
        measurement_id: The measurement's identity (file bytes + channel).
        processing_id: Output of :func:`processing_id`.
        context_digest: Output of :func:`context_digest`.

    Returns:
        The first 16 hex digits of the SHA-256 of the three joined by ``:``.

    Raises:
        ValueError: If any component is not a non-empty string.
    """
    parts = {
        "measurement_id": measurement_id,
        "processing_id": processing_id,
        "context_digest": context_digest,
    }
    for name, value in parts.items():
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string, got {value!r}.")
    joined = ":".join((measurement_id, processing_id, context_digest)).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()[:_ID_HEX_CHARS]


def recorded_locations(payload: Mapping[str, Any]) -> list[str]:
    """Every location ever declared for a recorded measurement, most recent
    first, without repeats.

    Args:
        payload: The measurement's current ``measurement_recorded`` payload.
    """
    locations = payload.get("locations")
    candidates = (
        [str(item) for item in locations] if isinstance(locations, list) else []
    )
    file_info = payload.get("file")
    if isinstance(file_info, dict) and file_info.get("location") is not None:
        candidates.append(str(file_info["location"]))
    ordered: list[str] = []
    for location in reversed(candidates):
        if location not in ordered:
            ordered.append(location)
    return ordered


#: Reason codes :func:`snapshot_blocker` returns, in the order it checks
#: them: the recorded payload alone shows that no snapshot can be computed.
VIEW_BLOCKER_CODES: tuple[str, ...] = (
    "no_valid_sampling_rate",
    "declaration_unresolvable",
    "raw_format_incomplete",
    "no_file_recorded",
)


def snapshot_blocker(
    payload: Mapping[str, Any],
    point: Optional[Mapping[str, Any]],
    *,
    history: Sequence[Mapping[str, Any]] = (),
) -> Optional[tuple[str, str]]:
    """Why no snapshot can be computed for a recorded measurement, read
    from its recorded payload and its point's declaration alone.

    The checks re-processing and the assessment share, so both agree on
    which stale measurements a re-processing call can act on: a positive
    and finite sampling rate, a declaration that resolves against the
    point, a raw declaration that names ``sample_format``, and a recorded
    location with its content hash. None of them reads a file.

    Args:
        payload: The measurement's current ``measurement_recorded``
            payload (``declaration``, ``file``, ``locations``).
        point: The point's current declaration, or None.
        history: The measurement's recorded payloads, oldest first: a
            declaration without an import interpretation that follows one
            with it (written by a server that predates the import) is not
            reprocessable.

    Returns:
        ``(code, reason)`` with ``code`` in :data:`VIEW_BLOCKER_CODES` for
        the first check that fails, or None when every check passes.
    """
    recorded = payload.get("declaration")
    declaration = dict(recorded) if isinstance(recorded, Mapping) else {}
    rate = declaration.get("sampling_rate")
    if rate is None:
        return ("no_valid_sampling_rate", "sampling_rate not declared")
    try:
        validate_sampling_rate(rate, name="sampling_rate")
    except ValueError:
        return (
            "no_valid_sampling_rate",
            f"sampling_rate {rate!r} is not a positive finite number",
        )
    try:
        context_digest(
            resolve_context(declaration, None if point is None else dict(point)),
            declaration,
        )
    except ValueError as exc:
        return (
            "declaration_unresolvable",
            f"the recorded declaration does not resolve: {exc}",
        )
    try:
        is_raw_declaration(declaration)
    except ValueError as exc:
        return (
            "declaration_unresolvable",
            f"the recorded declaration is refused: {exc}",
        )
    if not isinstance(declaration.get("import_format"), Mapping) and any(
        isinstance(entry, Mapping)
        and isinstance(entry.get("declaration"), Mapping)
        and isinstance(entry["declaration"].get("import_format"), Mapping)
        for entry in history
    ):
        return (
            "declaration_unresolvable",
            "the measurement was imported with its own interpretation, and a "
            "later declaration without it (written by a server that predates "
            "the import) replaced it, so the file is never read with either",
        )
    raw_format = declaration.get("raw_format")
    if isinstance(raw_format, Mapping) and raw_format.get("sample_format") is None:
        return (
            "raw_format_incomplete",
            "recorded raw_format declares no sample_format",
        )
    if not recorded_locations(payload):
        return ("no_file_recorded", "no file location recorded for the measurement")
    file_info = payload.get("file")
    recorded_file = file_info if isinstance(file_info, Mapping) else {}
    if not recorded_file.get("content_sha256"):
        return (
            "no_file_recorded",
            "no content hash recorded: the file cannot be verified",
        )
    return None
