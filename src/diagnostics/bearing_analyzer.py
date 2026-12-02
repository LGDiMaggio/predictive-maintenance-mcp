"""
Bearing fault detection functions.

Tests the envelope spectrum at expected bearing fault frequencies (BPFO,
BPFI, BSF, FTF, or any declared label) with :mod:`.bearing_evidence`, on one
envelope spectrum per check: per-check ``state``, line level and
corroboration, and per-summary ``outcome``, ``candidates`` and
``evidence_policy``. The per-check ``detected``, ``detected_frequency_hz``,
``magnitude``, ``deviation_pct``, ``harmonics_detected`` and
``evidence_strength`` derive from that evidence (a count of corroborating
lines of one spectrum, never a probability). The summary's ``claim``
(:mod:`.bearing_claims`) says what the check may state from that evidence,
and ``most_likely_fault``, ``most_likely_fault_canonical`` and
``overall_assessment`` follow it.
"""

import logging
from typing import Any, Optional

import numpy as np

from .bearing_catalog import compute_fault_frequencies, lookup_bearing
from .bearing_claims import (
    UNKNOWN,
    bearing_claim,
    claim_statement,
    named_candidate,
    validate_acquisition_eligibility,
)
from .bearing_evidence import (
    CORROBORATION_RULE_ANY_LINE,
    Hypothesis,
    evaluate_hypotheses,
)
from ..document_reader import calculate_bearing_frequencies
from ..signal_processing.spectral import (
    envelope_spectrum_arrays,
    resolve_envelope_band,
)
from ..signal_validation import (
    validate_expected_frequencies,
    validate_expected_frequency,
    validate_rpm,
    validate_signal_and_fs,
)

logger = logging.getLogger(__name__)

#: Remedy for an expected frequency the peak check cannot use. On the catalog
#: route the frequency is computed, so a valid speed can still round it to
#: zero (a fraction of 1 rpm) and the remedy points back at the speed.
_PEAK_FREQUENCY_REMEDY = (
    "pass an expected frequency in Hz above zero; when it is computed from the "
    "shaft speed and the bearing geometry, check that rpm is the measured speed "
    "in revolutions per minute and that the geometry is right"
)

#: Canonical fault vocabulary: acronym -> canonical fault type. Arbitrary
#: labels (e.g. "GMF" for a gear-mesh check) have no canonical mapping.
FAULT_TYPE_CANONICAL: dict[str, str] = {
    "BPFO": "outer_race",
    "BPFI": "inner_race",
    "BSF": "ball",
    "FTF": "cage",
}

_GEOMETRY_PARAMETERS = ("num_balls", "ball_diameter_mm", "pitch_diameter_mm")

_DIAMETER_TOLERANCE_MM = 0.01
_ANGLE_TOLERANCE_DEG = 0.1
#: Absorbs binary rounding of decimal inputs at the bound (for example,
#: 7.94 - 7.93 evaluates to 0.010000000000000675), so a difference of exactly
#: one tolerance agrees. It is far below any stated digit and does not widen
#: the tolerance.
_ROUNDING_EPSILON = 1e-9

_GEOMETRY_PHRASE = (
    "{n} rolling elements, ball diameter {bd:.2f} mm, pitch diameter {pd:.2f} mm and "
    "contact angle {ca:.1f} degrees"
)
_DESIGNATION_IN_CATALOG_WITH_GEOMETRY = (
    "Both a bearing designation and a bearing geometry were given, so the check did "
    "not run. The catalog geometry for {designation} is {catalog_geometry}; the "
    "geometry given is {given_geometry}. {agreement} The server verified neither "
    "against the machine. Pass only the source documented for this machine: bearing_id "
    "for a designation from its nameplate or records, or num_balls, ball_diameter_mm, "
    "pitch_diameter_mm and contact_angle_deg from the bearing manufacturer's data."
)
_GEOMETRIES_AGREE = "They agree."
_GEOMETRIES_DIFFER = "They differ."
_DESIGNATION_NOT_IN_CATALOG_WITH_GEOMETRY = (
    "Both a bearing designation and a bearing geometry were given, so the check did "
    "not run. {designation} is not in the bearing catalog, so the server has no "
    "geometry for it; the geometry given is {given_geometry}. The server verified "
    "neither against the machine. Pass only the source documented for this machine: "
    "num_balls, ball_diameter_mm, pitch_diameter_mm and contact_angle_deg from the "
    "bearing manufacturer's data, or bearing_id for a designation in the catalog."
)


def check_bearing_fault_peak(
    signal: np.ndarray,
    fs: float,
    expected_freq: float,
    fault_type: str,
    bearing_id: str,
    signal_id: str = "",
    tolerance_pct: float = 5.0,
    num_harmonics: int = 3,
    envelope_freq_range: Optional[tuple[float, float]] = None,
) -> dict:
    """Test the envelope spectrum for a line at one expected fault frequency.

    Args:
        signal: 1D vibration signal.
        fs: Sampling frequency (Hz).
        expected_freq: Expected fault frequency (Hz).
        fault_type: Fault type label (BPFO, BPFI, BSF, FTF).
        bearing_id: Bearing designation.
        signal_id: Signal identifier (for result labeling).
        tolerance_pct: Frequency tolerance in percent.
        num_harmonics: Number of harmonics to check (2x, 3x, ...).
        envelope_freq_range: Bandpass filter range for envelope. ``None``
            (default) uses the fs-aware default band (500 Hz up to
            min(5000, just below Nyquist)), so a low-fs signal is analyzed
            over its available band instead of raising.

    Returns:
        Dict compatible with BearingFaultCheckResult. The evidence fields
        test this one frequency alone and without a shaft speed, so no
        sideband or shaft-order test runs.

    Raises:
        ValueError: If fs is not a positive finite number, any sample is
            NaN or infinite, or ``expected_freq`` is not a positive finite
            number.
    """
    (check,), _ = _check_on_one_spectrum(
        signal,
        fs,
        [(fault_type, expected_freq)],
        bearing_id=bearing_id,
        signal_id=signal_id,
        tolerance_pct=tolerance_pct,
        num_harmonics=num_harmonics,
        envelope_freq_range=envelope_freq_range,
        shaft_hz=None,
        cage_hz=None,
    )
    return check


def _check_on_one_spectrum(
    signal: np.ndarray,
    fs: float,
    expected: list[tuple[str, float]],
    *,
    bearing_id: Optional[str],
    signal_id: str,
    tolerance_pct: float,
    num_harmonics: int,
    envelope_freq_range: Optional[tuple[float, float]],
    shaft_hz: Optional[float],
    cage_hz: Optional[float],
    catalog: bool = False,
    spectrum: Optional[tuple[np.ndarray, np.ndarray]] = None,
    corroboration_rule: str = CORROBORATION_RULE_ANY_LINE,
) -> tuple[list[dict], dict]:
    """Every (label, expected Hz) checked on ONE envelope spectrum.

    ``spectrum``, when given, is that spectrum as (frequencies, magnitudes),
    already computed by :func:`envelope_spectrum_arrays` on this signal and
    band; the signal, fs, frequencies and band are still validated first.

    Returns:
        (per-check dicts in input order, the evidence summary of
        :func:`.bearing_evidence.evaluate_hypotheses`).
    """
    # Every bearing verdict passes through here, so corrupt input is refused
    # before the envelope: a NaN envelope, or a zero, negative or NaN expected
    # frequency, would leave no line to test and read as no indication; an
    # infinite expected frequency has no window. The first frequency is
    # validated before the envelope band and spectrum, the others after, as
    # when the spectrum was computed once per frequency.
    signal = validate_signal_and_fs(signal, fs)
    (first_label, first_freq), *others = expected
    validate_expected_frequency(
        first_freq, label=first_label, remedy=_PEAK_FREQUENCY_REMEDY
    )
    band = resolve_envelope_band(fs, envelope_freq_range)
    # The band as the filter realizes it (an upper edge at Nyquist sits 1 Hz
    # below it, see envelope_spectrum_arrays).
    band_width = min(band[1], fs / 2.0 - 1.0) - band[0]
    if spectrum is None:
        freqs, mags = envelope_spectrum_arrays(signal, fs, band)
    else:
        freqs, mags = spectrum
    for label, expected_freq in others:
        validate_expected_frequency(
            expected_freq, label=label, remedy=_PEAK_FREQUENCY_REMEDY
        )

    hypotheses = _hypotheses(expected)
    evidence = evaluate_hypotheses(
        freqs,
        mags,
        hypotheses,
        shaft_hz=shaft_hz,
        cage_hz=cage_hz,
        num_harmonics=num_harmonics,
        tolerance_pct=tolerance_pct,
        catalog=catalog,
        envelope_band_hz=band_width,
        corroboration_rule=corroboration_rule,
    )
    checks = [
        {
            "signal_id": signal_id,
            "bearing_id": bearing_id,
            "fault_type": h.label,
            "fault_type_canonical": h.canonical,
            "expected_frequency_hz": round(expected_freq, 2),
            **fields,
        }
        for h, (_, expected_freq), fields in zip(
            hypotheses, expected, evidence["checks"]
        )
    ]
    return checks, evidence


def _hypotheses(expected: list[tuple[str, float]]) -> list[Hypothesis]:
    """The tested hypotheses of (label, expected Hz) pairs, in input order."""
    return [
        Hypothesis(label, float(f), FAULT_TYPE_CANONICAL.get(label.upper()))
        for label, f in expected
    ]


def _summary_evidence(
    evidence: dict,
    expected: list[tuple[str, float]],
    *,
    shaft_hz: Optional[float],
    tolerance_pct: float,
    acquisition_eligibility: str,
) -> dict[str, Any]:
    """The summary fields of an evidence result, with the claim and the
    fields that follow it."""
    hypotheses = _hypotheses(expected)
    claim = bearing_claim(
        evidence,
        hypotheses,
        shaft_hz=shaft_hz,
        tolerance_pct=tolerance_pct,
        acquisition_eligibility=acquisition_eligibility,
    )
    named = named_candidate(claim, evidence)
    return {
        "overall_assessment": claim_statement(claim, evidence, hypotheses),
        "most_likely_fault": named["fault_type"] if named else None,
        "most_likely_fault_canonical": (
            named["fault_type_canonical"] if named else None
        ),
        **{
            key: evidence[key]
            for key in (
                "outcome",
                "outcome_reason",
                "next_step",
                "candidates",
                "evidence_policy",
            )
        },
        "claim": claim,
    }


def check_all_bearing_faults(
    signal: np.ndarray,
    fs: float,
    bearing_id: str,
    rpm: float,
    signal_id: str = "",
    tolerance_pct: float = 5.0,
    envelope_freq_range: Optional[tuple[float, float]] = None,
    num_harmonics: int = 3,
    *,
    acquisition_eligibility: str = UNKNOWN,
    corroboration_rule: str = CORROBORATION_RULE_ANY_LINE,
) -> dict:
    """Run all four fault checks (BPFO, BPFI, BSF, FTF) for a bearing.

    Args:
        signal: 1D vibration signal.
        fs: Sampling frequency (Hz).
        bearing_id: Bearing designation (e.g. "6205").
        rpm: Shaft speed in RPM.
        signal_id: Signal identifier.
        tolerance_pct: Frequency tolerance in percent.
        envelope_freq_range: Bandpass filter range for envelope. ``None``
            (default) uses the fs-aware default band (500 Hz up to
            min(5000, just below Nyquist)).
        num_harmonics: Harmonics (2x, 3x, ...) checked per fault type; the
            default reproduces :func:`check_bearing_fault_peak`'s. Exposed
            so the asset ledger's snapshot policy can pin it explicitly.
        acquisition_eligibility: "known_inapplicable" when the signal's own
            companion metadata declares a generated signal without noise
            (the claim is then withheld), else "unknown".
        corroboration_rule: "any_line" (the released rule, the default) or
            the experimental "controlled_union_v1".

    Returns:
        Dict compatible with BearingFaultsSummary, with its ``claim`` and,
        in ``bearing_geometry``, the catalog entry's geometry.

    Raises:
        ValueError: If rpm is not a positive finite number, if
            acquisition_eligibility is not one of its two values, if
            corroboration_rule is not a named rule, if the
            bearing is not found in the catalog, or if
            :func:`check_bearing_fault_peak` refuses the signal, fs or a
            computed frequency (non-finite samples, a non-finite or
            non-positive fs, a frequency that rounds to zero at a fraction
            of 1 rpm).
    """
    # Before the catalog lookup, so the speed is reported even for an
    # unknown designation.
    validate_rpm(rpm)
    validate_acquisition_eligibility(acquisition_eligibility)
    freq_data = compute_fault_frequencies(bearing_id, rpm)
    if freq_data is None:
        raise ValueError(
            f"Bearing '{bearing_id}' not found in catalog. "
            f"Check designation or provide bearing geometry manually."
        )

    shaft_freq = freq_data["shaft_freq_hz"]
    fault_types = {
        "BPFO": freq_data["BPFO"],
        "BPFI": freq_data["BPFI"],
        "BSF": freq_data["BSF"],
        "FTF": freq_data["FTF"],
    }

    expected = list(fault_types.items())
    checks, evidence = _check_on_one_spectrum(
        signal,
        fs,
        expected,
        bearing_id=bearing_id,
        signal_id=signal_id,
        tolerance_pct=tolerance_pct,
        num_harmonics=num_harmonics,
        envelope_freq_range=envelope_freq_range,
        shaft_hz=shaft_freq,
        cage_hz=fault_types["FTF"],
        catalog=True,
        corroboration_rule=corroboration_rule,
    )

    bearing_freqs = {k: v for k, v in fault_types.items()}
    bearing_freqs["shaft_freq_hz"] = shaft_freq

    return {
        "signal_id": signal_id,
        "bearing_id": bearing_id,
        "rpm": rpm,
        "shaft_frequency_hz": shaft_freq,
        "bearing_frequencies": bearing_freqs,
        "fault_checks": checks,
        # Catalog traceability: every catalog entry carries a mandatory
        # source citation — echo it so results stay auditable.
        "source": (freq_data.get("bearing_info") or {}).get("source"),
        "bearing_geometry": _catalog_geometry(freq_data["bearing_info"]),
        **_summary_evidence(
            evidence,
            expected,
            shaft_hz=shaft_freq,
            tolerance_pct=tolerance_pct,
            acquisition_eligibility=acquisition_eligibility,
        ),
    }


def check_frequency_set(
    signal: np.ndarray,
    fs: float,
    frequencies: dict[str, float],
    rpm: Optional[float],
    signal_id: str = "",
    tolerance_pct: float = 5.0,
    envelope_freq_range: Optional[tuple[float, float]] = None,
    num_harmonics: int = 3,
    *,
    acquisition_eligibility: str = UNKNOWN,
    spectrum: Optional[tuple[np.ndarray, np.ndarray]] = None,
    corroboration_rule: str = CORROBORATION_RULE_ANY_LINE,
) -> dict:
    """Check an arbitrary set of labeled expected frequencies in the envelope.

    Covers the out-of-catalog and gearbox paths: labels may be the bearing
    acronyms (BPFO/BPFI/BSF/FTF — mapped to the canonical fault vocabulary)
    or any user label such as "GMF" (no canonical mapping).

    Args:
        signal: 1D vibration signal.
        fs: Sampling frequency (Hz).
        frequencies: {label: expected frequency in Hz}, all values positive
            and finite.
        rpm: Shaft speed in RPM (echoed; shaft frequency = rpm/60), positive
            and finite; None when no speed is declared, which runs no
            shaft-rate sideband or shaft-order test (the outcome reason says
            so) and echoes ``rpm`` and ``shaft_frequency_hz`` as None.
        signal_id: Signal identifier (for result labeling).
        tolerance_pct: Frequency tolerance in percent.
        envelope_freq_range: Bandpass filter range for envelope. ``None``
            (default) uses the fs-aware default band (500 Hz up to
            min(5000, just below Nyquist)).
        num_harmonics: Harmonics (2x, 3x, ...) checked per label; the
            default reproduces :func:`check_bearing_fault_peak`'s.
        acquisition_eligibility: "known_inapplicable" when the signal's own
            companion metadata declares a generated signal without noise
            (the claim is then withheld), else "unknown".
        spectrum: The envelope spectrum of this signal on this band as
            (frequencies, magnitudes), as :func:`envelope_spectrum_arrays`
            returns it, when the caller has already computed it (the
            envelope report); None computes it here. The signal and fs are
            validated first either way.
        corroboration_rule: "any_line" (the released rule, the default) or
            the experimental "controlled_union_v1".

    Returns:
        Dict compatible with BearingFaultsSummary (bearing_id, source and
        bearing_geometry None), with its ``claim``.

    Raises:
        ValueError: If a given rpm is not a positive finite number, if
            acquisition_eligibility is not one of its two values, if
            corroboration_rule is not a named rule, if
            frequencies is empty or contains a value that is not a positive
            finite number (every such label is listed), or if
            :func:`check_bearing_fault_peak` refuses the signal or fs
            (non-finite samples, a non-finite or non-positive fs).
    """
    if rpm is not None:
        validate_rpm(rpm)
    shaft_hz = None if rpm is None else rpm / 60.0
    validate_acquisition_eligibility(acquisition_eligibility)
    if not frequencies:
        raise ValueError(
            "frequencies is empty — pass at least one {label: hz} entry, "
            "e.g. {'BPFO': 107.4} or {'GMF': 350.0}."
        )
    validate_expected_frequencies(frequencies)

    expected = [(label, float(freq)) for label, freq in frequencies.items()]
    checks, evidence = _check_on_one_spectrum(
        signal,
        fs,
        expected,
        bearing_id="",
        signal_id=signal_id,
        tolerance_pct=tolerance_pct,
        num_harmonics=num_harmonics,
        envelope_freq_range=envelope_freq_range,
        shaft_hz=shaft_hz,
        # A declared cage frequency is the rolling element's modulation rate.
        cage_hz=next(
            (
                float(freq)
                for label, freq in frequencies.items()
                if FAULT_TYPE_CANONICAL.get(label.upper()) == "cage"
            ),
            None,
        ),
        spectrum=spectrum,
        corroboration_rule=corroboration_rule,
    )

    freq_echo = {k: float(v) for k, v in frequencies.items()}
    if shaft_hz is not None:
        freq_echo["shaft_freq_hz"] = shaft_hz

    return {
        "signal_id": signal_id,
        "bearing_id": None,
        "rpm": rpm,
        "shaft_frequency_hz": shaft_hz,
        "bearing_frequencies": freq_echo,
        "fault_checks": checks,
        "source": None,
        "bearing_geometry": None,
        **_summary_evidence(
            evidence,
            expected,
            shaft_hz=shaft_hz,
            tolerance_pct=tolerance_pct,
            acquisition_eligibility=acquisition_eligibility,
        ),
    }


def check_bearing_faults_from_geometry(
    signal: np.ndarray,
    fs: float,
    rpm: float,
    num_balls: int,
    ball_diameter_mm: float,
    pitch_diameter_mm: float,
    contact_angle_deg: float = 0.0,
    signal_id: str = "",
    tolerance_pct: float = 5.0,
    *,
    acquisition_eligibility: str = UNKNOWN,
    corroboration_rule: str = CORROBORATION_RULE_ANY_LINE,
) -> dict:
    """Run the four fault checks for a bearing given by its geometry.

    The explicit-geometry route of ``check_bearing_faults`` and of
    ``diagnose_vibration``: BPFO, BPFI, BSF and FTF are computed from the
    geometry and the speed with :func:`calculate_bearing_frequencies`, then
    checked as a frequency set with :func:`check_frequency_set`, so both
    tools give the same summary for the same geometry.

    Args:
        signal: 1D vibration signal.
        fs: Sampling frequency (Hz).
        rpm: Shaft speed in RPM, positive and finite.
        num_balls: Number of rolling elements.
        ball_diameter_mm: Ball or roller diameter in mm.
        pitch_diameter_mm: Pitch circle diameter in mm.
        contact_angle_deg: Contact angle in degrees.
        signal_id: Signal identifier.
        tolerance_pct: Frequency tolerance in percent.
        acquisition_eligibility: "known_inapplicable" when the signal's own
            companion metadata declares a generated signal without noise
            (the claim is then withheld), else "unknown".
        corroboration_rule: "any_line" (the released rule, the default) or
            the experimental "controlled_union_v1".

    Returns:
        Dict compatible with BearingFaultsSummary (bearing_id None, source
        "user-provided geometry"), with its ``claim`` and, in
        ``bearing_geometry``, the geometry given.

    Raises:
        ValueError: If rpm is not a positive finite number, if a frequency
            computed from the geometry and rpm is not a positive finite
            number (a NaN geometry, or a fraction of 1 rpm that rounds FTF
            to 0.0 Hz), or as :func:`check_frequency_set`.
    """
    freqs = calculate_bearing_frequencies(
        num_balls=num_balls,
        ball_diameter_mm=ball_diameter_mm,
        pitch_diameter_mm=pitch_diameter_mm,
        contact_angle_deg=contact_angle_deg,
        shaft_speed_rpm=rpm,
    )
    computed = {k: freqs[k] for k in ("BPFO", "BPFI", "BSF", "FTF")}
    # A NaN geometry gives NaN frequencies, and a fraction of 1 rpm rounds
    # FTF to 0.0 Hz: the refusal names what the caller passed, not a
    # frequencies argument it never typed.
    validate_expected_frequencies(
        computed, name="the frequency set computed from this geometry and rpm"
    )
    result = check_frequency_set(
        signal=signal,
        fs=fs,
        frequencies=computed,
        rpm=rpm,
        signal_id=signal_id,
        tolerance_pct=tolerance_pct,
        acquisition_eligibility=acquisition_eligibility,
        corroboration_rule=corroboration_rule,
    )
    result["source"] = "user-provided geometry"
    result["bearing_geometry"] = {
        "num_balls": num_balls,
        "ball_diameter_mm": ball_diameter_mm,
        "pitch_diameter_mm": pitch_diameter_mm,
        "contact_angle_deg": contact_angle_deg,
        "provenance": "explicit_geometry",
    }
    return result


def _catalog_geometry(entry: dict) -> dict[str, Any]:
    """The geometry of a catalog entry, as a bearing summary echoes it."""
    return {
        "num_balls": entry["num_balls"],
        "ball_diameter_mm": entry["ball_diameter_mm"],
        "pitch_diameter_mm": entry["pitch_diameter_mm"],
        "contact_angle_deg": entry.get("contact_angle_deg", 0.0),
        "provenance": "catalog",
    }


def _geometry_phrase(
    num_balls: int,
    ball_diameter_mm: float,
    pitch_diameter_mm: float,
    contact_angle_deg: float,
) -> str:
    return _GEOMETRY_PHRASE.format(
        n=num_balls, bd=ball_diameter_mm, pd=pitch_diameter_mm, ca=contact_angle_deg
    )


def incomplete_geometry_message(
    num_balls: Optional[int],
    ball_diameter_mm: Optional[float],
    pitch_diameter_mm: Optional[float],
) -> str:
    """The refusal of a bearing geometry given in part, naming what is missing.

    One wording for every entry point of the explicit-geometry route
    (``check_bearing_faults``, ``diagnose_vibration`` and the diagnosis
    pipeline). Call it only when some but not all of the three are given.
    """
    missing = [
        name
        for name, value in zip(
            _GEOMETRY_PARAMETERS, (num_balls, ball_diameter_mm, pitch_diameter_mm)
        )
        if value is None
    ]
    return (
        f"Incomplete bearing geometry: missing {', '.join(missing)} — "
        f"the explicit-geometry route needs num_balls, "
        f"ball_diameter_mm, and pitch_diameter_mm together."
    )


def designation_with_geometry_message(
    bearing_id: str,
    num_balls: int,
    ball_diameter_mm: float,
    pitch_diameter_mm: float,
    contact_angle_deg: float,
) -> str:
    """The refusal of a designation passed together with a complete geometry.

    The check never picks one of the two, even when they agree: the server
    cannot know which source is documented for the machine. When the catalog
    holds the designation, the refusal names its geometry next to the one
    given and says whether they agree (see the tolerances above); otherwise
    it says that the catalog has no geometry for the designation.
    """
    given = _geometry_phrase(
        num_balls, ball_diameter_mm, pitch_diameter_mm, contact_angle_deg
    )
    entry = lookup_bearing(bearing_id)
    if entry is None:
        return _DESIGNATION_NOT_IN_CATALOG_WITH_GEOMETRY.format(
            designation=repr(bearing_id), given_geometry=given
        )
    catalog = _catalog_geometry(entry)
    agree = (
        num_balls == catalog["num_balls"]
        and abs(ball_diameter_mm - catalog["ball_diameter_mm"])
        <= _DIAMETER_TOLERANCE_MM + _ROUNDING_EPSILON
        and abs(pitch_diameter_mm - catalog["pitch_diameter_mm"])
        <= _DIAMETER_TOLERANCE_MM + _ROUNDING_EPSILON
        and abs(contact_angle_deg - catalog["contact_angle_deg"])
        <= _ANGLE_TOLERANCE_DEG + _ROUNDING_EPSILON
    )
    return _DESIGNATION_IN_CATALOG_WITH_GEOMETRY.format(
        designation=repr(bearing_id),
        catalog_geometry=_geometry_phrase(
            catalog["num_balls"],
            catalog["ball_diameter_mm"],
            catalog["pitch_diameter_mm"],
            catalog["contact_angle_deg"],
        ),
        given_geometry=given,
        agreement=_GEOMETRIES_AGREE if agree else _GEOMETRIES_DIFFER,
    )


def lookup_bearing_and_compute(
    signal: np.ndarray,
    fs: float,
    bearing_type: str,
    rpm: float,
    signal_id: str = "",
    tolerance_pct: float = 5.0,
) -> dict:
    """End-to-end: look up bearing, compute frequencies, check all faults.

    Convenience function combining catalog lookup and analysis.

    Args:
        signal: 1D vibration signal.
        fs: Sampling frequency (Hz).
        bearing_type: Bearing designation (e.g. "SKF 6205-2RS").
        rpm: Shaft speed in RPM.
        signal_id: Signal identifier.
        tolerance_pct: Frequency tolerance in percent.

    Returns:
        Dict compatible with BearingFaultsSummary.

    Raises:
        ValueError: As :func:`check_all_bearing_faults`.
    """
    return check_all_bearing_faults(
        signal=signal,
        fs=fs,
        bearing_id=bearing_type,
        rpm=rpm,
        signal_id=signal_id,
        tolerance_pct=tolerance_pct,
    )
