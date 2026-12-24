"""Spectra, envelope peaks and line checks on seeded records, against a reference.

``tests/fixtures/spectral_decision_reference.json`` holds what
``signal_processing.spectral`` and the two checks that read it returned on
the records below while the module had only its uncorrected spectra: the
amplitude spectrum (Hamming window, ``2|X|/N``) and the envelope spectrum
(magnitude of the FFT of the Hann-windowed envelope). It pins four things:

- ``legacy_spectra``: the arrays of ``amplitude_spectrum``,
  ``envelope_analysis_arrays`` and ``envelope_spectrum_arrays`` (size, sum of
  absolute values, sum of squares, largest value and its index, and sixteen
  values spread over the array);
- ``envelope_peaks``: the peaks of ``compute_envelope_spectrum`` (frequency,
  ``magnitude`` and level in dB; the ``note`` is text and is not pinned);
- ``bearing`` and ``shaft_orders``: every outcome, state, level and amplitude
  of ``check_bearing_faults_from_geometry`` and ``measure_shaft_orders``.

The reading of peaks as lines (amplitude in the signal's unit, interpolated
frequency, ratio to the envelope mean) stands beside those spectra and must
change none of this: a change of scale would move the values by orders of
magnitude more than the tolerance, and a change of the line test would move
the levels.

The records are built here from seeded generators
(``tests/_bearing_scenarios.py``): impact trains through a 3 kHz resonance
in noise, with and without shaft lines, at two record lengths and two
signal-to-noise ratios; the fault-free families; and the shared-line
scenario. What a record contains is known from its construction; what the
reference pins is only that the engine answers as it did.

The reference was generated from the main branch at commit c115af31, the
last one before the line reading was added. The generator calls only
functions the module had then, so the same generator regenerates the file
from that source unchanged, byte for byte.

Regenerate the reference ON PURPOSE only when one of the pinned results is
meant to change (never to make a red test green). From the repo root, with
the checkout's interpreter::

    python -c "import sys; sys.path.insert(0, 'tests'); \\
               from test_spectral_decision_reference import write_reference; \\
               print(write_reference())"
"""

import functools
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from predictive_maintenance_mcp.diagnostics.bearing_analyzer import (
    check_bearing_faults_from_geometry,
)
from predictive_maintenance_mcp.diagnostics.shaft_orders import measure_shaft_orders
from predictive_maintenance_mcp.signal_processing.spectral import (
    amplitude_spectrum,
    compute_envelope_spectrum,
    envelope_analysis_arrays,
    envelope_spectrum_arrays,
    envelope_top_peaks,
)

import _bearing_scenarios as sc

REFERENCE_FILE = Path(__file__).parent / "fixtures" / "spectral_decision_reference.json"

FS = 12_000.0
SHAFT_HZ = sc.RPM_6205 / 60.0
#: Seed range of this module; no other test uses it.
SEED = 84_300

DEFECT_KINDS = ("outer", "inner", "rolling_element", "cage", "combined")
SNRS_DB = (0.0, -12.0)
DURATIONS_S = (2.0, 10.0)

#: Level and threshold in dB: absolute tolerance.
DB_TOLERANCE = 1e-9
#: Amplitudes and frequencies: relative tolerance, a few ulps of headroom
#: for other platforms. A change of scale is larger by many orders.
RELATIVE_TOLERANCE = 1e-9


def _rng(index: int) -> np.random.Generator:
    return np.random.default_rng([SEED, index])


def _shaft_lines(seconds: float) -> np.ndarray:
    """The 1x and 2x shaft lines every defect scenario adds."""
    t = np.arange(int(round(FS * seconds))) / FS
    return 0.3 * np.sin(2 * np.pi * SHAFT_HZ * t) + 0.1 * np.sin(
        2 * np.pi * 2 * SHAFT_HZ * t
    )


def _defect_name(kind: str, snr_db: float, seconds: float) -> str:
    return f"{kind}_snr{snr_db:+.0f}dB_{seconds:g}s"


def bearing_record_names() -> list[str]:
    """The names of :func:`bearing_records`, without building a record."""
    names = []
    for kind in DEFECT_KINDS:
        for snr_db in SNRS_DB:
            for seconds in DURATIONS_S:
                name = _defect_name(kind, snr_db, seconds)
                names += [f"{name}_shaft_lines", f"{name}_no_shaft_lines"]
    for family in sc.FAULT_FREE:
        names += [f"fault_free_{family}_{seconds:g}s" for seconds in DURATIONS_S]
    names += [f"shared_line_{seconds:g}s" for seconds in DURATIONS_S]
    return names


@functools.lru_cache(maxsize=None)
def bearing_records() -> dict[str, np.ndarray]:
    """Every record of the bearing replay, by name, in a fixed order.

    Each record draws from its own seeded generator. The two variants of a
    defect record share one draw and differ only by the shaft lines.
    """
    records: dict[str, np.ndarray] = {}
    index = 0
    for kind in DEFECT_KINDS:
        for snr_db in SNRS_DB:
            for seconds in DURATIONS_S:
                with_lines = sc.defect(
                    kind,
                    _rng(index),
                    FS,
                    seconds,
                    sc.FREQUENCIES_6205,
                    SHAFT_HZ,
                    snr_db,
                )
                index += 1
                # The combined scenario adds the shaft lines once per part.
                parts = 2 if kind == "combined" else 1
                name = _defect_name(kind, snr_db, seconds)
                records[f"{name}_shaft_lines"] = with_lines
                records[f"{name}_no_shaft_lines"] = with_lines - parts * _shaft_lines(
                    seconds
                )
    for family, generate in sc.FAULT_FREE.items():
        for seconds in DURATIONS_S:
            records[f"fault_free_{family}_{seconds:g}s"] = generate(
                _rng(index), FS, seconds, SHAFT_HZ
            )
            index += 1
    for seconds in DURATIONS_S:
        records[f"shared_line_{seconds:g}s"] = sc.shared_line(
            _rng(index), FS, seconds, sc.FREQUENCIES_6205
        )
        index += 1
    return records


#: Shaft-order replay: record name -> (bearing record it reads, declared unit).
SHAFT_ORDER_RECORDS: dict[str, tuple[str, Optional[str]]] = {
    "shaft_lines_2s_g": ("fault_free_shaft_lines_2s", "g"),
    "shaft_lines_10s_mm_s": ("fault_free_shaft_lines_10s", "mm/s"),
    "outer_2s_g": ("outer_snr+0dB_2s_shaft_lines", "g"),
    "outer_10s_undeclared": ("outer_snr+0dB_10s_shaft_lines", None),
    "inner_low_snr_10s_no_lines_g": ("inner_snr-12dB_10s_no_shaft_lines", "g"),
    "white_2s_g": ("fault_free_white_2s", "g"),
    "shaft_modulated_10s_m_s2": ("fault_free_shaft_modulated_10s", "m/s2"),
    "gear_tones_2s_undeclared": ("fault_free_gear_tones_2s", None),
}


def bearing_result(samples: np.ndarray) -> dict[str, Any]:
    """What the replay pins of one bearing check."""
    summary = check_bearing_faults_from_geometry(
        samples, FS, sc.RPM_6205, sc.Z_6205, sc.BD_6205, sc.PD_6205
    )
    return {
        "outcome": summary["outcome"],
        "most_likely_fault": summary["most_likely_fault"],
        "fault_checks": [
            {
                "fault_type": check["fault_type"],
                "state": check["state"],
                "state_reason": check["state_reason"],
                "level_db": check["level_db"],
                "threshold_db": check["threshold_db"],
                "line_peak_hz": check["line_peak_hz"],
                "line_amplitude": check["line_amplitude"],
                "detected": check["detected"],
                "magnitude": check["magnitude"],
                "evidence_strength": check["evidence_strength"],
                "corroboration": [
                    {
                        "kind": member["kind"],
                        "peak_hz": member["peak_hz"],
                        "level_db": member["level_db"],
                        "significant": member["significant"],
                        "counted": member["counted"],
                    }
                    for member in check["corroboration"]
                ],
            }
            for check in summary["fault_checks"]
        ],
    }


def shaft_order_result(samples: np.ndarray, unit: Optional[str]) -> dict[str, Any]:
    """What the replay pins of one shaft-order measurement."""
    measured = measure_shaft_orders(samples, FS, sc.RPM_6205, signal_unit=unit)
    speed = measured["speed"]
    return {
        "speed": {
            "source": speed["source"],
            "shaft_hz": speed["shaft_hz"],
            "search_status": speed["search"]["status"],
            "search_level_db": speed["search"]["level_db"],
            "search_threshold_db": speed["search"]["threshold_db"],
        },
        "lines": [
            {
                "order": line["order"],
                "testable": line["testable"],
                "significant": line["significant"],
                "peak_hz": line["peak_hz"],
                "level_db": line["level_db"],
                "threshold_db": line["threshold_db"],
                "amplitude": line["amplitude"],
                "amplitude_estimate": line["amplitude_estimate"],
                "velocity_amplitude_mm_s": line["velocity_amplitude_mm_s"],
            }
            for line in measured["lines"]
        ],
        "significant_orders": measured["significant_orders"],
        "velocity_band": measured["velocity_band"],
        "stationarity": measured["stationarity"],
    }


#: Records whose spectra and envelope peaks are pinned: every kind of
#: content, both record lengths.
SPECTRUM_RECORDS = (
    "outer_snr+0dB_2s_shaft_lines",
    "inner_snr-12dB_10s_no_shaft_lines",
    "combined_snr+0dB_2s_shaft_lines",
    "fault_free_white_2s",
    "fault_free_shaft_modulated_10s",
    "shared_line_2s",
)

#: Envelope calls pinned on each of those records: name -> (band, peaks).
ENVELOPE_CALLS: dict[str, tuple[Optional[tuple[float, float]], int]] = {
    "default_band_10_peaks": (None, 10),
    "band_2000_4000_5_peaks": ((2000.0, 4000.0), 5),
}


def array_summary(values: np.ndarray) -> dict[str, Any]:
    """What the replay pins of one array.

    No sum with cancellation: the sum of a band-pass filtered record is near
    zero and would not be comparable to a relative tolerance.
    """
    values = np.asarray(values, dtype=float)
    spread = np.linspace(0, values.size - 1, 16).astype(int)
    return {
        "size": int(values.size),
        "sum_abs": float(np.sum(np.abs(values))),
        "sum_squares": float(np.sum(values * values)),
        "max": float(np.max(values)),
        "argmax": int(np.argmax(values)),
        "samples": [float(values[i]) for i in spread],
    }


def legacy_spectra_result(samples: np.ndarray) -> dict[str, Any]:
    """What the replay pins of the three spectra functions."""
    freqs, mags = amplitude_spectrum(samples, FS)
    filtered, envelope, env_freqs, env_mags = envelope_analysis_arrays(samples, FS)
    arr_freqs, arr_mags = envelope_spectrum_arrays(samples, FS)
    return {
        "amplitude_spectrum": {
            "frequencies": array_summary(freqs),
            "magnitudes": array_summary(mags),
        },
        "envelope_analysis_arrays": {
            "filtered": array_summary(filtered),
            "envelope": array_summary(envelope),
            "frequencies": array_summary(env_freqs),
            "magnitudes": array_summary(env_mags),
        },
        "envelope_spectrum_arrays": {
            "frequencies": array_summary(arr_freqs),
            "magnitudes": array_summary(arr_mags),
        },
    }


def pinned_peaks(peaks: list[dict]) -> list[dict[str, float]]:
    """The numbers of a peak list; the ``note`` is text and is left out."""
    return [
        {
            "frequency_hz": peak["frequency_hz"],
            "magnitude": peak["magnitude"],
            "magnitude_db": peak["magnitude_db"],
        }
        for peak in peaks
    ]


def envelope_peaks_result(samples: np.ndarray) -> dict[str, Any]:
    """What the replay pins of the envelope peaks of one record."""
    result = {}
    for name, (band, num_peaks) in ENVELOPE_CALLS.items():
        computed = compute_envelope_spectrum(
            samples, FS, frequency_range=band, num_peaks=num_peaks
        )
        result[name] = {
            "num_envelope_samples": computed["num_envelope_samples"],
            "top_peaks": pinned_peaks(computed["top_peaks"]),
        }
    return result


def build_reference() -> dict[str, Any]:
    """Run every pinned computation on its records and return the payload."""
    return {
        "bearing": {
            name: bearing_result(samples) for name, samples in bearing_records().items()
        },
        "shaft_orders": {
            name: shaft_order_result(bearing_records()[source], unit)
            for name, (source, unit) in SHAFT_ORDER_RECORDS.items()
        },
        "legacy_spectra": {
            name: legacy_spectra_result(bearing_records()[name])
            for name in SPECTRUM_RECORDS
        },
        "envelope_peaks": {
            name: envelope_peaks_result(bearing_records()[name])
            for name in SPECTRUM_RECORDS
        },
    }


def write_reference() -> Path:
    """Regenerate the reference ON PURPOSE (see the module docstring)."""
    reference = build_reference()
    # One record per line: compact, and a change shows as one changed line.
    blocks = []
    for section in sorted(reference):
        lines = [
            f"  {json.dumps(name)}: {json.dumps(result, sort_keys=True)}"
            for name, result in sorted(reference[section].items())
        ]
        blocks.append(f" {json.dumps(section)}: {{\n" + ",\n".join(lines) + "\n }")
    REFERENCE_FILE.write_text("{\n" + ",\n".join(blocks) + "\n}\n", encoding="utf-8")
    return REFERENCE_FILE


def assert_same(new: Any, old: Any, path: str) -> None:
    """Recursive equality with the reference.

    Text, flags, ``None`` and counts are compared exactly. Numbers whose
    key ends in ``_db`` are compared to ``DB_TOLERANCE`` in absolute terms,
    every other number to ``RELATIVE_TOLERANCE`` in relative terms.
    """
    if isinstance(old, dict):
        assert isinstance(new, dict), f"{path}: expected a mapping"
        assert set(new) == set(old), f"{path}: keys {sorted(new)} != {sorted(old)}"
        for key, old_value in old.items():
            assert_same(new[key], old_value, f"{path}.{key}")
    elif isinstance(old, list):
        assert isinstance(new, list), f"{path}: expected a list"
        assert len(new) == len(old), f"{path}: {len(new)} entries != {len(old)}"
        for i, (new_value, old_value) in enumerate(zip(new, old)):
            assert_same(new_value, old_value, f"{path}[{i}]")
    elif isinstance(old, float) and not isinstance(new, bool) and new is not None:
        if path.endswith("_db"):
            expected = pytest.approx(old, rel=0.0, abs=DB_TOLERANCE)
        else:
            expected = pytest.approx(old, rel=RELATIVE_TOLERANCE, abs=0.0)
        assert new == expected, f"{path}: {new!r} != reference {old!r}"
    else:
        assert type(new) is type(old), f"{path}: {new!r} != reference {old!r}"
        assert new == old, f"{path}: {new!r} != reference {old!r}"


@pytest.fixture(scope="module")
def reference() -> dict[str, Any]:
    with open(REFERENCE_FILE, encoding="utf-8") as handle:
        return json.load(handle)


BEARING_NAMES = bearing_record_names()


def test_record_names_match_the_records():
    assert list(bearing_records()) == BEARING_NAMES
    assert len(BEARING_NAMES) == len(set(BEARING_NAMES)) == 54


def test_reference_covers_every_record(reference):
    assert sorted(reference) == [
        "bearing",
        "envelope_peaks",
        "legacy_spectra",
        "shaft_orders",
    ]
    assert sorted(reference["bearing"]) == sorted(BEARING_NAMES)
    assert sorted(reference["shaft_orders"]) == sorted(SHAFT_ORDER_RECORDS)
    assert sorted(reference["legacy_spectra"]) == sorted(SPECTRUM_RECORDS)
    assert sorted(reference["envelope_peaks"]) == sorted(SPECTRUM_RECORDS)
    assert set(SPECTRUM_RECORDS) <= set(BEARING_NAMES)


def test_the_records_exercise_more_than_one_answer(reference):
    """The replay is not vacuous: the reference holds indicated and not
    indicated outcomes, supported and absent states, significant and
    non-significant shaft lines."""
    outcomes = {entry["outcome"] for entry in reference["bearing"].values()}
    states = {
        check["state"]
        for entry in reference["bearing"].values()
        for check in entry["fault_checks"]
    }
    significant = {
        line["significant"]
        for entry in reference["shaft_orders"].values()
        for line in entry["lines"]
    }
    assert len(outcomes) >= 2, outcomes
    assert {"supported", "absent"} <= states, states
    assert significant == {True, False}


@pytest.mark.parametrize("name", BEARING_NAMES)
def test_bearing_check_equals_the_reference(name, reference):
    result = bearing_result(bearing_records()[name])
    assert_same(result, reference["bearing"][name], name)


@pytest.mark.parametrize("name", sorted(SHAFT_ORDER_RECORDS))
def test_shaft_orders_equal_the_reference(name, reference):
    source, unit = SHAFT_ORDER_RECORDS[name]
    result = shaft_order_result(bearing_records()[source], unit)
    assert_same(result, reference["shaft_orders"][name], name)


@pytest.mark.parametrize("name", SPECTRUM_RECORDS)
def test_legacy_spectra_equal_the_reference(name, reference):
    """``amplitude_spectrum``, ``envelope_analysis_arrays`` and
    ``envelope_spectrum_arrays`` return the arrays they returned."""
    result = legacy_spectra_result(bearing_records()[name])
    assert_same(result, reference["legacy_spectra"][name], name)


@pytest.mark.parametrize("name", SPECTRUM_RECORDS)
def test_envelope_peaks_equal_the_reference(name, reference):
    """Which envelope peaks are listed, their ``magnitude`` (with its
    rounding) and their level are what they were."""
    result = envelope_peaks_result(bearing_records()[name])
    assert_same(result, reference["envelope_peaks"][name], name)


def test_the_envelope_reference_is_not_vacuous(reference):
    """The pinned peak lists are full, and the strongest pinned ``magnitude``
    of a record is the largest value of its pinned envelope spectrum: the
    peaks are on the scale of that spectrum."""
    for name in SPECTRUM_RECORDS:
        for call, (_, num_peaks) in ENVELOPE_CALLS.items():
            peaks = reference["envelope_peaks"][name][call]["top_peaks"]
            assert len(peaks) == num_peaks, (name, call)
            assert max(peak["magnitude_db"] for peak in peaks) == 0.0
        spectrum = reference["legacy_spectra"][name]["envelope_analysis_arrays"]
        peaks = reference["envelope_peaks"][name]["default_band_10_peaks"]["top_peaks"]
        assert max(peak["magnitude"] for peak in peaks) == round(
            spectrum["magnitudes"]["max"], 6
        )
        assert spectrum["magnitudes"]["max"] > 10.0 * spectrum["envelope"]["max"]


@pytest.mark.parametrize("name", SPECTRUM_RECORDS)
def test_envelope_peak_magnitude_is_the_spectrum_bin(name):
    """Independent of the reference: each listed ``magnitude`` is the value
    of ``envelope_spectrum_arrays`` at that bin, to six decimals, and
    ``envelope_top_peaks`` on those arrays gives the same list."""
    samples = bearing_records()[name]
    freqs, mags = envelope_spectrum_arrays(samples, FS)
    computed = compute_envelope_spectrum(samples, FS, num_peaks=10)
    from_arrays = envelope_top_peaks(freqs, mags, FS / samples.size, 10)
    assert pinned_peaks(computed["top_peaks"]) == pinned_peaks(from_arrays)
    for peak in computed["top_peaks"]:
        assert set(peak) == {"frequency_hz", "magnitude", "magnitude_db", "note"}
        index = int(np.argmin(np.abs(freqs - peak["frequency_hz"])))
        assert peak["magnitude"] == round(float(mags[index]), 6)
