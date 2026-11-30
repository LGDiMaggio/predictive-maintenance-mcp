"""Regression tests of the study revision r3 (branch study/r3-dev-fixes).

r3 makes four changes to b6b10c3, each found on development data:

1. No example bearing designation, catalog geometry or fault-labelled
   example signal name in any text the server serves to a client.
2. One leading header row of a .csv/.txt file is left out and reported
   (tests in test_signal_repository.py and test_import_service.py).
3. A line that supports no fault type is never served as a detection: no
   ``detected`` field, ``evidence_strength`` 'not_supported', prose that
   names the window, not "the outer-race line", and no per-type grade in a
   several_types outcome.
4. Optional exclusion of lines that a declared baseline recording of the
   same machine already holds (``baseline_signal_id``); off by default.
"""

import asyncio
import json
import math
import re

import numpy as np
import pytest

from predictive_maintenance_mcp.diagnostics import bearing_evidence as E
from predictive_maintenance_mcp.diagnostics.bearing_catalog import (
    list_catalog_bearings,
)
from predictive_maintenance_mcp.diagnostics.bearing_evidence import (
    Hypothesis,
    evaluate_hypotheses,
)
from predictive_maintenance_mcp.models import (
    BearingFaultCheckResult,
    BearingFaultsSummary,
)


def _noise_spectrum(seed: int, bins: int = 6000, df: float = 0.1):
    rng = np.random.default_rng(seed)
    freqs = df * np.arange(1, bins + 1)
    return freqs, np.sqrt(rng.exponential(size=bins))


def _with_line(freqs, mags, line_hz, power):
    mags = mags.copy()
    mags[int(np.argmin(np.abs(freqs - line_hz)))] = math.sqrt(power)
    return mags


# ---------------------------------------------------------------------------
# 1. Served text
# ---------------------------------------------------------------------------


def _served_text() -> str:
    from predictive_maintenance_mcp import server

    async def collect():
        tools = await server.mcp.list_tools()
        prompts = await server.mcp.list_prompts()
        return tools, prompts

    tools, prompts = asyncio.run(collect())
    parts = [server.mcp.instructions or ""]
    for tool in tools:
        parts.append(tool.description or "")
        parts.append(json.dumps(tool.model_dump(mode="json", by_alias=True)))
    for prompt in prompts:
        parts.append(prompt.description or "")
    return "\n".join(parts)


class TestServedTextHasNoExamples:
    def test_no_catalog_designation_in_served_text(self):
        text = _served_text()
        for bearing in list_catalog_bearings():
            designation = bearing["designation"]
            assert not re.search(
                rf"(?<![\d.]){re.escape(designation)}(?![\d.])", text
            ), f"catalog designation {designation} appears in served text"
        assert "SKF" not in text

    def test_no_fault_labelled_example_signal_name(self):
        text = _served_text()
        # The rule against inferring faults from names may quote the pattern;
        # an example call may not pass such a name.
        for name in (
            "real_train_OuterRaceFault",
            "real_test_InnerRaceFault",
            "real_train_InnerRaceFault",
            "real_train_baseline",
            "real_test_baseline",
        ):
            assert name not in text

    def test_no_catalog_geometry_example(self):
        text = _served_text()
        for token in ("1797", "39.04", "7.94", "107.36", "107.4"):
            assert token not in text


# ---------------------------------------------------------------------------
# 3. Fields shown when a line supports no type
# ---------------------------------------------------------------------------

BPFO = Hypothesis("BPFO", 45.81, "outer_race")
BPFI = Hypothesis("BPFI", 74.19, "inner_race")


def _check_dicts(result):
    return [
        {
            "signal_id": "s",
            "bearing_id": None,
            "fault_type": h.label,
            "fault_type_canonical": h.canonical,
            "expected_frequency_hz": h.line_hz,
            **fields,
        }
        for h, fields in zip((BPFO, BPFI), result["checks"])
    ]


class TestUnsupportedLineIsNotADetection:
    def _lone_line(self):
        freqs, mags = _noise_spectrum(7101)
        mags = _with_line(freqs, mags, 47.5, power=400.0)  # 3.7 % above BPFO
        return evaluate_hypotheses(
            freqs, mags, [BPFO, BPFI], shaft_hz=15.0, cage_hz=None
        )

    def test_served_check_has_no_detected_field(self):
        result = self._lone_line()
        bpfo = BearingFaultCheckResult(**_check_dicts(result)[0])
        dumped = bpfo.model_dump()
        assert bpfo.state == "unconfirmed"
        assert "detected" not in dumped
        assert "harmonics_detected" not in dumped
        assert "detected_frequency_hz" not in dumped
        assert dumped["line_above_noise_floor"] is True
        assert dumped["supports_fault_type"] is False
        assert dumped["evidence_strength"] == "not_supported"

    def test_prose_names_the_window_not_the_fault_line(self):
        reason = self._lone_line()["outcome_reason"]
        assert "the outer-race line (BPFO) at" not in reason
        assert "stands above the local noise floor, but" not in reason
        assert "inside the search window of the outer-race line (BPFO)" in reason
        assert "it is not evidence of an outer-race defect" in reason

    def test_no_grade_ranking_between_types_in_several_types(self):
        checks = [
            {
                "signal_id": "s",
                "fault_type": label,
                "expected_frequency_hz": 10.0,
                "detected": True,
                "state": "supported",
                "state_reason": "corroborated",
                "evidence_strength": grade,
            }
            for label, grade in (("BPFO", "moderate"), ("BPFI", "high"))
        ]
        summary = BearingFaultsSummary(
            signal_id="s",
            rpm=900.0,
            shaft_frequency_hz=15.0,
            bearing_frequencies={},
            fault_checks=[BearingFaultCheckResult(**c) for c in checks],
            overall_assessment="x",
            outcome="several_types",
        )
        assert {c.evidence_strength for c in summary.fault_checks} == {
            "supported_not_ranked"
        }


# ---------------------------------------------------------------------------
# 4. Optional baseline exclusion
# ---------------------------------------------------------------------------


class TestBaselineExclusion:
    FIXED_HZ = 47.5

    def _spectra(self, current_power=400.0, baseline_power=400.0):
        freqs, mags = _noise_spectrum(7202)
        current = _with_line(freqs, mags, self.FIXED_HZ, power=current_power)
        b_freqs, b_mags = _noise_spectrum(7203)
        baseline = _with_line(b_freqs, b_mags, self.FIXED_HZ, power=baseline_power)
        return freqs, current, (b_freqs, baseline)

    def test_default_is_unchanged(self):
        freqs, current, _ = self._spectra()
        without = evaluate_hypotheses(
            freqs, current, [BPFO], shaft_hz=15.0, cage_hz=None
        )
        explicit = evaluate_hypotheses(
            freqs, current, [BPFO], shaft_hz=15.0, cage_hz=None, baseline=None
        )
        assert without == explicit
        assert without["checks"][0]["state_reason"] == "no_corroboration"

    def test_a_line_the_baseline_holds_is_not_counted(self):
        freqs, current, baseline = self._spectra()
        result = evaluate_hypotheses(
            freqs, current, [BPFO], shaft_hz=15.0, cage_hz=None, baseline=baseline
        )
        check = result["checks"][0]
        assert (check["state"], check["state_reason"]) == (
            "unconfirmed",
            "line_in_baseline",
        )
        assert "baseline recording already holds a line" in result["outcome_reason"]
        assert E.BASELINE_RISE_DB == result["evidence_policy"]["baseline_rise_db"]
        assert any(
            "baseline recording was declared" in a.lower()
            for a in result["evidence_policy"]["assumptions"]
        )

    def test_a_line_grown_since_the_baseline_is_kept(self):
        freqs, current, baseline = self._spectra(
            current_power=4000.0, baseline_power=200.0
        )
        result = evaluate_hypotheses(
            freqs, current, [BPFO], shaft_hz=15.0, cage_hz=None, baseline=baseline
        )
        assert result["checks"][0]["state_reason"] != "line_in_baseline"

    def test_a_corroborating_line_the_baseline_holds_is_excluded(self):
        freqs, mags = _noise_spectrum(7204)
        line = 45.81
        current = _with_line(
            freqs, _with_line(freqs, mags, line, 400.0), 2 * line, 400.0
        )
        b_freqs, b_mags = _noise_spectrum(7205)
        baseline = _with_line(b_freqs, b_mags, 2 * line, 400.0)
        without = evaluate_hypotheses(
            freqs, current, [BPFO], shaft_hz=None, cage_hz=None
        )
        assert without["checks"][0]["state"] == "supported"
        result = evaluate_hypotheses(
            freqs,
            current,
            [BPFO],
            shaft_hz=None,
            cage_hz=None,
            baseline=(b_freqs, baseline),
        )
        check = result["checks"][0]
        assert check["state"] == "unconfirmed"
        assert [
            m["excluded_by"] for m in check["corroboration"] if m["significant"]
        ] == ["baseline"]

    def test_tool_refuses_the_signal_as_its_own_baseline(self, tmp_path):
        from predictive_maintenance_mcp.mcp_tools.diagnostics_tools import (
            check_bearing_faults,
        )
        from predictive_maintenance_mcp.signal_acquisition.repository import (
            get_repository,
        )

        path = tmp_path / "r3_self.npy"
        np.save(path, np.random.default_rng(1).standard_normal(20000))
        get_repository().load_signal(
            str(path), signal_id="r3_self", sampling_rate=10000.0, overwrite=True
        )
        with pytest.raises(ValueError, match="names the signal under test"):
            asyncio.run(
                check_bearing_faults(
                    None,
                    "r3_self",
                    rpm=900.0,
                    frequencies={"BPFO": 45.81},
                    baseline_signal_id="r3_self",
                )
            )
