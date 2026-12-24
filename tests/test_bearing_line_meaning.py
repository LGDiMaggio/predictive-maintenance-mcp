"""A bearing line is present; it does not say what condition the bearing is in.

A bearing in good condition can show lines at its characteristic frequencies,
so no result may present one as a fault, and no report may read a change of
condition from one earlier recording:

- The diagnostic report compares no bearing line with its baseline. The
  envelope amplitude of a line grows with the record length and the sampling
  rate, so an unchanged machine could show a large rise. Two recordings of one
  synthetic machine, 20 s and 2 s long, give no bearing-line difference.
- The bearing claim says in a field, ``condition_evidence``, that the
  condition was not assessed, at every claim level. The core sets it, so every
  reader of the claim gets it.
- Reports give the candidate lines the neutral badge, not the warning one, and
  the envelope figure draws their windows and labels in the same neutral colour.
- The four tools that report bearing evidence, the plugin, the engineer's guide
  and the README call it experimental and say what a line is not.

Exact copies of the bearing sentences are held by the tests of each surface.
The tool runs use the sandbox of ``test_anomaly_compatibility`` on seeded
synthetic signals, so nothing is read from or written to the checkout.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from pydantic import ValidationError

import test_anomaly_compatibility
import test_bearing_claims as claims_tests
from _bearing_scenarios import FREQUENCIES_6205, REPO_ROOT
from predictive_maintenance_mcp.mcp_tools import diagnostics_tools, report_tools
from predictive_maintenance_mcp.models import BearingClaim
from test_anomaly_compatibility import diagnose, report

#: The module-wide sandbox fixture of the compatibility tests.
sandbox = test_anomaly_compatibility.sandbox

RPM = 1800
FS = 12_000.0
#: Outer-race order of the 6205 (its BPFO in shaft revolutions).
OUTER_RACE_ORDER = 3.5848

NOT_COMPARED = "Bearing lines are not compared here."
NOTHING_COMPARED = (
    "A baseline was supplied ({baseline_id}), but no indicator could be compared: the "
    "two diagnoses share no severity or anomaly-model result. Bearing lines are not "
    "compared here. Whether this condition is new, stable, or worsening cannot be "
    "determined."
)
BASELINE_ADVICE = (
    "To compare RMS velocity, re-run the diagnosis with a baseline signal id from the "
    "same measurement point under the same declared conditions, in a known-good "
    "state. Both recordings need the same declared unit and a severity result. To "
    "judge a change over time, use assess_asset_change, which compares a measurement "
    "point with several reference measurements and needs a declared unit on every "
    "recording."
)
SUPPORTED_BADGE = "above the floor, further lines counted"
#: The colour of the neutral badge in the reports.
NEUTRAL_COLOUR = "#3498db"


def machine(seed: int, seconds: float, fs: float = FS) -> np.ndarray:
    """One unchanged machine: a 3 kHz carrier modulated at the outer-race rate
    of a 6205, with two harmonics, plus seeded noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    phase = 2 * np.pi * OUTER_RACE_ORDER * RPM / 60 * t
    modulation = (
        1 + 0.5 * np.cos(phase) + 0.25 * np.cos(2 * phase) + 0.5 / 3 * np.cos(3 * phase)
    )
    return modulation * np.sin(2 * np.pi * 3000 * t) + 0.5 * rng.standard_normal(t.size)


@pytest.fixture(scope="module")
def recordings(sandbox) -> SimpleNamespace:
    """The machine recorded for 20 s, for 2 s, and for 20 s at twice the rate,
    and noise without any line."""
    noise = np.random.default_rng(7).standard_normal(int(5 * FS))
    return SimpleNamespace(
        long=sandbox.load("blm_long", machine(1, 20.0), fs=FS),
        short=sandbox.load("blm_short", machine(2, 2.0), fs=FS),
        double_rate=sandbox.load(
            "blm_double_rate", machine(3, 20.0, 2 * FS), fs=2 * FS
        ),
        noise=sandbox.load("blm_noise", noise, fs=FS),
    )


def check(signal_id: str, **arguments):
    return asyncio.run(
        diagnostics_tools.check_bearing_faults(
            AsyncMock(), signal_id, rpm=RPM, bearing_id="6205", **arguments
        )
    )


def outer_race(signal_id: str):
    (line,) = [c for c in check(signal_id).fault_checks if c.fault_type == "BPFO"]
    return line


def badge_classes(page: str, badge: str) -> list[str]:
    """The CSS classes of every badge with this text in a rendered report."""
    return re.findall(rf"<span class=['\"]badge ([\w-]+)['\"]>{re.escape(badge)}", page)


# ---------------------------------------------------------------------------
# The report's comparison with one earlier recording
# ---------------------------------------------------------------------------

PAIRS = [("long", "short"), ("short", "long"), ("double_rate", "long")]


class TestTheReportComparesNoBearingLine:
    def test_the_line_grows_with_the_record_length_on_an_unchanged_machine(
        self, recordings
    ):
        """Why the comparison is gone, and that the pairs below would show it."""
        long, short = outer_race(recordings.long), outer_race(recordings.short)

        assert long.supports_fault_type and short.supports_fault_type
        assert outer_race(recordings.double_rate).supports_fault_type
        assert 20 * np.log10(long.line_amplitude / short.line_amplitude) > 10

    @pytest.mark.parametrize("signal, baseline", PAIRS)
    def test_recordings_of_one_machine_give_no_bearing_line_difference(
        self, recordings, signal, baseline
    ):
        result = report(
            getattr(recordings, signal),
            bearing_id="6205",
            baseline_signal_id=getattr(recordings, baseline),
        )

        page = Path(result["files"][0]["file_path"]).read_text(encoding="utf-8")
        for text in (*result["statements"], page):
            assert "Envelope amplitude of the" not in text
            assert not re.search(r"dB (?:higher|lower) than baseline", text)
        (comparison,) = [
            s for s in result["statements"] if s.startswith("Compared with baseline")
        ]
        assert NOT_COMPARED in comparison

    def test_rms_velocity_is_still_compared(self, recordings):
        result = report(
            recordings.long, bearing_id="6205", baseline_signal_id=recordings.short
        )

        assert [
            s
            for s in result["statements"]
            if s.startswith("RMS velocity is") and "baseline" in s
        ]

    def test_a_shared_bearing_result_alone_leaves_nothing_to_compare(self, sandbox):
        """Without a declared unit and a model the two recordings share only the
        bearing result, so the report may not say that they share none."""
        signal, baseline = (
            sandbox.load(f"blm_no_unit_{seed}", machine(seed, 5.0), fs=FS, unit=None)
            for seed in (4, 5)
        )
        for signal_id in (signal, baseline):
            assert outer_race(signal_id).supports_fault_type

        result = report(signal, bearing_id="6205", baseline_signal_id=baseline)

        assert NOTHING_COMPARED.format(baseline_id=baseline) in result["statements"]

    def test_without_a_baseline_the_report_says_what_each_comparison_needs(
        self, recordings
    ):
        result = report(recordings.long, bearing_id="6205")

        page = Path(result["files"][0]["file_path"]).read_text(encoding="utf-8")
        assert page.count(BASELINE_ADVICE) == 1


# ---------------------------------------------------------------------------
# The condition, as data
# ---------------------------------------------------------------------------


class TestTheConditionIsNotAssessed:
    @pytest.mark.parametrize(
        "signal, level", [("long", "qualified"), ("noise", "withheld")]
    )
    def test_both_tools_say_so_in_the_claim(self, recordings, signal, level):
        signal_id = getattr(recordings, signal)

        for faults in (
            check(signal_id),
            diagnose(signal_id, bearing_id="6205").bearing_faults,
        ):
            assert faults.claim.level == level
            assert faults.claim.model_dump()["condition_evidence"] == "not_assessed"

    @pytest.mark.parametrize(
        "case", list(claims_tests.TestEvidencePointsAndActions.CASES)
    )
    def test_every_claim_of_the_core_says_so(self, case):
        """The claim before the tools' model could fill in its default."""
        states, reasons, _ = claims_tests.TestEvidencePointsAndActions.CASES[case]
        hypotheses, evidence = claims_tests._constructed(
            FREQUENCIES_6205, states, reasons=reasons
        )
        claim = claims_tests._claim(hypotheses, evidence)

        assert claim.get("condition_evidence") == "not_assessed"

    def test_the_field_takes_no_other_value(self, recordings):
        claim = check(recordings.long).claim.model_dump()

        def refused(value: str) -> bool:
            try:
                BearingClaim(**{**claim, "condition_evidence": value})
            except ValidationError as error:
                return [e["loc"] for e in error.errors()] == [("condition_evidence",)]
            return False

        assert not refused("not_assessed")
        assert refused("good")


# ---------------------------------------------------------------------------
# How the evidence is shown and described
# ---------------------------------------------------------------------------


class TestTheEvidenceIsShownAsExperimental:
    def test_the_diagnostic_report_gives_a_candidate_line_the_neutral_badge(
        self, recordings
    ):
        result = report(recordings.long, bearing_id="6205")
        page = Path(result["files"][0]["file_path"]).read_text(encoding="utf-8")

        assert badge_classes(page, SUPPORTED_BADGE) == ["badge-info"]

    def test_the_envelope_report_gives_a_candidate_line_the_neutral_badge(
        self, recordings
    ):
        result = asyncio.run(
            report_tools.generate_envelope_report(
                recordings.long,
                bearing_freqs={"BPFO": OUTER_RACE_ORDER * RPM / 60},
                ctx=AsyncMock(),
                rpm=RPM,
            )
        )
        page = Path(result["file_path"]).read_text(encoding="utf-8")

        assert badge_classes(page, SUPPORTED_BADGE) == ["badge-info"]

    def test_the_figure_draws_a_candidate_line_in_the_neutral_colour(self, recordings):
        result = report(recordings.long, bearing_id="6205")
        page = Path(result["files"][0]["file_path"]).read_text(encoding="utf-8")
        (figure,) = re.findall(r"<svg.*?</svg>", page, flags=re.DOTALL)

        windows = re.findall(r'fill="(#\w+)" fill-opacity="0.28"', figure)
        labels = re.findall(r'font-weight="700" fill="(#\w+)"', figure)

        assert windows and set(windows) == {NEUTRAL_COLOUR}
        assert labels and set(labels) == {NEUTRAL_COLOUR}

    @pytest.mark.parametrize(
        "tool",
        [
            diagnostics_tools.check_bearing_faults,
            diagnostics_tools.diagnose_vibration,
            report_tools.generate_diagnostic_report,
            report_tools.generate_envelope_report,
        ],
        ids=lambda tool: tool.__name__,
    )
    def test_the_tool_description_says_experimental_and_what_a_line_is_not(self, tool):
        description = " ".join(tool.__doc__.split())

        assert "The bearing evidence is experimental" in description
        assert re.search(
            r"a bearing in good condition can show (?:it )?too", description
        )

    @pytest.mark.parametrize(
        "path, sentence",
        [
            (
                "plugin/skills/bearing-diagnosis/SKILL.md",
                "A supported line is not a sign of a fault by itself: a bearing in "
                "good condition can show it too. The bearing evidence is experimental.",
            ),
            (
                "plugin/agents/diagnostic-pipeline.md",
                "A supported line is not a sign of a fault by itself: a bearing in "
                "good condition can show it too. The bearing evidence is experimental.",
            ),
            (
                "docs/QUICKSTART_ENGINEER.md",
                "The bearing evidence is experimental. "
                "A healthy bearing can show the same lines, so a supported fault type "
                "means that the line is present, not that the bearing is damaged.",
            ),
            (
                "README.md",
                "The bearing evidence is experimental. "
                "A healthy bearing can show the same lines. A supported fault type "
                "means that the line is present, not that the bearing is damaged.",
            ),
        ],
        ids=["skill", "agent", "guide", "readme"],
    )
    def test_the_plugin_and_the_documents_say_what_a_line_is_not(self, path, sentence):
        text = (REPO_ROOT / path).read_text(encoding="utf-8")

        assert sentence in " ".join(text.split())
