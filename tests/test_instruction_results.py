"""The instructions read the spectral and bearing results as the tools state them.

``magnitude`` of a spectral peak is not the amplitude of the line: the peak's
``note`` states that, with its unit. The peak list is in frequency order, so
"top N" is ambiguous and the instructions rank by ``magnitude_db``. The bearing
skill and the pipeline agent name fields of ``check_bearing_faults``; each one
must exist, or an agent is told to quote something no result holds. The
actions of the anomaly skill follow the server's own recommendations.
"""

from __future__ import annotations

import inspect
import re
from typing import get_args

import pytest

from _semantic_guards import flat, plugin_markdown
from predictive_maintenance_mcp.decision_support.recommendations import (
    generate_recommendations,
)
from predictive_maintenance_mcp.decision_support.statements import STATEMENTS
from predictive_maintenance_mcp.mcp_tools.diagnostics_tools import check_bearing_faults
from predictive_maintenance_mcp.models import (
    BearingBaselineComparison,
    BearingBaselineLine,
    BearingFaultsSummary,
    BearingSpeedCheck,
    SpectralPeak,
)
from test_documented_calls import rendered_prompt_texts

PLUGIN = plugin_markdown()
TEXTS = {**PLUGIN, **{f"prompt {k}": v for k, v in rendered_prompt_texts().items()}}
SKILL = "skills/bearing-diagnosis/SKILL.md"
AGENT = "agents/diagnostic-pipeline.md"
ANOMALY = "skills/anomaly-detection/SKILL.md"
START = "- Quote the `statement` of `speed_check`"
END = "say that this server cannot\n  compare the two."

#: ``magnitude`` or "top N" where a peak is reported. ``magnitude_db`` is fine.
_OLD_READING = re.compile(r"\bmagnitudes?\b|\btop \d+\b", re.I)


def old_readings(text: str) -> list[str]:
    return [m.group(0) for m in _OLD_READING.finditer(text)]


def block(text: str) -> str:
    assert text.count(START) == 1 and text.count(END) == 1
    return text[text.index(START) : text.index(END) + len(END)]


@pytest.mark.parametrize("source", sorted(TEXTS))
def test_no_instruction_asks_for_the_magnitude_or_the_top_of_the_list(source):
    assert old_readings(TEXTS[source]) == []


@pytest.mark.parametrize(
    "line",
    [
        "- Top 3 spectral peaks (frequency + magnitude)",
        "- Report peak frequency, magnitude (top 3 peaks only).",
        "specific numeric peaks (frequencies & magnitudes)",
    ],
)
def test_the_earlier_lines_are_reported(line):
    assert old_readings(line)


def test_no_prompt_asks_for_a_monitoring_interval():
    """No server text gives one, so an agent would invent the number."""
    prompts = rendered_prompt_texts()
    assert [k for k, v in prompts.items() if "interval suggestion" in v] == []
    assert any("lubrication review." in v for v in prompts.values())


def test_the_skill_and_the_agent_carry_the_same_block():
    assert block(PLUGIN[SKILL]) == block(PLUGIN[AGENT])


def test_every_field_the_instructions_name_exists():
    text = block(PLUGIN[SKILL])
    named = set(re.findall(r"`([a-z_]+)`", text)) - {"diagnose_vibration"}
    fields = {
        *(
            set(BearingFaultsSummary.model_fields)
            & {"speed_check", "baseline_comparison"}
        ),
        *BearingSpeedCheck.model_fields,
        *BearingBaselineComparison.model_fields,
        *BearingBaselineLine.model_fields,
        *get_args(BearingBaselineComparison.model_fields["status"].annotation),
        "bearing_faults",
    }
    assert named and named <= fields, sorted(named - fields)
    assert "baseline_signal_id=" in text
    assert "baseline_signal_id" in inspect.signature(check_bearing_faults).parameters
    assert {"note", "magnitude_db"} <= set(SpectralPeak.model_fields)


def test_the_anomaly_actions_are_the_servers():
    rows = {
        cells[1]: flat(cells[3])
        for line in PLUGIN[ANOMALY].splitlines()
        if len(cells := [c.strip() for c in line.split("|")]) == 5
    }
    check = (
        "Check whether speed, load or sensor mounting changed since training; if not, "
    )
    for label, ending in (
        ("suspicious", "measure more often"),
        ("faulty", "investigate the cause"),
    ):
        assert check + ending in STATEMENTS[f"diagnosis_action_anomaly_{label}"]
    assert rows["Moderate"] == check + "measure more often"
    assert rows["High"].startswith(check + "investigate the cause")
    assert rows["Near 0"].startswith(generate_recommendations("A")[0]["action"])
