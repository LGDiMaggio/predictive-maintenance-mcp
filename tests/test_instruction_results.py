"""The instructions read the spectral and bearing results as the tools state them.

``magnitude`` of a spectral peak is not the amplitude of the line: the peak's
``note`` states that, with its unit. The peak list is in frequency order, so
"top N" is ambiguous and the instructions rank by ``magnitude_db``. The bearing
skill and the pipeline agent name fields of ``check_bearing_faults``; each one
must exist, or an agent is told to quote something no result holds. The
actions of the anomaly skill follow the server's own recommendations.

The same holds for the amplitude of an envelope line, its modulation depth and
the ``asset_history`` block. ``RULES`` lists what a text must say about them:
which values compare recordings, that a small or a missing value is not good
news, and that two readings of the envelope never share a series.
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
    BearingFaultCheckResult,
    BearingFaultsSummary,
    BearingSpeedCheck,
    DiagnosisAssetHistory,
    DiagnosisHistoryBearingLine,
    DiagnosisHistoryEnvelopeQuantity,
    DiagnosisResult,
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


# --- The amplitude of a line, its modulation depth and the asset history -------

GEAR = "skills/gear-diagnosis/SKILL.md"
REPORT = "skills/report-generation/SKILL.md"
PROGNOSTICS = "skills/prognostics/SKILL.md"
BEARING_PROMPT = "prompt prompts.diagnose_bearing[minimal]"
GEAR_PROMPT = "prompt prompts.diagnose_gear[minimal]"
FIELDS_START = "- For the size of a bearing line, quote `envelope_line_amplitude`"
FIELDS_END = "- An older server returns none of these fields: leave them out."

DEPTH = (
    "a small value does not establish that the machine is healthy, a large one "
    "is not evidence of damage"
)
MISSING = "which does not establish that the machine is healthy or unchanged"

#: What each text must say. The bearing skill and the agent share one block, so
#: the skill stands for both (the next test compares the two).
RULES = {
    "size": (SKILL, "quote envelope_line_amplitude with the result's amplitude_unit"),
    "lower bound": (SKILL, "is lower_bound, say that the line can be larger"),
    "compare": (SKILL, "Compare recordings by this amplitude only, and only when both"),
    "one bin": (
        SKILL,
        "line_amplitude and level_db come from one spectrum bin and grow",
    ),
    "wandering": (SKILL, "frequency wanders reads lower in a longer record"),
    "depth": (SKILL, DEPTH),
    "no rating": (SKILL, "do not rate it or set a limit for it"),
    "null": (SKILL, "Null in these fields means that no value is available, never 0"),
    "status first": (SKILL, "read the status of asset_history first"),
    "quote": (SKILL, "Quote its statement and claim no more than it says"),
    "missing history": (SKILL, MISSING),
    "provisional": (SKILL, "When provisional is true, say that the classification is"),
    "no fault name": (SKILL, "none names a fault or the condition of the bearing"),
    "absent": (SKILL, "none supports it, which is not evidence that the bearing is"),
    "not assessed": (SKILL, "did not test it, which is not a negative result"),
    "latest": (SKILL, "only when latest_relative_present is true"),
    "which record": (SKILL, "the diagnosed record only when this_record is latest"),
    "report only": (SKILL, "neither the evidence strength nor the recommendations"),
    "typed reading": (SKILL, "there means a reading like envelope_line_amplitude"),
    "bin reading": (SKILL, "spectrum_bin one like the row's own line_amplitude"),
    "one series": (SKILL, "Never put the two in one series or comparison"),
    "gear compare": (GEAR, "compare the amplitude of the peaks"),
    "gear null": (GEAR, "not read as a line of its own, say that the peak cannot be"),
    "report history": (
        REPORT,
        "Its asset_history is not among the statements: quote its statement, and "
        "its remedy when there is one",
    ),
    "report missing": (REPORT, MISSING),
    "report older": (REPORT, "An older server returns no such block"),
    "agent report": (
        AGENT,
        "Its asset_history is not among them: relay it as Phase 4 says",
    ),
    "series quantity": (PROGNOSTICS, "All values of one series are the same quantity"),
    "series line": (
        PROGNOSTICS,
        "take the amplitude of its peak or the envelope_line_amplitude of its",
    ),
    "series reading": (
        PROGNOSTICS,
        "never join envelope values whose envelope_quantity differs",
    ),
    "series null": (PROGNOSTICS, "Leave out a measurement whose value is null"),
    "projection": (PROGNOSTICS, "same quantity, as in Step 1 of Workflow B"),
    "prompt size": (
        BEARING_PROMPT,
        "quote envelope_line_amplitude with amplitude_unit",
    ),
    "prompt bound": (BEARING_PROMPT, "is lower_bound, say that the line can be larger"),
    "prompt compare": (BEARING_PROMPT, "Compare recordings by this amplitude only"),
    "prompt depth": (BEARING_PROMPT, DEPTH),
    "prompt null": (BEARING_PROMPT, "Null means that no value is available, never 0"),
    "prompt history": (BEARING_PROMPT, "read the status of asset_history first"),
    "prompt quote": (BEARING_PROMPT, "Quote its statement, and its remedy when there"),
    "prompt missing": (BEARING_PROMPT, MISSING),
    "prompt provisional": (BEARING_PROMPT, "When provisional is true, say so"),
    "prompt absent": (BEARING_PROMPT, "absent is not evidence that the bearing is"),
    "prompt not assessed": (BEARING_PROMPT, "not_assessed is not a negative result"),
    "prompt gear": (GEAR_PROMPT, "trend the amplitude field of the GMF peak"),
}


def fields_block(text: str) -> str:
    assert text.count(FIELDS_START) == 1 and text.count(FIELDS_END) == 1
    return text[text.index(FIELDS_START) : text.index(FIELDS_END) + len(FIELDS_END)]


@pytest.mark.parametrize("rule", sorted(RULES))
def test_the_texts_state_how_to_read_the_new_fields(rule):
    source, words = RULES[rule]
    assert flat(words) in flat(TEXTS[source])


def test_the_skill_and_the_agent_read_the_new_fields_alike():
    assert fields_block(PLUGIN[SKILL]) == fields_block(PLUGIN[AGENT])


def _values(model, field: str) -> set[str]:
    """The strings a typed field can hold."""
    found, todo = set(), [model.model_fields[field].annotation]
    while todo:
        for arg in get_args(todo.pop()):
            (found.add if isinstance(arg, str) else todo.append)(arg)
    return found


def test_every_new_field_and_value_is_named_where_the_result_holds_it():
    """Each item of the block names only what its own part of a result holds."""
    row, line = set(BearingFaultCheckResult.model_fields), DiagnosisHistoryBearingLine
    history, quantity = DiagnosisAssetHistory, DiagnosisHistoryEnvelopeQuantity
    fields = set(history.model_fields)
    known = [
        {*row, *BearingFaultsSummary.model_fields}
        | _values(BearingFaultCheckResult, "envelope_line_reading"),
        row,
        {*fields, *_values(history, "status"), *DiagnosisResult.model_fields}
        | {"diagnose_vibration"},
        {*fields, *line.model_fields, *_values(line, "pattern")}
        | _values(history, "this_record"),
        fields,
        {*fields, *quantity.model_fields, *_values(quantity, "used"), *row},
        set(),
    ]
    items = fields_block(PLUGIN[SKILL]).split("\n- ")
    assert len(items) == len(known)
    for item, names in zip(items, known):
        named = set(re.findall(r"`([a-z_]+)`", item))
        assert named <= names, (item[:40], sorted(named - names))
    assert "amplitude" in SpectralPeak.model_fields


@pytest.mark.parametrize("source", [REPORT, AGENT])
def test_no_text_says_that_the_report_ignores_the_declared_point(source):
    """The report takes no machine group from the point, but shows its history."""
    text = flat(TEXTS[source])
    assert "generate_diagnostic_report does not read a declared" not in text
    assert "generate_diagnostic_report takes neither from a declared" in text
