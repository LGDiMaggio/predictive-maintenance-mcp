"""Every plugin workflow checks, before it starts, that its tools are there.

Each skill, and the agent, carries one section, "Check the tools first". It
lists the server tools a workflow needs; every other tool the file calls is an
extra step that can be skipped. The section reads only the tool names the
client already shows. This module holds the sections to the same rules, to the
calls in their own file and to the server's registry, and works out from the
lists which workflows a given server can run.
"""

from __future__ import annotations

import json
import re
from typing import NamedTuple

import pytest

from _semantic_guards import PLUGIN_DIR, REPO_ROOT, extract_calls, flat, plugin_markdown

HEADING = "## Check the tools first\n"
AGENT = "agents/diagnostic-pipeline.md"
SOURCES = sorted(s for s in plugin_markdown() if s.startswith("skills/")) + [AGENT]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
INVENTORY = frozenset(
    json.loads((FIXTURES / "tool_inventory.json").read_text("utf-8"))["tools"]
)
RELEASED = frozenset(
    json.loads((FIXTURES / "released_surface_v0.13.0.json").read_text("utf-8"))["tools"]
)

WHEN = (
    "Do this once per session for each workflow listed here, before its first "
    "step. Compare the tools it needs with the tool names you already have, "
    "including names listed for loading on request. Make no call for the check "
    "and do not repeat it before later calls. All the tools must come from the "
    "same server; the part of a name before the last double underscore can differ between "
    "installations."
)
NO_SERVER = {
    "skill": (
        "\"I can't find the predictive-maintenance server, so I can't run this. "
        "Check that it is installed, registered and connected: "
        'https://github.com/LGDiMaggio/predictive-maintenance-mcp/blob/main/INSTALL.md" '
        "Then stop."
    ),
    "agent": (
        '"The predictive-maintenance tools are not reachable from this agent, so '
        "I can't run this. Check that the server is connected and registered as "
        'predictive-maintenance." Then stop.'
    ),
}
NEEDED_MISSING = (
    "\"I can't run [workflow], because [tool] is not available here. The "
    "connected server may not include this tool, or a permission setting may "
    'block it." Do not start the workflow.'
)
EXTRA_MISSING = (
    '"I skipped [step], because [tool] is not available here." Run the rest.'
)
UNEXPECTED = (
    "(a field it reads is missing, or a parameter it passes is unknown to the "
    'server): "[tool] answered '
    "in a form this workflow does not expect, so I did not use that result. The "
    'connected server may be a different version." Where this file says what to '
    "do with an older server's result, do that instead."
)
DUPLICATE = (
    '"The predictive-maintenance server is registered twice, by the plugin and by '
    "hand, so I see each of its tools twice. Remove the one you registered by hand "
    'with `claude mcp remove predictive-maintenance`, then restart Claude Code." '
    "Until then, use only the tools of the server the plugin started."
)
NO_IMITATION = (
    "Never work out, estimate or imitate what a missing tool would have returned, "
    "and never use a tool of another server in its place, even one with the same "
    "name."
)


class Workflow(NamedTuple):
    source: str
    name: str
    needed: frozenset[str]
    extra: frozenset[str]


def section(text: str) -> str:
    """The check section of one file, up to the next heading."""
    text = text.replace("\r\n", "\n")
    assert text.count(HEADING) == 1, "the file has no check section, or several"
    return re.split(r"(?m)^#", text.split(HEADING)[1])[0]


def needed_lists(text: str) -> dict[str, frozenset[str]]:
    """{workflow name: needed tools} from the bullets under "Needed:"."""
    block = section(text).split("Needed:\n\n")[1].split("\n\n")[0]
    bullets = re.findall(r"(?ms)^- (.+?):\s(.+?)(?=^- |\Z)", block + "\n")
    return {
        " ".join(name.split()): frozenset(re.findall(r"`(\w+)`", tools))
        for name, tools in bullets
    }


def called_tools(text: str) -> frozenset[str]:
    body = text.replace("\r\n", "\n").replace(section(text), "")
    return frozenset(name for name, _, _ in extract_calls(body)) & INVENTORY


def workflows(texts: dict[str, str]) -> list[Workflow]:
    return [
        Workflow(source, name, needed, called_tools(texts[source]) - needed)
        for source in SOURCES
        for name, needed in needed_lists(texts[source]).items()
    ]


def unavailable(available: frozenset[str]) -> set[str]:
    return {w.name for w in workflows(plugin_markdown()) if not w.needed <= available}


# ---------------------------------------------------------------------------
# The sections
# ---------------------------------------------------------------------------


def rule_violations(source: str, text: str) -> list[str]:
    kind = "agent" if source == AGENT else "skill"
    body = flat(section(text))
    rules = (
        WHEN,
        NO_SERVER[kind],
        NEEDED_MISSING,
        EXTRA_MISSING,
        UNEXPECTED,
        DUPLICATE,
        NO_IMITATION,
    )
    return [rule for rule in rules if flat(rule) not in body]


def list_violations(text: str) -> list[str]:
    out = []
    called = called_tools(text)
    for name, needed in needed_lists(text).items():
        if not needed:
            out.append(f"{name}: no needed tool")
        out += [f"{name}: {t} is not a registered tool" for t in needed - INVENTORY]
        out += [f"{name}: {t} is never called in the file" for t in needed - called]
    return out


@pytest.mark.parametrize("source", SOURCES)
def test_the_section_carries_the_shared_rules(source):
    assert rule_violations(source, plugin_markdown()[source]) == []


@pytest.mark.parametrize("source", SOURCES)
def test_the_needed_tools_are_registered_and_called(source):
    text = plugin_markdown()[source]
    assert needed_lists(text), "no workflow listed"
    assert list_violations(text) == []


def test_every_skill_and_the_working_agent_are_covered():
    """The deprecated signal-explorer calls nothing; the commands hand over."""
    calling = {
        source
        for source, text in plugin_markdown().items()
        if {name for name, _, _ in extract_calls(text)} & INVENTORY
    }
    assert calling == set(SOURCES)
    assert len(SOURCES) == 1 + len(list((PLUGIN_DIR / "skills").iterdir()))


# ---------------------------------------------------------------------------
# What a given server can run
# ---------------------------------------------------------------------------


def test_the_current_server_runs_every_workflow():
    assert unavailable(INVENTORY) == set()


def test_version_0_13_0_lacks_three_workflows():
    assert unavailable(RELEASED) == {
        "Import of a text export",
        "Indicator projection",
        "Shaft-order evidence",
    }


def test_without_a_server_no_workflow_runs():
    assert unavailable(frozenset()) == {w.name for w in workflows(plugin_markdown())}


def test_one_removed_tool_stops_only_the_workflows_that_need_it():
    assert unavailable(INVENTORY - {"check_bearing_faults"}) == {"Bearing diagnosis"}
    assert unavailable(INVENTORY - {"estimate_rul"}) == {
        "Remaining life from repeated measurements"
    }
    assert unavailable(INVENTORY - {"generate_fft_report"}) == set()


# ---------------------------------------------------------------------------
# Red paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "old, new",
    [
        ("Make no call for the check", "Call `list_signals` for the check"),
        ("Do not start the workflow.", "Start the workflow."),
        ("Never work out, estimate", "If you can, work out, estimate"),
        ("never use a tool of another server", "you may use a tool of another server"),
        ("I did not use that", "I adapted that"),
        (
            "use only the tools of the server the plugin started",
            "use the tools of both servers",
        ),
    ],
)
def test_a_weakened_rule_is_reported(old, new):
    source = "skills/bearing-diagnosis/SKILL.md"
    text = " ".join(section(plugin_markdown()[source]).split(" "))
    assert old in text
    mutated = plugin_markdown()[source].replace("\r\n", "\n").replace(old, new)
    assert rule_violations(source, mutated)


@pytest.mark.parametrize(
    "tool, message",
    [
        ("delete_everything", "is not a registered tool"),
        ("clear_signals", "is never called in the file"),
    ],
)
def test_a_wrong_needed_tool_is_reported(tool, message):
    text = plugin_markdown()["skills/bearing-diagnosis/SKILL.md"]
    mutated = text.replace("`check_bearing_faults`\n", f"`{tool}`\n", 1)
    assert mutated != text
    assert any(message in v for v in list_violations(mutated))
