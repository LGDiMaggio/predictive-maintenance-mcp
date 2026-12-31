"""The gear workflow describes a spectrum and gives no verdict.

The server has no gear fault test, so no gear text may tell the assistant to
confirm a gear fault, to rule one out, or to call the workflow fault
detection. The prompt and the plugin skill offer the same closed list of
descriptions; a new or reworded one has to be listed here.

``test_model_facing_guidance.py`` scans the same prompt, skill and agent for
"confirmed", "healthy" and "strong evidence". This module adds what that scan
cannot see: the experimental sentence, the closed list, the gear wording of
the public texts, and the calls of the gear workflow. Each guard is a pure
function and runs on copies that carry the earlier wording.
"""

from __future__ import annotations

import functools
import json
import re

import pytest

from _semantic_guards import PLUGIN_DIR, REPO_ROOT, extract_calls, flat
from test_model_facing_guidance import _registered, full_instructions
from test_documented_calls import rendered_prompt_texts

EXPERIMENTAL = (
    "Experimental. This workflow helps inspect a spectrum around the gear mesh "
    "frequency. The server has no gear fault test, so it cannot confirm or rule "
    "out a gear fault."
)
NEVER = "Never write that a gear fault is present, confirmed, absent or ruled out"
#: Every description the gear workflow may give, in order.
DESCRIPTIONS = [
    "Pattern consistent with a gear tooth fault, not confirmed",
    "Partial pattern, evidence missing",
    "GMF line without sidebands",
    "No mesh pattern found",
]

PROMPT_MIN = "prompt[minimal]"
PROMPT_FULL = "prompt[full]"
PROMPT_DESC = "prompt description"
SKILL = "plugin/skills/gear-diagnosis/SKILL.md"
AGENT = "plugin/agents/diagnostic-pipeline.md (gear branch)"
PLUGIN_README = "plugin/README.md"
CATALOG = "docs/TOOL_CATALOG.md (gear row)"
README = "README.md (plugin skills)"
SITE = "docs/features.html (plugin)"
INSTRUCTIONS = "server instructions (gear line)"
MANIFEST = "plugin/.claude-plugin/plugin.json"
MARKETPLACE = ".claude-plugin/marketplace.json"

#: Texts that carry the experimental sentence in full, and short texts that
#: only have room for the word.
LABELLED = (PROMPT_MIN, PROMPT_FULL, SKILL, PLUGIN_README)
SHORT = (PROMPT_DESC, AGENT, CATALOG, README, SITE, INSTRUCTIONS, MANIFEST, MARKETPLACE)


def _line(text: str, needle: str) -> str:
    """The one line of *text* that holds *needle*."""
    (line,) = [row for row in text.splitlines() if needle in row]
    return line


def _gear_branch(agent: str) -> str:
    """The agent's gear branch: from its bold heading to the next one."""
    (branch,) = re.findall(r"(?ms)^\*\*If (?:a )?gear .*?(?=^\*\*If )", agent)
    return branch


@functools.lru_cache(maxsize=None)
def surfaces() -> dict[str, str]:
    prompts = rendered_prompt_texts()
    plugin_readme = (PLUGIN_DIR / "README.md").read_text(encoding="utf-8")
    catalog = (REPO_ROOT / "docs" / "TOOL_CATALOG.md").read_text(encoding="utf-8")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    site = (REPO_ROOT / "docs" / "features.html").read_text(encoding="utf-8")
    agent = (PLUGIN_DIR / "agents" / "diagnostic-pipeline.md").read_text("utf-8")
    manifest = json.loads((REPO_ROOT / MANIFEST).read_text(encoding="utf-8"))
    market = json.loads((REPO_ROOT / MARKETPLACE).read_text(encoding="utf-8"))
    return {
        PROMPT_MIN: prompts["prompts.diagnose_gear[minimal]"],
        PROMPT_FULL: prompts["prompts.diagnose_gear[full]"],
        PROMPT_DESC: _registered()[1]["diagnose_gear"],
        SKILL: (REPO_ROOT / SKILL).read_text(encoding="utf-8"),
        AGENT: _gear_branch(agent),
        PLUGIN_README: "\n".join(
            row for row in plugin_readme.splitlines() if "**gear-diagnosis**" in row
        ),
        CATALOG: _line(catalog, "| `diagnose_gear` |"),
        README: re.findall(r"[^,(]*gear-diagnosis", readme)[0],
        SITE: re.findall(r"[^,>]*gear[^,<]*", _line(site, 'plugin-desc">Bearing'))[0],
        INSTRUCTIONS: _line(full_instructions(), "diagnose_gear()"),
        MANIFEST: manifest["description"],
        MARKETPLACE: market["plugins"][0]["description"],
    }


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

#: Wording that promises or states a gear verdict, whatever the case.
VERDICT_RE = re.compile(
    r"gear fault detection"
    r"|gear fault diagnosis"
    r"|bearing/gear fault"
    r"|detect(?:s|ing)? gear"
    r"|gear diagnostic"
    r"|gear signatures"
    r"|(?:tooth|gear) fault(?: is)? confirmed"
    r"|confirmed (?:gear |tooth )?fault"
    r"|strong evidence"
    r"|localized (?:tooth )?damage"
    r"|chipped tooth"
    r"|corroborates? gear fault"
    r"|secondary confirmation"
    r"|uniform wear"
    r"|normal gear operation"
    r"|already conclusive"
    r"|confirmation rule",
    re.IGNORECASE,
)


def verdict_violations(text: str) -> list[str]:
    return [m.group(0) for m in VERDICT_RE.finditer(flat(text))]


def offered_descriptions(text: str) -> list[str]:
    """The quoted or bold names offered in the section that describes the
    pattern, in order. The section ends at the next step heading."""
    (section,) = re.findall(
        r"(?ms)^ *(?:#+ )?STEP \d+: DESCRIBE THE PATTERN$(.*?)^ *(?:#+ )?STEP \d",
        text.replace("### Step", "### STEP").replace(
            "Describe the Pattern", "DESCRIBE THE PATTERN"
        ),
    )
    return re.findall(r'(?m)^ *- (?:"|\*\*)(.+?)(?:"|\*\*)', section)


# ---------------------------------------------------------------------------
# The real surfaces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("surface", LABELLED)
def test_the_experimental_sentence_is_present(surface):
    assert flat(EXPERIMENTAL) in flat(surfaces()[surface])


@pytest.mark.parametrize("surface", SHORT)
def test_every_other_gear_text_says_experimental(surface):
    assert "experimental" in surfaces()[surface].lower()


@pytest.mark.parametrize("surface", [PROMPT_MIN, PROMPT_FULL, SKILL, AGENT])
def test_every_gear_workflow_forbids_a_verdict(surface):
    assert NEVER in flat(surfaces()[surface])


@pytest.mark.parametrize("surface", LABELLED + SHORT)
def test_no_gear_text_states_or_promises_a_verdict(surface):
    assert verdict_violations(surfaces()[surface]) == []


@pytest.mark.parametrize("surface", [PROMPT_MIN, PROMPT_FULL, SKILL])
def test_the_workflow_offers_only_the_listed_descriptions(surface):
    assert offered_descriptions(surfaces()[surface]) == DESCRIPTIONS


@pytest.mark.parametrize("surface", [PROMPT_MIN, PROMPT_FULL, SKILL, AGENT])
def test_the_gear_workflow_never_runs_the_bearing_line_test(surface):
    """check_bearing_faults reads the envelope spectrum; a gear mesh line and
    its sidebands are read from the spectrum itself."""
    assert "check_bearing_faults" not in surfaces()[surface]
    calls = {name for name, _, _ in extract_calls(surfaces()[surface])}
    if surface != AGENT:
        assert "analyze_fft" in calls, "the call scan sees no call"


# ---------------------------------------------------------------------------
# Red paths: the earlier wording, put back on a copy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "earlier",
    [
        '- "Gear tooth fault CONFIRMED" → Requires: GMF harmonics',
        "- Confirmed fault: plan inspection, tooth visual check",
        "- **Gear tooth fault: strong evidence**: GMF harmonics present",
        '- "Possible localized tooth damage" → Partial sidebands',
        '- "Uniform wear / increased load" → Elevated GMF amplitude',
        "| GMF with low harmonics, no sidebands | Normal gear operation |",
        "Detect gear faults through spectral analysis",
        "| `diagnose_gear` | Gear fault detection workflow |",
        "vibration analysis, bearing/gear fault diagnosis, anomaly detection",
    ],
)
@pytest.mark.parametrize("surface", [PROMPT_FULL, SKILL])
def test_the_earlier_wording_is_reported_on_a_copy(surface, earlier):
    assert verdict_violations(surfaces()[surface] + "\n" + earlier)


@pytest.mark.parametrize(
    "surface, quote",
    [(PROMPT_FULL, '"{}"'), (SKILL, "**{}**")],
    ids=["prompt", "skill"],
)
def test_a_verdict_in_new_words_leaves_the_closed_list(surface, quote):
    """A verdict no pattern above knows still changes the list."""
    first = quote.format(DESCRIPTIONS[0])
    assert surfaces()[surface].count(first) == 1
    text = surfaces()[surface].replace(first, quote.format("Tooth breakage proven"))
    assert verdict_violations(text) == []
    assert offered_descriptions(text) == ["Tooth breakage proven", *DESCRIPTIONS[1:]]


def test_the_project_page_names_no_gear_signature():
    for page in ("index.html", "features.html", "demo/index.html", "developers.html"):
        site = (REPO_ROOT / "docs" / page).read_text(encoding="utf-8")
        assert verdict_violations(site.replace("&amp;", "&")) == [], page
    assert verdict_violations("<span>Bearing & gear signatures</span>")
