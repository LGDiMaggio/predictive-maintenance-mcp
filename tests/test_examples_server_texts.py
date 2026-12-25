"""EXAMPLES.md quotes the server word for word and orders no bearing replacement.

``test_documented_calls`` keeps the calls of EXAMPLES.md executable, but not
what the examples say the server answers. Three checks close part of that gap:

* **Quotes.** Every block quote inside an example is presented as the server's
  own sentence. Example 9 is run here as written, in one MCP session, and its
  two quotes must equal what that session returned. Example 4 quotes the next
  step of an indicated bearing line, which the same session returns, and the
  zone recommendations. A quote in any other example fails until it has a
  source here.
* **Orders.** One reading does not establish a bearing fault, so no line of the
  file may order a bearing replacement or set a deadline for maintenance.
  :func:`orders_in` is a pure function over text, with red cases (the lines
  Example 4 used to have) and lines that must pass.
* **Figures.** The ISO zone limits must equal the server's table, and the
  reading of Example 3 must sit in the zone the server gives it. The bearing
  frequencies and the catalog entry of Example 7 must equal what the server
  returns, and its maintenance excerpt must be in the test manual.

Not checked: the other figures and the response formats of Examples 1 to 7.
Several come from an earlier version, as the note at the start of the file says.

The signal is synthetic and every file is written under a temporary directory.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import Client

from conftest import REPO_ROOT
from predictive_maintenance_mcp import server
from predictive_maintenance_mcp.decision_support.recommendations import ZONE_ENTRIES
from predictive_maintenance_mcp.diagnostics.iso20816 import (
    classify_zone,
    get_zone_boundaries,
)
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository
from test_wire_success_sweep import sweep_sandbox

EXAMPLES = REPO_ROOT / "EXAMPLES.md"
EXAMPLE_COUNT = 9
CALL_TIMEOUT_S = 300
#: What Example 9 tells the reader to replace with the returned path.
PLACEHOLDER = "<filepath returned by generate_test_signal>"

_MAINTENANCE = (
    r"(?:replac\w+|maintenance|repairs?|inspections?|work|actions?|operation)"
)
#: A line that orders a bearing replacement.
_REPLACEMENT = re.compile(
    r"\b(?:schedule|perform|plan|order|carry out|arrange|proceed with|recommend(?:s|ed)?"
    r"|needs?|requires?)\b[^.|]*\breplac(?:e|ed|ing|ement)\b"
    r"|\breplace (?:it|(?:the |this |your )?bearings?)\b"
    r"|\breplace (?:within|immediately|now|at)\b",
    re.IGNORECASE,
)
#: A line that sets a deadline for maintenance.
_DEADLINE = re.compile(
    r"\bwithin (?:\d+(?: ?- ?\d+)?|an?|one|two|the next) (?:hour|day|week|month)s?\b"
    r"|\bnext available window\b"
    rf"|\b{_MAINTENANCE} (?:immediately|at once)\b"
    rf"|\b(?:urgent|immediate) {_MAINTENANCE}\b",
    re.IGNORECASE,
)

#: A zone limit as the response states it, or the range of a zone in mm/s.
_ZONE_LIMIT = re.compile(
    r'"zone_(?P<pair>[A-C]_[B-D])": (?P<limit>[\d.]+)'
    r"|\bZone (?P<zone>[A-D])\b[^\d\n]*"
    r"(?:(?P<low>[\d.]+) - (?P<high>[\d.]+)|> (?P<above>[\d.]+)) mm/s"
)
#: Every velocity of the file, both ends of a range included.
_VELOCITY = re.compile(r"(\d+(?:\.\d+)?)(?= mm/s| - [\d.]+ mm/s)")
#: The machine Example 3 assumes.
MACHINE = (2, "rigid")
MANUAL = REPO_ROOT / "resources" / "machine_manuals" / "test_pump_manual.txt"


def example_sections(text: str) -> dict[int, str]:
    """The text of each ``## Example N:`` section, by number."""
    parts = re.split(r"^## (?=\S)", text, flags=re.MULTILINE)
    found = ((re.match(r"Example (\d+): ", part), part) for part in parts)
    return {int(match.group(1)): part for match, part in found if match}


def block_quotes(section: str) -> list[str]:
    """Each ``>`` block of a section as one line, outside fenced code."""
    prose = re.sub(r"^```.*?^```", "", section, flags=re.DOTALL | re.MULTILINE)
    blocks = re.findall(r"(?:^>.*\n?)+", prose, flags=re.MULTILINE)
    return [
        " ".join(line.removeprefix(">").strip() for line in block.splitlines())
        for block in blocks
    ]


def orders_in(text: str) -> list[str]:
    """The lines that order a bearing replacement or set a deadline."""
    return [
        f"line {number}: {line.strip()}"
        for number, line in enumerate(text.splitlines(), start=1)
        if _REPLACEMENT.search(line) or _DEADLINE.search(line)
    ]


def zone_limits_in(text: str) -> list[tuple[str, tuple[float, ...]]]:
    """The ISO zone limits a text states: ("A_B", (1.4,)) or ("B", (1.4, 2.8))."""
    return [
        (
            match["pair"] or match["zone"],
            tuple(
                float(match[name])
                for name in ("limit", "low", "high", "above")
                if match[name]
            ),
        )
        for match in _ZONE_LIMIT.finditer(text)
    ]


def json_blocks(section: str) -> list[dict[str, Any]]:
    """The parsed ``json`` blocks of a section, in order."""
    blocks = re.findall(r"^```json\n(.*?)^```", section, re.DOTALL | re.MULTILINE)
    return [json.loads(block) for block in blocks]


def documented_calls(section: str) -> list[tuple[str, dict[str, Any]]]:
    """The tool calls of a section's Python blocks, in order."""
    calls = []
    for block in re.findall(
        r"^```python\n(.*?)^```", section, re.DOTALL | re.MULTILINE
    ):
        for statement in ast.parse(block).body:
            assert isinstance(statement, ast.Expr)
            call = statement.value
            assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            assert not call.args, f"{call.func.id} is written with positional arguments"
            calls.append(
                (
                    call.func.id,
                    {k.arg: ast.literal_eval(k.value) for k in call.keywords},
                )
            )
    return calls


@pytest.fixture(scope="module")
def sections() -> dict[int, str]:
    return example_sections(EXAMPLES.read_text(encoding="utf-8"))


async def _run(calls: list[tuple[str, dict[str, Any]]]) -> list[tuple[str, dict]]:
    """Run the calls in one session, with the generated path filled in."""
    results: list[tuple[str, dict]] = []
    generated = None
    async with Client(server.mcp, mode="legacy") as client:
        for tool, arguments in calls:
            arguments = {
                key: generated if value == PLACEHOLDER else value
                for key, value in arguments.items()
            }
            answer = await client.call_tool(
                tool, arguments, read_timeout_seconds=CALL_TIMEOUT_S
            )
            assert not answer.is_error, f"{tool}: {answer.content}"
            returned = answer.structured_content
            assert returned is not None, f"{tool} returned no structured result"
            if tool == "generate_test_signal":
                generated = returned.get("result", returned)["filepath"]
            results.append((tool, returned))
    return results


@pytest.fixture(scope="module")
def session(sections, tmp_path_factory) -> list[tuple[str, dict]]:
    """What the server returns for the calls of Example 9, run as written."""
    root: Path = tmp_path_factory.mktemp("examples")
    repository = get_repository()
    repository.clear_all()
    try:
        with sweep_sandbox(root):
            return anyio.run(_run, documented_calls(sections[9]))
    finally:
        repository.clear_all()


def _in_sandbox(root: Path, calls: list[tuple[str, dict[str, Any]]]) -> list[dict]:
    with sweep_sandbox(root):
        return [result for _, result in anyio.run(_run, calls)]


def _returned(session: list[tuple[str, dict]], tool: str) -> list[dict]:
    return [result for name, result in session if name == tool]


# ---------------------------------------------------------------------------
# The quotes are the server's own sentences
# ---------------------------------------------------------------------------


def test_the_file_has_the_examples_this_module_reads(sections):
    """Anchor: an empty parse would pass every other check."""
    assert sorted(sections) == list(range(1, EXAMPLE_COUNT + 1))


def test_only_examples_with_a_source_here_quote_the_server(sections):
    quoting = [n for n, section in sections.items() if block_quotes(section)]
    assert quoting == [4, 9]


def test_example_9_quotes_what_its_own_calls_return(sections, session):
    (faults,) = _returned(session, "check_bearing_faults")
    without_bearing, with_bearing = _returned(session, "generate_diagnostic_report")
    assert block_quotes(sections[9]) == [
        faults["overall_assessment"],
        without_bearing["verdict"],
    ]
    # Step 5: the second report "includes the same single-spectrum assessment".
    assert faults["overall_assessment"] in with_bearing["verdict"]


def test_example_4_quotes_the_next_step_and_the_zone_recommendations(sections, session):
    (faults,) = _returned(session, "check_bearing_faults")
    assert faults["outcome"] == "indicated"
    assert ZONE_ENTRIES["A"].action == ZONE_ENTRIES["B"].action
    assert block_quotes(sections[4]) == [
        faults["next_step"],
        ZONE_ENTRIES["B"].action,
        ZONE_ENTRIES["C"].action,
    ]


def test_block_quotes_reads_quotes_and_not_code():
    section = "a\n\n> one\n> two\n\n```\n> code\n```\n\n> three\n"
    assert block_quotes(section) == ["one two", "three"]


# ---------------------------------------------------------------------------
# No example orders a bearing replacement from one reading
# ---------------------------------------------------------------------------


def test_no_line_orders_a_replacement_or_sets_a_deadline():
    assert orders_in(EXAMPLES.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(
    "line",
    [
        "- Interpretation: Unsatisfactory - plan maintenance immediately",
        "Immediate Actions:",
        "1. ⚠️ URGENT: Schedule bearing replacement within 1 week",
        "5. Perform bearing replacement during next available window",
        "| Recommendation | Replace within 1 week | ⚠️ URGENT |",
        "Replace the bearing.",
        "The bearing needs to be replaced.",
        "Plan an inspection within 2 weeks.",
    ],
)
def test_an_order_is_reported(line):
    assert orders_in(f"first line\n{line}\n") == [f"line 2: {line}"]


@pytest.mark.parametrize(
    "line",
    [
        ZONE_ENTRIES["C"].action,
        ZONE_ENTRIES["D"].action,
        "(after an inspection, after a bearing replacement), declare them",
        "No recommendation asks for a bearing replacement or sets a deadline.",
        "Plan bearing work only from the inspection that establishes the fault.",
        "To replace the default band, pass both edges.",
    ],
)
def test_other_mentions_pass(line):
    assert orders_in(line) == []


# ---------------------------------------------------------------------------
# The figures of Examples 3 and 7 are the server's
# ---------------------------------------------------------------------------


def test_example_3_states_the_zone_limits_of_the_server(sections):
    """Read from the whole file: a limit in another example fails too."""
    ab, bc, cd = get_zone_boundaries(*MACHINE)
    stated = zone_limits_in(EXAMPLES.read_text(encoding="utf-8"))
    assert stated == zone_limits_in(sections[3])
    assert stated == [
        ("A_B", (ab,)),
        ("B_C", (bc,)),
        ("C_D", (cd,)),
        ("A", (0.0, ab)),
        ("B", (ab, bc)),
        ("C", (bc, cd)),
        ("D", (cd,)),
        ("B", (ab, bc)),  # the compliance report's own zone
    ]


def test_example_3_puts_its_reading_in_the_zone_of_the_server(sections):
    section = sections[3]
    (answer,) = json_blocks(section)
    assert (answer["machine_group"], answer["support_type"]) == MACHINE
    served = classify_zone(answer["rms_velocity"], *MACHINE)
    zone, colour = served["zone"], served["color_code"].capitalize()
    assert answer["severity_zone"] == zone
    assert answer["interpretation"] == served["zone_description"]
    (current,) = [line for line in section.splitlines() if "(CURRENT:" in line]
    assert current.startswith(f"Zone {zone} (")
    assert f"- Severity Zone: {zone} ({colour})\n" in section
    assert f"in Zone {zone} ({served['severity_level'].lower()}" in section
    assert ZONE_ENTRIES[zone].action.rstrip(".") in section


def test_every_velocity_of_the_file_is_a_zone_limit_or_the_reading(sections):
    """Covers the figures in mm/s that no zone name introduces."""
    text = EXAMPLES.read_text(encoding="utf-8")
    (answer,) = json_blocks(sections[3])
    stated = [float(figure) for figure in _VELOCITY.findall(text)]
    assert set(stated) == {0.0, answer["rms_velocity"], *get_zone_boundaries(*MACHINE)}
    assert len(stated) == len(_VELOCITY.findall(sections[3]))


def test_zone_limits_are_read_in_both_forms():
    text = '"zone_A_B": 2.3,\nZone C (x): 3.5 - 5.5 mm/s\nZone D (x): > 5.5 mm/s\n'
    assert zone_limits_in(text) == [("A_B", (2.3,)), ("C", (3.5, 5.5)), ("D", (5.5,))]


def test_example_7_gives_the_figures_the_server_returns(sections, tmp_path):
    section = sections[7]
    _, _, documented, catalog = json_blocks(section)
    (entry,) = catalog.values()
    rpm = float(re.search(r"at (\d+) RPM with:", section).group(1))
    manual_pitch = float(re.search(r"- Pitch diameter: ([\d.]+) mm", section).group(1))
    geometry = {
        "num_balls": entry["num_balls"],
        "ball_diameter_mm": entry["ball_diameter_mm"],
        "contact_angle_deg": 0.0,
        "rpm": rpm,
    }
    tool = "calculate_bearing_characteristic_frequencies"
    served_entry, from_manual, from_catalog = _in_sandbox(
        tmp_path / "bearing",
        [
            ("search_bearing_catalog", {"bearing_id": "6205"}),
            (tool, {**geometry, "pitch_diameter_mm": manual_pitch}),
            (tool, {**geometry, "pitch_diameter_mm": entry["pitch_diameter_mm"]}),
        ],
    )
    assert entry.items() <= served_entry["result"].items()
    assert documented.pop("shaft_frequency_hz") == from_manual.pop("shaft_freq_hz")
    assert documented == from_manual
    # Step 4 states what the catalog's geometry gives, step 7 repeats step 3.
    assert "BPFO {BPFO:.2f} Hz and BPFI {BPFI:.2f} Hz".format(**from_catalog) in section
    assert "BPFO = {BPFO:.2f} Hz, BPFI = {BPFI:.2f} Hz".format(**from_manual) in section


def test_example_7_quotes_the_maintenance_schedule_of_the_manual(sections):
    excerpt = re.search(
        r"^MAINTENANCE SCHEDULE\n-+\n((?:- .*\n)+)", sections[7], re.MULTILINE
    )
    manual = MANUAL.read_text(encoding="utf-8").splitlines()
    assert [ln for ln in excerpt.group(1).splitlines() if ln not in manual] == []
