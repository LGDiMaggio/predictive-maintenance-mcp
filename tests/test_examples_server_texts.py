"""EXAMPLES.md quotes the server word for word and orders no bearing replacement.

``test_documented_calls`` keeps the calls of EXAMPLES.md executable, but not
what the examples say the server answers. Two checks close part of that gap:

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

Not checked: the figures and response formats of Examples 1 to 7. Several come
from an earlier version, as the note at the start of the file says.

The signal is synthetic and every file is written under a temporary directory.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import Client

from conftest import REPO_ROOT
from predictive_maintenance_mcp import server
from predictive_maintenance_mcp.decision_support.recommendations import ZONE_ENTRIES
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
