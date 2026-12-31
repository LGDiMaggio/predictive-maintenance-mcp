"""The README leads each reader to something that exists.

The README is shown on GitHub and, unchanged, on the PyPI page, where a relative link leads nowhere. These tests check
that every link is complete, that every link into this repository names a file and a heading that exist, that both entry
points are there, and that the results the README prints are the ones of the pump example and of the developer page.
Those two are compared with the server by ``test_demo_case.py`` and ``test_use_in_your_agent.py``.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = "https://github.com/LGDiMaggio/predictive-maintenance-mcp/blob/main/"
IMAGES = "https://raw.githubusercontent.com/LGDiMaggio/predictive-maintenance-mcp/main/"
README = (ROOT / "README.md").read_text(encoding="utf-8")
LINKS = sorted(
    set(re.findall(r"\]\(([^)\s]+)\)", README))
    | set(re.findall(r'(?:src|srcset|href)="([^"]+)"', README))
)


def _headings(page: Path) -> set[str]:
    """The anchors GitHub gives to the headings of a page."""
    text = re.sub(
        r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.M | re.S
    )
    anchors = set()
    for title in re.findall(r"^#+ (.+?)\s*$", text, flags=re.M):
        plain = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title).lower()
        anchors.add(re.sub(r"[^\w\- ]", "", plain).replace(" ", "-"))
    return anchors


def link_problem(link: str) -> str | None:
    """Say why a README link leads nowhere, or return None."""
    if link.startswith("#"):
        return (
            None
            if link[1:] in _headings(ROOT / "README.md")
            else "no such heading in the README"
        )
    if not link.startswith("https://"):
        return "a relative link does not work on PyPI"
    for prefix in (PAGES, IMAGES):
        if link.startswith(prefix):
            name, _, anchor = link.removeprefix(prefix).partition("#")
            if not (ROOT / name).exists():
                return "no such file"
            if anchor and anchor not in _headings(ROOT / name):
                return "no such heading"
    return None


def _table(text: str) -> dict[str, str]:
    return dict(re.findall(r"^\| ([^|*]+\?) \| (.+) \|$", text, flags=re.MULTILINE))


def _json_blocks(text: str) -> list[dict]:
    found = re.findall(r"^```json\n(.*?)^```$", text, re.MULTILINE | re.DOTALL)
    return [json.loads(block) for block in found]


@pytest.mark.parametrize("link", LINKS)
def test_every_link_leads_somewhere(link):
    assert link_problem(link) is None


@pytest.mark.parametrize(
    "link",
    ["INSTALL.md", "#no-such-heading", PAGES + "docs/NO_PAGE.md", PAGES + "INSTALL.md#no-such-heading",
     IMAGES + "assets/no-picture.png"],
)  # fmt: skip
def test_a_dead_link_is_reported(link):
    assert link_problem(link)


def test_both_entry_points_lead_to_their_pages():
    header, doors = re.search(
        r"^(\| I look after machines \| I build AI agents or applications \|)\n\|[-| ]+\|\n((?:\|.*\n)+)",
        README, re.MULTILINE,
    ).groups()  # fmt: skip
    machines, agents = (
        " ".join(cells)
        for cells in zip(*(row.strip("|").split("|") for row in doors.splitlines()))
    )
    assert "#a-finished-result" in machines and "QUICKSTART_ENGINEER.md" in machines
    assert (
        "USE_IN_YOUR_AGENT.md" in agents and "QUICKSTART_DEVELOPER.md" in agents
    ), header


def test_the_finished_result_is_the_one_of_the_pump_example():
    example = (ROOT / "examples" / "demo_case" / "README.md").read_text(
        encoding="utf-8"
    )
    section = README.split("## A Finished Result\n")[1].split("\n## ")[0]
    assert len(_table(section)) == 5
    assert _table(section) == _table(example)
    assert "The four measurements are synthetic." in section


def test_the_agent_result_is_the_one_of_the_developer_page():
    page = (ROOT / "docs" / "USE_IN_YOUR_AGENT.md").read_text(encoding="utf-8")
    report = next(block for block in _json_blocks(README) if "recording" in block)
    assert report in _json_blocks(page)
