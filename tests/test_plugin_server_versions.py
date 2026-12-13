"""The plugin README's server versions table states what each server can run.

Each row is computed from the plugin's own "Check the tools first" lists (as in
``test_plugin_tool_check.py``) against a recorded tool list: the current registry for
``main``, the released surfaces for 0.13.0 and 0.13.1, and no tools at all. A row that
overstates or understates what runs, or names the wrong workflows, fails.
"""

from __future__ import annotations

import json

import pytest

from _semantic_guards import PLUGIN_DIR, REPO_ROOT, plugin_markdown
from test_plugin_tool_check import INVENTORY, Workflow, workflows

FIXTURES = REPO_ROOT / "tests" / "fixtures"


def released(version: str) -> frozenset[str]:
    path = FIXTURES / f"released_surface_v{version}.json"
    return frozenset(json.loads(path.read_text("utf-8"))["tools"])


SURFACES = {
    "Built from the `main` branch": INVENTORY,
    "0.13.0 or 0.13.1": released("0.13.0"),
    "None connected": frozenset(),
}


def table(readme: str) -> dict[str, str]:
    """{server cell: what-runs cell} from the README's server versions table."""
    text = readme.replace("\r\n", "\n")
    block = text.split("\n## Server versions\n")[1].split("\n## ")[0]
    rows = [
        r
        for r in block.splitlines()
        if r.startswith("| ") and not r.startswith("| Server")
    ]
    cells = ([c.strip() for c in r.strip().strip("|").split("|")] for r in rows)
    return {c[0]: c[1] for c in cells}


def row_violations(row: str, cell: str, available: frozenset[str]) -> list[str]:
    every: list[Workflow] = workflows(plugin_markdown())
    runs = [w for w in every if w.needed <= available]
    total = len(every)
    if len(runs) == total:
        return (
            []
            if cell == f"All {total} workflows"
            else [f"{row}: should say All {total} workflows"]
        )
    if not runs:
        return (
            [] if cell.startswith("No workflow") else [f"{row}: should say No workflow"]
        )
    out = (
        []
        if cell.startswith(f"{len(runs)} of {total} workflows")
        else [f"{row}: should say {len(runs)} of {total} workflows"]
    )
    out += [
        f"{row}: does not name {w.name}"
        for w in every
        if w not in runs and w.name.lower() not in cell.lower()
    ]
    return out


README = (PLUGIN_DIR / "README.md").read_text("utf-8")


def test_the_table_has_exactly_these_rows():
    assert set(table(README)) == set(SURFACES)


@pytest.mark.parametrize("row", SURFACES)
def test_each_row_states_what_runs(row):
    assert row_violations(row, table(README)[row], SURFACES[row]) == []


def test_the_two_patch_releases_offer_the_same_tools():
    assert released("0.13.0") == released("0.13.1")


#: The plugin README's prerequisites while no published version runs every workflow.
NO_FULL_RELEASE = "No published version has every tool the plugin's workflows need yet"


def full_releases(fixtures=FIXTURES) -> list[str]:
    """Published versions, by their recorded tool lists, that run every workflow."""
    every = workflows(plugin_markdown())
    out = []
    for path in sorted(fixtures.glob("released_surface_v*.json")):
        tools = frozenset(json.loads(path.read_text("utf-8"))["tools"])
        if all(w.needed <= tools for w in every):
            out.append(path.stem.removeprefix("released_surface_v"))
    return out


def prerequisites_violations(readme: str, full: list[str]) -> list[str]:
    says = NO_FULL_RELEASE in readme
    if says and full:
        return [
            f"the prerequisites say no published version runs every workflow, but {full} do"
        ]
    if not says and not full:
        return [
            "the prerequisites do not say that no published version runs every workflow"
        ]
    return []


def test_the_prerequisites_say_whether_a_published_version_runs_every_workflow():
    assert prerequisites_violations(README, full_releases()) == []


# ---------------------------------------------------------------------------
# Red paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "old, new",
    [
        ("15 of 18 workflows", "16 of 18 workflows"),
        ("Indicator projection, shaft-order evidence", "Shaft-order evidence"),
        ("All 18 workflows", "All workflows"),
        ("No workflow: the plugin", "Some workflows: the plugin"),
    ],
)
def test_a_wrong_row_is_reported(old, new):
    assert old in README
    rows = table(README.replace(old, new))
    assert any(row_violations(r, rows[r], SURFACES[r]) for r in SURFACES)


def test_the_prerequisites_sentence_follows_the_recorded_releases(tmp_path):
    for path in FIXTURES.glob("released_surface_v*.json"):
        (tmp_path / path.name).write_text(path.read_text("utf-8"), "utf-8")
    assert full_releases(tmp_path) == []
    (tmp_path / "released_surface_v99.0.0.json").write_text(
        json.dumps({"tools": sorted(INVENTORY)}), "utf-8"
    )
    assert full_releases(tmp_path) == ["99.0.0"]
    assert prerequisites_violations(README, ["99.0.0"]) == [
        "the prerequisites say no published version runs every workflow, but ['99.0.0'] do"
    ]
    assert prerequisites_violations(README.replace(NO_FULL_RELEASE, ""), []) == [
        "the prerequisites do not say that no published version runs every workflow"
    ]


def test_a_server_with_one_more_tool_changes_the_row():
    more = SURFACES["0.13.0 or 0.13.1"] | {"assess_shaft_fault_evidence"}
    assert row_violations("0.13.0 or 0.13.1", table(README)["0.13.0 or 0.13.1"], more)
