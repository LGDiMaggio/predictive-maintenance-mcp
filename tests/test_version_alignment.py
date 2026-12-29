"""U10 CI guard: version strings and endpoint counts cannot drift.

Version/count drift is a documented recurring failure here (CITATION.cff
forgotten in past bumps; four different stale tool counts across doc
surfaces at once — audit 4.2/4.7). This guard pins:

- ONE build version across ``pyproject.toml`` and ``src/__init__.py``, and
  ONE released version across ``server.json`` (both version fields: what an
  MCP client installs from PyPI), ``CITATION.cff``, the README citation block
  and ``docs/index.html``. Between releases the build version carries a
  ``.devN`` suffix; without one, the two must be equal;
- the plugin manifest version (``plugin/.claude-plugin/plugin.json``)
  == the plugin entry in ``.claude-plugin/marketplace.json``;
- every "N tools / N prompts / N endpoints / N resources" claim in
  ``README.md`` and ``plugin/README.md`` equals the INTROSPECTED registered
  surface (MCPServer + register_all — the single source of truth);
- every "N skills / N agents / N commands" claim equals the number of
  plugin components actually on disk.

U1 (distribution plan) widened the guarded surfaces after "52 endpoints /
7 skills / 0.8.0 / 86%" shipped stale on the public funnel:

- the count-claim guard also scans ``pyproject.toml``'s ``description`` and
  ``docs/_config.yml``;
- ``docs/index.html`` gets a dedicated scanner
  (:func:`scan_landing_page_claims`): the landing page carries numbers in
  meta/OG/Twitter descriptions, nested JSON-LD strings, animated
  ``data-target`` counters (where the number and its noun live in different
  HTML elements), and a BibTeX block. The scanner DERIVES every occurrence
  from the text — never from a hardcoded list of N known copies;
- coverage percentages are compared against the CI-enforced minimum
  (``[tool.coverage.report] fail_under``), never a measured snapshot;
- ``.zenodo.json`` must parse as strict JSON (a trailing comma shipped).

U11 release-bump touchpoints (must change together, this test enforces it):
pyproject.toml, src/__init__.py, server.json (x2), CITATION.cff, the
README.md BibTeX block, docs/index.html (JSON-LD softwareVersion) and
docs/get-started.html (BibTeX block). The plugin manifests (plugin.json + marketplace.json)
version independently but must match each other.

U2 (README funnel) widened the guarded surfaces again:

- ``docs/TOOL_CATALOG.md`` (the tool catalog migrated out of the README)
  joins the count-claim scan, with its own anti-rot check — its stated
  totals must equal the introspected surface;
- the ``<!-- mcp-name: ... -->`` marker in README.md must equal the
  ``name`` field of ``server.json``. The MCP registry validates PyPI
  package ownership by finding this marker in the long description (the
  README), and losing it fails ``publish-mcp.yml`` only AFTER the
  immutable PyPI upload — forcing a patch release.

U11 (asset ledger) adds a deployment rule: ``docker-compose.yml`` must set
``PMM_LEDGER_DIR`` outside the read-only ``./data`` mount and mount a NAMED
volume there (:func:`compose_ledger_violations`), or the ledger is either
unwritable or lost with the container. The ignore-file side (``data/ledger/``
in ``.gitignore`` and ``.dockerignore``) is guarded in
``tests/test_signal_measurement.py::TestPackaging``.
"""

import copy
import json
import re
import tomllib
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import pytest
import yaml
from mcp.server.mcpserver import MCPServer

from predictive_maintenance_mcp.mcp_tools import register_all

REPO_ROOT = Path(__file__).resolve().parents[1]


def _read(relative: str) -> str:
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


#: docs/index.html version markers, shared by the package-version alignment
#: and the landing-page scanner below.
_SOFTWARE_VERSION_RE = re.compile(r'"softwareVersion"\s*:\s*"([^"]+)"')
_BIBTEX_VERSION_RE = re.compile(r"\bversion\s*=\s*\{([^}]+)\}")


# ---------------------------------------------------------------------------
# Version strings
# ---------------------------------------------------------------------------


def collect_build_versions() -> dict[str, str]:
    """Every place that says which version this source tree builds."""
    versions = {}
    versions["pyproject.toml"] = tomllib.loads(_read("pyproject.toml"))["project"][
        "version"
    ]
    m = re.search(r'^__version__ = "([^"]+)"', _read("src/__init__.py"), re.M)
    assert m, "src/__init__.py: __version__ not found"
    versions["src/__init__.py"] = m.group(1)
    return versions


def collect_released_versions() -> dict[str, str]:
    """Every public place that names the last released version."""
    versions = {}
    server_json = json.loads(_read("server.json"))
    versions["server.json (top-level)"] = server_json["version"]
    versions["server.json (packages[0])"] = server_json["packages"][0]["version"]

    # CITATION.cff declares the version TWICE: the top-level ``version:`` and
    # the indented ``preferred-citation.version:``. The old ``^version:``
    # anchor only caught the top-level one, so the indented copy silently
    # drifted (it was stuck at 0.8.1 while everything else moved to 0.9.0).
    # Capture BOTH occurrences (leading whitespace allowed) so the guard
    # covers the preferred-citation version too.
    cff_versions = re.findall(r"^\s*version:\s*(\S+)\s*$", _read("CITATION.cff"), re.M)
    assert len(cff_versions) >= 2, (
        f"CITATION.cff: expected both the top-level and preferred-citation "
        f"version fields, found {cff_versions}"
    )
    versions["CITATION.cff (top-level)"] = cff_versions[0]
    versions["CITATION.cff (preferred-citation)"] = cff_versions[1]

    m = _BIBTEX_VERSION_RE.search(_read("README.md"))
    assert m, "README.md: BibTeX version field not found"
    versions["README.md (BibTeX)"] = m.group(1).strip()

    # The website declares the version TWICE: the JSON-LD ``softwareVersion``
    # of the home page and the copyable BibTeX block of the "Get started"
    # page. Both sat at 0.8.0 while the package moved to 0.12.0 — exactly the
    # drift class this module exists for — so both join the alignment set.
    m = _SOFTWARE_VERSION_RE.search(_read("docs/index.html"))
    assert m, "docs/index.html: JSON-LD softwareVersion not found"
    versions["docs/index.html (JSON-LD softwareVersion)"] = m.group(1)
    m = _BIBTEX_VERSION_RE.search(_read("docs/get-started.html"))
    assert m, "docs/get-started.html: BibTeX version field not found"
    versions["docs/get-started.html (BibTeX)"] = m.group(1).strip()
    return versions


def version_violations(build: dict[str, str], released: dict[str, str]) -> list[str]:
    """What is wrong between the build version and the released one."""
    problems = [
        f"{label} version strings diverged: {versions}"
        for label, versions in (("build", build), ("released", released))
        if len(set(versions.values())) != 1
    ]
    if problems:
        return problems
    (built,), (public,) = set(build.values()), set(released.values())
    if built != public and not re.fullmatch(r"\d+\.\d+\.\d+\.dev\d+", built):
        return [f"build version {built} is no development version, but {public} is out"]
    return []


class TestPackageVersionAlignment:
    def test_the_repository_declares_one_build_and_one_released_version(self):
        build, released = collect_build_versions(), collect_released_versions()
        assert version_violations(build, released) == []

    @pytest.mark.parametrize("built", ["1.2.3", "1.3.0.dev0"])
    def test_a_release_and_a_development_version_pass(self, built):
        assert version_violations({"a": built, "b": built}, {"c": "1.2.3"}) == []

    @pytest.mark.parametrize(
        "build, released, expected",
        [
            (("1.3.0.dev0", "1.2.3"), ("1.2.3", "1.2.3"), "build version strings"),
            (("1.2.3", "1.2.3"), ("1.2.3", "1.2.2"), "released version strings"),
            (("1.3.0", "1.3.0"), ("1.2.3", "1.2.3"), "is no development version"),
        ],
    )
    def test_each_disagreement_is_reported(self, build, released, expected):
        (problem,) = version_violations(
            dict(zip("ab", build)), dict(zip("cd", released))
        )
        assert expected in problem

    def test_plugin_manifest_versions_match(self):
        plugin_version = json.loads(_read("plugin/.claude-plugin/plugin.json"))[
            "version"
        ]
        marketplace = json.loads(_read(".claude-plugin/marketplace.json"))
        entries = [
            p for p in marketplace["plugins"] if p["name"] == "predictive-maintenance"
        ]
        assert len(entries) == 1, "marketplace.json: plugin entry missing/duplicated"
        assert entries[0]["version"] == plugin_version, (
            f"plugin.json says {plugin_version}, marketplace.json says "
            f"{entries[0]['version']}"
        )


# ---------------------------------------------------------------------------
# MCP registry ownership marker (U2)
# ---------------------------------------------------------------------------

_MCP_NAME_RE = re.compile(r"<!--\s*mcp-name:\s*(\S+)\s*-->")


def mcp_name_marker_violations(readme_text: str, expected_name: str) -> list[str]:
    """Every way the README can break MCP-registry ownership validation.

    Pure over its inputs so each failure mode can be mutation-tested on
    small fixtures: the marker missing entirely; the marker naming a
    different server than *expected_name*; the marker sitting after the
    first '## ' section heading (outside the header block, where a
    section-level restructure is most likely to orphan or delete it).
    """
    m = _MCP_NAME_RE.search(readme_text)
    if m is None:
        return ["<!-- mcp-name: ... --> marker not found"]
    violations: list[str] = []
    if m.group(1) != expected_name:
        violations.append(
            f"mcp-name marker says {m.group(1)!r} but server.json name is "
            f"{expected_name!r}"
        )
    first_section = readme_text.find("\n## ")
    if first_section != -1 and m.start() > first_section:
        violations.append(
            "the mcp-name marker must appear before the first '## ' section " "heading"
        )
    return violations


class TestMcpNameMarker:
    """README must carry the registry ownership marker, equal to server.json.

    The MCP registry validates PyPI-package ownership by finding
    ``<!-- mcp-name: ... -->`` in the package long description (the README).
    Losing or mistyping the marker — e.g. in a README restructure — fails
    ``publish-mcp.yml`` only AFTER the immutable PyPI upload, forcing a
    patch release. This turns the constraint into an executable check.
    """

    def test_readme_marker_is_valid(self):
        expected = json.loads(_read("server.json"))["name"]
        violations = mcp_name_marker_violations(_read("README.md"), expected)
        assert violations == [], "README.md: " + "; ".join(violations)

    def test_readme_still_has_a_section_heading(self):
        """Anti-rot for the header-block rule: it compares the marker's
        position against the first '## ' heading, so a README with no such
        heading would make that check vacuously green."""
        assert "\n## " in _read("README.md"), (
            "README.md has no '## ' section headings — the mcp-name "
            "header-block check has nothing to anchor to"
        )


#: Synthetic README fixture for the marker mutations — deliberately NOT the
#: real README, so these tests exercise the checker, not the repo state.
_MARKER_FIXTURE = (
    "# Predictive Maintenance MCP\n"
    "\n"
    "<!-- mcp-name: io.github.acme/pmm -->\n"
    "\n"
    "Intro paragraph.\n"
    "\n"
    "## Install\n"
    "\n"
    "pip install pmm\n"
)


class TestMcpNameMarkerMutations:
    """Executable proof the marker check catches each failure mode (and
    stays green on clean input)."""

    def test_clean_fixture_is_green(self):
        assert mcp_name_marker_violations(_MARKER_FIXTURE, "io.github.acme/pmm") == []

    def test_missing_marker_goes_red(self):
        mutated = _MARKER_FIXTURE.replace("<!-- mcp-name: io.github.acme/pmm -->\n", "")
        violations = mcp_name_marker_violations(mutated, "io.github.acme/pmm")
        assert any("not found" in v for v in violations), violations

    def test_name_mismatch_goes_red(self):
        violations = mcp_name_marker_violations(_MARKER_FIXTURE, "io.github.acme/other")
        assert any(
            "io.github.acme/pmm" in v and "io.github.acme/other" in v
            for v in violations
        ), violations

    def test_marker_after_first_heading_goes_red(self):
        marker = "<!-- mcp-name: io.github.acme/pmm -->\n"
        mutated = _MARKER_FIXTURE.replace(marker + "\n", "") + "\n" + marker
        violations = mcp_name_marker_violations(mutated, "io.github.acme/pmm")
        assert any("before the first" in v for v in violations), violations


# ---------------------------------------------------------------------------
# Endpoint counts: docs vs the introspected registered surface
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def surface_counts() -> dict[str, int]:
    mcp = MCPServer("version-alignment-guard")
    register_all(mcp)
    n_tools = len(mcp._tool_manager._tools)
    n_resources = len(mcp._resource_manager._resources) + len(
        mcp._resource_manager._templates
    )
    n_prompts = len(mcp._prompt_manager._prompts)
    return {
        "tools": n_tools,
        "resources": n_resources,
        "prompts": n_prompts,
        "endpoints": n_tools + n_resources + n_prompts,
    }


@pytest.fixture(scope="module")
def component_counts() -> dict[str, int]:
    return {
        "skills": len(list((REPO_ROOT / "plugin" / "skills").glob("*/SKILL.md"))),
        "agents": len(list((REPO_ROOT / "plugin" / "agents").glob("*.md"))),
        "commands": len(list((REPO_ROOT / "plugin" / "commands").glob("*.md"))),
    }


#: Numeric claims recognized on the prose surfaces, per counted kind.
#: "coverage" is special: its expected value is the CI-enforced minimum
#: (``fail_under``), not a surface count.
CLAIM_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "tools": [re.compile(r"\b(\d+)\s+(?:specialized\s+)?(?:MCP\s+)?tools\b", re.I)],
    "endpoints": [
        re.compile(r"\b(\d+)\s+(?:specialized\s+)?(?:MCP\s+)?endpoints\b", re.I)
    ],
    "prompts": [re.compile(r"\b(\d+)\s+(?:MCP\s+|guided\s+)?prompts\b", re.I)],
    "resources": [re.compile(r"\b(\d+)\s+(?:MCP\s+)?resources?\b", re.I)],
    "skills": [
        re.compile(r"\b(\d+)\s+(?:diagnostic\s+|domain\s+|Claude\s+)?skills\b", re.I),
        re.compile(r"\bSkills\s*\((\d+)\)", re.I),
    ],
    "agents": [
        re.compile(r"\b(\d+)\s+(?:autonomous\s+)?agents\b", re.I),
        re.compile(r"\bAgents\s*\((\d+)\)", re.I),
    ],
    "commands": [
        re.compile(r"\b(\d+)\s+(?:slash\s+)?commands\b", re.I),
        re.compile(r"\bCommands\s*\((\d+)\)", re.I),
    ],
    "coverage": [
        # "86% test coverage" / "85%+ test coverage"
        re.compile(r"\b(\d+)\s*%\+?\s+test\s+coverage\b", re.I),
        # "test coverage: 85%" / "test coverage of 85%"
        re.compile(r"\btest\s+coverage\b\D{0,15}?(\d+)\s*%", re.I),
    ],
}

README_FILES = ["README.md", "plugin/README.md"]


def _pyproject_description() -> str:
    return tomllib.loads(_read("pyproject.toml"))["project"]["description"]


#: Every public prose surface the count-claim guard scans, mapping a display
#: name (used in test ids and failure messages) to a loader for its text.
#: docs/index.html is NOT here: its numbers hide in data-target attributes
#: and JSON-LD, so it gets the dedicated scanner below.
COUNTED_PROSE_SURFACES: dict[str, Callable[[], str]] = {
    "README.md": lambda: _read("README.md"),
    "plugin/README.md": lambda: _read("plugin/README.md"),
    "pyproject.toml (project.description)": _pyproject_description,
    "docs/_config.yml": lambda: _read("docs/_config.yml"),
    "docs/TOOL_CATALOG.md": lambda: _read("docs/TOOL_CATALOG.md"),
}

#: Surfaces that describe the main branch: their tool, endpoint, prompt and
#: resource counts must equal the registered surface.
MAIN_BRANCH_SURFACES = ["README.md", "plugin/README.md", "docs/TOOL_CATALOG.md"]

#: Surfaces that describe the published package (its PyPI metadata and the
#: site): they state no tool, endpoint, prompt or resource count, so a count of
#: the main branch is never read as what a published release contains.
#: docs/index.html follows the same rule through scan_landing_page_claims.
RELEASE_FACING_SURFACES = ["pyproject.toml (project.description)", "docs/_config.yml"]

SURFACE_KINDS = ("tools", "endpoints", "prompts", "resources")

#: Any number before a surface noun, with an optional '+', up to two words
#: between ('40+ MCP tools', '39 diagnostic tools'), matched after HTML tags
#: are removed ('<strong>42</strong> MCP endpoints'). Release-facing surfaces
#: must contain none.
_SURFACE_COUNT_RE = re.compile(
    r"\b(\d[\d,]*)\+?\s+(?:[\w-]+\s+){0,2}(tools|endpoints|prompts|resources?)\b",
    re.I,
)


def _surface_count_mentions(text: str) -> list[str]:
    """Every surface count in *text*, in any of the forms above.

    The raw text is scanned for counts inside attributes (meta descriptions)
    and the text without tags for counts split by inline markup.
    """
    found: list[str] = []
    for source in (text, re.sub(r"<[^>]+>", "", text)):
        for m in _SURFACE_COUNT_RE.finditer(source):
            if m.group(0) not in found:
                found.append(m.group(0))
    return found


#: Tool names of the latest published release (0.14.0). Update it in the
#: release that ships the unreleased tools.
RELEASED_TOOLS = frozenset(
    {
        "analyze_envelope",
        "analyze_fft",
        "analyze_signal_trend",
        "analyze_statistics",
        "assess_asset_change",
        "assess_severity",
        "assess_shaft_fault_evidence",
        "calculate_bearing_characteristic_frequencies",
        "check_bearing_faults",
        "clear_signals",
        "compute_power_spectral_density",
        "compute_spectrogram_stft",
        "declare_healthy_baseline",
        "declare_measurement_point",
        "diagnose_vibration",
        "estimate_rul",
        "extract_features_from_signal",
        "extract_manual_specs",
        "forecast_asset_indicator",
        "generate_diagnostic_report",
        "generate_diagnostic_report_docx",
        "generate_envelope_report",
        "generate_feature_comparison_report",
        "generate_fft_report",
        "generate_iso_report",
        "generate_maintenance_recommendations",
        "generate_pca_visualization_report",
        "generate_test_signal",
        "get_asset_history",
        "get_signal_imports",
        "get_signal_info",
        "import_signal_file",
        "inspect_signal_file",
        "list_html_reports",
        "list_machine_manuals",
        "list_signals",
        "load_signal",
        "plot_signal",
        "predict_anomalies",
        "read_manual_excerpt",
        "search_bearing_catalog",
        "search_documentation",
        "train_anomaly_model",
        "validate_signal_import",
    }
)

#: Tools registered on the main branch that no published release contains:
#: exactly the registered tools outside RELEASED_TOOLS (checked below). The
#: catalog rows, the CHANGELOG [Unreleased] section and the main-branch
#: pointer are checked against it.
UNRELEASED_TOOLS: frozenset[str] = frozenset()
UNRELEASED_MARKER = "Unreleased: main branch only"
UNRELEASED_POINTER = "listed under Unreleased in the"


#: The surface that is rewritten once a release is published and its installation
#: checked. The release build itself may still carry the pointer there; main's next
#: development version may not.
REWRITTEN_AFTER_PUBLICATION = frozenset({"plugin/README.md"})


def pointer_violations(surface: str, text: str, unreleased, build: str) -> list[str]:
    """What is wrong with *surface*'s pointer to the unreleased tools."""
    points = UNRELEASED_POINTER in text
    if unreleased and not points:
        return [
            f"{surface}: states main-branch counts without the pointer "
            f"{UNRELEASED_POINTER!r} to the CHANGELOG's Unreleased section"
        ]
    waits = ".dev" not in build and surface in REWRITTEN_AFTER_PUBLICATION
    if points and not unreleased and not waits:
        return [f"{surface}: every tool is released, but it still points to Unreleased"]
    return []


@pytest.fixture(scope="module")
def coverage_minimum() -> int:
    """The CI-enforced coverage floor — the only coverage number a public
    surface may state (a measured snapshot always goes stale; 86% shipped
    while CI enforced 85%)."""
    pyproject = tomllib.loads(_read("pyproject.toml"))
    return int(pyproject["tool"]["coverage"]["report"]["fail_under"])


def _claims(text: str, kind: str) -> list[tuple[int, str]]:
    """All numeric claims of *kind* in *text* as (value, matched snippet)."""
    found = []
    for pattern in CLAIM_PATTERNS[kind]:
        for m in pattern.finditer(text):
            found.append((int(m.group(1)), m.group(0)))
    return found


class TestEndpointCountClaims:
    @pytest.mark.parametrize("surface", MAIN_BRANCH_SURFACES)
    @pytest.mark.parametrize("kind", SURFACE_KINDS)
    def test_surface_claims_match_introspection(self, surface, kind, surface_counts):
        text = COUNTED_PROSE_SURFACES[surface]()
        expected = surface_counts[kind]
        wrong = [
            f"{surface}: claims '{snippet}' but the registered surface has "
            f"{expected} {kind}"
            for value, snippet in _claims(text, kind)
            if value != expected
        ]
        assert wrong == [], "\n".join(wrong)

    @pytest.mark.parametrize("surface", COUNTED_PROSE_SURFACES)
    @pytest.mark.parametrize("kind", ["skills", "agents", "commands"])
    def test_component_claims_match_disk(self, surface, kind, component_counts):
        text = COUNTED_PROSE_SURFACES[surface]()
        expected = component_counts[kind]
        wrong = [
            f"{surface}: claims '{snippet}' but plugin/ contains " f"{expected} {kind}"
            for value, snippet in _claims(text, kind)
            if value != expected
        ]
        assert wrong == [], "\n".join(wrong)

    @pytest.mark.parametrize("surface", COUNTED_PROSE_SURFACES)
    def test_coverage_claims_state_the_ci_minimum(self, surface, coverage_minimum):
        text = COUNTED_PROSE_SURFACES[surface]()
        wrong = [
            f"{surface}: claims '{snippet}' but the CI-enforced coverage "
            f"minimum (fail_under) is {coverage_minimum}"
            for value, snippet in _claims(text, "coverage")
            if value != coverage_minimum
        ]
        assert wrong == [], "\n".join(wrong)

    def test_readme_coverage_claim_recognizable(self):
        """Anti-rot: README states a coverage number on purpose (bound to
        fail_under). If the wording drifts out of CLAIM_PATTERNS, fail here
        instead of the guard silently checking nothing."""
        assert _claims(_read("README.md"), "coverage"), (
            "README.md: no recognizable coverage claim found — either the "
            "number was removed or the wording escaped CLAIM_PATTERNS"
        )

    @pytest.mark.parametrize("surface", RELEASE_FACING_SURFACES)
    def test_release_facing_surfaces_state_no_surface_count(self, surface):
        """The published package's descriptions carry no count of the main
        branch's surface: a count there would read as what PyPI ships."""
        found = _surface_count_mentions(COUNTED_PROSE_SURFACES[surface]())
        assert found == [], (
            f"{surface} describes the published package but states {found}; "
            f"state counts only on the main-branch surfaces"
        )

    def test_tool_catalog_states_its_totals(self):
        """Anti-rot for the migrated catalog page (U2): it must keep a
        recognizable total for endpoints, tools AND prompts — the whole
        point of the page is the complete guarded inventory."""
        text = COUNTED_PROSE_SURFACES["docs/TOOL_CATALOG.md"]()
        for kind in ("endpoints", "tools", "prompts"):
            assert _claims(text, kind), (
                f"docs/TOOL_CATALOG.md: no recognizable '{kind}' count claim "
                f"found — either the total was removed or the wording escaped "
                f"CLAIM_PATTERNS"
            )

    @pytest.mark.parametrize("readme", README_FILES)
    def test_readmes_state_the_tool_count(self, readme):
        """Anti-rot: each README must make at least one tool-count claim the
        guard can check (if the wording drifts out of CLAIM_PATTERNS, this
        fails instead of the guard silently checking nothing)."""
        assert _claims(_read(readme), "tools"), (
            f"{readme}: no recognizable 'N tools' claim found — either the "
            f"count was removed or the wording escaped CLAIM_PATTERNS"
        )

    def test_plugin_readme_states_component_counts(self):
        text = _read("plugin/README.md")
        for kind in ("skills", "agents", "commands"):
            assert _claims(
                text, kind
            ), f"plugin/README.md: no recognizable '{kind}' count claim"

    @pytest.mark.parametrize("surface", MAIN_BRANCH_SURFACES)
    def test_main_branch_surfaces_point_to_the_unreleased_tools(self, surface):
        """A main-branch count is distinguished from what PyPI ships, and only
        while the two differ."""
        text = COUNTED_PROSE_SURFACES[surface]()
        build = collect_build_versions()["pyproject.toml"]
        assert pointer_violations(surface, text, UNRELEASED_TOOLS, build) == []

    @pytest.mark.parametrize(
        "surface, points, unreleased, build, expected",
        [
            ("README.md", True, {"a_tool"}, "1.3.0.dev0", None),
            ("README.md", False, frozenset(), "1.3.0", None),
            ("README.md", False, {"a_tool"}, "1.3.0.dev0", "without the pointer"),
            ("README.md", True, frozenset(), "1.3.0", "still points"),
            ("plugin/README.md", True, frozenset(), "1.3.0", None),
            ("plugin/README.md", True, frozenset(), "1.4.0.dev0", "still points"),
        ],
    )
    def test_the_pointer_follows_the_unreleased_tools(
        self, surface, points, unreleased, build, expected
    ):
        text = f"44 tools, {UNRELEASED_POINTER} CHANGELOG" if points else "44 tools"
        problems = pointer_violations(surface, text, unreleased, build)
        assert problems == [] if expected is None else expected in problems[0]

    def test_expected_final_surface(self, surface_counts):
        """The current surface, restated here so a surface change makes
        BOTH the inventory test and the doc guards go red together.

        v0.10 added generate_diagnostic_report (33 -> 34 tools); the asset
        ledger (U7) added declare_measurement_point, declare_healthy_baseline,
        get_asset_history and assess_asset_change (34 -> 38 tools); forecast
        PR 1 added forecast_asset_indicator (38 -> 39 tools); the
        shaft-order evidence added assess_shaft_fault_evidence (39 -> 40
        tools); the signal import added inspect_signal_file,
        validate_signal_import, import_signal_file and get_signal_imports
        (40 -> 44 tools) and the guided_signal_import prompt (3 -> 4
        prompts). v0.14.0 ships them. The additions register lives in
        tests/test_surface_parity.py."""
        assert surface_counts == {
            "tools": 44,
            "resources": 0,
            "prompts": 4,
            "endpoints": 48,
        }


@pytest.fixture(scope="module")
def registered() -> set[str]:
    mcp = MCPServer("unreleased-tools-guard")
    register_all(mcp)
    return set(mcp._tool_manager._tools)


class TestUnreleasedTools:
    """Every tool the main branch has and no published release contains is
    named as such where tools are listed one by one."""

    def test_every_registered_tool_is_released_or_unreleased(self, registered):
        """A new tool cannot slip through unclassified, and none is both."""
        assert not RELEASED_TOOLS & UNRELEASED_TOOLS
        assert registered == RELEASED_TOOLS | UNRELEASED_TOOLS, {
            "unclassified": sorted(registered - RELEASED_TOOLS - UNRELEASED_TOOLS),
            "not registered": sorted((RELEASED_TOOLS | UNRELEASED_TOOLS) - registered),
        }

    def test_catalog_marks_exactly_the_unreleased_tools(self, registered):
        rows = dict(
            re.findall(
                r"^\| `([a-z_]+)` \|(.*)\|\s*$",
                _read("docs/TOOL_CATALOG.md"),
                re.MULTILINE,
            )
        )
        assert UNRELEASED_TOOLS <= set(rows), UNRELEASED_TOOLS - set(rows)
        wrong = [
            name
            for name, cell in rows.items()
            if name in registered
            and (UNRELEASED_MARKER in cell) != (name in UNRELEASED_TOOLS)
        ]
        assert wrong == [], (
            f"docs/TOOL_CATALOG.md: the {UNRELEASED_MARKER!r} marker must be on "
            f"exactly the rows of UNRELEASED_TOOLS; wrong rows: {wrong}"
        )

    def test_changelog_unreleased_section_names_every_unreleased_tool(self):
        changelog = _read("CHANGELOG.md")
        start = changelog.index("## [Unreleased]")
        section = changelog[start : changelog.index("\n## [", start + 1)]
        missing = sorted(t for t in UNRELEASED_TOOLS if f"`{t}`" not in section)
        assert missing == [], (
            f"CHANGELOG.md [Unreleased] does not name {missing}, so the "
            f"main-branch pointer to it would be wrong"
        )


# ---------------------------------------------------------------------------
# The website: meta descriptions, JSON-LD, counters, BibTeX
# ---------------------------------------------------------------------------

_DATA_TARGET_RE = re.compile(r'data-target="(\d+)"')
#: An animated counter paired with its sibling label — the number lives in a
#: ``data-target`` attribute, the noun in the adjacent ``num-label`` element.
_COUNTER_WITH_LABEL_RE = re.compile(
    r'data-target="(\d+)"[^>]*>[^<]*</div>\s*<div class="num-label">([^<]+)</div>'
)

#: Counter-label substring (lowercased) -> expected-value key. First hit wins.
_COUNTER_LABEL_KINDS: list[tuple[str, str]] = [
    ("endpoint", "endpoints"),
    ("tool", "tools"),
    ("skill", "skills"),
    ("prompt", "prompts"),
    ("agent", "agents"),
    ("command", "commands"),
    ("coverage", "coverage"),
]


def scan_landing_page_claims(text: str, expected: dict[str, int | str]) -> list[str]:
    """Every wrong numeric or version claim in landing-page *text*.

    Occurrence-agnostic by design: claims are DERIVED by scanning the text —
    prose/meta/JSON-LD strings via CLAIM_PATTERNS, animated counters via
    their ``data-target`` attribute plus adjacent label, versions via the
    JSON-LD ``softwareVersion`` and BibTeX markers — never from a hardcoded
    list of N known copies, so adding or removing a copy keeps the guard
    valid. Pure function over text so it can be mutation-tested on small
    fixtures (same shape as the CWRU drift guard).

    *expected* carries the plugin component counts, the CI coverage minimum
    under ``"coverage"``, and the released version under ``"version"``. The
    page describes the published package, so any tool, endpoint, prompt or
    resource count (SURFACE_KINDS) is itself a finding.
    """
    findings: list[str] = []

    # 1. Text claims where the noun sits next to the number (prose, meta/OG/
    #    Twitter descriptions, nested JSON-LD strings — all just text here).
    for snippet in _surface_count_mentions(text):
        findings.append(
            f"states '{snippet}': the landing page describes the published "
            f"package and states no tool, endpoint, prompt or resource count"
        )
    for kind in CLAIM_PATTERNS:
        if kind in SURFACE_KINDS:
            continue
        for value, snippet in _claims(text, kind):
            if value != expected[kind]:
                findings.append(
                    f"claims '{snippet}' but the real value is "
                    f"{expected[kind]} ({kind})"
                )

    # 2. Animated counters. Every data-target must be classifiable via its
    #    label — an unlabeled or unrecognized counter is itself a finding,
    #    because it would be a number outside any guard.
    labelled = _COUNTER_WITH_LABEL_RE.findall(text)
    n_targets = len(_DATA_TARGET_RE.findall(text))
    if len(labelled) != n_targets:
        findings.append(
            f"{n_targets} data-target counters but only {len(labelled)} have "
            f"an adjacent num-label — every counter needs a label the guard "
            f"can classify"
        )
    for raw_value, label in labelled:
        kind = next(
            (k for sub, k in _COUNTER_LABEL_KINDS if sub in label.lower()), None
        )
        if kind is None:
            findings.append(
                f'counter data-target="{raw_value}" labelled {label!r} is not '
                f"bound to any introspected value — extend _COUNTER_LABEL_KINDS"
            )
        elif kind in SURFACE_KINDS:
            findings.append(
                f'counter data-target="{raw_value}" labelled {label!r} states a '
                f"{kind} count; the landing page states none"
            )
        elif int(raw_value) != expected[kind]:
            findings.append(
                f'counter data-target="{raw_value}" labelled {label!r} should '
                f"be {expected[kind]} ({kind})"
            )

    # 3. Version markers: JSON-LD softwareVersion and the BibTeX block.
    for version in _SOFTWARE_VERSION_RE.findall(text):
        if version != expected["version"]:
            findings.append(
                f'JSON-LD softwareVersion "{version}" != package version '
                f'{expected["version"]}'
            )
    for version in _BIBTEX_VERSION_RE.findall(text):
        if version.strip() != expected["version"]:
            findings.append(
                f"BibTeX version {{{version.strip()}}} != package version "
                f'{expected["version"]}'
            )
    return findings


@pytest.fixture(scope="module")
def landing_expected(surface_counts, component_counts) -> dict[str, int | str]:
    pyproject = tomllib.loads(_read("pyproject.toml"))
    return {
        **surface_counts,
        **component_counts,
        "coverage": int(pyproject["tool"]["coverage"]["report"]["fail_under"]),
        "version": json.loads(_read("server.json"))["version"],
    }


#: The pages of the website; each one describes the published package.
SITE_PAGES = [
    "docs/index.html",
    "docs/features.html",
    "docs/developers.html",
    "docs/get-started.html",
    "docs/demo/index.html",
]


class TestLandingPageClaims:
    @pytest.mark.parametrize("page", SITE_PAGES)
    def test_the_page_carries_no_stale_claims(self, page, landing_expected):
        findings = scan_landing_page_claims(_read(page), landing_expected)
        assert findings == [], f"{page}:\n  " + "\n  ".join(findings)

    def test_index_html_remains_scannable(self):
        """Anti-rot: the scanner must keep finding something to check on the
        live page — a restructure that removed all recognizable claims would
        otherwise leave the guard green while checking nothing."""
        text = _read("docs/index.html")
        assert _SOFTWARE_VERSION_RE.search(text), "no JSON-LD softwareVersion"
        assert _claims(text, "skills"), "no recognizable skills claim"


#: Synthetic fixture values — deliberately NOT read from the repo, so these
#: mutation tests exercise the scanner itself, not the repo state.
_FIXTURE_EXPECTED: dict[str, int | str] = {
    "tools": 34,
    "endpoints": 37,
    "prompts": 3,
    "resources": 0,
    "skills": 8,
    "agents": 2,
    "commands": 3,
    "coverage": 85,
    "version": "0.12.0",
}

#: Minimal page exercising every claim carrier the scanner knows: meta
#: description, nested JSON-LD strings + softwareVersion, two labelled
#: counters, plain prose, and a BibTeX block. Like the real page, it states no
#: tool, endpoint, prompt or resource count.
_CLEAN_PAGE = """\
<meta name="description" content="Diagnostics via natural language. \
Open-source, runs locally.">
<script type="application/ld+json">
{"softwareVersion": "0.12.0",
 "featureList": ["Claude Code plugin with 8 skills"],
 "text": "It provides MCP tools for vibration analysis."}
</script>
<div class="num-val" data-target="8">0</div>
<div class="num-label">Diagnostic Skills</div>
<div class="num-val" data-target="85">0</div>
<div class="num-label">%+ Test Coverage (CI Minimum)</div>
<p>8 skills, 2 autonomous agents, 3 slash commands</p>
<pre>version = {0.12.0},</pre>
"""


class TestLandingPageScannerMutations:
    """Executable proof the scanner catches each drift class (and stays
    green on clean input) — small-fixture style, like the CWRU drift guard."""

    def test_clean_fixture_is_green(self):
        assert scan_landing_page_claims(_CLEAN_PAGE, _FIXTURE_EXPECTED) == []

    def test_one_stale_occurrence_among_correct_ones_goes_red(self):
        """The edge case that matters: ONE stale copy among several correct
        ones must be flagged, and only that one."""
        mutated = _CLEAN_PAGE.replace("8 skills", "9 skills", 1)
        findings = scan_landing_page_claims(mutated, _FIXTURE_EXPECTED)
        assert len(findings) == 1, findings
        assert "9 skills" in findings[0]

    @pytest.mark.parametrize(
        "claim",
        [
            "37 MCP endpoints",
            "34 tools",
            "3 prompts",
            "0 resources",
            "40+ MCP tools",
            "39 diagnostic tools",
            "<strong>42</strong> MCP endpoints",
        ],
    )
    def test_any_surface_count_goes_red(self, claim):
        """Even a count equal to the published one: the page states none."""
        mutated = _CLEAN_PAGE.replace("runs locally.", f"{claim}, runs locally.")
        findings = scan_landing_page_claims(mutated, _FIXTURE_EXPECTED)
        plain = re.sub(r"<[^>]+>", "", claim)
        assert len(findings) == 1 and plain in findings[0], findings

    @pytest.mark.parametrize("surface", RELEASE_FACING_SURFACES)
    def test_release_facing_surfaces_go_red_on_other_count_forms(self, surface):
        for claim in ("40+ MCP tools", "39 diagnostic tools", "<b>42</b> endpoints"):
            text = COUNTED_PROSE_SURFACES[surface]() + f" {claim}."
            assert _surface_count_mentions(text), claim

    def test_surface_count_counter_goes_red(self):
        mutated = _CLEAN_PAGE.replace(
            '<div class="num-label">Diagnostic Skills</div>',
            '<div class="num-label">Diagnostic Skills</div>\n'
            '<div class="num-val" data-target="37">0</div>\n'
            '<div class="num-label">MCP Endpoints</div>',
        )
        findings = scan_landing_page_claims(mutated, _FIXTURE_EXPECTED)
        assert any(
            'data-target="37"' in f and "MCP Endpoints" in f for f in findings
        ), findings

    def test_stale_counter_data_target_goes_red(self):
        mutated = _CLEAN_PAGE.replace('data-target="8"', 'data-target="9"')
        findings = scan_landing_page_claims(mutated, _FIXTURE_EXPECTED)
        assert any(
            'data-target="9"' in f and "Diagnostic Skills" in f for f in findings
        ), findings

    def test_stale_coverage_counter_goes_red(self):
        mutated = _CLEAN_PAGE.replace('data-target="85"', 'data-target="86"')
        findings = scan_landing_page_claims(mutated, _FIXTURE_EXPECTED)
        assert any('data-target="86"' in f for f in findings), findings

    def test_stale_software_version_goes_red(self):
        mutated = _CLEAN_PAGE.replace(
            '"softwareVersion": "0.12.0"', '"softwareVersion": "0.8.0"'
        )
        findings = scan_landing_page_claims(mutated, _FIXTURE_EXPECTED)
        assert any("softwareVersion" in f and "0.8.0" in f for f in findings), findings

    def test_stale_bibtex_version_goes_red(self):
        mutated = _CLEAN_PAGE.replace("version = {0.12.0}", "version = {0.8.0}")
        findings = scan_landing_page_claims(mutated, _FIXTURE_EXPECTED)
        assert any("BibTeX" in f and "0.8.0" in f for f in findings), findings

    def test_version_bump_without_page_update_goes_red(self):
        """Simulated release bump: expected version moves, page untouched —
        both version carriers (JSON-LD + BibTeX) must be flagged."""
        bumped = {**_FIXTURE_EXPECTED, "version": "0.13.0"}
        findings = scan_landing_page_claims(_CLEAN_PAGE, bumped)
        assert len(findings) == 2, findings

    def test_unrecognized_counter_label_goes_red(self):
        mutated = _CLEAN_PAGE.replace("Diagnostic Skills</div>", "GitHub Stars</div>")
        findings = scan_landing_page_claims(mutated, _FIXTURE_EXPECTED)
        assert any("GitHub Stars" in f for f in findings), findings

    def test_counter_without_label_goes_red(self):
        mutated = _CLEAN_PAGE.replace(
            '<div class="num-label">Diagnostic Skills</div>', ""
        )
        findings = scan_landing_page_claims(mutated, _FIXTURE_EXPECTED)
        assert any("num-label" in f for f in findings), findings

    def test_claim_pattern_wordings(self):
        """The qualifier spellings the public surfaces actually use must
        stay recognizable to CLAIM_PATTERNS."""
        assert _claims("8 Claude skills", "skills") == [(8, "8 Claude skills")]
        assert _claims("2 autonomous agents", "agents") == [(2, "2 autonomous agents")]
        assert _claims("3 slash commands", "commands") == [(3, "3 slash commands")]
        assert _claims("86% test coverage", "coverage") == [(86, "86% test coverage")]
        assert _claims("85%+ test coverage", "coverage")[0][0] == 85
        assert _claims("test coverage: 85%", "coverage")[0][0] == 85


# ---------------------------------------------------------------------------
# .zenodo.json: Zenodo reads this with a strict JSON parser
# ---------------------------------------------------------------------------


class TestZenodoMetadata:
    def test_zenodo_json_parses_as_strict_json(self):
        """A trailing comma once shipped in the keywords array; json.loads
        (strict, like Zenodo's parser) rejects it, so a deposit would fall
        back to default metadata. Strict parse is the guard."""
        try:
            data = json.loads(_read(".zenodo.json"))
        except json.JSONDecodeError as exc:
            pytest.fail(f".zenodo.json is not strict JSON: {exc}")
        keywords = data.get("keywords", [])
        assert keywords and all(
            isinstance(k, str) and k.strip() for k in keywords
        ), f".zenodo.json: empty or malformed keywords entries: {keywords!r}"


# ---------------------------------------------------------------------------
# Lockfile vs manifest: the drift that shipped the mcp 2.x migration
# ---------------------------------------------------------------------------


class TestLockfileAgreesWithManifest:
    """uv.lock must not contradict pyproject.toml's declared requirements.

    The mcp 1.x -> 2.x migration raised the floor to >=2.0.0 and left the
    lockfile resolving 1.16.0. CI and Docker install with pip and never read
    the lock, so nothing went red; the failure was reserved for whoever ran
    the documented `uv sync`. This repo already turns each such incident into
    a permanent guard (see the endpoint-count and package-version checks
    above) — this is that guard for the lockfile.
    """

    def test_lock_records_the_declared_dependency_specifiers(self):
        lock_path = REPO_ROOT / "uv.lock"
        if not lock_path.exists():
            pytest.skip("no uv.lock in this checkout")

        pyproject = tomllib.loads(
            (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        declared = {}
        for entry in pyproject["project"]["dependencies"]:
            name = re.split(r"[\[><=!~;]", entry, maxsplit=1)[0].strip()
            declared[name.lower()] = entry.strip()

        lock_text = lock_path.read_text(encoding="utf-8")
        mismatches = []
        for name, spec in declared.items():
            # The lock echoes each requirement verbatim in [package.metadata]
            # requires-dist as `specifier = "<constraint>"`.
            constraint = spec[len(spec.split(name)[0]) + len(name) :].strip()
            constraint = constraint.lstrip("]").strip()
            if constraint.startswith("["):
                constraint = constraint.split("]", 1)[-1].strip()
            if not constraint:
                continue
            if f'specifier = "{constraint}"' not in lock_text:
                mismatches.append(f"{name}: pyproject wants {constraint!r}")

        assert mismatches == [], (
            "uv.lock does not record these declared specifiers — run "
            "`uv lock` and commit the result:\n  " + "\n  ".join(mismatches)
        )


# ---------------------------------------------------------------------------
# docker-compose.yml: the asset ledger must outlive the container
# ---------------------------------------------------------------------------

#: The service the compose file runs, the variable that relocates the
#: ledger, and the target of the read-only data mount.
COMPOSE_SERVICE = "mcp-server"
LEDGER_ENV_VAR = "PMM_LEDGER_DIR"
DATA_MOUNT_TARGET = PurePosixPath("/app/data")


def _environment_mapping(environment: object) -> dict[str, str]:
    """Compose's two ``environment`` forms (a mapping, or a list of
    ``KEY=VALUE`` strings) as one ``{key: value}`` dict."""
    if isinstance(environment, dict):
        return {str(k): "" if v is None else str(v) for k, v in environment.items()}
    mapping: dict[str, str] = {}
    for entry in environment or []:
        key, _, value = str(entry).partition("=")
        mapping[key.strip()] = value.strip()
    return mapping


def _mount(entry: object) -> tuple[str, str, bool]:
    """``(source, target, read_only)`` of one service volume entry, in the
    short ``source:target[:mode]`` or the long mapping syntax."""
    if isinstance(entry, dict):
        return (
            str(entry.get("source") or ""),
            str(entry.get("target") or ""),
            bool(entry.get("read_only", False)),
        )
    parts = str(entry).split(":")
    source = parts[0]
    target = parts[1] if len(parts) > 1 else ""
    mode = parts[2] if len(parts) > 2 else ""
    return source, target, "ro" in mode.split(",")


def compose_ledger_violations(compose: dict) -> list[str]:
    """Every way the compose file can lose the ledger, as violation strings.

    Pure over the parsed document so it can be mutation-tested on small
    fixtures. The service must set ``PMM_LEDGER_DIR`` to an absolute path
    outside the read-only ``/app/data`` mount (the code's default,
    ``data/ledger`` under the project root, would land on that mount and
    nothing would be recorded) and mount a NAMED volume, declared under the
    top-level ``volumes``, read-write at that path: a bind mount gives the
    sidecar file locks the semantics of the host's sharing layer rather
    than of a local filesystem, and a path in the container's writable
    layer vanishes with the container. The data mount must stay read-only.
    """
    services = compose.get("services") or {}
    service = services.get(COMPOSE_SERVICE)
    if not isinstance(service, dict):
        return [f"docker-compose.yml: no '{COMPOSE_SERVICE}' service"]
    violations: list[str] = []
    mounts = [_mount(entry) for entry in service.get("volumes") or []]

    for source, target, read_only in mounts:
        if PurePosixPath(target) == DATA_MOUNT_TARGET and not read_only:
            violations.append(
                f"docker-compose.yml: the {DATA_MOUNT_TARGET} mount ({source}) must "
                f"stay read-only: the container never writes raw signals"
            )

    ledger_dir = _environment_mapping(service.get("environment")).get(
        LEDGER_ENV_VAR, ""
    )
    if not ledger_dir:
        violations.append(
            f"docker-compose.yml: service '{COMPOSE_SERVICE}' does not set "
            f"{LEDGER_ENV_VAR}; the default lands under the read-only "
            f"{DATA_MOUNT_TARGET} mount and no measurement is recorded"
        )
        return violations
    ledger_path = PurePosixPath(ledger_dir)
    if not ledger_path.is_absolute():
        violations.append(
            f"docker-compose.yml: {LEDGER_ENV_VAR}={ledger_dir!r} must be an "
            f"absolute container path"
        )
    if ledger_path == DATA_MOUNT_TARGET or DATA_MOUNT_TARGET in ledger_path.parents:
        violations.append(
            f"docker-compose.yml: {LEDGER_ENV_VAR}={ledger_dir!r} lies under the "
            f"read-only {DATA_MOUNT_TARGET} mount"
        )

    at_ledger = [m for m in mounts if PurePosixPath(m[1]) == ledger_path]
    if not at_ledger:
        violations.append(
            f"docker-compose.yml: no volume mounted at {ledger_dir}; the ledger "
            f"would live in the container's writable layer and vanish with it"
        )
        return violations
    source, _, read_only = at_ledger[-1]
    if read_only:
        violations.append(
            f"docker-compose.yml: the volume at {ledger_dir} is read-only; the "
            f"ledger must be writable"
        )
    if not source or source[0] in "./~":
        violations.append(
            f"docker-compose.yml: {source!r} at {ledger_dir} is a bind mount; the "
            f"ledger needs a NAMED volume (file-lock semantics, survival across "
            f"rebuilds)"
        )
    elif source not in (compose.get("volumes") or {}):
        violations.append(
            f"docker-compose.yml: named volume {source!r} at {ledger_dir} is not "
            f"declared under the top-level 'volumes'"
        )
    return violations


class TestComposeLedgerVolume:
    """The real compose file keeps the ledger, and the checker really goes
    red on every way of losing it (small-fixture mutations)."""

    _CLEAN: dict = {
        "services": {
            COMPOSE_SERVICE: {
                "environment": ["MCP_TRANSPORT=sse", f"{LEDGER_ENV_VAR}=/app/ledger"],
                "volumes": ["./data:/app/data:ro", "ledger:/app/ledger"],
            }
        },
        "volumes": {"ledger": None},
    }

    @pytest.fixture(scope="class")
    def compose(self) -> dict:
        return yaml.safe_load(_read("docker-compose.yml"))

    def test_real_compose_file_keeps_the_ledger(self, compose):
        assert compose_ledger_violations(compose) == []

    def test_real_compose_file_actually_parsed(self, compose):
        """Anti-rot: the real file was read into a service with an
        environment and volumes before any 'no violations' is believed."""
        service = compose["services"][COMPOSE_SERVICE]
        assert service.get("environment") and service.get("volumes")

    def _mutated(self, **service_overrides) -> dict:
        doc = copy.deepcopy(self._CLEAN)
        doc["services"][COMPOSE_SERVICE].update(service_overrides)
        return doc

    def test_clean_fixture_is_green(self):
        assert compose_ledger_violations(self._CLEAN) == []

    def test_mapping_environment_form_is_green(self):
        doc = self._mutated(
            environment={"MCP_TRANSPORT": "sse", LEDGER_ENV_VAR: "/app/ledger"}
        )
        assert compose_ledger_violations(doc) == []

    def test_long_volume_syntax_is_green(self):
        doc = self._mutated(
            volumes=[
                {
                    "type": "bind",
                    "source": "./data",
                    "target": "/app/data",
                    "read_only": True,
                },
                {"type": "volume", "source": "ledger", "target": "/app/ledger"},
            ]
        )
        assert compose_ledger_violations(doc) == []

    def test_missing_env_var_goes_red(self):
        doc = self._mutated(environment=["MCP_TRANSPORT=sse"])
        violations = compose_ledger_violations(doc)
        assert any(LEDGER_ENV_VAR in v for v in violations), violations

    def test_ledger_under_the_data_mount_goes_red(self):
        doc = self._mutated(
            environment=[f"{LEDGER_ENV_VAR}=/app/data/ledger"],
            volumes=["./data:/app/data:ro", "ledger:/app/data/ledger"],
        )
        violations = compose_ledger_violations(doc)
        assert any(
            "read-only" in v and "lies under" in v for v in violations
        ), violations

    def test_relative_ledger_path_goes_red(self):
        doc = self._mutated(
            environment=[f"{LEDGER_ENV_VAR}=data/ledger"],
            volumes=["./data:/app/data:ro", "ledger:data/ledger"],
        )
        violations = compose_ledger_violations(doc)
        assert any("absolute" in v for v in violations), violations

    def test_bind_mount_goes_red(self):
        doc = self._mutated(volumes=["./data:/app/data:ro", "./ledger:/app/ledger"])
        violations = compose_ledger_violations(doc)
        assert any("bind mount" in v for v in violations), violations

    def test_undeclared_named_volume_goes_red(self):
        doc = copy.deepcopy(self._CLEAN)
        doc["volumes"] = {}
        violations = compose_ledger_violations(doc)
        assert any("not declared" in v for v in violations), violations

    def test_read_only_ledger_goes_red(self):
        doc = self._mutated(volumes=["./data:/app/data:ro", "ledger:/app/ledger:ro"])
        violations = compose_ledger_violations(doc)
        assert any("read-only" in v and "writable" in v for v in violations), violations

    def test_no_mount_at_the_ledger_path_goes_red(self):
        doc = self._mutated(volumes=["./data:/app/data:ro"])
        violations = compose_ledger_violations(doc)
        assert any("no volume mounted" in v for v in violations), violations

    def test_writable_data_mount_goes_red(self):
        doc = self._mutated(volumes=["./data:/app/data", "ledger:/app/ledger"])
        violations = compose_ledger_violations(doc)
        assert any("stay read-only" in v for v in violations), violations
