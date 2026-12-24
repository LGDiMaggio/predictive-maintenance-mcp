"""U10 CI guard: every documented tool call is executable against the inventory.

Doc/code drift is this repo's #1 recurring bug class (audit 3.1/3.2: the
plugin shipped calls against parameters that never existed; prompts cited a
resource as a tool). This guard makes silent drift impossible:

- It introspects the REAL registered surface (``MCPServer`` + ``register_all``):
  tool names + input-schema parameter names, prompt names + argument names.
- It extracts every call-shaped snippet ``some_tool(kw=..., ...)`` from
  ``plugin/**/*.md`` AND from the RENDERED MCP prompt templates
  (``src/mcp_tools/prompts.py``), then validates each one:
    1. the called name exists on the registered surface (tool or prompt);
    2. every keyword argument is a real parameter of that endpoint;
    3. arguments are keyword-only — positional call examples caused real
       bugs (audit 3.2: ``generate_iso_report`` called positionally put
       ``machine_group`` into ``sampling_rate``). ``...`` placeholders are
       allowed.
- Retired v0.8.x endpoint names must not appear ANYWHERE in the golden-path
  docs (plugin, README.md, docs/TOOL_CATALOG.md, rendered prompts) — not
  even as prose.
- ``docs/TOOL_CATALOG.md`` (the catalog migrated out of the README in U2)
  gets the same call-shape sweep PLUS a name-parity check: the set of
  backticked names in its table rows must equal the registered surface
  exactly, so the catalog can neither list a phantom endpoint nor silently
  omit a real one.
- ``docs/ADAPTER_GUIDE.md`` (U3) gets the same call-shape and retired-names
  sweeps PLUS a declaration-parity check: the parameter names in its marked
  declaration table must equal the raw-declaration surface the code exports
  (``RAW_PARAM_DEFAULTS`` plus the required ``sample_format``/
  ``sampling_rate`` and the unit declaration), including allowed-value
  vocabularies (set-equality, per table cell) and documented defaults (in
  the 'Default' cell specifically) — both directions, so the guide can
  neither document a parameter the code dropped nor omit one it gained.
- The guide's SECOND marked table (asset ledger, U11), the fields of the
  companion's ``measurement`` object, is guarded the same way against the
  leaf module ``signal_acquisition/measurement.py``: name parity both ways
  (required = ``REQUIRED_MEASUREMENT_FIELDS``, optional = the rest of
  ``MEASUREMENT_FIELDS``), the 'Required' cell of every row, the direction
  vocabulary and aliases, and the id / free-text length caps. The
  companion-file paragraph that enumerates the honored keys must name the
  ``measurement`` object next to every raw declaration parameter.
- ``docs/IMPORT_GUIDE.md`` gets the call-shape and retired-names sweeps PLUS
  a vocabulary-parity check: each row of its marked vocabulary table must
  equal a closed vocabulary of the signal import (bases, time-base sources,
  roles, quantities, units, sensitivity units and sources, DC policies, time
  units, dialect and encoding tokens, value statuses, validation outcomes),
  both ways, and the role row must name exactly the importable roles. The
  complete call of its speed section is also run as written, against a file
  synthesized to match its description.
- ``EXAMPLES.md`` gets the same call-shape sweep.

If this test fails after an intentional signature change, fix the docs, not
the guard: the docs are a public API surface.
"""

import json
import math
import re
from pathlib import Path
from typing import Optional, get_args

import pytest
from mcp.server.mcpserver import MCPServer

from predictive_maintenance_mcp.mcp_tools import prompts as prompt_templates
from predictive_maintenance_mcp.mcp_tools import register_all
from predictive_maintenance_mcp.signal_acquisition.loaders import (
    RAW_PARAM_DEFAULTS,
    VALID_BYTE_ORDERS,
    VALID_SAMPLE_FORMATS,
)
from predictive_maintenance_mcp.signal_acquisition.measurement import (
    DIRECTION_ALIASES,
    FREE_TEXT_FIELDS,
    MAX_FREE_TEXT_CHARS,
    MAX_LEDGER_ID_CHARS,
    MEASUREMENT_FIELD_DEFAULTS,
    MEASUREMENT_FIELDS,
    MEASUREMENT_KEY,
    REQUIRED_MEASUREMENT_FIELDS,
    VALID_DIRECTIONS,
)
from predictive_maintenance_mcp.signal_acquisition.import_config import (
    DC_POLICIES,
    DECIMAL_MARKS,
    DELIMITERS,
    ELECTRICAL_UNITS,
    ENCODINGS,
    IMPORTABLE_ROLES,
    QUANTITIES,
    ROLES,
    SENSITIVITY_SOURCES,
    SENSITIVITY_UNITS,
    TIME_BASE_SOURCES,
    TIME_UNITS,
    VALUE_STATUSES,
)
from predictive_maintenance_mcp.signal_acquisition.measurement import UNIT_FAMILIES
from predictive_maintenance_mcp.signal_acquisition.repository import VALID_SIGNAL_UNITS
from predictive_maintenance_mcp.signal_import.attestation import BASES, SPEED_SOURCES
from predictive_maintenance_mcp.signal_import.contracts import ValidationOutcome
from predictive_maintenance_mcp.signal_import.validation import validate_import

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = REPO_ROOT / "plugin"
README = REPO_ROOT / "README.md"
TOOL_CATALOG = REPO_ROOT / "docs" / "TOOL_CATALOG.md"
ADAPTER_GUIDE = REPO_ROOT / "docs" / "ADAPTER_GUIDE.md"
IMPORT_GUIDE = REPO_ROOT / "docs" / "IMPORT_GUIDE.md"
EXAMPLES = REPO_ROOT / "EXAMPLES.md"

# A documented call: snake_case identifier (>= 1 underscore, all lowercase —
# every registered endpoint matches this) IMMEDIATELY followed by "(" so that
# prose like "frequency (f_rot)" never matches.
CALL_RE = re.compile(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\(")

KWARG_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")

#: Argument segments that are documentation placeholders, not arguments.
PLACEHOLDER_ARGS = {"...", "…"}

#: snake_case calls in docs that are NOT MCP endpoints but are allowed
#: (currently none — add here ONLY with a comment justifying the exception).
ALLOWED_NON_ENDPOINT_CALLS: set[str] = set()

#: v0.8.x endpoint names removed by the U9 consolidation (see the OLD_TO_NEW
#: map in tests/test_surface_parity.py) plus names the old plugin invented.
#: None of these may appear in golden-path docs, even as prose.
RETIRED_NAMES = {
    # merged / renamed in U9
    "list_stored_signals",
    "clear_signal",
    "clear_all_signals",
    "compute_envelope_spectrum_tool",
    "evaluate_iso_20816",
    "assess_vibration_severity",
    "check_vibration_alert",
    "check_custom_vibration_alert",
    "check_bearing_fault_peak_tool",
    "check_bearing_faults_direct",
    "lookup_bearing_and_compute_tool",
    "diagnose_vibration_tool",
    "plot_spectrum",
    "plot_envelope",
    "plot_iso_20816_chart",
    "get_report_info",
    "detect_signal_degradation_onset",
    "generate_iso_diagnostic_report",
    # cited by the old plugin but never registered on the modular server
    "list_available_signals",
    "load_and_validate_metadata",
}


# ---------------------------------------------------------------------------
# Inventory introspection + call extraction / validation
# ---------------------------------------------------------------------------


def build_endpoints() -> dict[str, set[str]]:
    """Registered surface as {endpoint name: set of parameter names}."""
    mcp = MCPServer("documented-calls-guard")
    register_all(mcp)
    endpoints = {
        t.name: set(t.parameters.get("properties", {}))
        for t in mcp._tool_manager._tools.values()
    }
    for p in mcp._prompt_manager._prompts.values():
        endpoints[p.name] = {a.name for a in (p.arguments or [])}
    return endpoints


def extract_calls(text: str) -> list[tuple[str, str, int]]:
    """All ``name(args)`` snippets in *text* as (name, args, line_number)."""
    calls = []
    for m in CALL_RE.finditer(text):
        start = m.end()  # index just past "("
        depth, i, quote = 1, start, None
        while i < len(text) and depth:
            ch = text[i]
            if quote:
                if ch == quote:
                    quote = None
            elif ch in "\"'":
                quote = ch
            elif ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            i += 1
        if depth:  # unbalanced to end of text: prose, not a call
            continue
        line = text.count("\n", 0, m.start()) + 1
        calls.append((m.group(1), text[start : i - 1], line))
    return calls


def split_top_level_args(args: str) -> list[str]:
    """Split an argument string on top-level commas (bracket/quote aware)."""
    parts: list[str] = []
    cur: list[str] = []
    depth, quote = 0, None
    for ch in args:
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def validate_documented_calls(
    text: str, endpoints: dict[str, set[str]], source: str
) -> list[str]:
    """Return one violation string per non-executable documented call."""
    violations = []
    for name, args, line in extract_calls(text):
        if name in ALLOWED_NON_ENDPOINT_CALLS:
            continue
        if name not in endpoints:
            violations.append(
                f"{source}:{line}: call to unknown endpoint '{name}(...)' — "
                f"not a registered tool or prompt"
            )
            continue
        params = endpoints[name]
        for seg in split_top_level_args(args):
            if seg in PLACEHOLDER_ARGS:
                continue
            m = KWARG_RE.match(seg)
            if not m:
                violations.append(
                    f"{source}:{line}: {name}(...): positional/malformed "
                    f"argument '{seg}' — documented calls must be keyword-only"
                )
                continue
            kwarg = m.group(1)
            if kwarg not in params:
                violations.append(
                    f"{source}:{line}: {name}({kwarg}=...): '{kwarg}' is not "
                    f"a parameter of {name} (valid: {sorted(params)})"
                )
    return violations


def rendered_prompt_texts() -> dict[str, str]:
    """The 3 MCP prompt templates rendered on both argument branches."""
    return {
        "prompts.diagnose_bearing[minimal]": prompt_templates.diagnose_bearing(
            signal_id="sig_demo"
        ),
        "prompts.diagnose_bearing[full]": prompt_templates.diagnose_bearing(
            signal_id="sig_demo",
            sampling_rate=97656.0,
            machine_group=2,
            support_type="rigid",
            rpm=1797.0,
            bpfo=107.4,
            bpfi=162.2,
            bsf=70.6,
            ftf=14.3,
        ),
        "prompts.diagnose_gear[minimal]": prompt_templates.diagnose_gear(
            signal_id="sig_demo"
        ),
        "prompts.diagnose_gear[full]": prompt_templates.diagnose_gear(
            signal_id="sig_demo",
            sampling_rate=10000.0,
            num_teeth=32,
            rpm=1500.0,
        ),
        "prompts.quick_diagnostic_report": prompt_templates.quick_diagnostic_report(
            signal_id="sig_demo"
        ),
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def endpoints() -> dict[str, set[str]]:
    return build_endpoints()


def _plugin_markdown_files() -> list[Path]:
    files = sorted(PLUGIN_DIR.rglob("*.md"))
    assert len(files) >= 15, (
        f"Expected the full plugin surface (9 skills + 2 agents + 3 commands "
        f"+ README), found only {len(files)} markdown files in {PLUGIN_DIR}"
    )
    return files


PLUGIN_FILES = _plugin_markdown_files()
PLUGIN_IDS = [str(p.relative_to(REPO_ROOT)).replace("\\", "/") for p in PLUGIN_FILES]


# ---------------------------------------------------------------------------
# Meta: the validator itself works (a broken validator = a useless guard)
# ---------------------------------------------------------------------------


class TestValidatorMeta:
    def test_flags_nonexistent_parameter(self, endpoints):
        """Fixture skill calling analyze_fft(signal_path=...) is flagged."""
        fixture_skill = (
            "### Step 1\n"
            'Call `analyze_fft(signal_path="data/foo.csv", fs=10000)` to '
            "inspect the spectrum.\n"
        )
        violations = validate_documented_calls(fixture_skill, endpoints, "fixture")
        assert any("signal_path" in v for v in violations), violations
        assert any("fs" in v for v in violations), violations

    def test_flags_unknown_tool(self, endpoints):
        violations = validate_documented_calls(
            "Call `list_available_signals()` first.", endpoints, "fixture"
        )
        assert any("list_available_signals" in v for v in violations), violations

    def test_flags_positional_arguments(self, endpoints):
        """The audit 3.2 bug shape: positional args land in the wrong param."""
        violations = validate_documented_calls(
            'Call `generate_iso_report("my_signal", 2)`.', endpoints, "fixture"
        )
        assert any("keyword-only" in v for v in violations), violations

    def test_accepts_valid_call(self, endpoints):
        violations = validate_documented_calls(
            'Call `analyze_fft(signal_id="sig", max_frequency=2000)`.',
            endpoints,
            "fixture",
        )
        assert violations == []

    def test_accepts_placeholder_and_nested_structures(self, endpoints):
        text = (
            "Call `load_signal(...)` then\n"
            '`check_bearing_faults(signal_id="s", rpm=1480, '
            'frequencies={"GMF": 350.0, "BPFO": 107.4})` and\n'
            '`estimate_rul(signal_ids=["a", "b", "c"], '
            "timestamps=[0, 24, 48], failure_threshold=4.5)`.\n"
        )
        assert validate_documented_calls(text, endpoints, "fixture") == []

    def test_prose_parentheses_do_not_match(self, endpoints):
        """Identifiers followed by a space + paren are prose, not calls."""
        text = "sidebands spaced by the shaft frequency f_rot (n=1..3)"
        assert extract_calls(text) == []


# ---------------------------------------------------------------------------
# Plugin markdown: every documented call is executable
# ---------------------------------------------------------------------------


class TestPluginDocumentedCalls:
    @pytest.mark.parametrize("md_file", PLUGIN_FILES, ids=PLUGIN_IDS)
    def test_all_calls_executable(self, md_file, endpoints):
        text = md_file.read_text(encoding="utf-8")
        source = str(md_file.relative_to(REPO_ROOT)).replace("\\", "/")
        violations = validate_documented_calls(text, endpoints, source)
        assert violations == [], "\n".join(violations)

    def test_parser_actually_bites(self, endpoints):
        """Sanity: the plugin docs DO contain call snippets to validate
        (protects against a regression that silently matches nothing)."""
        total = sum(
            len(extract_calls(p.read_text(encoding="utf-8"))) for p in PLUGIN_FILES
        )
        assert total >= 25, f"only {total} documented calls found across plugin/"


# ---------------------------------------------------------------------------
# docs/TOOL_CATALOG.md: the migrated catalog stays executable and complete
# ---------------------------------------------------------------------------

#: Any backticked-name markdown table row: a backticked snake_case
#: identifier as the FIRST cell of the row. Shared by the tool-catalog
#: parity check and the adapter-guide declaration-table parser.
TABLE_ROW_NAME_RE = re.compile(r"^\|\s*`([a-z][a-z0-9_]*)`\s*\|", re.M)


def catalog_parity_violations(text: str, endpoints: dict[str, set[str]]) -> list[str]:
    """Name parity between catalog *text* and *endpoints*, both directions.

    Pure over its inputs so it can be mutation-tested on small fixtures.
    One violation string each for: duplicate table rows, table-row names
    that are not registered endpoints, and registered endpoints without a
    table row (the catalog is the COMPLETE inventory it claims to be).
    """
    listed = TABLE_ROW_NAME_RE.findall(text)
    violations: list[str] = []
    duplicated = sorted({name for name in listed if listed.count(name) > 1})
    if duplicated:
        violations.append(f"duplicate catalog rows: {duplicated}")
    unknown = sorted(set(listed) - set(endpoints))
    if unknown:
        violations.append(f"lists names that are not registered endpoints: {unknown}")
    missing = sorted(set(endpoints) - set(listed))
    if missing:
        violations.append(f"omits registered endpoints: {missing}")
    return violations


class TestToolCatalogDocumentedCalls:
    def test_all_calls_executable(self, endpoints):
        text = TOOL_CATALOG.read_text(encoding="utf-8")
        violations = validate_documented_calls(text, endpoints, "docs/TOOL_CATALOG.md")
        assert violations == [], "\n".join(violations)

    def test_catalog_rows_are_exactly_the_registered_surface(self, endpoints):
        """Name parity, both directions: every table-row name is a real
        registered endpoint (no phantom or retired names) and every
        registered endpoint has a row (the catalog is the COMPLETE
        inventory it claims to be)."""
        violations = catalog_parity_violations(
            TOOL_CATALOG.read_text(encoding="utf-8"), endpoints
        )
        assert violations == [], "docs/TOOL_CATALOG.md: " + "; ".join(violations)

    def test_parity_check_actually_parses_rows(self):
        """Anti-rot: a table-format change that stopped the row regex from
        matching would make the parity test pass vacuously."""
        listed = TABLE_ROW_NAME_RE.findall(TOOL_CATALOG.read_text(encoding="utf-8"))
        assert len(listed) >= 30, (
            f"only {len(listed)} catalog rows parsed — the table format "
            f"escaped TABLE_ROW_NAME_RE"
        )


class TestCatalogParityMutations:
    """Executable proof :func:`catalog_parity_violations` catches each
    drift class (and stays green on clean input) — small-fixture style,
    like the landing-page scanner mutations."""

    _ENDPOINTS: dict[str, set[str]] = {"analyze_fft": set(), "load_signal": set()}
    _CLEAN = (
        "| Tool | Purpose |\n"
        "|------|---------|\n"
        "| `analyze_fft` | Spectrum analysis |\n"
        "| `load_signal` | Load a signal |\n"
    )

    def test_clean_fixture_is_green(self):
        assert catalog_parity_violations(self._CLEAN, self._ENDPOINTS) == []

    def test_phantom_name_goes_red(self):
        mutated = self._CLEAN + "| `plot_spectrum` | Retired name |\n"
        violations = catalog_parity_violations(mutated, self._ENDPOINTS)
        assert any("plot_spectrum" in v for v in violations), violations

    def test_omitted_endpoint_goes_red(self):
        mutated = self._CLEAN.replace("| `load_signal` | Load a signal |\n", "")
        violations = catalog_parity_violations(mutated, self._ENDPOINTS)
        assert any("load_signal" in v and "omits" in v for v in violations), violations

    def test_duplicate_row_goes_red(self):
        mutated = self._CLEAN + "| `analyze_fft` | Duplicate row |\n"
        violations = catalog_parity_violations(mutated, self._ENDPOINTS)
        assert any(
            "duplicate" in v.lower() and "analyze_fft" in v for v in violations
        ), violations


# ---------------------------------------------------------------------------
# docs/ADAPTER_GUIDE.md: the documented declaration surface cannot drift
# ---------------------------------------------------------------------------

#: Markers delimiting the guide's declaration-parameter table. The table is
#: parsed ONLY between these, so other tables in the guide (formats, merge
#: precedence) can never pollute the parity check.
ADAPTER_DECL_START = "<!-- adapter-declaration:start -->"
ADAPTER_DECL_END = "<!-- adapter-declaration:end -->"


def expected_adapter_declaration_params() -> set[str]:
    """The declaration surface an adapter targets, derived from code — never
    a hand-maintained copy: the two REQUIRED raw declarations (absent from
    RAW_PARAM_DEFAULTS by design — they have no default), the unit
    declaration ISO severity verdicts require, and every optional raw
    parameter with a documented default."""
    return {"sample_format", "sampling_rate", "signal_unit", *RAW_PARAM_DEFAULTS}


#: A backticked value inside a table cell.
_BACKTICKED_RE = re.compile(r"`([^`]+)`")


def _row_cells(row: str) -> list[str]:
    """A markdown table row's cells, in order, outer pipes stripped."""
    return [c.strip() for c in row.strip().strip("|").split("|")]


def _marked_table_rows(
    text: str, start_marker: str, end_marker: str
) -> Optional[dict[str, list[str]]]:
    """Parse ``{name: [full table row, ...]}`` from the table between two markers.

    EVERY row for a name is kept (not last-wins) so the caller can flag
    duplicates instead of letting a stale duplicate silently shadow — or
    be shadowed by — the correct row.

    Returns None when the markers are missing or misordered — the caller
    treats that as a violation, so deleting a marker cannot silently
    disable the guard. Shared by the raw-declaration table and the
    measurement-object table of the adapter guide, which differ only in
    their markers and in the code surface they are checked against.
    """
    start = text.find(start_marker)
    end = text.find(end_marker)
    if start == -1 or end == -1 or end < start:
        return None
    rows: dict[str, list[str]] = {}
    for line in text[start:end].splitlines():
        m = TABLE_ROW_NAME_RE.match(line)
        if m:
            rows.setdefault(m.group(1), []).append(line)
    return rows


def _marked_table_header(
    text: str, start_marker: str, end_marker: str
) -> Optional[list[str]]:
    """Lowercased header cells of the marked table (the first ``|``-row
    between the markers), or None when it cannot be found."""
    start = text.find(start_marker)
    end = text.find(end_marker)
    if start == -1 or end == -1 or end < start:
        return None
    for line in text[start:end].splitlines():
        if line.lstrip().startswith("|"):
            return [c.lower() for c in _row_cells(line)]
    return None


def _resolve_columns(
    header: Optional[list[str]], labels: tuple[str, ...], table: str
) -> tuple[dict[str, int], list[str]]:
    """``{label: column index}`` for the *labels* the cell-anchored checks
    read, plus one violation per label the header of *table* lacks."""
    columns: dict[str, int] = {}
    violations: list[str] = []
    if header is None:
        violations.append(
            f"docs/ADAPTER_GUIDE.md: no header row found in the {table} table"
        )
        return columns, violations
    for label in labels:
        if label in header:
            columns[label] = header.index(label)
        else:
            violations.append(
                f"docs/ADAPTER_GUIDE.md: the {table} table header lacks a "
                f"'{label}' column: the cell-anchored checks need it"
            )
    return columns, violations


def _table_cell(
    rows: dict[str, list[str]], columns: dict[str, int], name: str, label: str
) -> Optional[str]:
    """The named column's cell of *name*'s (last) row, or None when the row
    or column is unavailable (each already reported by the caller)."""
    if label not in columns or name not in rows:
        return None
    cells = _row_cells(rows[name][-1])
    return cells[columns[label]] if columns[label] < len(cells) else ""


def adapter_declaration_rows(text: str) -> Optional[dict[str, list[str]]]:
    """The raw-declaration table's rows (see :func:`_marked_table_rows`)."""
    return _marked_table_rows(text, ADAPTER_DECL_START, ADAPTER_DECL_END)


def _adapter_table_header(text: str) -> Optional[list[str]]:
    """Header cells of the raw-declaration table (see :func:`_marked_table_header`)."""
    return _marked_table_header(text, ADAPTER_DECL_START, ADAPTER_DECL_END)


def validate_adapter_declaration_table(text: str) -> list[str]:
    """One violation string per way the guide's declaration table can drift.

    Checks, all derived from the code's own exports and CELL-anchored
    (each row is split on ``|`` and every check reads the column the
    header names, so a value in the wrong column cannot satisfy it):
    - name parity BOTH ways against :func:`expected_adapter_declaration_params`,
      with duplicate rows reported by name;
    - closed vocabularies (VALID_SAMPLE_FORMATS / VALID_BYTE_ORDERS /
      VALID_SIGNAL_UNITS) via SET EQUALITY on the backticked values in the
      'Allowed values' cell — a missing value and a phantom value both go
      red;
    - each RAW_PARAM_DEFAULTS default shown backticked in the 'Default'
      cell specifically (None defaults must say 'none' there);
    - the two required parameters marked required in the 'Scope' cell,
      negation-aware: 'not required' or 'optional' is a violation.
    """
    rows = adapter_declaration_rows(text)
    if rows is None:
        return [
            "docs/ADAPTER_GUIDE.md: adapter-declaration markers missing or "
            f"misordered — the declaration table must sit between "
            f"'{ADAPTER_DECL_START}' and '{ADAPTER_DECL_END}'"
        ]
    violations = []
    duplicated = sorted(name for name, lines in rows.items() if len(lines) > 1)
    if duplicated:
        violations.append(
            f"docs/ADAPTER_GUIDE.md: duplicate declaration row(s) for "
            f"{duplicated} — each parameter must have exactly one row"
        )
    expected = expected_adapter_declaration_params()
    phantom = sorted(set(rows) - expected)
    missing = sorted(expected - set(rows))
    if phantom:
        violations.append(
            f"docs/ADAPTER_GUIDE.md documents parameter(s) that are not part "
            f"of the code's raw-declaration surface: {phantom}"
        )
    if missing:
        violations.append(
            f"docs/ADAPTER_GUIDE.md omits declaration parameter(s) the code "
            f"exports: {missing}"
        )

    columns, header_violations = _resolve_columns(
        _adapter_table_header(text),
        ("scope", "allowed values", "default"),
        "adapter-declaration",
    )
    violations.extend(header_violations)

    def cell(name: str, label: str) -> Optional[str]:
        return _table_cell(rows, columns, name, label)

    vocabularies = {
        "sample_format": VALID_SAMPLE_FORMATS,
        "byte_order": VALID_BYTE_ORDERS,
        "signal_unit": VALID_SIGNAL_UNITS,
    }
    for name, vocabulary in vocabularies.items():
        allowed_cell = cell(name, "allowed values")
        if allowed_cell is None:
            continue
        documented = set(_BACKTICKED_RE.findall(allowed_cell))
        absent = sorted(set(vocabulary) - documented)
        extra = sorted(documented - set(vocabulary))
        if absent:
            violations.append(
                f"docs/ADAPTER_GUIDE.md: 'Allowed values' cell for '{name}' "
                f"is missing value(s) {absent} (each must appear backticked)"
            )
        if extra:
            violations.append(
                f"docs/ADAPTER_GUIDE.md: 'Allowed values' cell for '{name}' "
                f"lists value(s) {extra} the code does not accept"
            )
    for name, default in RAW_PARAM_DEFAULTS.items():
        default_cell = cell(name, "default")
        if default_cell is None:
            continue
        if default is None:
            if "none" not in default_cell.lower():
                violations.append(
                    f"docs/ADAPTER_GUIDE.md: 'Default' cell for '{name}' "
                    f"must state its default is none"
                )
        elif f"`{default}`" not in default_cell:
            violations.append(
                f"docs/ADAPTER_GUIDE.md: 'Default' cell for '{name}' does "
                f"not show the documented default `{default}`"
            )
    for name in ("sample_format", "sampling_rate"):
        scope_cell = cell(name, "scope")
        if scope_cell is None:
            continue
        lowered = scope_cell.lower()
        if (
            "not required" in lowered
            or "optional" in lowered
            or "required" not in lowered
        ):
            violations.append(
                f"docs/ADAPTER_GUIDE.md: 'Scope' cell for '{name}' must "
                f"state — without negation — that it is required (it has no "
                f"default by design)"
            )
    return violations


class TestAdapterGuideDeclarationParams:
    def test_expected_set_is_on_the_load_signal_surface(self, endpoints):
        """The code-derived declaration set must itself exist on the
        registered load_signal tool — ties the loaders module's exports to
        the MCP surface, so a rename on either side goes red."""
        extra = sorted(expected_adapter_declaration_params() - endpoints["load_signal"])
        assert extra == [], (
            f"declaration parameter(s) {extra} are not parameters of the "
            f"registered load_signal tool"
        )

    def test_guide_table_matches_the_code(self):
        violations = validate_adapter_declaration_table(
            ADAPTER_GUIDE.read_text(encoding="utf-8")
        )
        assert violations == [], "\n".join(violations)

    def test_parity_check_actually_parses_rows(self):
        """Anti-rot: a table-format change that stopped the row regex from
        matching would surface as mass 'omits' violations, but assert the
        parse directly too so the failure names the real cause."""
        rows = adapter_declaration_rows(ADAPTER_GUIDE.read_text(encoding="utf-8"))
        assert rows is not None, "adapter-declaration markers not found"
        assert len(rows) >= 8, (
            f"only {len(rows)} declaration rows parsed — the table format "
            f"escaped TABLE_ROW_NAME_RE"
        )

    # --- mutation tests: the checker really goes red on drifted text ---

    def test_mutation_renamed_param_goes_red(self):
        """Renaming a documented parameter (code rename not mirrored, or
        guide typo) is flagged in BOTH directions."""
        mutated = ADAPTER_GUIDE.read_text(encoding="utf-8").replace(
            "`header_offset`", "`hdr_offset`"
        )
        violations = validate_adapter_declaration_table(mutated)
        assert any("hdr_offset" in v for v in violations), violations
        assert any("header_offset" in v for v in violations), violations

    def test_mutation_phantom_param_goes_red(self):
        """A documented parameter the code does not export is flagged."""
        mutated = ADAPTER_GUIDE.read_text(encoding="utf-8").replace(
            ADAPTER_DECL_END,
            "| `endianness` | Raw files | `little`, `big` | `little` |\n\n"
            + ADAPTER_DECL_END,
        )
        violations = validate_adapter_declaration_table(mutated)
        assert any("endianness" in v for v in violations), violations

    def test_mutation_dropped_vocabulary_value_goes_red(self):
        """A sample format missing from the guide's allowed values is
        flagged (the vocabularies are checked, not just the names)."""
        mutated = ADAPTER_GUIDE.read_text(encoding="utf-8").replace(
            "`int32`", "`int64`"
        )
        violations = validate_adapter_declaration_table(mutated)
        assert any("int32" in v for v in violations), violations

    def test_mutation_stale_default_goes_red(self):
        """A default that no longer matches RAW_PARAM_DEFAULTS is flagged."""
        mutated = ADAPTER_GUIDE.read_text(encoding="utf-8").replace(
            "`little`", "`middle`"
        )
        violations = validate_adapter_declaration_table(mutated)
        assert any("byte_order" in v for v in violations), violations

    def test_mutation_duplicate_row_goes_red(self):
        """A stale duplicate row placed BEFORE the correct one is flagged —
        last-wins parsing used to let the correct row silently mask it."""
        text = ADAPTER_GUIDE.read_text(encoding="utf-8")
        row = next(
            line for line in text.splitlines() if line.startswith("| `byte_order`")
        )
        stale = "| `byte_order` | Raw files | `little`, `big` | `big` |"
        mutated = text.replace(row, stale + "\n" + row)
        violations = validate_adapter_declaration_table(mutated)
        assert any(
            "duplicate" in v.lower() and "byte_order" in v for v in violations
        ), violations

    def test_mutation_phantom_vocabulary_value_goes_red(self):
        """A value the code does NOT accept, added to an allowed-values
        cell, is flagged — the cell must EQUAL the code vocabulary, not
        merely contain it."""
        mutated = ADAPTER_GUIDE.read_text(encoding="utf-8").replace(
            "`int32`", "`int32`, `int64`"
        )
        violations = validate_adapter_declaration_table(mutated)
        assert any("int64" in v for v in violations), violations

    def test_mutation_default_outside_default_cell_goes_red(self):
        """Cell anchoring: the documented default moved OUT of the 'Default'
        cell — but still present backticked elsewhere in the same row — is
        flagged (a whole-row substring check would wrongly pass it)."""
        text = ADAPTER_GUIDE.read_text(encoding="utf-8")
        row = next(
            line for line in text.splitlines() if line.startswith("| `byte_order`")
        )
        mutated_row = (
            "| `byte_order` | Raw files (default `little`) | `little`, `big` | — |"
        )
        mutated = text.replace(row, mutated_row)
        violations = validate_adapter_declaration_table(mutated)
        assert any(
            "byte_order" in v and "`little`" in v for v in violations
        ), violations

    def test_mutation_not_required_wording_goes_red(self):
        """Negation awareness: 'not required' contains 'required', so a
        plain substring check would wrongly pass it."""
        mutated = ADAPTER_GUIDE.read_text(encoding="utf-8").replace(
            "**required**", "**not required**"
        )
        violations = validate_adapter_declaration_table(mutated)
        assert any(
            "sample_format" in v and "required" in v for v in violations
        ), violations
        assert any(
            "sampling_rate" in v and "required" in v for v in violations
        ), violations

    def test_mutation_removed_marker_goes_red(self):
        """Deleting a marker cannot silently disable the guard."""
        mutated = ADAPTER_GUIDE.read_text(encoding="utf-8").replace(
            ADAPTER_DECL_START, ""
        )
        violations = validate_adapter_declaration_table(mutated)
        assert any("marker" in v for v in violations), violations


# ---------------------------------------------------------------------------
# docs/ADAPTER_GUIDE.md: the documented measurement contract cannot drift
# ---------------------------------------------------------------------------

#: Markers delimiting the guide's table of the companion's ``measurement``
#: object. Distinct from the raw-declaration markers: the two tables are
#: checked against two different code surfaces.
MEASUREMENT_DECL_START = "<!-- measurement-declaration:start -->"
MEASUREMENT_DECL_END = "<!-- measurement-declaration:end -->"

#: The companion-file paragraph that enumerates the honored keys: from the
#: line starting with "Honored keys" to the next blank line.
HONORED_KEYS_RE = re.compile(r"^Honored keys\b.*?(?=\n[ \t]*\n|\Z)", re.M | re.S)


def expected_measurement_fields() -> dict[str, bool]:
    """``{field: required}`` of the companion's ``measurement`` object,
    derived from the leaf module, never a hand-maintained copy: the
    required fields are ``REQUIRED_MEASUREMENT_FIELDS`` and every other
    member of ``MEASUREMENT_FIELDS`` is optional (it has a default)."""
    return {name: name in REQUIRED_MEASUREMENT_FIELDS for name in MEASUREMENT_FIELDS}


def validate_measurement_declaration_table(text: str) -> list[str]:
    """One violation string per way the guide's measurement table can drift.

    Cell-anchored like :func:`validate_adapter_declaration_table`, every
    check derived from ``signal_acquisition/measurement.py``:
    - name parity BOTH ways against :func:`expected_measurement_fields`,
      with duplicate rows reported by name;
    - the 'Required' cell reads exactly 'yes' for a required field and
      'no' for an optional one, so a flipped flag and hedged wording both
      go red;
    - the 'Notes' cell of ``direction`` shows every value of
      ``VALID_DIRECTIONS`` and every alias of ``DIRECTION_ALIASES``,
      backticked;
    - the 'Notes' cells of the two ids state ``MAX_LEDGER_ID_CHARS`` and
      those of the free-text fields state ``MAX_FREE_TEXT_CHARS``.
    """
    rows = _marked_table_rows(text, MEASUREMENT_DECL_START, MEASUREMENT_DECL_END)
    if rows is None:
        return [
            "docs/ADAPTER_GUIDE.md: measurement-declaration markers missing or "
            f"misordered: the measurement table must sit between "
            f"'{MEASUREMENT_DECL_START}' and '{MEASUREMENT_DECL_END}'"
        ]
    violations: list[str] = []
    duplicated = sorted(name for name, lines in rows.items() if len(lines) > 1)
    if duplicated:
        violations.append(
            f"docs/ADAPTER_GUIDE.md: duplicate measurement row(s) for "
            f"{duplicated}: each field must have exactly one row"
        )
    expected = expected_measurement_fields()
    phantom = sorted(set(rows) - set(expected))
    missing = sorted(set(expected) - set(rows))
    if phantom:
        violations.append(
            f"docs/ADAPTER_GUIDE.md documents measurement field(s) the "
            f"contract does not accept: {phantom}"
        )
    if missing:
        violations.append(
            f"docs/ADAPTER_GUIDE.md omits measurement field(s) the contract "
            f"accepts: {missing}"
        )

    columns, header_violations = _resolve_columns(
        _marked_table_header(text, MEASUREMENT_DECL_START, MEASUREMENT_DECL_END),
        ("field", "required", "type", "notes"),
        "measurement-declaration",
    )
    violations.extend(header_violations)

    def cell(name: str, label: str) -> Optional[str]:
        return _table_cell(rows, columns, name, label)

    for name, required in expected.items():
        required_cell = cell(name, "required")
        if required_cell is None:
            continue
        wanted = "yes" if required else "no"
        if required_cell.replace("*", "").strip().lower() != wanted:
            violations.append(
                f"docs/ADAPTER_GUIDE.md: 'Required' cell for '{name}' must read "
                f"'{wanted}' (the contract {'requires' if required else 'defaults'} "
                f"it), got {required_cell!r}"
            )

    direction_notes = cell("direction", "notes")
    if direction_notes is not None:
        documented = set(_BACKTICKED_RE.findall(direction_notes))
        absent = sorted((set(VALID_DIRECTIONS) | set(DIRECTION_ALIASES)) - documented)
        if absent:
            violations.append(
                f"docs/ADAPTER_GUIDE.md: 'Notes' cell for 'direction' is missing "
                f"vocabulary value(s) or alias(es) {absent} (each must appear "
                f"backticked)"
            )

    for name, cap in (
        ("asset_id", MAX_LEDGER_ID_CHARS),
        ("measurement_point_id", MAX_LEDGER_ID_CHARS),
        *((field, MAX_FREE_TEXT_CHARS) for field in FREE_TEXT_FIELDS),
    ):
        notes = cell(name, "notes")
        if notes is not None and not re.search(rf"\b{cap}\b", notes):
            violations.append(
                f"docs/ADAPTER_GUIDE.md: 'Notes' cell for '{name}' does not state "
                f"its length cap of {cap} characters"
            )
    return violations


def validate_honored_keys_paragraph(text: str) -> list[str]:
    """The companion-file paragraph that enumerates the honored keys must
    name every raw declaration parameter the code exports AND the
    ``measurement`` object (the pre-ledger wording listed only the raw
    parameters, which would misdocument the object as a free-form key)."""
    m = HONORED_KEYS_RE.search(text)
    if m is None:
        return [
            "docs/ADAPTER_GUIDE.md: the companion-file section must keep a "
            "paragraph starting with 'Honored keys' that enumerates the keys "
            "the loader honors"
        ]
    documented = set(_BACKTICKED_RE.findall(m.group(0)))
    violations: list[str] = []
    missing = sorted(expected_adapter_declaration_params() - documented)
    if missing:
        violations.append(
            f"docs/ADAPTER_GUIDE.md: the 'Honored keys' paragraph omits "
            f"declaration parameter(s) {missing}"
        )
    if MEASUREMENT_KEY not in documented:
        violations.append(
            f"docs/ADAPTER_GUIDE.md: the 'Honored keys' paragraph must name the "
            f"`{MEASUREMENT_KEY}` object as an honored companion key"
        )
    return violations


def _measurement_row(text: str, name: str) -> str:
    """The (last) row of *name* in the guide's measurement table."""
    rows = _marked_table_rows(text, MEASUREMENT_DECL_START, MEASUREMENT_DECL_END)
    assert rows is not None and name in rows, f"no measurement row for {name!r}"
    return rows[name][-1]


class TestAdapterGuideMeasurementFields:
    def test_expected_fields_tie_the_three_exports_together(self):
        """The derived {field: required} map must agree with the leaf
        module's three exports, so a field added to one tuple but not the
        other goes red here rather than passing vacuously."""
        expected = expected_measurement_fields()
        assert set(expected) == set(MEASUREMENT_FIELDS)
        assert {n for n, r in expected.items() if r} == set(REQUIRED_MEASUREMENT_FIELDS)
        assert {n for n, r in expected.items() if not r} == set(
            MEASUREMENT_FIELD_DEFAULTS
        )

    def test_guide_table_matches_the_code(self):
        violations = validate_measurement_declaration_table(
            ADAPTER_GUIDE.read_text(encoding="utf-8")
        )
        assert violations == [], "\n".join(violations)

    def test_parity_check_actually_parses_rows(self):
        """Anti-rot: assert the parse directly so a table-format change
        fails by name, not as mass 'omits' violations."""
        rows = _marked_table_rows(
            ADAPTER_GUIDE.read_text(encoding="utf-8"),
            MEASUREMENT_DECL_START,
            MEASUREMENT_DECL_END,
        )
        assert rows is not None, "measurement-declaration markers not found"
        assert len(rows) >= len(MEASUREMENT_FIELDS), (
            f"only {len(rows)} measurement rows parsed: the table format "
            f"escaped TABLE_ROW_NAME_RE"
        )

    def test_honored_keys_paragraph_names_the_measurement_object(self):
        violations = validate_honored_keys_paragraph(
            ADAPTER_GUIDE.read_text(encoding="utf-8")
        )
        assert violations == [], "\n".join(violations)

    # --- mutation tests: the checker really goes red on drifted text ---

    def test_mutation_removed_row_goes_red(self):
        """A field the contract accepts but the guide dropped is flagged."""
        text = ADAPTER_GUIDE.read_text(encoding="utf-8")
        mutated = text.replace(_measurement_row(text, "load"), "")
        violations = validate_measurement_declaration_table(mutated)
        assert any("load" in v and "omits" in v for v in violations), violations

    def test_mutation_phantom_row_goes_red(self):
        """A documented field the contract does not accept is flagged."""
        mutated = ADAPTER_GUIDE.read_text(encoding="utf-8").replace(
            MEASUREMENT_DECL_END,
            "| `shaft_speed` | no | number | Shaft frequency in Hz |\n\n"
            + MEASUREMENT_DECL_END,
        )
        violations = validate_measurement_declaration_table(mutated)
        assert any("shaft_speed" in v for v in violations), violations

    def test_mutation_renamed_field_goes_red(self):
        """A renamed field is flagged in BOTH directions."""
        text = ADAPTER_GUIDE.read_text(encoding="utf-8")
        row = _measurement_row(text, "sensor_id")
        mutated = text.replace(row, row.replace("`sensor_id`", "`sensor`", 1))
        violations = validate_measurement_declaration_table(mutated)
        assert any("'sensor'" in v for v in violations), violations
        assert any("sensor_id" in v for v in violations), violations

    @pytest.mark.parametrize(
        "name, before, after",
        [("rpm", "| no |", "| yes |"), ("asset_id", "| yes |", "| no |")],
    )
    def test_mutation_flipped_required_goes_red(self, name, before, after):
        """An optional field marked required, and a required one marked
        optional, are both flagged by name."""
        text = ADAPTER_GUIDE.read_text(encoding="utf-8")
        row = _measurement_row(text, name)
        assert before in row, row
        mutated = text.replace(row, row.replace(before, after, 1))
        violations = validate_measurement_declaration_table(mutated)
        assert any(f"'{name}'" in v and "Required" in v for v in violations), violations

    def test_mutation_dropped_direction_value_goes_red(self):
        """A direction missing from the documented vocabulary is flagged."""
        text = ADAPTER_GUIDE.read_text(encoding="utf-8")
        row = _measurement_row(text, "direction")
        mutated = text.replace(row, row.replace("`axial`", "`radial`", 1))
        violations = validate_measurement_declaration_table(mutated)
        assert any("axial" in v for v in violations), violations

    def test_mutation_removed_marker_goes_red(self):
        """Deleting a marker cannot silently disable the guard."""
        mutated = ADAPTER_GUIDE.read_text(encoding="utf-8").replace(
            MEASUREMENT_DECL_START, ""
        )
        violations = validate_measurement_declaration_table(mutated)
        assert any("marker" in v for v in violations), violations

    def test_mutation_old_honored_keys_sentence_goes_red(self):
        """Restoring the pre-ledger sentence (raw parameters only) is
        flagged: the paragraph must name the measurement object."""
        old_sentence = (
            "Honored keys are exactly the declaration parameters above: "
            "`sampling_rate`, `signal_unit`, `sample_format`, `byte_order`, "
            "`n_channels`, `channel_index`, `header_offset`, and `scale_factor`."
        )
        text = ADAPTER_GUIDE.read_text(encoding="utf-8")
        assert HONORED_KEYS_RE.search(text) is not None
        mutated = HONORED_KEYS_RE.sub(lambda _m: old_sentence, text, count=1)
        violations = validate_honored_keys_paragraph(mutated)
        assert any(f"`{MEASUREMENT_KEY}`" in v for v in violations), violations

    def test_mutation_honored_keys_dropping_a_parameter_goes_red(self):
        """A raw declaration parameter the code exports but the paragraph
        no longer lists is flagged by name."""
        text = ADAPTER_GUIDE.read_text(encoding="utf-8")
        paragraph = HONORED_KEYS_RE.search(text)
        assert paragraph is not None and "`scale_factor`" in paragraph.group(0)
        mutated = text.replace(
            paragraph.group(0), paragraph.group(0).replace("`scale_factor`", ""), 1
        )
        violations = validate_honored_keys_paragraph(mutated)
        assert any("scale_factor" in v for v in violations), violations

    def test_mutation_removed_honored_keys_paragraph_goes_red(self):
        text = ADAPTER_GUIDE.read_text(encoding="utf-8")
        mutated = HONORED_KEYS_RE.sub("", text, count=1)
        violations = validate_honored_keys_paragraph(mutated)
        assert any("Honored keys" in v for v in violations), violations


class TestAdapterGuideDocumentedCalls:
    def test_all_calls_executable(self, endpoints):
        text = ADAPTER_GUIDE.read_text(encoding="utf-8")
        violations = validate_documented_calls(text, endpoints, "docs/ADAPTER_GUIDE.md")
        assert violations == [], "\n".join(violations)

    def test_guide_contains_calls(self):
        """Anti-rot: the guide's worked example DOES document real calls
        (protects against a rewrite that silently drops them)."""
        calls = extract_calls(ADAPTER_GUIDE.read_text(encoding="utf-8"))
        assert len(calls) >= 3, f"only {len(calls)} documented calls found"


# ---------------------------------------------------------------------------
# docs/IMPORT_GUIDE.md: the import vocabulary cannot drift from the code
# ---------------------------------------------------------------------------

#: Markers delimiting the import guide's vocabulary table. Only the rows
#: between them are parsed, so no other table of the guide can satisfy them.
IMPORT_VOCAB_START = "<!-- import-vocabulary:start -->"
IMPORT_VOCAB_END = "<!-- import-vocabulary:end -->"

#: Sentences of the 'Meaning' cells that state what the code enforces, each
#: with the row that carries it. A lost negation or a rewritten claim fails.
IMPORT_VOCAB_PINNED = {
    "role": "the others are shown and never imported",
    "basis": (
        "`user_accepted_profile_value` is reserved: this version has no import "
        "profiles and refuses it"
    ),
    "outcome": "Only `ready` returns an `import_digest`",
    "speed_source": "It is recorded as stated, and no diagnosis reads it yet",
}

#: The role sentence that names the importable roles, read for its roles.
_IMPORTABLE_ROLES_RE = re.compile(
    r"\bOnly ((?:`[a-z_]+`(?:, | or | and )?)+) columns become signals\b"
)


def expected_import_vocabulary() -> dict[str, frozenset[str]]:
    """Each row of the guide's vocabulary table and the closed vocabulary the
    code accepts for it, read from the code, never a hand-kept copy."""
    return {
        "basis": frozenset(BASES),
        "time_base_source": frozenset(TIME_BASE_SOURCES),
        "role": frozenset(ROLES),
        "quantity": frozenset(QUANTITIES),
        "unit": frozenset(u for units in UNIT_FAMILIES.values() for u in units),
        "source_unit": frozenset(ELECTRICAL_UNITS),
        "sensitivity_unit": frozenset(SENSITIVITY_UNITS),
        "sensitivity_source": frozenset(SENSITIVITY_SOURCES),
        "dc_policy": frozenset(DC_POLICIES),
        "speed_source": frozenset(SPEED_SOURCES),
        "time_unit": frozenset(TIME_UNITS),
        "delimiter": frozenset(DELIMITERS),
        "decimal": frozenset(DECIMAL_MARKS),
        "encoding": frozenset(ENCODINGS),
        "value_status": frozenset(VALUE_STATUSES),
        "outcome": frozenset(get_args(ValidationOutcome)),
    }


def validate_import_vocabulary_table(text: str) -> list[str]:
    """One violation string per way the import guide's vocabulary can drift.

    Checks, all derived from the code's own exports and cell-anchored by the
    header's 'Values' and 'Meaning' columns:
    - row parity both ways against :func:`expected_import_vocabulary`, with
      duplicate rows reported by name (a row moved out of the markers is a
      missing row);
    - each 'Values' cell equals its code vocabulary as a set of backticked
      values: a missing value and a phantom value both fail;
    - the role row names exactly ``IMPORTABLE_ROLES`` as the roles that become
      signals, and the pinned 'Meaning' sentences stay, negations included.
    """
    where = "docs/IMPORT_GUIDE.md"
    rows = _marked_table_rows(text, IMPORT_VOCAB_START, IMPORT_VOCAB_END)
    if rows is None:
        return [
            f"{where}: import-vocabulary markers missing or misordered: the "
            f"vocabulary table must sit between '{IMPORT_VOCAB_START}' and "
            f"'{IMPORT_VOCAB_END}'"
        ]
    violations = []
    duplicated = sorted(name for name, lines in rows.items() if len(lines) > 1)
    if duplicated:
        violations.append(
            f"{where}: duplicate vocabulary row(s) for {duplicated}: each field "
            f"must have exactly one row"
        )
    expected = expected_import_vocabulary()
    phantom = sorted(set(rows) - set(expected))
    missing = sorted(set(expected) - set(rows))
    if phantom:
        violations.append(
            f"{where} documents vocabulary row(s) the code has not: {phantom}"
        )
    if missing:
        violations.append(f"{where} omits vocabulary row(s) the code has: {missing}")

    header = _marked_table_header(text, IMPORT_VOCAB_START, IMPORT_VOCAB_END)
    columns = {}
    for label in ("values", "meaning"):
        if header is None or label not in header:
            violations.append(
                f"{where}: the vocabulary table header lacks a '{label}' column"
            )
        else:
            columns[label] = header.index(label)

    def cell(name: str, label: str) -> Optional[str]:
        return _table_cell(rows, columns, name, label)

    for name, vocabulary in expected.items():
        values = cell(name, "values")
        if values is None:
            continue
        documented = set(_BACKTICKED_RE.findall(values))
        absent = sorted(vocabulary - documented)
        extra = sorted(documented - vocabulary)
        if absent:
            violations.append(
                f"{where}: 'Values' cell for '{name}' is missing value(s) {absent}"
            )
        if extra:
            violations.append(
                f"{where}: 'Values' cell for '{name}' lists value(s) {extra} the "
                f"code does not accept"
            )
    role_meaning = cell("role", "meaning")
    if role_meaning is not None:
        match = _IMPORTABLE_ROLES_RE.search(role_meaning)
        named = set(_BACKTICKED_RE.findall(match.group(1))) if match else set()
        if named != set(IMPORTABLE_ROLES):
            violations.append(
                f"{where}: the role row must say 'Only {', '.join(f'`{r}`' for r in IMPORTABLE_ROLES)} "
                f"columns become signals' (found {sorted(named)})"
            )
    for name, sentence in IMPORT_VOCAB_PINNED.items():
        meaning = cell(name, "meaning")
        if meaning is not None and " ".join(sentence.split()) not in " ".join(
            meaning.split()
        ):
            violations.append(f"{where}: the '{name}' row no longer says {sentence!r}")
    return violations


class TestImportGuideVocabulary:
    def test_guide_table_matches_the_code(self):
        violations = validate_import_vocabulary_table(
            IMPORT_GUIDE.read_text(encoding="utf-8")
        )
        assert violations == [], "\n".join(violations)

    def test_parity_check_actually_parses_rows(self):
        rows = _marked_table_rows(
            IMPORT_GUIDE.read_text(encoding="utf-8"),
            IMPORT_VOCAB_START,
            IMPORT_VOCAB_END,
        )
        assert rows is not None, "import-vocabulary markers not found"
        assert set(rows) == set(expected_import_vocabulary())

    def test_every_vocabulary_is_closed_and_non_empty(self):
        assert all(expected_import_vocabulary().values())
        assert set(expected_import_vocabulary()["unit"]) == set(VALID_SIGNAL_UNITS)

    # --- mutations: each kind of drift goes red ---

    @staticmethod
    def _text() -> str:
        return IMPORT_GUIDE.read_text(encoding="utf-8")

    @staticmethod
    def _row(text: str, name: str) -> str:
        return next(
            line for line in text.splitlines() if line.startswith(f"| `{name}` |")
        )

    def test_mutation_substitute_value_goes_red(self):
        mutated = self._text().replace("`teds`", "`tedz`")
        violations = validate_import_vocabulary_table(mutated)
        assert any("teds" in v and "missing" in v for v in violations), violations
        assert any("tedz" in v for v in violations), violations

    def test_mutation_substitute_row_name_goes_red(self):
        mutated = self._text().replace("| `time_unit` |", "| `time_units` |")
        violations = validate_import_vocabulary_table(mutated)
        assert any("time_units" in v for v in violations), violations
        assert any("omits" in v and "'time_unit'" in v for v in violations), violations

    def test_mutation_negate_role_sentence_goes_red(self):
        mutated = self._text().replace(
            "the others are shown and never imported",
            "the others are shown and imported",
        )
        violations = validate_import_vocabulary_table(mutated)
        assert any("'role' row" in v for v in violations), violations

    def test_mutation_negate_importable_roles_goes_red(self):
        mutated = self._text().replace(
            "Only `vibration` columns become signals",
            "Only `vibration` columns never become signals",
        )
        violations = validate_import_vocabulary_table(mutated)
        assert any("columns become signals" in v for v in violations), violations

    def test_mutation_widen_importable_roles_goes_red(self):
        mutated = self._text().replace(
            "Only `vibration` columns become signals",
            "Only `vibration` and `displacement` columns become signals",
        )
        violations = validate_import_vocabulary_table(mutated)
        assert any("displacement" in v for v in violations), violations

    def test_mutation_negate_profile_refusal_goes_red(self):
        mutated = self._text().replace(
            "profiles and refuses it", "profiles and accepts it"
        )
        violations = validate_import_vocabulary_table(mutated)
        assert any("'basis' row" in v for v in violations), violations

    def test_mutation_duplicate_row_goes_red(self):
        text = self._text()
        row = self._row(text, "decimal")
        mutated = text.replace(row, "| `decimal` | `.` | The decimal mark. |\n" + row)
        violations = validate_import_vocabulary_table(mutated)
        assert any("duplicate" in v and "decimal" in v for v in violations), violations

    def test_mutation_relocate_row_outside_markers_goes_red(self):
        text = self._text()
        row = self._row(text, "encoding")
        mutated = text.replace(row + "\n", "").replace(
            IMPORT_VOCAB_END, IMPORT_VOCAB_END + "\n\n" + row
        )
        violations = validate_import_vocabulary_table(mutated)
        assert any("omits" in v and "encoding" in v for v in violations), violations

    def test_mutation_add_phantom_row_goes_red(self):
        mutated = self._text().replace(
            IMPORT_VOCAB_END,
            "| `profile` | `default` | An import profile. |\n" + IMPORT_VOCAB_END,
        )
        violations = validate_import_vocabulary_table(mutated)
        assert any("profile" in v and "has not" in v for v in violations), violations

    def test_mutation_add_phantom_value_goes_red(self):
        mutated = self._text().replace("`ms`, `us`, `ns`", "`ms`, `us`, `ns`, `min`")
        violations = validate_import_vocabulary_table(mutated)
        assert any(
            "min" in v and "does not accept" in v for v in violations
        ), violations

    @pytest.mark.parametrize("marker", [IMPORT_VOCAB_START, IMPORT_VOCAB_END])
    def test_mutation_remove_marker_goes_red(self, marker):
        mutated = self._text().replace(marker, "")
        violations = validate_import_vocabulary_table(mutated)
        assert any("markers" in v for v in violations), violations

    def test_mutation_value_in_the_wrong_column_goes_red(self):
        text = self._text()
        row = self._row(text, "dc_policy")
        mutated = text.replace(
            row, "| `dc_policy` | none | The mean is kept (`keep`). |"
        )
        violations = validate_import_vocabulary_table(mutated)
        assert any("dc_policy" in v and "keep" in v for v in violations), violations


class TestImportGuideDocumentedCalls:
    def test_all_calls_executable(self, endpoints):
        text = IMPORT_GUIDE.read_text(encoding="utf-8")
        violations = validate_documented_calls(text, endpoints, "docs/IMPORT_GUIDE.md")
        assert violations == [], "\n".join(violations)

    def test_guide_contains_calls(self):
        """Anti-rot: the guide documents the import's calls."""
        calls = {
            name
            for name, _, _ in extract_calls(IMPORT_GUIDE.read_text(encoding="utf-8"))
        }
        assert {
            "inspect_signal_file",
            "validate_signal_import",
            "import_signal_file",
        } <= calls, calls

    def test_the_speed_reference_call_validates_as_documented(self, sandbox_data_dir):
        """The complete call of the speed section is run as it is written: its
        arguments are read from the guide, the file it describes is
        synthesized, and validation returns ready with the statement of the
        stated source and uncertainty."""
        text = IMPORT_GUIDE.read_text(encoding="utf-8")
        section = text.split("## The source of the shaft speed", 1)[1]
        section = section.split("\n## ", 1)[0]
        (args,) = [
            args
            for name, args, _ in extract_calls(section)
            if name == "validate_signal_import"
        ]
        arguments = dict(part.split("=", 1) for part in split_top_level_args(args))
        assert set(arguments) == {"filepath", "config"}
        filepath = json.loads(arguments["filepath"])
        config = json.loads(arguments["config"])
        rows = [
            f"{row / 25600:.6f},{0.5 * math.sin(2 * math.pi * row / 64):.6f}"
            for row in range(400)
        ]
        (sandbox_data_dir / filepath).write_bytes(
            ("\n".join(["time [s],acc [g]"] + rows) + "\n").encode("utf-8")
        )
        result = validate_import(
            filepath, config, channel="mcp_tool_argument", transport="stdio"
        )
        assert result.outcome == "ready", [issue.message for issue in result.issues]
        assert result.import_digest is not None
        (speed,) = [s.text for s in result.statements if s.field == "defaults.rpm"]
        assert speed == (
            "The shaft speed is 1480 rpm, as stated, as the caller asserted (not "
            "verified as the user's own act). The configuration states that this "
            "speed was measured during this recording, with an uncertainty of "
            "plus or minus 0.5 % of its value. The import records this statement "
            "as given: the server does not verify it, it does not change the "
            "speed, and no diagnosis reads it yet."
        )


# ---------------------------------------------------------------------------
# EXAMPLES.md: every documented call is executable
# ---------------------------------------------------------------------------


class TestExamplesDocumentedCalls:
    def test_all_calls_executable(self, endpoints):
        text = EXAMPLES.read_text(encoding="utf-8")
        violations = validate_documented_calls(text, endpoints, "EXAMPLES.md")
        assert violations == [], "\n".join(violations)

    def test_examples_contain_calls(self):
        """Anti-rot: the examples DO contain call snippets to validate
        (protects against a regression that silently matches nothing)."""
        total = len(extract_calls(EXAMPLES.read_text(encoding="utf-8")))
        assert total >= 5, f"only {total} documented calls found in EXAMPLES.md"


# ---------------------------------------------------------------------------
# MCP prompt templates: every rendered call template is executable
# ---------------------------------------------------------------------------


class TestPromptTemplateCalls:
    @pytest.mark.parametrize("label", sorted(rendered_prompt_texts()))
    def test_all_calls_executable(self, label, endpoints):
        text = rendered_prompt_texts()[label]
        violations = validate_documented_calls(text, endpoints, label)
        assert violations == [], "\n".join(violations)

    @pytest.mark.parametrize("label", sorted(rendered_prompt_texts()))
    def test_prompts_contain_calls(self, label):
        """Each rendered template must actually guide with tool calls."""
        assert len(extract_calls(rendered_prompt_texts()[label])) >= 3

    def test_diagnose_bearing_cites_no_resources_as_tools(self, endpoints):
        """The diagnose_bearing prompt contains only executable calls: no
        resource URIs, no retired names (audit 3.2 regression guard)."""
        for label, text in rendered_prompt_texts().items():
            if not label.startswith("prompts.diagnose_bearing"):
                continue
            assert "signal://" not in text, label
            assert "manual://" not in text, label
            assert validate_documented_calls(text, endpoints, label) == []


# ---------------------------------------------------------------------------
# Retired names: gone from every golden-path doc surface
# ---------------------------------------------------------------------------


def _golden_path_texts() -> dict[str, str]:
    texts = {
        str(p.relative_to(REPO_ROOT)).replace("\\", "/"): p.read_text(encoding="utf-8")
        for p in PLUGIN_FILES
    }
    texts["README.md"] = README.read_text(encoding="utf-8")
    texts["docs/TOOL_CATALOG.md"] = TOOL_CATALOG.read_text(encoding="utf-8")
    texts["docs/ADAPTER_GUIDE.md"] = ADAPTER_GUIDE.read_text(encoding="utf-8")
    texts["docs/IMPORT_GUIDE.md"] = IMPORT_GUIDE.read_text(encoding="utf-8")
    texts.update(rendered_prompt_texts())
    return texts


class TestRetiredNamesAbsent:
    @pytest.mark.parametrize("source", sorted(_golden_path_texts()))
    def test_no_retired_endpoint_names(self, source):
        text = _golden_path_texts()[source]
        found = sorted(
            name for name in RETIRED_NAMES if re.search(rf"\b{re.escape(name)}\b", text)
        )
        assert found == [], f"{source} still references retired names: {found}"

    def test_retired_names_really_are_retired(self, endpoints):
        """If a name in RETIRED_NAMES gets re-registered, the sweep above
        would wrongly ban documenting it — keep the list honest."""
        resurrected = sorted(RETIRED_NAMES & set(endpoints))
        assert resurrected == [], resurrected
