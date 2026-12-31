"""Characterization test: the registered MCP inventory is frozen.

The U6 refactor converted every tool from a closure inside ``register(mcp)``
to a module-level function registered by reference. The conversion must be
protocol-invisible: tool names, input schemas, async-ness, context wiring,
resource URIs, and prompt argument lists must match the snapshot taken
BEFORE the conversion (tests/fixtures/tool_inventory.json).

Output models are deliberately NOT frozen here: the U6 error-contract work
intentionally replaces error-shaped dict returns with raises/typed results,
and U9 consolidates the surface. When a unit intentionally changes tool
signatures, regenerate the fixture on purpose (see the snapshot recipe
below) — never edit it by hand.

Fixture history:
- U6: original pre-conversion snapshot (closure -> module-level parity).
- U8: regenerated intentionally — every analysis/diagnosis/report/
  prognostics tool switched its handle to signal_id (filename-era
  parameters removed) and load_signal gained batch + overwrite. Tool/
  resource/prompt COUNTS were unchanged (46/4/4).
- U9a: regenerated intentionally — the four MAJOR merges landed:
  assess_severity (<- evaluate_iso_20816 + assess_vibration_severity +
  check_vibration_alert + check_custom_vibration_alert), analyze_envelope
  (<- compute_envelope_spectrum_tool), check_bearing_faults
  (<- check_bearing_fault_peak_tool + check_bearing_faults_direct +
  lookup_bearing_and_compute_tool), analyze_signal_trend
  (<- detect_signal_degradation_onset). Counts: 46 -> 39 tools;
  resources/prompts unchanged (4/4).
- U9b: regenerated intentionally — FINAL target surface 33/0/3. Minor
  merges: list_signals(scope) <- list_stored_signals;
  clear_signals(signal_id=None) <- clear_signal + clear_all_signals;
  list_html_reports(file_name) <- get_report_info; generate_fft_report <-
  plot_spectrum; generate_envelope_report <- plot_envelope;
  generate_iso_report <- plot_iso_20816_chart. Dropped: all 4 resources
  (covered by list_signals/get_signal_info/list_machine_manuals/
  read_manual_excerpt) and the generate_iso_diagnostic_report prompt.
  Renames: diagnose_vibration_tool -> diagnose_vibration; one-name-per-
  concept sweep (rpm, file_name, bearing_id); typed vocabularies
  (fault_types, severity_zone, scope). Full old->new mapping asserted in
  tests/test_surface_parity.py.
- v0.10: regenerated intentionally — ADDITIVE. generate_diagnostic_report
  joins the surface (33 -> 34 tools; resources/prompts unchanged at 0/3).
  It is the first tool that is not a migration destination, so it is
  declared in tests/test_surface_parity.py POST_U9_ADDITIONS; the parity
  test's "no orphan tools" property now reads "migrated or declared".
  No existing tool signature changed.
- Raw ingestion U3 (2026-08-09): regenerated intentionally — ADDITIVE.
  load_signal gained six OPTIONAL raw-binary decode parameters
  (sample_format, byte_order, n_channels, channel_index, header_offset,
  scale_factor), all defaulting to null. No other tool's schema changed;
  counts unchanged (34/0/3).
- Asset ledger U9 (2026-09-10): regenerated intentionally — ADDITIVE.
  diagnose_vibration: rpm, machine_group, support_type optional (point
  context defaults). The three parameters now default to null and are
  resolved explicit argument > the measurement's own declaration (rpm
  from the companion's "measurement" object) > the measurement point's
  current declaration in the asset ledger (nominal_rpm, bearing_id,
  machine_group, support_type) > the historical defaults 2 / rigid; an
  rpm with no source is refused. Only signal_id stays required. No other
  tool's schema changed; counts unchanged (34/0/3) — the four ledger
  tools of U7 regenerate this fixture once more.
- Asset ledger U7 (2026-09-11): regenerated intentionally — ADDITIVE.
  Four tools join the surface (34 -> 38 tools; resources/prompts
  unchanged at 0/3): declare_measurement_point (versioned point context:
  bearing_id or fault_orders, machine_group, support_type,
  machine_power_kw, expected_signal_unit, expected_sensor_id,
  expected_direction, nominal_rpm, declared_by, note),
  declare_healthy_baseline (measurement_ids, declared_by, note),
  get_asset_history (asset_id=None is the index; measurement_point_id,
  max_measurements) and assess_asset_change (acquired_since,
  acquired_until, last_k, reference_measurements, reprocess). All four
  carry ctx (context_kwarg pinned) and are declared in
  tests/test_surface_parity.py POST_U9_ADDITIONS. No existing tool's
  schema changed.
- Re-processing progress (2026-10-19): regenerated intentionally: ADDITIVE.
  assess_asset_change gained the OPTIONAL reprocess_cursor (default null),
  the continuation token a reprocess block's next_call carries. No other
  tool's schema changed; counts unchanged (38/0/3).
- Envelope report speed (2026-10-22, T1 PR C): regenerated intentionally:
  ADDITIVE. generate_envelope_report gained the OPTIONAL rpm (default
  null), declared after ctx so no positional argument moves; it takes
  precedence over the speed the signal declares. No other tool's schema
  changed; counts unchanged (38/0/3).
- Indicator projection (2026-10-24, forecast PR 1): regenerated
  intentionally: ADDITIVE. New tool forecast_asset_indicator (observed_at,
  values, indicator, unit, resolution, horizon_steps, backend, aggregation,
  season_length_steps; ctx pinned), declared in tests/test_surface_parity.py
  POST_U9_ADDITIONS. No existing tool's schema changed; counts 39/0/3.
- Shaft-order evidence (2026-11-05): regenerated intentionally: ADDITIVE.
  New tool assess_shaft_fault_evidence (signal_ids, rpm, directions,
  machine_group, support_type, speed_tolerance_pct, max_order,
  line_frequency_hz; ctx pinned), declared in tests/test_surface_parity.py
  POST_U9_ADDITIONS. No existing tool's schema changed; counts 40/0/3.
- Signal import (2026-11-07): regenerated intentionally: ADDITIVE. New tools
  inspect_signal_file (filepath, columns_from), validate_signal_import
  (filepath, config: the import configuration model, unknown keys refused),
  import_signal_file (filepath, config, import_digest, import_id,
  overwrite, signal_id_prefix) and get_signal_imports (import_id,
  file_sha256, file_name, signal_id, offset, limit), all synchronous with
  ctx pinned, declared in tests/test_surface_parity.py POST_U9_ADDITIONS;
  new prompt guided_signal_import (filepath), declared in
  POST_U9_PROMPT_ADDITIONS. The config parameter is typed with the
  configuration model on purpose, so its schema is in this inventory. No
  existing tool's schema changed; counts 44/0/4.
- Bearing corroboration rule (2026-11-09): regenerated intentionally:
  ADDITIVE. check_bearing_faults gains the optional corroboration_rule
  (default any_line, the released rule; controlled_union_v1 is experimental).
  No tool added or removed; counts 44/0/4.
- Rows a data range leaves out (2026-11-16): regenerated intentionally:
  ADDITIVE. The configuration model of validate_signal_import and
  import_signal_file gains the optional attestation.exclusions (default
  null), a list of ExclusionInput (source_sha256, import_id, first_line,
  last_line, rows, reason), and the attestation description names it. No
  tool added or removed; counts 44/0/4.
- Optional Chronos-2 backend (2026-11-22): regenerated intentionally:
  ADDITIVE. forecast_asset_indicator's backend enum gains 'chronos2' (default
  still 'naive'). No tool added or removed; counts 44/0/4.
- Bearing geometry route (2026-12-01): regenerated intentionally: ADDITIVE.
  diagnose_vibration gains four optional parameters for the explicit-geometry
  route: num_balls (integer or null), ball_diameter_mm and pitch_diameter_mm
  (number or null), all three default null, and contact_angle_deg (number,
  default 0.0). signal_id stays the only required parameter. No tool added or
  removed; counts 44/0/4.
- Anomaly model compatibility (2026-12-02): regenerated intentionally:
  ADDITIVE. train_anomaly_model gains the optional overwrite (boolean, default
  false), which replacing an existing model of the same name needs. No tool
  added or removed; counts 44/0/4.
- Anomaly model by name (2026-12-08): regenerated intentionally: ADDITIVE.
  diagnose_vibration and generate_diagnostic_report gain the optional
  anomaly_model_name (string or null, default null): without it no anomaly
  model is used. No tool added or removed; counts 44/0/4.
- Speed reference of an import (2026-12-23): regenerated intentionally:
  ADDITIVE. The configuration model of validate_signal_import and
  import_signal_file gains the optional attestation.speed_reference (default
  null), a SpeedReferenceInput (source, accuracy_pct), and the attestation
  description names it. source lists the three values it takes, as basis
  lists its own; accuracy_pct is typed like the other decimals (string,
  integer or number), the shaft speed included, and the server accepts only
  the string. No other tool's schema changed, load_signal included.
  No tool added or removed; counts 44/0/4.
- Baseline comparison (2026-12-24): regenerated intentionally: ADDITIVE.
  check_bearing_faults gains the optional baseline_signal_id (string or null,
  default null): without it the result is as before. No other tool's schema
  changed; no tool added or removed; counts 44/0/4.
- Signal handle description (2026-12-17): regenerated intentionally: one
  description added. diagnose_vibration's signal_id carries "ID of the
  stored signal." in its schema; the tool description no longer repeats it.
  No type, default or required parameter changed; counts 44/0/4.

Snapshot recipe (run from the repo root):
    python -c "from tests.test_tool_inventory import build_inventory, \\
               FIXTURE; import json; FIXTURE.write_text(\\
               json.dumps(build_inventory(), indent=2, sort_keys=True))"
"""

import json
from pathlib import Path

import pytest
from _schema_titles import without_generated_titles
from mcp.server.mcpserver import MCPServer

from predictive_maintenance_mcp.mcp_tools import register_all

FIXTURE = Path(__file__).parent / "fixtures" / "tool_inventory.json"


def build_inventory() -> dict:
    """Introspect a freshly registered server into a comparable dict."""
    mcp = MCPServer("inventory-characterization")
    register_all(mcp)
    return {
        "tools": {
            t.name: {
                "parameters": t.parameters,
                "is_async": t.is_async,
                "context_kwarg": t.context_kwarg,
            }
            for t in mcp._tool_manager._tools.values()
        },
        "resources": sorted(
            [str(uri) for uri in mcp._resource_manager._resources.keys()]
            + [str(t.uri_template) for t in mcp._resource_manager._templates.values()]
        ),
        "prompts": {
            p.name: sorted(a.name for a in (p.arguments or []))
            for p in mcp._prompt_manager._prompts.values()
        },
    }


def _comparable(name: str, tool: dict) -> dict:
    """The entry without generated schema titles, which mcp 2.4.0 leaves out."""
    return {**tool, "parameters": without_generated_titles(tool["parameters"], name)}


@pytest.fixture(scope="module")
def inventory() -> dict:
    return build_inventory()


@pytest.fixture(scope="module")
def reference() -> dict:
    with open(FIXTURE, encoding="utf-8") as f:
        return json.load(f)


class TestInventoryCharacterization:
    """Registered surface == pre-conversion snapshot, member by member."""

    def test_tool_names_identical(self, inventory, reference):
        assert sorted(inventory["tools"]) == sorted(reference["tools"])

    def test_tool_schemas_identical(self, inventory, reference):
        for name, ref_tool in reference["tools"].items():
            assert _comparable(name, inventory["tools"][name]) == _comparable(
                name, ref_tool
            ), (
                f"Tool '{name}' drifted from the frozen inventory "
                f"(input schema / async-ness / ctx wiring changed)"
            )

    def test_resources_identical(self, inventory, reference):
        assert inventory["resources"] == reference["resources"]

    def test_prompts_identical(self, inventory, reference):
        assert inventory["prompts"] == reference["prompts"]

    def test_expected_counts(self, inventory):
        """U9 target surface (33/0/3) plus declared post-U9 additions.

        The additions register lives in tests/test_surface_parity.py so
        there is one place to declare a new tool, not two.
        """
        # Sibling-module import: CI runs the pytest console script, which
        # does not put the repo root on sys.path.
        from test_surface_parity import POST_U9_ADDITIONS, POST_U9_PROMPT_ADDITIONS

        assert len(inventory["tools"]) == 33 + len(POST_U9_ADDITIONS)
        assert len(inventory["resources"]) == 0
        assert len(inventory["prompts"]) == 3 + len(POST_U9_PROMPT_ADDITIONS)

    def test_merged_tools_absent_new_tools_present(self, inventory):
        """U9 clean cut: absorbed tool names gone, unified names present."""
        absorbed = {
            # U9a major merges
            "evaluate_iso_20816",
            "assess_vibration_severity",
            "check_vibration_alert",
            "check_custom_vibration_alert",
            "compute_envelope_spectrum_tool",
            "check_bearing_fault_peak_tool",
            "check_bearing_faults_direct",
            "lookup_bearing_and_compute_tool",
            "detect_signal_degradation_onset",
            # U9b minor merges + renames
            "list_stored_signals",
            "clear_signal",
            "clear_all_signals",
            "get_report_info",
            "plot_spectrum",
            "plot_envelope",
            "plot_iso_20816_chart",
            "diagnose_vibration_tool",
        }
        assert absorbed.isdisjoint(inventory["tools"])
        for unified in (
            "assess_severity",
            "analyze_envelope",
            "check_bearing_faults",
            "analyze_signal_trend",
            "list_signals",
            "clear_signals",
            "list_html_reports",
            "diagnose_vibration",
        ):
            assert unified in inventory["tools"]
