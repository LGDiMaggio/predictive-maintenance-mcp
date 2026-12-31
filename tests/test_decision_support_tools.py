"""Tests for MCP decision support tools (ISO 13374 Block 6).

The former alert tools (check_vibration_alert / check_custom_vibration_alert)
were absorbed into the unified ``assess_severity`` diagnostics tool in U9 —
their behavior is characterized in tests/test_golden_merges.py. This module
keeps only generate_maintenance_recommendations.
"""

import pytest
from unittest.mock import AsyncMock

from mcp.server.mcpserver import MCPServer
from test_recommendations import APPROVED_ZONES, BEARING_ENTRIES

from predictive_maintenance_mcp.mcp_tools.decision_support_tools import register

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mcp():
    server = MCPServer("test-decision-support")
    register(server)
    return server


@pytest.fixture
def tools(mcp):
    return {t.name: t.fn for t in mcp._tool_manager._tools.values()}


@pytest.fixture
def mock_ctx():
    ctx = AsyncMock()
    ctx.info = AsyncMock()
    ctx.warning = AsyncMock()
    return ctx


# ---------------------------------------------------------------------------
# Surface: the alert tools are gone (merged into assess_severity)
# ---------------------------------------------------------------------------


class TestAlertToolsMerged:
    def test_alert_tools_not_registered(self, tools):
        assert "check_vibration_alert" not in tools
        assert "check_custom_vibration_alert" not in tools
        assert set(tools) == {"generate_maintenance_recommendations"}


# ---------------------------------------------------------------------------
# generate_maintenance_recommendations
# ---------------------------------------------------------------------------


class TestGenerateMaintenanceRecommendations:
    """Tests for generate_maintenance_recommendations tool."""

    @pytest.mark.asyncio
    async def test_zone_a_recommendations(self, tools, mock_ctx):
        result = await tools["generate_maintenance_recommendations"](
            ctx=mock_ctx,
            severity_zone="A",
        )
        assert isinstance(result, str)
        assert "monitoring" in result.lower()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("zone", sorted(APPROVED_ZONES))
    async def test_the_tool_renders_the_approved_zone_entry(
        self, tools, mock_ctx, zone
    ):
        action, urgency, description, _, _ = APPROVED_ZONES[zone]
        result = await tools["generate_maintenance_recommendations"](
            ctx=mock_ctx,
            severity_zone=zone,
        )
        assert result == f"1. [{urgency.upper()}] {action}\n   {description}"

    @pytest.mark.asyncio
    async def test_with_fault_types(self, tools, mock_ctx):
        result = await tools["generate_maintenance_recommendations"](
            ctx=mock_ctx,
            severity_zone="C",
            fault_types=["outer_race", "misalignment"],
        )
        assert isinstance(result, str)
        assert "outer_race" in result or "bearing" in result.lower()
        assert "misalignment" in result.lower() or "alignment" in result.lower()
        assert "confidence" not in result.lower()

    @pytest.mark.asyncio
    async def test_confidence_input_rejected(self, tools, mock_ctx):
        """The tool must reject a caller-supplied confidence number."""
        with pytest.raises(TypeError):
            await tools["generate_maintenance_recommendations"](
                ctx=mock_ctx,
                severity_zone="C",
                fault_types=["outer_race"],
                confidence=0.87,
            )

    @pytest.mark.asyncio
    async def test_none_fault_types(self, tools, mock_ctx):
        result = await tools["generate_maintenance_recommendations"](
            ctx=mock_ctx,
            severity_zone="B",
            fault_types=None,
        )
        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_unknown_fault_type_raises_with_vocabulary(self, tools, mock_ctx):
        """U9 loop closure: an acronym like 'BPFO' is NOT silently dropped —
        the error names the canonical vocabulary and the acronym mapping."""
        with pytest.raises(ValueError) as exc:
            await tools["generate_maintenance_recommendations"](
                ctx=mock_ctx,
                severity_zone="C",
                fault_types=["BPFO"],
            )
        msg = str(exc.value)
        assert "BPFO" in msg
        for allowed in (
            "outer_race",
            "inner_race",
            "ball",
            "cage",
            "misalignment",
            "unbalance",
            "looseness",
        ):
            assert allowed in msg

    def test_fault_type_literal_matches_engine_vocabulary(self, mcp):
        """The tool's Literal vocabulary and the engine's VALID_FAULT_TYPES
        are the same closed set (single source of truth, no drift)."""
        from typing import get_args

        from predictive_maintenance_mcp.decision_support.recommendations import (
            VALID_FAULT_TYPES,
        )
        from predictive_maintenance_mcp.mcp_tools.decision_support_tools import (
            FaultType,
        )

        assert set(get_args(FaultType)) == set(VALID_FAULT_TYPES)


class TestCallerSuppliedFaultTypesStayCompatible:
    """The description now tells callers not to pass unbalance, misalignment
    or looseness taken from a strongest 1x/2x line or from a status of
    assess_shaft_fault_evidence. That is guidance only: the tool cannot see
    where a fault type came from, and a fault established independently (for
    example by inspection) still gets its action, with the same signature."""

    def test_signature_is_unchanged(self, mcp):
        import inspect

        tool = next(
            t
            for t in mcp._tool_manager._tools.values()
            if t.name == "generate_maintenance_recommendations"
        )
        assert list(inspect.signature(tool.fn).parameters) == [
            "ctx",
            "severity_zone",
            "fault_types",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("fault_type", "action"),
        [
            ("unbalance", "Balance rotor, check for deposit buildup"),
            ("misalignment", "Realign coupling, check foundation bolts"),
            ("looseness", "Tighten foundation bolts, inspect mounting"),
        ],
    )
    async def test_machine_level_fault_types_still_get_their_action(
        self, tools, mock_ctx, fault_type, action
    ):
        result = await tools["generate_maintenance_recommendations"](
            ctx=mock_ctx, severity_zone="C", fault_types=[fault_type]
        )
        assert action in result

    @pytest.mark.asyncio
    @pytest.mark.parametrize("zone", ["A", "B", "C", "D"])
    @pytest.mark.parametrize("fault_type", sorted(BEARING_ENTRIES))
    async def test_bearing_fault_types_get_no_maintenance_action(
        self, tools, mock_ctx, fault_type, zone
    ):
        tool = tools["generate_maintenance_recommendations"]
        zone_only = await tool(ctx=mock_ctx, severity_zone=zone)
        result = await tool(ctx=mock_ctx, severity_zone=zone, fault_types=[fault_type])
        assert result == (
            f"{zone_only}\n\n2. [LOW] {BEARING_ENTRIES[fault_type]}\n"
            f"   Fault type supplied by the caller ({fault_type}); this tool does "
            f"not verify it."
        )

    def test_the_description_names_which_fault_types_get_an_action(self, mcp):
        tool = next(
            t
            for t in mcp._tool_manager._tools.values()
            if t.name == "generate_maintenance_recommendations"
        )
        text = " ".join(tool.description.split())
        assert (
            "Combines ISO zone-based urgency with maintenance actions for "
            "misalignment, unbalance and looseness." in text
        )
        assert (
            "these exclusions are instructions to the caller, not a check. Bearing "
            "fault types return no maintenance action, because the tool cannot "
            "verify where a fault type came from." in text
        )

    def test_the_description_does_not_claim_to_check_provenance(self, mcp):
        tool = next(
            t
            for t in mcp._tool_manager._tools.values()
            if t.name == "generate_maintenance_recommendations"
        )
        text = " ".join(tool.description.split())
        assert (
            "The tool cannot establish where a fault type came from: these "
            "exclusions are instructions to the caller, not a check." in text
        )
