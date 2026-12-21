"""MCP tools for decision support (ISO 13374 Block 6).

Exposes maintenance recommendation generation as an MCP tool. Alert
classification lives in the unified ``assess_severity`` diagnostics tool
(U9), which accepts a direct rms_velocity_mm_s reading and optional
custom thresholds.
Logging note
------------
Every tool here takes a ``ctx`` parameter it never uses. That is deliberate,
not leftover: ``tests/fixtures/tool_inventory.json`` pins ``context_kwarg``
per tool, so dropping the parameter would be a protocol-visible change to
the tool surface.

What changed in 0.12.0 is *how* progress is emitted, not whether tools
accept a context. SEP-2577 deprecated the MCP logging capability with no
in-protocol replacement, so narration goes to this module's logger, which
``server.configure_logging`` binds to stderr — stdout is the stdio
transport's JSON-RPC channel. Clients no longer receive progress
notifications; any fact a caller needs is carried by the return value.
"""

import logging
from typing import Literal, Optional

from mcp.server.mcpserver import MCPServer, Context

from ..decision_support import generate_recommendations
from ._utils import refusal_boundary

logger = logging.getLogger(__name__)

#: Closed fault vocabulary: canonical bearing faults (FAULT_TYPE_CANONICAL
#: values) + machine-level faults. Kept in sync with
#: decision_support.recommendations.VALID_FAULT_TYPES (asserted in tests).
FaultType = Literal[
    "ball",
    "cage",
    "inner_race",
    "looseness",
    "misalignment",
    "outer_race",
    "unbalance",
]


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


async def generate_maintenance_recommendations(
    ctx: Context,
    severity_zone: Literal["A", "B", "C", "D"],
    fault_types: Optional[list[FaultType]] = None,
) -> str:
    """Generate maintenance recommendations based on severity and fault types.

    Combines ISO zone-based urgency with maintenance actions for
    misalignment, unbalance and looseness. This tool intentionally does
    NOT accept a confidence value: any number supplied by the caller
    would be echoed into advisory output without evidential basis.

    Args:
        ctx: MCP context. Unused — see this module's docstring on logging.
        severity_zone: ISO zone letter — "A", "B", "C", or "D".
        fault_types: Fault types supplied by the caller, from the closed
            canonical vocabulary: outer_race/inner_race/ball/cage for
            bearings (NOT the BPFO/BPFI/BSF/FTF acronyms) plus
            misalignment/unbalance/looseness. They are not verified by this
            tool. They may represent independently established faults (for
            example by inspection) or explicitly requested scenarios, and
            must not be a type taken from an envelope indication of
            check_bearing_faults or diagnose_vibration, or from any other
            bearing evidence this server reports (such as
            assess_asset_change), and must not be unbalance, misalignment or
            looseness taken from a strongest spectral line at 1x or 2x in
            diagnose_vibration or from a status of
            assess_shaft_fault_evidence. The tool cannot establish where a
            fault type came from: these exclusions are instructions to the
            caller, not a check. Bearing fault types return no maintenance
            action, because the tool cannot verify where a fault type came
            from. None for zone-only advice.

    Returns:
        Formatted string listing all maintenance recommendations.

    Raises:
        ValueError: If any fault type is outside the canonical
            vocabulary (the message lists the allowed values —
            unknown values are never dropped silently).
    """
    fault_list = list(fault_types) if fault_types else None

    logger.info(
        f"Generating recommendations for zone {severity_zone}"
        + (f" with faults: {fault_list}" if fault_list else "")
        + " ..."
    )

    recs = generate_recommendations(severity_zone, fault_list)

    lines: list[str] = []
    for i, rec in enumerate(recs, 1):
        lines.append(
            f"{i}. [{rec['urgency'].upper()}] {rec['action']}\n"
            f"   {rec['description']}"
        )

    return "\n\n".join(lines)


def register(mcp: MCPServer) -> None:
    """Register decision-support MCP tools on *mcp*."""
    mcp.tool()(refusal_boundary(generate_maintenance_recommendations))
