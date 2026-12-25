"""
Predictive Maintenance MCP Server

A Model Context Protocol server for industrial machinery diagnostics,
vibration analysis, and predictive maintenance.

Installable as 'predictive-maintenance-mcp' from PyPI.
Package name: predictive_maintenance_mcp (mapped from src/ directory).
"""

__version__ = "0.14.0.dev0"
__author__ = "Luigi Gianpio Di Maggio"
__license__ = "MIT"

from typing import TYPE_CHECKING, Any

from .server import main

if TYPE_CHECKING:
    from .server import mcp


def __getattr__(name: str) -> Any:
    """``mcp`` on first use: it comes with every tool registered, and loading
    the tools brings in the scientific libraries (see ``server``)."""
    if name == "mcp":
        from .server import mcp

        return mcp
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["mcp", "main", "__version__"]
