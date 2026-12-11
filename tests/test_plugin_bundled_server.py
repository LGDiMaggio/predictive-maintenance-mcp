"""A server entry shipped with the plugin must point to a server that fits it.

The marketplace serves ``plugin/`` from ``main``, so an entry merged there
reaches users at once. No entry ships today: the prepared one waits in
``tests/fixtures/plugin_server/entry.json``. Once an entry is under
``plugin/``, the guard asks for an exact released version whose recorded tool
list has every tool the plugin's workflows need, and for data folders the user
chose. Claude Code deletes a plugin's own data folder when the plugin is
uninstalled, so the asset history must never be kept there.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest

from _semantic_guards import PLUGIN_DIR, REPO_ROOT, plugin_markdown
from test_plugin_tool_check import INVENTORY, workflows

FIXTURES = REPO_ROOT / "tests" / "fixtures"
ENTRY = json.loads((FIXTURES / "plugin_server" / "entry.json").read_text("utf-8"))
NAME = "predictive-maintenance"
FOLDER = "${user_config.project_dir}"
FOLDERS = {
    "PDM_PROJECT_DIR": FOLDER,
    "PMM_LEDGER_DIR": f"{FOLDER}/data/ledger",
    "PMM_IMPORT_DIR": f"{FOLDER}/data/imports",
}


def released_tools(version: str) -> frozenset[str] | None:
    """The recorded tool list of a published version, or None."""
    path = FIXTURES / f"released_surface_v{version}.json"
    if not path.is_file():
        return None
    return frozenset(json.loads(path.read_text("utf-8"))["tools"])


def shipped_servers(plugin_dir: Path) -> dict[str, Any]:
    """Every server the plugin declares, in .mcp.json or in its manifest."""
    manifest = json.loads(
        (plugin_dir / ".claude-plugin" / "plugin.json").read_text("utf-8")
    )
    declared = manifest.get("mcpServers", [])
    sources = declared if isinstance(declared, list) else [declared]
    if (plugin_dir / ".mcp.json").is_file():
        sources = ["./.mcp.json", *sources]
    servers: dict[str, Any] = {}
    for source in sources:
        if isinstance(source, str):
            source = json.loads((plugin_dir / source).read_text("utf-8"))
        servers.update(source.get("mcpServers", source))
    return servers


def entry_violations(servers: dict[str, Any], released=released_tools) -> list[str]:
    out = []
    needed = {t for w in workflows(plugin_markdown()) for t in w.needed}
    for name, server in servers.items():
        if name != NAME:
            out.append(f"{name}: the server must be named {NAME}")
        pin = re.fullmatch(
            r"predictive-maintenance-mcp==(\d+\.\d+\.\d+)",
            " ".join(server.get("args", [])),
        )
        if server.get("command") != "uvx" or not pin:
            out.append(f"{name}: does not run one exact published version")
        else:
            tools = released(pin.group(1))
            if tools is None:
                out.append(f"{name}: no recorded tool list for {pin.group(1)}")
            elif needed - tools:
                out.append(f"{name}: {pin.group(1)} lacks {sorted(needed - tools)}")
        if server.get("env") != FOLDERS:
            out.append(f"{name}: the data folders are not the user's")
    return out


def test_the_shipped_plugin_declares_no_unfit_server():
    assert entry_violations(shipped_servers(PLUGIN_DIR)) == []


def test_the_prepared_entry_cannot_ship_without_a_version():
    assert entry_violations(ENTRY["mcpServers"]) == [
        f"{NAME}: does not run one exact published version"
    ]


def _pinned(version: str) -> dict[str, Any]:
    servers = copy.deepcopy(ENTRY["mcpServers"])
    servers[NAME]["args"] = [f"predictive-maintenance-mcp=={version}"]
    return servers


def test_version_0_13_0_is_refused_for_its_missing_tools():
    (violation,) = entry_violations(_pinned("0.13.0"))
    assert "0.13.0 lacks" in violation
    assert "assess_shaft_fault_evidence" in violation


def test_a_version_without_a_recorded_tool_list_is_refused():
    assert entry_violations(_pinned("99.0.0")) == [
        f"{NAME}: no recorded tool list for 99.0.0"
    ]


def test_a_version_with_every_tool_is_accepted():
    assert entry_violations(_pinned("99.0.0"), lambda version: INVENTORY) == []


@pytest.mark.parametrize(
    "variable, value",
    [
        ("PMM_LEDGER_DIR", "${CLAUDE_PLUGIN_DATA}/ledger"),
        ("PMM_LEDGER_DIR", None),
        ("PDM_PROJECT_DIR", "${CLAUDE_PLUGIN_ROOT}"),
    ],
)
def test_a_folder_the_user_did_not_choose_is_refused(variable, value):
    servers = _pinned("99.0.0")
    servers[NAME]["env"].pop(variable)
    if value:
        servers[NAME]["env"][variable] = value
    assert entry_violations(servers, lambda version: INVENTORY) == [
        f"{NAME}: the data folders are not the user's"
    ]


@pytest.mark.parametrize("where", ["manifest", "file", "manifest path"])
def test_an_entry_is_found_wherever_the_plugin_declares_it(tmp_path, where):
    manifest: dict[str, Any] = {"name": NAME}
    servers = {"mcpServers": ENTRY["mcpServers"]}
    if where == "manifest":
        manifest.update(servers)
    elif where == "file":
        (tmp_path / ".mcp.json").write_text(json.dumps(servers), "utf-8")
    else:
        manifest["mcpServers"] = "./servers.json"
        (tmp_path / "servers.json").write_text(json.dumps(servers), "utf-8")
    (tmp_path / ".claude-plugin").mkdir()
    (tmp_path / ".claude-plugin" / "plugin.json").write_text(
        json.dumps(manifest), "utf-8"
    )
    assert entry_violations(shipped_servers(tmp_path))
