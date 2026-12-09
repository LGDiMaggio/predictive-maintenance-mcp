"""Network-share and device names are refused before any path resolution.

On Windows, resolving a path opens it to read its final name, so resolving a
share name (``\\\\host\\share\\...``) can reach the network before the
containment check refuses the path. ``safe_resolve`` therefore refuses those
forms as text first, unless the name lies on the base directory's own share.
The rule (``_is_share_or_device_name``) and its table are the same on the 0.13
line and on main; the call site and the tool-level tests are this line's.
"""

import inspect
from pathlib import Path

import pytest

from predictive_maintenance_mcp.mcp_tools import diagnostics_tools, report_tools
from predictive_maintenance_mcp.path_safety import (
    _is_share_or_device_name,
    safe_resolve,
)

#: A documentation address (RFC 5737): never a real host.
SHARE = "\\\\203.0.113.9\\share\\manual.pdf"

REFUSED = [
    pytest.param(SHARE, id="share"),
    pytest.param("//203.0.113.9/share/manual.pdf", id="share-forward-slashes"),
    pytest.param("\\\\?\\UNC\\203.0.113.9\\share\\manual.pdf", id="extended-share"),
    pytest.param("\\\\?\\C:\\pmm\\manual.pdf", id="extended-drive"),
    pytest.param("\\\\.\\pipe\\manual", id="device"),
    pytest.param("\\??\\C:\\pmm\\manual.pdf", id="object-namespace"),
    pytest.param("\\/203.0.113.9/share/manual.pdf", id="share-mixed-separators"),
    pytest.param("\\??\\UNC\\203.0.113.9\\share\\manual.pdf", id="object-share"),
]


@pytest.fixture
def resolved(monkeypatch) -> list[str]:
    """A recording stand-in for ``Path.resolve``: it records the path and
    returns it unchanged, so nothing reaches the operating system."""
    calls: list[str] = []

    def record(self, strict=False):
        calls.append(str(self))
        return self

    monkeypatch.setattr(Path, "resolve", record)
    return calls


class TestSafeResolve:
    @pytest.mark.parametrize("raw", REFUSED)
    def test_a_share_or_device_name_is_refused_before_any_resolution(
        self, tmp_path, resolved, raw
    ):
        with pytest.raises(ValueError, match="network share or device"):
            safe_resolve(tmp_path, raw)
        assert resolved == []

    @pytest.mark.parametrize(
        "raw",
        ["manual.pdf", "sub/manual.pdf"],
        ids=["relative", "relative-folder"],
    )
    def test_a_relative_name_still_reaches_containment(self, tmp_path, resolved, raw):
        assert safe_resolve(tmp_path, raw) == tmp_path / raw
        assert resolved

    def test_an_absolute_name_under_the_base_still_reaches_containment(
        self, tmp_path, resolved
    ):
        inside = tmp_path / "manual.pdf"
        assert safe_resolve(tmp_path, str(inside)) == inside
        assert resolved

    def test_a_name_on_the_base_directorys_own_share_reaches_containment(
        self, resolved
    ):
        base = "\\\\fileserver\\pmm\\data"
        try:
            safe_resolve(Path(base), base + "\\run_metadata.json")
        except ValueError as exc:
            raise AssertionError(f"a name on the base's own share was refused: {exc}")
        assert resolved


class TestTheToolsThatReachedIt:
    """Before the refusal, these tools resolved a share name on Windows;
    none of them sits behind the network-caller file gate."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool",
        [
            diagnostics_tools.extract_manual_specs,
            diagnostics_tools.read_manual_excerpt,
            report_tools.list_html_reports,
        ],
        ids=lambda tool: tool.__name__,
    )
    @pytest.mark.parametrize("raw", REFUSED)
    async def test_a_share_name_is_refused_before_any_resolution(
        self, resolved, tool, raw
    ):
        with pytest.raises(ValueError):
            result = tool(file_name=raw)
            if inspect.isawaitable(result):
                await result
        assert resolved == []


# ---------------------------------------------------------------------------
# The rule itself: which names count as a network share or device name, as a
# table. Pure string work, so every case runs on every operating system.
# ---------------------------------------------------------------------------

RULE_LOCAL_BASE = "C:\\pmm\\data"
RULE_NO_DRIVE_BASE = "/srv/pmm/data"
RULE_SHARE_BASE = "\\\\fileserver\\pmm\\data"

RULE = [
    # (base, name, refused)
    pytest.param(RULE_LOCAL_BASE, "\\\\203.0.113.9\\share\\x.pdf", True, id="share"),
    pytest.param(RULE_LOCAL_BASE, "//203.0.113.9/share/x.pdf", True, id="slashes"),
    pytest.param(RULE_LOCAL_BASE, "\\/203.0.113.9/share/x.pdf", True, id="mixed"),
    pytest.param(RULE_LOCAL_BASE, "/\\203.0.113.9\\share\\x.pdf", True, id="mixed-2"),
    pytest.param(
        RULE_LOCAL_BASE, "\\\\?\\UNC\\203.0.113.9\\share\\x.pdf", True, id="ext-share"
    ),
    pytest.param(RULE_LOCAL_BASE, "\\\\?\\C:\\pmm\\data\\x.pdf", True, id="ext-drive"),
    pytest.param(RULE_LOCAL_BASE, "\\\\.\\C:\\pmm\\data\\x.pdf", True, id="dev-drive"),
    pytest.param(RULE_LOCAL_BASE, "\\\\.\\pipe\\x", True, id="dev-pipe"),
    pytest.param(RULE_LOCAL_BASE, "\\??\\C:\\pmm\\data\\x.pdf", True, id="obj-drive"),
    pytest.param(
        RULE_LOCAL_BASE, "\\??\\UNC\\203.0.113.9\\share\\x.pdf", True, id="obj-share"
    ),
    pytest.param(
        RULE_NO_DRIVE_BASE, "\\\\203.0.113.9\\share\\x.pdf", True, id="no-drive-share"
    ),
    pytest.param(
        RULE_NO_DRIVE_BASE, "\\??\\C:\\pmm\\data\\x.pdf", True, id="no-drive-obj"
    ),
    pytest.param(
        RULE_SHARE_BASE, "\\\\203.0.113.9\\share\\x.pdf", True, id="other-host"
    ),
    pytest.param(
        RULE_SHARE_BASE, "\\\\fileserver\\other\\x.pdf", True, id="other-share"
    ),
    pytest.param(
        RULE_SHARE_BASE,
        "\\??\\UNC\\fileserver\\pmm\\data\\x.pdf",
        True,
        id="own-share-obj-form",
    ),
    pytest.param(
        RULE_SHARE_BASE,
        "\\\\?\\UNC\\fileserver\\pmm\\data\\x.pdf",
        True,
        id="own-share-ext-form",
    ),
    pytest.param(
        RULE_LOCAL_BASE, "/??/UNC/203.0.113.9/share/x.pdf", True, id="obj-share-slashes"
    ),
    pytest.param(
        "\\\\?\\C:\\pmm\\data", "\\\\?\\C:\\pmm\\data\\x.pdf", True, id="ext-base"
    ),
    pytest.param(
        "\\\\.\\C:\\pmm\\data", "\\\\.\\C:\\pmm\\data\\x.pdf", True, id="dev-base"
    ),
    pytest.param(
        "\\\\?\\UNC\\fileserver\\pmm\\data",
        "\\\\?\\UNC\\fileserver\\pmm\\data\\x.pdf",
        True,
        id="ext-share-base",
    ),
    pytest.param(RULE_LOCAL_BASE, "x.pdf", False, id="relative"),
    pytest.param(RULE_LOCAL_BASE, "sub/x.pdf", False, id="relative-folder"),
    pytest.param(RULE_LOCAL_BASE, "sub\\x.pdf", False, id="relative-backslash"),
    pytest.param(RULE_LOCAL_BASE, "..\\..\\x.pdf", False, id="traversal"),
    pytest.param(RULE_LOCAL_BASE, "C:\\pmm\\data\\x.pdf", False, id="local-absolute"),
    pytest.param(RULE_LOCAL_BASE, "\\pmm\\data\\x.pdf", False, id="root-relative"),
    pytest.param(RULE_NO_DRIVE_BASE, "/srv/pmm/data/x.pdf", False, id="posix-absolute"),
    pytest.param(
        RULE_SHARE_BASE, "\\\\fileserver\\pmm\\data\\x.pdf", False, id="own-share"
    ),
    pytest.param(
        RULE_SHARE_BASE,
        "\\\\fileserver\\pmm\\other\\x.pdf",
        False,
        id="own-share-other-folder",
    ),
    pytest.param(
        "\\\\FileServer\\PMM\\data",
        "\\\\fileserver\\pmm\\data\\x.pdf",
        False,
        id="own-share-letter-case",
    ),
    pytest.param(
        "//fileserver/pmm/data",
        "//fileserver/pmm/data/x.pdf",
        False,
        id="own-share-slashes",
    ),
]


class TestTheRule:
    @pytest.mark.parametrize(("base", "name", "refused"), RULE)
    def test_case(self, base, name, refused):
        assert _is_share_or_device_name(name, base) is refused
