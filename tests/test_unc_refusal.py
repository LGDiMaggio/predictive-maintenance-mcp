"""Network-share and device names are refused before any path resolution.

On Windows, resolving a path opens it to read its final name, so resolving a
share name (``\\\\host\\share\\...``) can reach the network before the
containment check refuses the path. ``safe_resolve`` and ``resolve_under``
therefore refuse those forms as text first, unless the name lies on the base
directory's own share. Every share name below is a documentation address
(RFC 5737) that is never resolved: a recording stand-in replaces
``Path.resolve`` wherever one appears.
"""

import inspect
from pathlib import Path

import pytest

from predictive_maintenance_mcp.mcp_tools import diagnostics_tools, report_tools
from predictive_maintenance_mcp.path_safety import (
    _is_share_or_device_name,
    resolve_under,
    safe_resolve,
)

SHARE = "\\\\203.0.113.9\\share\\manual.pdf"

REFUSED = [
    pytest.param(SHARE, id="share"),
    pytest.param("//203.0.113.9/share/manual.pdf", id="share-forward-slashes"),
    pytest.param("\\/203.0.113.9/share/manual.pdf", id="share-mixed-slashes"),
    pytest.param("\\\\?\\UNC\\203.0.113.9\\share\\manual.pdf", id="extended-share"),
    pytest.param("\\\\?\\C:\\pmm\\manual.pdf", id="extended-drive"),
    pytest.param("\\\\.\\pipe\\manual", id="device"),
    pytest.param("\\??\\C:\\pmm\\manual.pdf", id="object-namespace"),
    pytest.param(
        "\\??\\UNC\\203.0.113.9\\share\\manual.pdf", id="object-namespace-share"
    ),
]

#: A base on a share, as an operator may configure the data directory.
SHARE_BASE = "\\\\fileserver\\pmm\\data"


def refusal(raw: str) -> str:
    return f"Invalid path (a network share or device name is not resolved): {raw}"


def outcome(call):
    """The call's result, or the text of the ``ValueError`` it raised."""
    try:
        return call()
    except ValueError as exc:
        return f"refused: {exc}"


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


@pytest.fixture(params=["local", "no-drive"])
def base(request, tmp_path) -> Path:
    """A local base directory, and one with no drive (a POSIX-style root)."""
    return tmp_path if request.param == "local" else Path("/srv/pmm/data")


class TestRefusedBeforeResolution:
    @pytest.mark.parametrize("raw", REFUSED)
    def test_safe_resolve(self, base, resolved, raw):
        result = outcome(lambda: safe_resolve(base, raw))
        assert resolved == []
        assert result == f"refused: {refusal(raw)}"

    @pytest.mark.parametrize("raw", REFUSED)
    def test_resolve_under(self, base, resolved, raw):
        result = outcome(lambda: resolve_under(base, raw))
        assert resolved == []
        assert result == f"refused: {refusal(raw)}"

    @pytest.mark.parametrize(
        "raw",
        [
            SHARE,
            "\\\\fileserver\\other\\run_metadata.json",
            "\\??\\UNC\\fileserver\\pmm\\data\\run_metadata.json",
        ],
        ids=["another-server", "same-server-another-share", "object-namespace"],
    )
    @pytest.mark.parametrize("function", [safe_resolve, resolve_under])
    def test_a_name_off_the_base_directorys_share(self, resolved, function, raw):
        result = outcome(lambda: function(Path(SHARE_BASE), raw))
        assert resolved == []
        assert result == f"refused: {refusal(raw)}"


class TestNamesThatStillReachContainment:
    @pytest.mark.parametrize("name", ["manual.pdf", "sub/manual.pdf"])
    def test_a_relative_name(self, tmp_path, resolved, name):
        result = outcome(lambda: safe_resolve(tmp_path, name))
        assert resolved == [str(tmp_path / name), str(tmp_path)]
        assert result == tmp_path / name

    def test_a_local_absolute_name_under_the_base(self, tmp_path, resolved):
        inside = tmp_path / "manual.pdf"
        result = outcome(lambda: safe_resolve(tmp_path, str(inside)))
        assert resolved == [str(inside), str(tmp_path)]
        assert result == inside

    def test_a_local_absolute_name_under_a_resolved_base(self, tmp_path, resolved):
        inside = tmp_path / "manual.pdf"
        result = outcome(lambda: resolve_under(tmp_path, str(inside)))
        assert resolved == [str(inside)]
        assert result == inside

    @pytest.mark.parametrize(
        ("share_base", "name"),
        [
            (SHARE_BASE, SHARE_BASE + "\\run_metadata.json"),
            ("\\\\FileServer\\PMM\\data", SHARE_BASE + "\\run_metadata.json"),
            ("//fileserver/pmm/data", "//fileserver/pmm/data/run_metadata.json"),
        ],
        ids=["same-share", "letter-case", "forward-slashes"],
    )
    def test_a_name_on_the_base_directorys_own_share(self, resolved, share_base, name):
        result = outcome(lambda: safe_resolve(Path(share_base), name))
        assert resolved == [str(Path(share_base) / name), str(Path(share_base))]
        assert result == Path(share_base) / name

    def test_a_name_on_a_resolved_base_directorys_own_share(self, resolved):
        name = SHARE_BASE + "\\run_metadata.json"
        result = outcome(lambda: resolve_under(Path(SHARE_BASE), name))
        assert resolved == [str(Path(SHARE_BASE) / name)]
        assert result == Path(SHARE_BASE) / name


class TestLocalAbsolutePathsResolveAsBefore:
    """No stand-in here: the operating system resolves a real file."""

    def test_safe_resolve(self, tmp_path):
        inside = tmp_path / "manual.pdf"
        inside.write_text("x")
        result = outcome(lambda: safe_resolve(tmp_path, str(inside)))
        assert result == inside.resolve()

    def test_resolve_under(self, tmp_path):
        base = tmp_path.resolve()
        inside = base / "manual.pdf"
        inside.write_text("x")
        result = outcome(lambda: resolve_under(base, str(inside)))
        assert result == inside


class TestTheToolsThatReachedIt:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("tool", "expected"),
        [
            (diagnostics_tools.extract_manual_specs, refusal),
            (diagnostics_tools.read_manual_excerpt, refusal),
            (report_tools.list_html_reports, "Invalid report filename: {}".format),
        ],
        ids=["extract_manual_specs", "read_manual_excerpt", "list_html_reports"],
    )
    @pytest.mark.parametrize("raw", REFUSED)
    async def test_a_share_or_device_name(self, resolved, tool, expected, raw):
        try:
            result = tool(file_name=raw)
            if inspect.isawaitable(result):
                await result
            message = None
        except ValueError as exc:
            message = str(exc)
        assert resolved == []
        assert message == expected(raw)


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
