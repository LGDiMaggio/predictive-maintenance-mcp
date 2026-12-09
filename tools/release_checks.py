"""Two checks of the 0.13 release workflow (maintainer tooling, not shipped).

``tag``: the pushed tag must name the version that every release file
declares, so a mistyped tag stops the run before anything is built::

    python tools/release_checks.py tag v0.13.1

``probe``: run by the interpreter of a fresh environment where the built
wheel is installed, from outside the checkout and in isolated mode, so that
the package imports from that environment. With the transport recorded as a
server started over SSE on ``0.0.0.0``, the installed ``load_signal`` must
refuse a file under the data directory with the closed-files refusal. The
stdio smoke cannot show this: stdio calls count as local::

    python -I tools/release_checks.py probe
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The operator's opt-in the probe must run without.
OPT_IN = "PMM_ALLOW_NETWORK_DATA_DIR_ACCESS"


def declared_versions(root: Path = REPO_ROOT) -> dict[str, str]:
    """The package version as each release file declares it."""
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    init = (root / "src" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__ = "([^"]+)"', init, re.M)
    server = json.loads((root / "server.json").read_text(encoding="utf-8"))
    packages = server.get("packages") or [{}]
    return {
        "pyproject.toml": str(pyproject["project"]["version"]),
        "src/__init__.py": match.group(1) if match else "",
        "server.json": str(server.get("version", "")),
        "server.json packages[0]": str(packages[0].get("version", "")),
    }


def tag_problem(tag: str, root: Path = REPO_ROOT) -> Optional[str]:
    """Why *tag* does not name the declared version, or None when it does."""
    versions = declared_versions(root)
    distinct = sorted(set(versions.values()))
    if len(distinct) != 1:
        return f"the release files declare different versions: {versions}"
    expected = f"v{distinct[0]}"
    if tag != expected:
        return f"the tag {tag!r} does not name the declared version {expected!r}"
    return None


def refusal_problem(data_dir: Path) -> Optional[str]:
    """Why a network caller could read a signal file under *data_dir*, or None.

    Records the transport as a server started over SSE on ``0.0.0.0``, calls
    ``load_signal`` on a file written under *data_dir*, and restores the
    recorded transport afterwards.
    """
    from predictive_maintenance_mcp.mcp_tools import _call_origin, acquisition_tools

    sample = Path(data_dir) / "release-probe.csv"
    sample.write_text(
        "\n".join(str((i % 7) / 7) for i in range(256)) + "\n", encoding="utf-8"
    )
    saved = dict(_call_origin._SERVER)
    _call_origin.configure_server_transport("sse", "0.0.0.0")
    try:
        asyncio.run(
            acquisition_tools.load_signal(None, sample.name, sampling_rate=1000.0)
        )
    except ValueError as exc:
        if str(exc) == _call_origin.NETWORK_FILES_CLOSED:
            return None
        return f"the load was refused with another message: {exc}"
    finally:
        _call_origin._SERVER.update(saved)
    return "a network caller loaded a signal file"


def probe() -> Optional[str]:
    """:func:`refusal_problem` against the installed package, in a temporary
    project directory."""
    project = Path(tempfile.mkdtemp(prefix="pmm-release-probe-"))
    os.environ["PDM_PROJECT_DIR"] = str(project)
    os.environ.pop(OPT_IN, None)
    import predictive_maintenance_mcp
    from predictive_maintenance_mcp import config

    location = Path(predictive_maintenance_mcp.__file__).resolve()
    if not location.is_relative_to(Path(sys.prefix).resolve()):
        return f"the package imports from {location}, outside {sys.prefix}"
    data_dir = Path(config.DATA_DIR)
    if not data_dir.resolve().is_relative_to(project.resolve()):
        return f"the data directory {data_dir} is not the probe's"
    data_dir.mkdir(parents=True, exist_ok=True)
    return refusal_problem(data_dir)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point: 0 when the check passes, 1 when it fails, 2 on misuse."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 2 and args[0] == "tag":
        problem = tag_problem(args[1])
    elif args == ["probe"]:
        problem = probe()
    else:
        print("usage: release_checks.py tag <tag> | probe", file=sys.stderr)
        return 2
    if problem is not None:
        print(f"error: {problem}", file=sys.stderr)
        return 1
    print(f"release check {args[0]}: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
