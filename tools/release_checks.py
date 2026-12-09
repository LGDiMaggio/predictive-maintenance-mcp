"""Version checks the release workflows run before any upload (not shipped).

``tag``: the pushed tag, the version in the package files and ``server.json``,
and the two built file names must agree::

    python tools/release_checks.py tag v1.2.3 dist

``dev``: for the TestPyPI rehearsal. The package files must declare one
development version (``.devN``) and the two built files must carry it.
``server.json`` is not read: it names the version on PyPI::

    python tools/release_checks.py dev dist
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The files that carry the version into the built package.
PACKAGE_FILES = ("pyproject.toml", "src/__init__.py")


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


def dev_problem(root: Path = REPO_ROOT) -> Optional[str]:
    """Why the package files do not declare one development version, or None."""
    declared = declared_versions(root)
    versions = {name: declared[name] for name in PACKAGE_FILES}
    if len(set(versions.values())) != 1:
        return f"the package files declare different versions: {versions}"
    version = versions["pyproject.toml"]
    if not re.search(r"\.dev\d+$", version):
        return f"{version!r} is not a development version (.devN)"
    return None


def files_problem(dist: Path, root: Path = REPO_ROOT) -> Optional[str]:
    """Why *dist* is not exactly the wheel and the sdist of the declared
    version, or None. An extra file would be uploaded too."""
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    name = re.sub(r"[-_.]+", "_", project["project"]["name"]).lower()
    stem = f"{name}-{project['project']['version']}"
    expected = sorted([f"{stem}-py3-none-any.whl", f"{stem}.tar.gz"])
    names = [path.name for path in dist.iterdir()] if dist.is_dir() else []
    found = sorted(name for name in names if not name.startswith("."))
    if found != expected:
        return f"{dist} holds {found}, expected {expected}"
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point: 0 when the check passes, 1 when it fails, 2 on misuse."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 3 and args[0] == "tag":
        problem = tag_problem(args[1])
    elif len(args) == 2 and args[0] == "dev":
        problem = dev_problem()
    else:
        print("usage: release_checks.py tag <tag> <dist> | dev <dist>", file=sys.stderr)
        return 2
    problem = problem or files_problem(Path(args[-1]))
    if problem is not None:
        print(f"error: {problem}", file=sys.stderr)
        return 1
    print(f"release check {args[0]}: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
