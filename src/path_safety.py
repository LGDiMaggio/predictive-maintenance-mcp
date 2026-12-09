"""Canonical path-safety helpers — the single source of truth for containment.

Every filesystem path built from a user-supplied string (signal filename, model
name, report filename) must be resolved through :func:`safe_resolve` so it cannot
escape its intended base directory. Model files, which are additionally pickled
and un-pickled, go through :func:`resolve_model_paths` so the name is validated
*and* every derived path is contained in one call.

Housing these here (rather than under ``mcp_tools/``) keeps the deprecated
monolith, the report generator, and the decision-support pipeline all importing
the same implementation instead of each rolling — or drifting from — its own.

.. note::
    ``safe_resolve`` uses :meth:`pathlib.Path.is_relative_to`, not
    ``str.startswith``. The startswith form (used in commit ``61627b0``) was
    bypassable via a sibling directory: ``/data/signals_evil`` passes
    ``startswith("/data/signals")``. See ``tests/test_security_paths.py``.
"""

import ntpath
import os
import posixpath
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, Optional

__all__ = [
    "safe_resolve",
    "sanitize_filename",
    "validate_name_component",
    "resolve_model_paths",
    "ModelPaths",
    "WINDOWS_DEVICE_NAMES",
    "PathRefused",
    "GatedPath",
    "gate_import_path",
]


class ModelPaths(NamedTuple):
    """The four contained filesystem paths that make up a saved ML model."""

    model: Path
    scaler: Path
    pca: Path
    metadata: Path


_SHARE_OR_DEVICE_REFUSAL = (
    "Invalid path (a network share or device name is not resolved): {}"
)


def _is_share_or_device_name(name: str, base: Path | str) -> bool:
    """Whether *name* is a network share or device-namespace name off *base*'s share.

    Pure string work, the same on every operating system, so it can run
    before anything is resolved: on Windows, ``Path.resolve`` opens a path to
    read its final name, and resolving ``\\\\host\\share\\...`` contacts that
    host before containment can refuse it. With ``/`` read as ``\\``, a name
    starting with ``\\\\`` (a share, ``\\\\?\\`` or ``\\\\.\\``) or ``\\??\\``
    counts, unless *base* is on a plain ``\\\\server\\share`` and the name lies
    on that same share: the operator chose that share (a data directory on a
    share). The namespace forms never count as that share.
    """
    text = str(name).replace("/", "\\")
    if not text.startswith(("\\\\", "\\??\\")):
        return False
    share = ntpath.splitdrive(str(base).replace("/", "\\"))[0]
    if not share.startswith("\\\\") or share.startswith(("\\\\?\\", "\\\\.\\")):
        return True
    return ntpath.splitdrive(text)[0].lower() != share.lower()


def safe_resolve(base_dir: Path, user_input: str) -> Path:
    """Resolve *user_input* under *base_dir* and verify containment.

    Prevents path-traversal attacks (e.g. ``../../etc/passwd``) and the
    sibling-directory bypass (e.g. ``<base>_evil``).

    Args:
        base_dir: The directory the resolved path must stay inside.
        user_input: User-supplied filename / relative path.

    Returns:
        The resolved, validated :class:`Path`.

    Raises:
        ValueError: If *user_input* is a network-share or device name off the
            base directory's own share, or the resolved path escapes
            *base_dir*.
    """
    if _is_share_or_device_name(user_input, base_dir):
        raise ValueError(_SHARE_OR_DEVICE_REFUSAL.format(user_input))
    candidate = (Path(base_dir) / user_input).resolve()
    allowed = Path(base_dir).resolve()
    # Path.is_relative_to (Python 3.9+) avoids the sibling-directory bypass:
    # /data/signals_evil would pass a naive startswith("/data/signals") check.
    if not candidate.is_relative_to(allowed):
        raise ValueError(f"Invalid path — escapes base directory: {user_input}")
    return candidate


def sanitize_filename(name: str) -> str:
    """Strip directory separators and dangerous characters from *name*.

    Useful when constructing output filenames from user-provided strings.

    Returns:
        A safe filename component containing only ``[a-zA-Z0-9_.-]``.
    """
    stem = Path(name).name  # drop any directory components
    return re.sub(r"[^a-zA-Z0-9_.\-]", "_", stem)


def validate_name_component(name: str, *, kind: str = "name") -> str:
    """Return *name* unchanged if it is already a safe single path component.

    Unlike :func:`sanitize_filename`, this does not silently rewrite the input —
    it rejects anything that is not already clean, so a caller cannot be tricked
    into believing ``../../evil`` was accepted and then writing to a mangled
    ``.._.._evil`` path. Use it as the guard before building model/output paths.

    Args:
        name: The user-supplied component (e.g. a model name).
        kind: Human-readable label used in the error message.

    Raises:
        ValueError: If *name* is empty or contains path separators / unsafe
            characters.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"Invalid {kind}: must be a non-empty string.")
    # "." / ".." survive sanitize_filename (they contain only allowed chars) but
    # are never valid names — reject them explicitly.
    if name in (".", ".."):
        raise ValueError(f"Invalid {kind} '{name}': reserved path name.")
    if sanitize_filename(name) != name:
        raise ValueError(
            f"Invalid {kind} '{name}'. Use only alphanumeric, underscore, "
            f"hyphen, or dot characters (no path separators)."
        )
    return name


def resolve_model_paths(models_dir: Path, model_name: str) -> ModelPaths:
    """Validate *model_name* and return the four contained model file paths.

    Single entry point for every model read/write site (train, predict, PCA
    report, diagnosis pipeline) so the containment check cannot be forgotten at
    one call site and present at another.

    Args:
        models_dir: Base directory for model artifacts.
        model_name: User-supplied model name (validated as a single component).

    Returns:
        A :class:`ModelPaths` named tuple (``.model``, ``.scaler``, ``.pca``,
        ``.metadata``) of resolved, contained paths — attribute access is
        statically checkable, unlike a stringly-keyed dict.

    Raises:
        ValueError: If *model_name* is not a safe single path component.
    """
    safe = validate_name_component(model_name, kind="model_name")
    return ModelPaths(
        model=safe_resolve(models_dir, f"{safe}_model.pkl"),
        scaler=safe_resolve(models_dir, f"{safe}_scaler.pkl"),
        pca=safe_resolve(models_dir, f"{safe}_pca.pkl"),
        metadata=safe_resolve(models_dir, f"{safe}_metadata.json"),
    )


# ---------------------------------------------------------------------------
# Signal paths from a caller that may be on another machine: a lexical gate
# that runs before any operating-system call. The code below is the gate of
# the later signal import, unchanged; the load gate replaces its messages.
# ---------------------------------------------------------------------------

#: Win32 device names. A path component whose stem (before the first dot,
#: trailing spaces ignored) is one of them names a device on Windows, with or
#: without an extension, so it is refused in import paths on every operating
#: system. A superset of ``measurement.WIN32_RESERVED_NAMES`` (the console
#: names and the superscript port numbers Windows also treats as devices).
WINDOWS_DEVICE_NAMES: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{port}{digit}" for port in ("COM", "LPT") for digit in "123456789"}
    | {f"{port}{chr(code)}" for port in ("COM", "LPT") for code in (0xB9, 0xB2, 0xB3)}
)

#: Longest path string the gate considers.
_MAX_PATH_CHARS = 4096

#: Longest path component (the limit of NTFS, ext4 and APFS names).
_MAX_COMPONENT_CHARS = 255


class PathRefused(ValueError):
    """An import path refused by the gate or by the open-file checks.

    Attributes:
        code: The issue code of the import contract (``unsafe_path``,
            ``path_outside_roots``, ``file_not_found``, ``file_unreadable``,
            ``not_a_regular_file``, ``unsupported_suffix``, ``file_too_large``,
            ``source_changed``).
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class GatedPath(NamedTuple):
    """A path that passed the lexical gate (nothing resolved, nothing opened).

    Attributes:
        path: The lexically normalized absolute path.
        root: The normalized allowed root that contains it (the most specific
            one when roots nest).
        relative: *path* relative to *root*, with the platform separator.
    """

    path: str
    root: str
    relative: str


def _unsafe(problem: str) -> PathRefused:
    return PathRefused(
        "unsafe_path",
        f"The path is refused: {problem}. Pass a plain local path "
        f"to a file under the data directory or a folder listed in "
        f"PMM_IMPORT_ROOTS (a network share through a mapped drive letter).",
    )


def _comparable(path: str, windows: bool) -> str:
    return path.replace("/", "\\").lower() if windows else path


def gate_import_path(
    raw: object,
    roots: Sequence[object],
    *,
    base: Optional[object] = None,
    windows: bool = os.name == "nt",
) -> GatedPath:
    """Refuse a dangerous import path before any operating-system call.

    Pure string work: nothing is resolved, stat-ed or opened, so a path that
    would make the host contact the network or a device (a UNC share, the
    ``\\\\?\\``, ``\\\\.\\`` or ``\\??\\`` namespaces, a device name) is refused
    without ever reaching the filesystem. Then the lexically normalized path
    must lie under one of *roots*.

    Refused on Windows: UNC and namespace prefixes, drive-relative
    (``C:data.csv``) and root-relative (``\\data.csv``) forms, and any ``:``
    after the drive (alternate data streams). Refused everywhere: control,
    format and line-separator characters, a leading ``//``, components that
    end with a dot or a space (Windows drops them silently, so the name
    would alias another file) and device names in any component.

    Args:
        raw: The path as given.
        roots: The allowed roots (absolute paths).
        base: Directory a relative *raw* is joined to (the data directory).
        windows: Apply the Windows path grammar; the default follows the host.

    Returns:
        The :class:`GatedPath`.

    Raises:
        PathRefused: ``unsafe_path`` or ``path_outside_roots``.
    """
    flavor = ntpath if windows else posixpath
    if not isinstance(raw, str) or not raw.strip():
        raise PathRefused("unsafe_path", "Pass the file path as a non-empty string.")
    if len(raw) > _MAX_PATH_CHARS:
        raise _unsafe(f"it is {len(raw)} characters long")
    if any(unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp") for ch in raw):
        raise _unsafe("it contains control or invisible formatting characters")

    if windows:
        text = raw.replace("/", "\\")
        if text.startswith("\\\\"):
            raise _unsafe(
                "network shares and the \\\\?\\ and \\\\.\\ forms are not read"
            )
        if text.startswith("\\??\\"):
            raise _unsafe("the \\??\\ namespace is not read")
        drive, rest = ntpath.splitdrive(text)
        if drive and not re.fullmatch(r"[A-Za-z]:", drive):
            raise _unsafe("only a drive letter may precede the path")
        if drive and rest and not rest.startswith("\\"):
            raise _unsafe("a drive-relative path (no separator after the drive)")
        if not drive and text.startswith("\\"):
            raise _unsafe("a root-relative path (no drive letter)")
        if ":" in rest:
            raise _unsafe("a ':' after the drive (an alternate data stream)")
        if any(char in rest for char in '<>"|?*'):
            raise _unsafe('a character Windows reserves in names (< > " | ? *)')
        components = rest.split("\\")
    else:
        text = raw
        if text.startswith("//"):
            raise _unsafe("a path starting with '//'")
        components = text.split("/")

    for component in components:
        if component in ("", ".", ".."):
            continue
        if len(component) > _MAX_COMPONENT_CHARS:
            raise _unsafe(f"a path component is over {_MAX_COMPONENT_CHARS} characters")
        if component.endswith((".", " ")):
            raise _unsafe("a path component ends with a dot or a space")
        if component.split(".")[0].rstrip(" ").upper() in WINDOWS_DEVICE_NAMES:
            raise _unsafe("a path component is a Windows device name")

    if not flavor.isabs(text):
        if base is None:
            raise _unsafe("a relative path with no base directory")
        text = flavor.join(str(base), text)
    normalized = flavor.normpath(text)
    if not flavor.isabs(normalized):
        raise _unsafe("it does not form an absolute path")

    sep = "\\" if windows else "/"
    match: Optional[str] = None
    target = _comparable(normalized, windows)
    for root in roots:
        candidate = flavor.normpath(str(root))
        prefix = _comparable(candidate, windows).rstrip(sep) + sep
        if target == _comparable(candidate, windows) or target.startswith(prefix):
            if match is None or len(candidate) > len(match):
                match = candidate
    if match is None:
        raise PathRefused(
            "path_outside_roots",
            "The path is outside the folders the import reads: the "
            "data directory and the folders listed in PMM_IMPORT_ROOTS. Copy "
            "the file into one of them, or ask the operator to list its "
            "folder in PMM_IMPORT_ROOTS.",
        )
    relative = normalized[len(match.rstrip(sep)) :].lstrip(sep)
    return GatedPath(path=normalized, root=match, relative=relative)
