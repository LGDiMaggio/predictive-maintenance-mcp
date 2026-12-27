"""Downloader: one byte range per recording, two pins, an external unpacker.

The dataset is published as one RAR archive per bearing with 80 recordings
each. The archives this group needs hold 3.7 GB, the recordings it uses 0.2 GB
of that. The archives are not solid, that is, every recording is packed on its
own and is one contiguous byte range. For each record :func:`ensure_cached`

1. fetches the byte range named in ``locations.json``;
2. puts :data:`RAR_START` in front of it, the 20 bytes every archive of the
   dataset starts with: the result is a complete archive with one file;
3. compares it with the ``packed`` pin, before another program reads it;
4. unpacks it with the first program of :data:`UNPACKERS` that can;
5. compares the result with the ``mat`` pin, and only then stores it under its
   opaque name in the gitignored cache ``data/cache/paderborn/``.

The ``mat`` pins are the checksums of the original ``.mat`` files. Whoever has
the dataset can compare them without this module.

**Source.** Only the server of Paderborn University, which publishes the
dataset under CC BY-NC 4.0.

**Unpacking.** Neither Python nor the project's dependencies read RAR. The
programs of :data:`UNPACKERS` do; macOS and Windows 10 or later ship one of
them as ``tar``. They are needed only here, never by the server, so they are
not a dependency of the project.

**Freeze.** :func:`freeze_checksums` fetches every recording again and
compares it with its pins. It writes new pins only for records without one, or
with ``force=True``. On committed pins it is therefore the check whether the
server still has the same files.

Every failure is a "problem — remedy" ``ValueError``, and nothing that fails a
check is left in the cache.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import subprocess
import time
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict

from benchmarks.cwru.download import ChecksumPin, build_https_opener
from benchmarks.cwru.records import _read_json
from benchmarks.paderborn.records import (
    Location,
    OpsRecord,
    _validated,
    location_view,
)
from predictive_maintenance_mcp.config import PROJECT_ROOT
from predictive_maintenance_mcp.path_safety import safe_resolve

__all__ = [
    "CHECKSUMS_PATH",
    "DEFAULT_CACHE_ROOT",
    "ARCHIVE_URL",
    "RAR_START",
    "UNPACKERS",
    "RecordPins",
    "ensure_cached",
    "freeze_checksums",
    "unpack",
]

#: Vendored pins, written by the freeze step and required by every download.
CHECKSUMS_PATH: Path = Path(__file__).resolve().parent / "checksums.json"

#: Cache of the unpacked ``.mat`` files: gitignored, never redistributed.
DEFAULT_CACHE_ROOT: Path = Path(PROJECT_ROOT) / "data" / "cache" / "paderborn"

#: Where the university publishes the archives. The opener refuses redirects
#: to another host.
ARCHIVE_URL: str = "https://groups.uni-paderborn.de/kat/BearingDataCenter/{archive}"

#: The first 20 bytes of every archive of the dataset: the RAR 4 signature
#: (7 bytes) and an archive header without any option set (13 bytes).
RAR_START: bytes = bytes.fromhex("526172211a0700" + "cf907300000d00000000000000")

#: Programs that print the unpacked file to standard output, in the order they
#: are tried. ``tar`` is bsdtar on macOS and Windows; GNU tar cannot read RAR,
#: fails, and the next one is tried.
UNPACKERS: tuple[tuple[str, ...], ...] = (
    ("bsdtar", "-xOf"),
    ("tar", "-xOf"),
    ("unrar", "p", "-inul"),
    ("7z", "x", "-so"),
)

_TIMEOUT_S = 60.0
_MAX_ATTEMPTS = 3
_BACKOFF_S = 2.0

#: Fetch seam, replaced in tests: ``(url, offset, length) -> bytes``.
Fetcher = Callable[[str, int, int], bytes]

#: Unpack seam, replaced in tests: path of a one-file archive -> its content.
Unpacker = Callable[[Path], bytes]


class RecordPins(BaseModel):
    """The two checksums of one record.

    Attributes:
        packed: The one-file archive: :data:`RAR_START` plus the byte range.
        mat: The unpacked ``.mat`` file, as in the original dataset.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    packed: ChecksumPin
    mat: ChecksumPin


def _fetch_range(url: str, offset: int, length: int) -> bytes:
    """Default fetch seam: read ``length`` bytes from ``offset`` over https."""
    request = urllib.request.Request(
        url, headers={"Range": f"bytes={offset}-{offset + length - 1}"}
    )
    with build_https_opener().open(request, timeout=_TIMEOUT_S) as response:
        if response.status != 206:
            raise ValueError(
                f"{url} answered the request for a byte range with status "
                f"{response.status} instead of 206 — the server would send the "
                f"whole archive. Nothing was read; try again later."
            )
        data: bytes = response.read(length)
    return data


def _fetch_packed(opaque_id: str, location: Location, fetch: Fetcher) -> bytes:
    """Fetch one recording as a one-file archive, with a bounded retry.

    Raises:
        ValueError: If every attempt fails or delivers too few bytes.
    """
    url = ARCHIVE_URL.format(archive=location.archive)
    problem = ""
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            data = fetch(url, location.offset, location.length)
        except (OSError, http.client.HTTPException) as exc:
            problem = str(exc)
        else:
            if len(data) == location.length:
                return RAR_START + data
            problem = f"got {len(data)} of {location.length} bytes"
        if attempt < _MAX_ATTEMPTS:
            time.sleep(_BACKOFF_S * attempt)
    raise ValueError(
        f"Download failed for record '{opaque_id}' from {url} after "
        f"{_MAX_ATTEMPTS} attempts ({problem}) — check the network and whether "
        f"the university's server is up, then run the command again; recordings "
        f"already in the cache are not fetched twice."
    )


def unpack(archive: Path) -> bytes:
    """Unpack a one-file RAR archive with a program installed on this machine.

    Args:
        archive: The archive to read.

    Returns:
        The content of the file in the archive.

    Raises:
        ValueError: If no program of :data:`UNPACKERS` is installed or none of
            the installed ones can read the archive.
    """
    failed = []
    for program, *options in UNPACKERS:
        executable = shutil.which(program)
        if executable is None:
            continue
        try:
            done = subprocess.run(
                [executable, *options, str(archive)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            failed.append(program)
            continue
        if done.returncode == 0 and done.stdout:
            return done.stdout
        failed.append(program)
    raise ValueError(
        f"No installed program can unpack RAR archives (tried without success: "
        f"{failed or 'none found'}) — install one of "
        f"{[command[0] for command in UNPACKERS]}, for example with 'apt "
        f"install libarchive-tools' (bsdtar) on Debian or Ubuntu. macOS and "
        f"Windows 10 or later have a suitable 'tar'."
    )


def _unpack_packed(packed: bytes, archive: Path, unpacker: Unpacker) -> bytes:
    """Unpack archive bytes through a temporary file at *archive*."""
    archive.write_bytes(packed)
    try:
        return unpacker(archive)
    finally:
        archive.unlink(missing_ok=True)


def _pin_of(data: bytes) -> ChecksumPin:
    """The checksum and size of *data*."""
    return ChecksumPin(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def _require_pin(data: bytes, pin: ChecksumPin, what: str, opaque_id: str) -> None:
    """Refuse *data* unless it has exactly the pinned size and checksum.

    Raises:
        ValueError: Naming the pinned and the actual size and checksum.
    """
    if not data or _pin_of(data) != pin:
        digest = hashlib.sha256(data).hexdigest()
        raise ValueError(
            f"The {what} of record '{opaque_id}' does not match its pin: "
            f"expected {pin.bytes} bytes with sha256 {pin.sha256}, got "
            f"{len(data)} bytes with {digest} — nothing was stored. Retry; if "
            f"it persists, the published file or the unpacking program is not "
            f"the one the pins were made with."
        )


def _write_atomic(path: Path, data: bytes) -> None:
    """Write *data* through a ``.part`` file, so a crash leaves no torn file."""
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    os.replace(part, path)


def _load_pins(path: Path) -> dict[str, RecordPins]:
    """Read the pin table; a missing table is empty."""
    if not path.exists():
        return {}
    raw = _read_json(path, description="Paderborn checksum table")
    if not isinstance(raw, dict):
        raise ValueError(
            f"Checksum table {path} must be a JSON object keyed by opaque id — "
            f"restore it from git."
        )
    return {key: _validated(RecordPins, entry, path, key) for key, entry in raw.items()}


def _cache_root(cache_dir: Optional[Path]) -> Path:
    """The cache directory, created if absent."""
    root = cache_dir if cache_dir is not None else DEFAULT_CACHE_ROOT
    root.mkdir(parents=True, exist_ok=True)
    return root


def ensure_cached(
    records: Sequence[OpsRecord],
    *,
    cache_dir: Optional[Path] = None,
    checksums_path: Path = CHECKSUMS_PATH,
    locations_path: Optional[Path] = None,
    fetch: Fetcher = _fetch_range,
    unpacker: Unpacker = unpack,
) -> list[Path]:
    """Make sure the verified ``.mat`` file of every record is in the cache.

    A file already in the cache is compared with its pin on every call and
    fetched again if it does not match.

    Args:
        records: The records to cache.
        cache_dir: Cache override (tests only).
        checksums_path: Pin table override (tests only).
        locations_path: Location table override (tests only).
        fetch: Fetch seam (tests only).
        unpacker: Unpack seam (tests only).

    Returns:
        The cached files, in record order.

    Raises:
        ValueError: If a record has no pin, a download or the unpacking fails,
            or the result differs from its pin.
    """
    pins = _load_pins(checksums_path)
    locations = location_view(locations_path)
    root = _cache_root(cache_dir)
    paths = []
    for record in records:
        opaque_id = record.opaque_id
        if opaque_id not in pins or opaque_id not in locations:
            raise ValueError(
                f"Record '{opaque_id}' has no entry in {checksums_path} or in "
                f"the location table — restore both from git."
            )
        pin = pins[opaque_id]
        path = safe_resolve(root, record.cache_filename)
        if not (path.exists() and _pin_of_file(path) == pin.mat):
            path.unlink(missing_ok=True)
            packed = _fetch_packed(opaque_id, locations[opaque_id], fetch)
            _require_pin(packed, pin.packed, "packed recording", opaque_id)
            mat = _unpack_packed(packed, path.with_suffix(".rar"), unpacker)
            _require_pin(mat, pin.mat, "unpacked recording", opaque_id)
            _write_atomic(path, mat)
        paths.append(path)
    return paths


def _pin_of_file(path: Path) -> Optional[ChecksumPin]:
    """The checksum and size of a cached file (``None`` for an empty one)."""
    data = path.read_bytes()
    return _pin_of(data) if data else None


def freeze_checksums(
    records: Sequence[OpsRecord],
    *,
    force: bool = False,
    cache_dir: Optional[Path] = None,
    checksums_path: Path = CHECKSUMS_PATH,
    locations_path: Optional[Path] = None,
    fetch: Fetcher = _fetch_range,
    unpacker: Unpacker = unpack,
) -> list[str]:
    """Fetch every record again and compare it with its pins, or pin it.

    Args:
        records: The records to fetch.
        force: Overwrite pins that differ instead of refusing.
        cache_dir: Cache override (tests only).
        checksums_path: Pin table override (tests only).
        locations_path: Location table override (tests only).
        fetch: Fetch seam (tests only).
        unpacker: Unpack seam (tests only).

    Returns:
        The opaque ids whose pins are new or were overwritten. An empty list
        means the server has exactly the pinned files.

    Raises:
        ValueError: If a download or the unpacking fails, or, without
            ``force``, records differ from their pins. All of them are named
            and nothing is written.
    """
    pins = _load_pins(checksums_path)
    locations = location_view(locations_path)
    root = _cache_root(cache_dir)
    fresh: dict[str, RecordPins] = {}
    differing = []
    for record in records:
        opaque_id = record.opaque_id
        old = None if force else pins.get(opaque_id)
        packed = _fetch_packed(opaque_id, locations[opaque_id], fetch)
        if old is not None and _pin_of(packed) != old.packed:
            differing.append(opaque_id)  # not unpacked: it is not the pinned file
            continue
        archive = safe_resolve(root, f"{opaque_id}.rar")
        mat = _unpack_packed(packed, archive, unpacker)
        if old is not None and _pin_of(mat) != old.mat:
            differing.append(opaque_id)
            continue
        fresh[opaque_id] = RecordPins(packed=_pin_of(packed), mat=_pin_of(mat))
    if differing:
        raise ValueError(
            f"{len(differing)} record(s) on the server differ from their pins: "
            f"{differing} — nothing was written. If the dataset "
            f"was changed on purpose, run freeze with --force and review the "
            f"diff of {checksums_path.name}."
        )
    changed = [key for key, value in fresh.items() if pins.get(key) != value]
    if changed:
        table = {
            key: value.model_dump() for key, value in sorted({**pins, **fresh}.items())
        }
        text = json.dumps(table, indent=2, sort_keys=True) + "\n"
        _write_atomic(checksums_path, text.encode("utf-8"))
    return changed
