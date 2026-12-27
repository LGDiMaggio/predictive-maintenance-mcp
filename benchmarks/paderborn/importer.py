"""Importer: cached Paderborn ``.mat`` files to opaque signals.

Counterpart of :mod:`benchmarks.cwru.importer`, with the same contract. For
each record it reads the declared channel from the cached ``.mat`` file,
writes ``data/signals/paderborn/<opaque_id>.npy`` with a companion that holds
operational data only, and loads both through the real ingestion path
(``SignalRepository.load_signal``).

What is specific to this dataset:

- **The MATLAB variable is named after the recording, bearing code included.**
  The importer takes the only variable of the file without looking at its name
  and picks the channel inside it by the declared channel name.
- **No unit is declared.** The files leave the unit field of every channel
  empty and the dataset paper names none, so the companion holds the sampling
  rate and nothing else. The pipeline then refuses the ISO severity block,
  which is not scored; the bearing check compares lines with the noise floor
  around them and needs no unit.
- **The sampling rate is the documented 64 kHz, not the time stamps in the
  file.** Some files hold more samples than their 4 s of time stamps allow,
  because the stamps run slow for a stretch. The samples themselves are evenly
  spaced: counted in samples at 64 kHz, the motor current keeps the frequency
  that belongs to the measured shaft speed. A rate computed from the stamps
  would be up to 13 % too high, more than the search window of the check.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.io import loadmat

from benchmarks.cwru.importer import _atomic_write_json, _atomic_write_npy
from benchmarks.paderborn.download import DEFAULT_CACHE_ROOT
from benchmarks.paderborn.records import OpsRecord
from predictive_maintenance_mcp.config import DATA_DIR
from predictive_maintenance_mcp.path_safety import safe_resolve
from predictive_maintenance_mcp.signal_acquisition.repository import (
    SignalRepository,
    get_repository,
)

__all__ = ["DEFAULT_SIGNALS_DIR", "import_records"]

#: Converted signals, inside the repository's data boundary and gitignored.
DEFAULT_SIGNALS_DIR: Path = Path(DATA_DIR) / "paderborn"


def _read_channel(record: OpsRecord, mat_path: Path) -> np.ndarray:
    """Read the declared channel of a cached recording as 1-D ``float64``.

    Args:
        record: The record to read (its channel is the only thing used).
        mat_path: The cached ``.mat`` file.

    Returns:
        The samples of the channel.

    Raises:
        ValueError: If the file is missing or unreadable, does not hold
            exactly one variable with exactly one channel of that name, or the
            channel is not a non-empty vector of finite numbers.
    """
    if not mat_path.exists():
        raise ValueError(
            f"Cached .mat for record '{record.opaque_id}' not found at "
            f"{mat_path} — run 'python -m benchmarks.paderborn download' first."
        )
    remedy = (
        "delete the cached file and run 'python -m benchmarks.paderborn "
        "download' again. Nothing was written."
    )
    try:
        content = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
        (recording,) = [value for key, value in content.items() if key[:2] != "__"]
        (channel,) = [
            entry
            for entry in np.atleast_1d(recording.Y)
            if entry.Name == record.channel
        ]
        samples = np.asarray(channel.Data, dtype=np.float64)
    except Exception as exc:
        raise ValueError(
            f"Cached .mat for record '{record.opaque_id}' at {mat_path} is not a "
            f"recording with exactly one channel '{record.channel}' ({exc}) — "
            f"{remedy}"
        ) from exc
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError(
            f"Channel '{record.channel}' of record '{record.opaque_id}' at "
            f"{mat_path} is not a non-empty vector of finite numbers — {remedy}"
        )
    return samples


def import_records(
    records: Iterable[OpsRecord],
    *,
    cache_dir: Optional[Path] = None,
    signals_dir: Optional[Path] = None,
    repository: Optional[SignalRepository] = None,
    overwrite: bool = False,
) -> int:
    """Import records into the signal repository, stopping at the first problem.

    Args:
        records: The records to import.
        cache_dir: Cache override (tests only).
        signals_dir: Target directory override (tests only).
        repository: Repository override (tests only); defaults to the process
            singleton.
        overwrite: Replace signals that were imported before. Without it they
            are refused.

    Returns:
        The number of imported records.

    Raises:
        ValueError: If a cached file cannot be used (see
            :func:`_read_channel`), a signal exists already, or the loaded
            signal does not carry the declared sampling rate.
    """
    source_dir = cache_dir if cache_dir is not None else DEFAULT_CACHE_ROOT
    target_dir = signals_dir if signals_dir is not None else DEFAULT_SIGNALS_DIR
    repo = repository if repository is not None else get_repository()
    count = 0
    for record in records:
        samples = _read_channel(record, safe_resolve(source_dir, record.cache_filename))
        npy_path = safe_resolve(target_dir, f"{record.opaque_id}.npy")
        companion_path = safe_resolve(target_dir, f"{record.opaque_id}_metadata.json")
        if not overwrite and (npy_path.exists() or companion_path.exists()):
            raise ValueError(
                f"Record '{record.opaque_id}' is already imported at {npy_path} "
                f"— pass overwrite=True (--overwrite) to replace it. Nothing "
                f"was written."
            )
        target_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_npy(npy_path, samples)
        # The sampling rate and nothing else: get_signal_info shows the whole
        # companion, so any further key would reach the system under test.
        _atomic_write_json(companion_path, {"sampling_rate": record.fs_hz})
        info = repo.load_signal(
            str(npy_path), signal_id=record.opaque_id, overwrite=overwrite
        )
        if info.get("sampling_rate") != record.fs_hz:
            raise ValueError(
                f"Record '{record.opaque_id}' was loaded with sampling rate "
                f"{info.get('sampling_rate')!r} instead of {record.fs_hz} — the "
                f"companion {companion_path.name} was not read. Import again "
                f"with overwrite=True."
            )
        count += 1
    return count
