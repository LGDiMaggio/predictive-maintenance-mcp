"""Vendored Paderborn record tables, split by who may read them.

The dataset names every bearing by its main damage: ``KA..`` on the outer
ring, ``KI..`` on the inner ring, ``KB..`` on both, ``K0..`` healthy. The code
is part of every archive, file and MATLAB variable name. So there are three
tables, each with its own accessor:

- ``records_ops.json`` -- operational data only, read by every stage through
  :func:`ops_view`. Each of its text fields is a closed set or, for the opaque
  id, the pattern ``pu_NNN``, so a bearing code cannot hide in it.
- ``locations.json`` -- where each recording lies in the published archives,
  read through :func:`location_view` by the downloader alone, because an
  archive name gives the damage away.
- ``labels.json`` -- the damage of every bearing and the bearing of every
  record, read through :func:`label_view` by the scorer alone.

The damages are those of the fact sheet (PDF) that every archive contains.
Table 5 of the paper describes a bearing with several damages by the largest
one: it lists KI04 and KI14 as multiple damage but names the inner ring only,
while their fact sheets add indentations on the outer ring. ``paper_rings``
keeps what the paper says, so that both readings can be counted.

Record selection (Lessmeier et al. 2016, fixed before any recording was
downloaded):

- every bearing with real damage (Table 5) and every healthy bearing
  (Table 7); of the artificially damaged bearings (Table 4) only KA01 and
  KI01, whose ring carries a trench cut by electrical discharge machining, as
  a control with one sharp, known defect per ring;
- all four operating conditions (Table 6);
- the first of the 20 measurements taken at each condition.

The opaque ids number the recordings in the order of the SHA-256 of their
``.mat`` file, an order that says nothing about the damage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from benchmarks.cwru.records import _read_json

__all__ = [
    "LABELS_PATH",
    "LOCATIONS_PATH",
    "RECORDS_OPS_PATH",
    "STRATA",
    "BearingLabel",
    "Damage",
    "LabeledRecord",
    "Location",
    "OpsRecord",
    "label_view",
    "location_view",
    "ops_view",
]

_PACKAGE_DIR = Path(__file__).resolve().parent

#: Operational table, the only one the importer and the runner may read.
RECORDS_OPS_PATH: Path = _PACKAGE_DIR / "records_ops.json"

#: Archive positions, read only by the downloader.
LOCATIONS_PATH: Path = _PACKAGE_DIR / "locations.json"

#: Damage labels, read only by the scorer.
LABELS_PATH: Path = _PACKAGE_DIR / "labels.json"

#: Reporting strata, in order. Bearings damaged on both rings have two
#: labelled fault types, so they are never counted with the others.
STRATA: tuple[str, ...] = ("real_one_ring", "real_both_rings", "artificial", "healthy")


class OpsRecord(BaseModel):
    """Operational data of one record (no damage information).

    Attributes:
        opaque_id: Damage-blind identifier (``pu_001``, ...).
        channel: Channel the benchmark reads, the accelerometer at the
            housing of the test bearing.
        condition: Operating condition, in the dataset's own code:
            ``N15_M07_F10`` is 1500 rpm, 0.7 Nm load torque and 1000 N radial
            force.
        fs_hz: Sampling rate declared by the dataset documentation.
        nominal_rpm: Shaft speed set at this operating condition.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    opaque_id: str = Field(pattern=r"^pu_\d{3}$")
    channel: Literal["vibration_1"]
    condition: Literal["N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
    fs_hz: int = Field(gt=0)
    nominal_rpm: int = Field(gt=0)

    @property
    def cache_filename(self) -> str:
        """Name of the recording's ``.mat`` file in the local cache."""
        return f"{self.opaque_id}.mat"


class Location(BaseModel):
    """Position of one packed recording inside a published archive.

    Attributes:
        archive: File name of the archive (one per bearing).
        member: Name of the recording inside the archive. For the reader
            only: the downloader needs just the byte range.
        offset: First byte of the recording's block in the archive.
        length: Length of that block in bytes.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    archive: str = Field(pattern=r"^K[0ABI]\d\d\.rar$")
    member: str
    offset: int = Field(gt=0)
    length: int = Field(gt=0)


class Damage(BaseModel):
    """One damage of a bearing, as its fact sheet lists it.

    Only ``ring`` is scored. The other fields describe the damage to a reader
    of the results.

    Attributes:
        ring: The damaged ring. The dataset has no damaged rolling elements.
        symptom: What the damage looks like.
        extent: Size class of the paper's Table 2: 1 up to 2 mm long, 2 above
            2 mm, 3 above 4.5 mm. ``None`` where the fact sheet gives none.
        characteristic: One point, or distributed over the raceway.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    ring: Literal["outer", "inner"]
    symptom: str
    extent: Optional[Literal[1, 2, 3]]
    characteristic: Literal["single point", "distributed"]


class BearingLabel(BaseModel):
    """The damage of one bearing.

    Attributes:
        origin: How the damage came about, or ``"healthy"``.
        damages: Every damage the fact sheet lists, in its order.
        paper_rings: The damaged rings that Table 4 or 5 of the paper names.
            They differ from the fact sheet for KI04 and KI14 only.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    origin: Literal["healthy", "artificial", "accelerated_life_test"]
    damages: tuple[Damage, ...]
    paper_rings: tuple[Literal["outer", "inner"], ...]

    @model_validator(mode="after")
    def _healthy_iff_undamaged(self) -> "BearingLabel":
        """A bearing is healthy exactly when it has no damage."""
        if (self.origin == "healthy") != (not self.damages):
            raise ValueError(
                f"damages must be empty exactly for a healthy bearing, got "
                f"{len(self.damages)} with origin={self.origin!r}"
            )
        unlisted = set(self.paper_rings) - set(self.damaged_rings)
        if unlisted or bool(self.paper_rings) != bool(self.damages):
            raise ValueError(
                f"paper_rings must be damaged rings of the fact sheet and name "
                f"at least one of a damaged bearing, got {self.paper_rings} for "
                f"{self.damaged_rings}"
            )
        return self

    @property
    def damaged_rings(self) -> tuple[str, ...]:
        """The damaged rings, each once, however often it is damaged."""
        return tuple(dict.fromkeys(damage.ring for damage in self.damages))


class LabeledRecord(BaseModel):
    """One record joined with its bearing and damage (scorer only)."""

    model_config = ConfigDict(frozen=True)

    ops: OpsRecord
    bearing: str
    label: BearingLabel

    @property
    def stratum(self) -> str:
        """The record's reporting stratum, one of :data:`STRATA`."""
        return self._stratum(self.label.damaged_rings)

    @property
    def paper_stratum(self) -> str:
        """The stratum the record has with the labels of the paper."""
        return self._stratum(self.label.paper_rings)

    def _stratum(self, rings: tuple[str, ...]) -> str:
        """The stratum of this record if *rings* are its damaged rings."""
        if self.label.origin != "accelerated_life_test":
            return self.label.origin
        return "real_one_ring" if len(rings) == 1 else "real_both_rings"


_Model = TypeVar("_Model", bound=BaseModel)


def _validated(model: type[_Model], entry: object, source: Path, key: str) -> _Model:
    """Validate one table entry, naming the table and the entry on failure."""
    try:
        return model.model_validate(entry)
    except ValidationError as exc:
        raise ValueError(
            f"Table {source} entry '{key}' failed validation — restore the "
            f"vendored table from git. Details: {exc}"
        ) from exc


def ops_view(path: Optional[Path] = None) -> tuple[OpsRecord, ...]:
    """Read the operational table, and nothing else.

    Args:
        path: Table override (tests only).

    Returns:
        The validated records, in table order.

    Raises:
        ValueError: If the table is missing or malformed, an entry carries any
            field or value the model does not allow (a label among them), or
            two entries share an opaque id.
    """
    source = path if path is not None else RECORDS_OPS_PATH
    raw = _read_json(source, description="Paderborn ops table")
    if not isinstance(raw, list):
        raise ValueError(
            f"Ops table {source} must be a JSON array — restore the vendored "
            f"table from git."
        )
    records = tuple(
        _validated(OpsRecord, entry, source, str(index))
        for index, entry in enumerate(raw)
    )
    ids = [record.opaque_id for record in records]
    duplicates = sorted({opaque_id for opaque_id in ids if ids.count(opaque_id) > 1})
    if duplicates:
        raise ValueError(
            f"Ops table {source} repeats the opaque id(s) {duplicates} — two "
            f"records would share one signal; restore the vendored table from "
            f"git."
        )
    return records


def location_view(path: Optional[Path] = None) -> dict[str, Location]:
    """Read the archive positions. For the downloader only.

    Args:
        path: Table override (tests only).

    Returns:
        The position of every recording, keyed by opaque id.

    Raises:
        ValueError: If the table is missing or malformed.
    """
    source = path if path is not None else LOCATIONS_PATH
    raw = _read_json(source, description="Paderborn location table")
    if not isinstance(raw, dict):
        raise ValueError(
            f"Location table {source} must be a JSON object keyed by opaque id "
            f"— restore the vendored table from git."
        )
    return {key: _validated(Location, entry, source, key) for key, entry in raw.items()}


def label_view(
    ops_path: Optional[Path] = None, labels_path: Optional[Path] = None
) -> tuple[LabeledRecord, ...]:
    """Join the ops table with the damage labels. For the scorer only.

    Args:
        ops_path: Ops table override (tests only).
        labels_path: Label table override (tests only).

    Returns:
        One joined record per ops entry, in ops-table order.

    Raises:
        ValueError: If a table is missing or malformed, the two do not cover
            the same opaque ids, or a record names a bearing without a label.
    """
    source = labels_path if labels_path is not None else LABELS_PATH
    raw = _read_json(source, description="Paderborn label table")
    if not isinstance(raw, dict) or set(raw) != {"bearings", "records"}:
        raise ValueError(
            f"Label table {source} must be a JSON object with 'bearings' and "
            f"'records' — restore the vendored table from git."
        )
    labels = {
        code: _validated(BearingLabel, entry, source, code)
        for code, entry in raw["bearings"].items()
    }
    bearing_of = raw["records"]
    ops_records = ops_view(ops_path)
    unmatched = sorted({record.opaque_id for record in ops_records} ^ set(bearing_of))
    unknown = sorted(set(bearing_of.values()) - set(labels))
    if unmatched or unknown:
        raise ValueError(
            f"Label table {source} does not fit the ops table — record(s) in "
            f"only one of them: {unmatched or 'none'}; bearing(s) without a "
            f"label: {unknown or 'none'}. Restore both tables from git."
        )
    return tuple(
        LabeledRecord(
            ops=record,
            bearing=bearing_of[record.opaque_id],
            label=labels[bearing_of[record.opaque_id]],
        )
        for record in ops_records
    )
