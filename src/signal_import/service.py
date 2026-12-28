"""
The signal import service: import, re-materialization and the import index.

ISO 13374 Block 1 (data acquisition). The operations a caller strings
together are inspect (:mod:`.inspection`), configure (:mod:`.configure`),
validate (:mod:`.validation`) and, here, import. Every adapter (the MCP
tools, the Python API, later the playground) goes through
:class:`SignalImportService` and passes its own confirmation channel and
transport; no request field can set them.

An import runs in this order:

1. validate the configuration against the whole file again, keeping the
   samples, through one verified descriptor, and compare the import digest
   the caller presents with the one this validation computes. A byte of the
   file, a value, a basis, an override, the channel or the transport that
   changed since the caller validated is refused with "validate again";
2. check the signal ids in the store;
3. write the import record's interpretation line, then the attestation,
   location and runtime lines;
4. insert every channel into the signal store in one batch, or none;
5. append the outcome (signal ids, materialized flags) to the record;
6. record each bound channel in the asset ledger, computing its snapshot
   from the array this import decoded, never from a store lookup that a
   concurrent load could have replaced.

A successful import or restore then adds the entries missing from the record
store's source index, which later validations read; a failure to add them is
logged and changes nothing about the import.

A refusal before step 3 leaves the store, the record store and the ledger
unchanged. A store collision after step 3 (a concurrent load) leaves the
record, which is harmless because it is content-addressed, and reports the
channels as not materialized. A ledger failure never undoes the store
insert; it is reported per channel, and repeating the import records the
channels not yet recorded. Repeating an import of a recorded interpretation
returns ``already_imported`` with the same signal ids and re-materializes
the channels the store evicted.

A configuration may state where its shaft speed comes from and how accurate
it is (``attestation.speed_reference``). The import records that statement
with every channel, beside the speed it describes; it does not verify it,
derives neither value, never changes the speed, and no diagnosis reads it. A
repeat that states another one, or none, brings the record and the stored
channels up to date, and a restore brings the stored channels in line with
the record. On a channel the store already holds, such an update changes the
statement and, with it, the basis recorded for the speed; a statement that
is caller-asserted also sets ``caller_asserted`` on that channel, which no
later statement sets back to false. Nothing else the stored signal shows
changes, and the update never touches a signal that is not that channel. A
repeat updates the stored channels after it has appended the record's
outcome, so an append that fails leaves them as they were.

Nothing here leaves the machine, and file text reaches a result only as
:class:`~predictive_maintenance_mcp.file_text.FileText`.
"""

import copy
import dataclasses
import hashlib
import logging
import platform
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path, PurePath
from typing import Any, Literal, NamedTuple, Optional, Union

import numpy as np

from .. import config
from ..asset_ledger.service import (
    IMPORT_DECLARED_BY,
    mark_unconfirmed_reading,
    record_measurements,
)
from ..asset_ledger.store import LedgerError, LedgerStore
from ..file_text import LABEL_CHARS, FileText
from ..path_safety import (
    PathRefused,
    gate_import_path,
    open_import_file,
    validate_name_component,
)
from ..signal_acquisition.import_config import build_import_format, is_import_id
from ..signal_acquisition.measurement import measurement_id_from_digest
from ..signal_acquisition.repository import (
    DecodedChannel,
    SignalIdTaken,
    SignalRepository,
)
from ..signal_acquisition.text_decoder import (
    DECODER_CONTRACT,
    TextDecodeError,
    get_decoder,
)
from .attestation import check_channel, check_transport, is_caller_asserted
from .contracts import ImportedChannel, ImportResult, ImportStatus
from .records import (
    ImportRecord,
    ImportRecordIndexEntry,
    ImportRecordMissing,
    ImportRecordStore,
)
from .statements import excluded_list, excluded_verb, position_words
from .validation import Validated, validate_for_import

__all__ = [
    "COMPLETENESS_KEYS",
    "SPEED_REFERENCE_KEY",
    "ImportRefused",
    "Presence",
    "SignalImportService",
    "check_result",
    "record_locations",
    "recorded_channels",
    "speed_reference_of",
]

logger = logging.getLogger(__name__)

#: Whether a channel of an import is stored under its id: this import's
#: channel (``same``), nothing (``absent``) or another signal (``other``).
Presence = Literal["same", "absent", "other"]

#: Remedy of an import whose digest no longer matches.
_VALIDATE_AGAIN = (
    "validate the configuration again and import with the import_digest that "
    "validation returns; if the file is still being written (an export in "
    "progress), wait until it is complete first"
)

#: Most locations a refusal lists.
_MAX_LISTED_LOCATIONS = 3

#: Bytes hashed per read when a recorded file is verified before decoding.
_HASH_CHUNK = 4 * 1024 * 1024


class ImportRefused(ValueError):
    """An import the service refuses.

    Attributes:
        code: What was refused (``validate_again``, ``import_digest_malformed``,
            ``import_id_malformed``, ``signal_id_invalid``,
            ``signal_id_taken``, ``source_unavailable``,
            ``determinism_failure``, ``record_incomplete``,
            ``record_predates_row_check``; the MCP adapter adds
            ``remote_import_refused``, ``mixed_modes`` and
            ``incomplete_request``).
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _package_version() -> str:
    try:
        return metadata.version("predictive-maintenance-mcp")
    except metadata.PackageNotFoundError:
        return "unknown"


def _validate_again_message(validated: Validated) -> str:
    result = validated.result
    if result.outcome != "ready":
        return (
            f"This configuration is not ready to import: validation now returns "
            f"'{result.outcome}'. Nothing was written. Resolve what "
            f"validate_signal_import reports, then {_VALIDATE_AGAIN}."
        )
    return (
        "The import_digest does not match what this configuration and file "
        "validate to now: the file, a value, a basis, an override, the "
        "confirmation channel or the transport changed since it was validated. "
        f"Nothing was written; {_VALIDATE_AGAIN}."
    )


def _under(raw: str, root: Union[str, Path]) -> Optional[str]:
    """*raw* relative to *root* when the lexical gate places it there."""
    try:
        return gate_import_path(raw, [root], base=config.DATA_DIR).relative
    except PathRefused:
        return None


def _default_base(raw: str) -> str:
    """The path-derived id base: the path relative to the data directory, or
    relative to the import root with the root folder's name first, its parts
    joined by ``_`` and the suffix dropped."""
    relative = _under(raw, config.DATA_DIR)
    parts: list[str]
    if relative is not None:
        parts = list(PurePath(relative).with_suffix("").parts)
    else:
        gated = gate_import_path(raw, config.get_import_roots(), base=config.DATA_DIR)
        parts = [
            PurePath(gated.root).name,
            *PurePath(gated.relative).with_suffix("").parts,
        ]
    return "_".join(part for part in parts if part)


def _signal_ids(raw: str, columns: list[int], prefix: Optional[str]) -> dict[int, str]:
    if prefix is None:
        base = _default_base(raw)
        try:
            validate_name_component(base, kind="signal_id")
        except ValueError:
            raise ImportRefused(
                "signal_id_invalid",
                "The file's path holds characters a signal id cannot hold, so "
                "no default signal id can be formed from it. Pass "
                "signal_id_prefix=... made of letters, digits, '_', '-' or "
                "'.'; each channel is stored as <prefix>_c<index>. Nothing was "
                "written.",
            ) from None
    else:
        base = prefix
    return {column: f"{base}_c{column}" for column in columns}


def _check_prefix(prefix: Optional[str]) -> Optional[str]:
    if prefix is None:
        return None
    try:
        return validate_name_component(prefix, kind="signal_id_prefix")
    except ValueError:
        raise ImportRefused(
            "signal_id_invalid",
            "signal_id_prefix must be a non-empty name made of letters, digits, "
            "'_', '-' or '.' (no path separators, not '.' or '..'). Nothing was "
            "written.",
        ) from None


def _latest(record: ImportRecord, kind: str) -> Optional[dict[str, Any]]:
    for event in reversed(record.events):
        if event.kind == kind:
            return event.payload
    return None


def _check_import_id(import_id: str) -> None:
    if not is_import_id(import_id):
        raise ImportRefused(
            "import_id_malformed",
            "An import_id is exactly 64 lowercase hexadecimal characters; "
            "get_signal_imports lists them.",
        )


def _identity_field(item: DecodedChannel, key: str) -> Optional[str]:
    """A field of the channel's identity block (None without a binding)."""
    if item.measurement is None:
        return None
    value = item.measurement.get(key)
    return None if value is None else str(value)


def record_locations(record: ImportRecord) -> list[str]:
    """Every recorded location, most recent first, each once."""
    seen: list[str] = []
    for event in reversed(record.events):
        location = event.payload.get("location") if event.kind == "location" else None
        if isinstance(location, str) and location and location not in seen:
            seen.append(location)
    return seen


def recorded_channels(record: Optional[ImportRecord]) -> dict[int, dict[str, Any]]:
    """The channels of the latest outcome that stored their samples, by
    column (empty when no outcome stored any)."""
    if record is None:
        return {}
    for event in reversed(record.events):
        if event.kind != "outcome":
            continue
        channels = event.payload.get("channels")
        stored = {
            item["column"]: item
            for item in channels or []
            if isinstance(item, dict)
            and type(item.get("column")) is int
            and isinstance(item.get("signal_id"), str)
            and item.get("materialized") is True
        }
        if stored:
            return stored
    return {}


#: The keys of an import's check for rows left out of its data range, in the
#: provenance of every channel it stores.
COMPLETENESS_KEYS: tuple[str, ...] = ("partial_acquisition", "excluded_rows")

_UPDATED_NOTICE = (
    "This interpretation was imported before with another result, or none, of the "
    "check for rows left out of the data range; its stored channels and its import "
    "record now carry the current result."
)


def check_result(provenance: Any) -> Optional[tuple[bool, list[Any]]]:
    """The check result a channel's provenance records, or None when it
    records none (a channel stored before the check existed)."""
    if not isinstance(provenance, Mapping) or any(
        key not in provenance for key in COMPLETENESS_KEYS
    ):
        return None
    partial = provenance["partial_acquisition"]
    excluded = provenance["excluded_rows"]
    if not isinstance(partial, bool) or not isinstance(excluded, list):
        return None
    return partial, excluded


def _partial_notice(excluded: list[Mapping[str, Any]]) -> str:
    return (
        f"This import is recorded as a partial acquisition: {excluded_list(excluded)} "
        f"could be part of the acquisition and {excluded_verb(excluded)} left out as "
        f"the user acknowledged."
    )


#: The key of the speed reference in the provenance of every channel of an
#: import whose configuration states one; absent when it states none.
SPEED_REFERENCE_KEY = "speed_reference"

#: The field whose recorded basis goes with the speed statement: a statement
#: is accepted for the basis its configuration gives the speed, so the two
#: are shown together.
_SPEED_FIELD = "defaults.rpm"

#: The key that says a channel's provenance records what a caller claimed.
_CALLER_KEY = "caller_asserted"

# Each notice holds whether the record or the store was the one behind: the
# record may already carry the statement when only this store shows another.
_RESTATED_NOTICE = (
    "This interpretation was imported before, and its import record or its "
    "stored channels carried another stated source or accuracy of the shaft "
    "speed, or none. The record and the stored channels carry what this "
    "configuration states."
)

_WITHDRAWN_NOTICE = (
    "This interpretation was imported before, and its import record or its "
    "stored channels carried a stated source of the shaft speed. This "
    "configuration states none, and neither the record nor the stored channels "
    "carry one."
)


class _SpeedChange(NamedTuple):
    """What changed on one channel when its speed statement was brought up to
    date: the statement, the basis recorded for the speed and whether the
    channel is shown as caller-asserted, before and after. Nothing else
    changes."""

    signal_id: str
    before: Optional[dict[str, Any]]
    after: Optional[dict[str, Any]]
    basis_before: Optional[str]
    basis_after: Optional[str]
    caller_before: bool
    caller_after: bool


def speed_reference_of(provenance: Any) -> Optional[dict[str, Any]]:
    """The speed reference a channel's provenance records, or None when it
    records none: the shaft speed as configured (``rpm``), the ``source`` the
    configuration states for it and the ``accuracy_pct`` it states, if any."""
    if not isinstance(provenance, Mapping):
        return None
    stated = provenance.get(SPEED_REFERENCE_KEY)
    if not isinstance(stated, Mapping) or not isinstance(stated.get("source"), str):
        return None
    return {
        "rpm": stated.get("rpm"),
        "source": stated["source"],
        "accuracy_pct": stated.get("accuracy_pct"),
    }


def _stated_speed_reference(
    attestation: Mapping[str, Any], interpretation: Mapping[str, Any]
) -> Optional[dict[str, Any]]:
    """What a channel's provenance records for the speed reference of this
    configuration: the statement as it was validated, beside the speed it
    describes. Nothing is derived; None when the configuration states none."""
    stated = attestation.get(SPEED_REFERENCE_KEY)
    if stated is None:
        return None
    return {
        "rpm": interpretation["defaults"]["rpm"],
        "source": stated["source"],
        "accuracy_pct": stated["accuracy_pct"],
    }


def _speed_basis(provenance: Any) -> Optional[str]:
    """The basis a channel's provenance records for the shaft speed."""
    bases = provenance.get("bases") if isinstance(provenance, Mapping) else None
    basis = bases.get(_SPEED_FIELD) if isinstance(bases, Mapping) else None
    return basis if isinstance(basis, str) else None


def _same_identity(stored: Mapping[str, Any], provenance: Mapping[str, Any]) -> bool:
    """Whether two provenances name the same import, samples and column: the
    one comparison that decides whether a stored signal is a channel of an
    import. A key both leave out compares equal."""
    return all(
        stored.get(key) == provenance.get(key)
        for key in ("import_id", "samples_digest", "column")
    )


def _same_channel(stored: Any, provenance: Mapping[str, Any]) -> bool:
    """Whether *stored*, the provenance a stored signal shows, is the channel
    *provenance* describes: the same import, column and samples. A signal
    that was not imported, or that shows no import, is never one."""
    return (
        isinstance(stored, Mapping)
        and stored.get("import_id") is not None
        and _same_identity(stored, provenance)
    )


def _with_speed_statement(
    provenance: Mapping[str, Any], wanted: Mapping[str, Any]
) -> dict[str, Any]:
    """A copy of *provenance* that carries the speed statement of *wanted*,
    or none when *wanted* carries none.

    With a statement, the basis recorded for the speed becomes the one
    *wanted* records too: a statement is accepted for the basis its
    configuration gives the speed, so a speed taken from a point declaration
    is never shown beside a statement accepted for a stated one.

    With a statement that *wanted* records as caller-asserted, the copy is
    caller-asserted too: a statement a tool caller asserted is never shown
    under an earlier confirmation that was not caller-asserted. The flag only
    ever becomes true this way; no statement, and no statement withdrawn,
    sets it back to false. Every other key is kept as it is.
    """
    updated = copy.deepcopy(dict(provenance))
    stated = speed_reference_of(wanted)
    if stated is None:
        updated.pop(SPEED_REFERENCE_KEY, None)
        return updated
    updated[SPEED_REFERENCE_KEY] = stated
    basis = _speed_basis(wanted)
    if basis is not None and isinstance(updated.get("bases"), dict):
        updated["bases"] = dict(
            sorted({**updated["bases"], _SPEED_FIELD: basis}.items())
        )
    if _caller_asserted(wanted):
        updated[_CALLER_KEY] = True
    return updated


def _caller_asserted(provenance: Any) -> bool:
    """Whether a channel's provenance is recorded as caller-asserted; a
    provenance that does not say reads as not caller-asserted."""
    return isinstance(provenance, Mapping) and provenance.get(_CALLER_KEY) is True


def _caller_change_words(changes: list[tuple[bool, bool]]) -> str:
    """The sentence a notice adds when a statement made a channel
    caller-asserted (each pair: before, after); empty when it made none."""
    if not any(after and not before for before, after in changes):
        return ""
    return (
        " The caller_asserted flag changed with it, from false to true: the "
        "statement shown now is caller-asserted."
    )


def _basis_change_words(changes: list[tuple[Optional[str], Optional[str]]]) -> str:
    """The sentence a notice adds when the basis recorded for the shaft speed
    changed with the statement (each pair: before, after); empty when it did
    not."""
    differing = [(before, after) for before, after in changes if before != after]
    if not differing:
        return ""
    befores = sorted({repr(before) if before else "none" for before, _ in differing})
    afters = sorted({repr(after) if after else "none" for _, after in differing})
    return (
        f" The basis recorded for the shaft speed changed with it, from "
        f"{' or '.join(befores)} to {' or '.join(afters)}."
    )


def _statement_words(stated: Mapping[str, Any]) -> str:
    """A recorded speed statement as a notice names it."""
    accuracy = stated.get("accuracy_pct")
    uncertainty = (
        f"an uncertainty of plus or minus {accuracy} % of the speed value"
        if accuracy is not None
        else "no stated uncertainty"
    )
    return f"source {stated['source']!r}, {uncertainty}"


def _restored_speed_notices(changes: list[_SpeedChange]) -> list[str]:
    """What a restore says about the stored channels it brought in line with
    the import record: which channels, and the statement they show now."""
    groups: dict[str, list[_SpeedChange]] = {}
    for change in changes:
        key = "" if change.after is None else _statement_words(change.after)
        groups.setdefault(key, []).append(change)
    notices = []
    for words, group in groups.items():
        ids = [change.signal_id for change in group]
        if not words:
            notices.append(
                f"Stored channel(s) {ids} showed a stated source of the shaft "
                f"speed, and the import record carries none; they no longer show "
                f"one."
            )
            continue
        tail = _basis_change_words(
            [(change.basis_before, change.basis_after) for change in group]
        ) + _caller_change_words(
            [(change.caller_before, change.caller_after) for change in group]
        )
        notices.append(
            f"Stored channel(s) {ids} showed another stated source or accuracy of "
            f"the shaft speed than the import record, or none; they now show the "
            f"record's statement: {words}.{tail}"
        )
    return notices


def _bases_for(attestation: Mapping[str, Any], column: int) -> dict[str, str]:
    """The basis of every file-level value and of this channel's values."""
    prefix = f"channels[{column}]"
    return {
        field: entry["basis"]
        for field, entry in sorted(attestation.get("bases", {}).items())
        if not field.startswith(("channels[", "time_columns["))
        or field.startswith(prefix + ".")
        or field == prefix
    }


def _overrides_for(attestation: Mapping[str, Any], column: int) -> list[str]:
    prefix = f"channels[{column}]"
    return sorted(
        field
        for field in attestation.get("overrides", {})
        if not field.startswith("channels[") or field.startswith(prefix + ".")
    )


def _sha256_of(file: Any) -> str:
    hasher = hashlib.sha256()
    for chunk in file.iter_chunks(_HASH_CHUNK):
        hasher.update(chunk)
    return hasher.hexdigest()


class SignalImportService:
    """Import, re-materialize and list signal imports.

    Args:
        repository: The signal store the channels go into.
        records: The import record store; None reads ``PMM_IMPORT_DIR`` at
            each call.
        ledger: The asset ledger store; None reads ``PMM_LEDGER_DIR`` at each
            call.
    """

    def __init__(
        self,
        repository: SignalRepository,
        *,
        records: Optional[ImportRecordStore] = None,
        ledger: Optional[LedgerStore] = None,
    ) -> None:
        self.repository = repository
        self._records = records
        self._ledger = ledger

    @property
    def records(self) -> ImportRecordStore:
        if self._records is not None:
            return self._records
        return ImportRecordStore(config.get_import_dir())

    @property
    def ledger(self) -> LedgerStore:
        if self._ledger is not None:
            return self._ledger
        return LedgerStore(config.get_ledger_dir())

    # -- import --------------------------------------------------------------

    def import_(
        self,
        path: str,
        configuration: Mapping[str, Any],
        import_digest: str,
        *,
        channel: str,
        transport: Optional[str],
        overwrite: bool = False,
        signal_id_prefix: Optional[str] = None,
    ) -> ImportResult:
        """Import a validated configuration.

        Args:
            path: The file, as it was validated.
            configuration: The configuration, as it was validated.
            import_digest: The digest validation returned with ``ready``.
            channel: The confirmation channel, set by the calling adapter.
            transport: The MCP transport, when the channel is an MCP one.
            overwrite: Replace stored signals with the same ids.
            signal_id_prefix: Store each channel as ``<prefix>_c<index>``
                instead of the path-derived id. A repeat of a recorded import
                keeps the ids it stored first.

        Returns:
            The :class:`ImportResult`.

        Raises:
            ImportRefused: The digest is malformed or no longer matches (also
                when the outcome is not ``ready``), no valid signal id can be
                formed, or an id is taken by another signal.
            ConfigurationError, PathRefused, TextScanRefused, LedgerError,
            ImportRecordError: As for ``validate_import``, and from the
                record store's writes (``LedgerLockTimeout``,
                ``LedgerWriteError``).
        """
        channel = check_channel(channel)
        transport = check_transport(transport)
        if not is_import_id(import_digest):
            raise ImportRefused(
                "import_digest_malformed",
                "import_digest must be the 64 lowercase hexadecimal characters "
                "validate_signal_import returns with 'ready'. Nothing was written.",
            )
        prefix = _check_prefix(signal_id_prefix)
        validated = validate_for_import(
            path, configuration, channel=channel, transport=transport, mode="full"
        )
        result = validated.result
        decode = validated.decode
        if (
            result.outcome != "ready"
            or result.import_digest != import_digest
            or decode is None
            or result.import_id is None
        ):
            raise ImportRefused("validate_again", _validate_again_message(validated))
        import_id = result.import_id
        location = gate_import_path(
            path, config.get_import_roots(), base=config.DATA_DIR
        ).path

        records = self.records
        try:
            existing: Optional[ImportRecord] = records.read(import_id)
        except ImportRecordMissing:
            existing = None
        stored_before = recorded_channels(existing)
        # The check result this validation computed from its census, the same
        # for every channel of the file; never from the acknowledgments'
        # reasons, so a repeat with another reason computes the same result.
        completeness = validated.completeness or {
            "partial_acquisition": False,
            "excluded_rows": [],
        }
        current = (
            bool(completeness["partial_acquisition"]),
            list(completeness["excluded_rows"]),
        )
        # The record's latest stored outcome carries another result, or none
        # (it was recorded before the check existed, or an outcome append
        # failed after the channels were stored): this import brings it up to
        # date.
        outdated = bool(stored_before) and any(
            check_result(item.get("provenance")) != current
            for item in stored_before.values()
        )
        # What this configuration states about its shaft speed, if anything.
        # The record's latest stored outcome carries another statement, or
        # none where this one states one: this import brings it up to date
        # in the same way.
        speed_reference = _stated_speed_reference(
            validated.attestation, validated.interpretation
        )
        restated = bool(stored_before) and any(
            speed_reference_of(item.get("provenance")) != speed_reference
            for item in stored_before.values()
        )
        columns = [entry.column for entry in decode.channels]
        notices: list[str] = []
        if stored_before and set(stored_before) == set(columns):
            ids = {column: stored_before[column]["signal_id"] for column in columns}
            if prefix is not None and any(
                ids[column] != f"{prefix}_c{column}" for column in columns
            ):
                notices.append(
                    "This interpretation was imported before, so its channels "
                    "keep the signal ids they were stored under first; "
                    "signal_id_prefix was not used."
                )
        else:
            ids = _signal_ids(path, columns, prefix)
            stored_before = {}

        rate = float(validated.interpretation["time_base"]["sampling_rate_hz"])
        units = {
            entry["column"]: entry["unit"]
            for entry in validated.interpretation["channels"]
        }
        labels = {entry.column: entry.label for entry in result.channels}
        caller = is_caller_asserted(channel)
        decoded: list[DecodedChannel] = []
        for entry in decode.channels:
            column = entry.column
            identity = validated.identities.get(column)
            provenance = {
                "import_id": import_id,
                "column": column,
                "position": position_words(column),
                "label": (
                    labels[column].as_dict() if labels.get(column) is not None else None
                ),
                "time_base_source": validated.interpretation["time_base"]["source"],
                "sampling_rate_hz": validated.interpretation["time_base"][
                    "sampling_rate_hz"
                ],
                "quantity": validated.formats[column]["quantity"],
                "unit": units[column],
                "scaling": validated.formats[column]["scaling"],
                "samples_digest": entry.samples_digest,
                "sample_count": entry.sample_count,
                "decoder_contract": decode.contract,
                "confirmation_channel": channel,
                "transport": transport,
                "caller_asserted": caller,
                "bases": _bases_for(validated.attestation, column),
                "overrides": _overrides_for(validated.attestation, column),
                "partial_acquisition": current[0],
                "excluded_rows": [dict(block) for block in current[1]],
            }
            if speed_reference is not None:
                # Absent when the configuration states none, so an import
                # without one records exactly what it recorded before.
                provenance[SPEED_REFERENCE_KEY] = dict(speed_reference)
            decoded.append(
                DecodedChannel(
                    signal_id=ids[column],
                    filepath=Path(location),
                    samples=np.asarray(entry.samples, dtype=np.float64),
                    sampling_rate=rate,
                    signal_unit=units[column],
                    measurement=None if identity is None else dict(identity),
                    import_provenance=provenance,
                )
            )

        presence = {item.signal_id: self._presence(item) for item in decoded}
        taken = [sid for sid, state in presence.items() if state == "other"]
        if taken and not overwrite and stored_before:
            raise ImportRefused(
                "signal_id_taken",
                f"Signal id(s) {taken}, where this import's channels were stored "
                f"first, now hold other signals. A repeated import keeps those "
                f"ids: pass overwrite=True to replace the other signals. Nothing "
                f"was written.",
            )
        if taken and not overwrite:
            raise ImportRefused(
                "signal_id_taken",
                f"Signal id(s) {taken} already hold other signals. Pass "
                f"overwrite=True to replace them, or signal_id_prefix=... to "
                f"store this import under other ids. Nothing was written.",
            )
        formats = {
            item.signal_id: validated.formats[item.import_provenance["column"]]
            for item in decoded
        }

        # Step 3: the record, before any signal becomes visible.
        write = records.write_interpretation(
            decode.source_sha256, decode.size_bytes, validated.interpretation
        )
        record = existing
        attested = {
            event.payload.get("import_digest")
            for event in (record.events if record is not None else ())
            if event.kind == "attestation"
        }
        if import_digest not in attested:
            records.append_event(
                import_id,
                "attestation",
                {
                    "attestation": validated.attestation,
                    "confirmation_channel": channel,
                    "transport": transport,
                    "caller_asserted": caller,
                    "import_digest": import_digest,
                },
            )
        recorded_locations = record_locations(record) if record is not None else []
        if not recorded_locations or recorded_locations[0] != location:
            records.append_event(import_id, "location", {"location": location})
        if write.created or record is None or _latest(record, "runtime") is None:
            records.append_event(
                import_id,
                "runtime",
                {
                    "package_version": _package_version(),
                    "decoder_contract": decode.contract,
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                },
            )

        # Steps 4 and 5: the store, then the outcome.
        materialized = self._materialize(decoded, presence, overwrite, notices)
        basis_changes: list[tuple[Optional[str], Optional[str]]] = []
        caller_changes: list[tuple[bool, bool]] = []
        status: ImportStatus = "already_imported" if stored_before else "imported"
        inserted = any(presence[item.signal_id] != "same" for item in decoded)
        if inserted or not stored_before or outdated:
            self._append_outcome(records, import_id, status, decoded, materialized)
        elif restated:
            # Nothing was stored and the check result stands: the record's
            # latest outcome is repeated with the statement this configuration
            # gives and what goes with it (see _with_speed_statement), and
            # nothing else of it changes. A record that already carries the
            # statement (only this store was behind) gets no line. Every
            # channel of that outcome carries a provenance here: one without
            # it has no check result, which is the outdated case above.
            repeated = []
            for item in decoded:
                earlier = stored_before[item.import_provenance["column"]]
                recorded = earlier["provenance"]
                updated = _with_speed_statement(recorded, item.import_provenance)
                basis_changes.append((_speed_basis(recorded), _speed_basis(updated)))
                caller_changes.append(
                    (_caller_asserted(recorded), _caller_asserted(updated))
                )
                repeated.append(
                    dataclasses.replace(
                        item,
                        measurement=earlier.get("measurement"),
                        import_provenance=updated,
                    )
                )
            self._append_outcome(records, import_id, status, repeated, materialized)
        # The channels the store already held keep everything else they show;
        # their speed statement is brought up to date only now, after the
        # record's outcome: an append that fails leaves the store as it was,
        # never ahead of the record, and a store behind the record is what a
        # repeat or a restore brings in line.
        refreshed = self._align_speed_statements(decoded, presence)
        basis_changes.extend(
            (change.basis_before, change.basis_after) for change in refreshed
        )
        caller_changes.extend(
            (change.caller_before, change.caller_after) for change in refreshed
        )
        if outdated:
            notices.append(_UPDATED_NOTICE)
        if restated or refreshed:
            notices.append(
                _WITHDRAWN_NOTICE
                if speed_reference is None
                else _RESTATED_NOTICE
                + _basis_change_words(basis_changes)
                + _caller_change_words(caller_changes)
            )
        if current[0]:
            notices.append(_partial_notice(current[1]))

        # Step 6: the ledger, per bound channel that is stored.
        ledger_outcomes = self._record_in_ledger(
            decoded, materialized, formats, validated.holders, decode.contract
        )
        if validated.interpretation["dialect"]["decimal"] == "," and any(
            outcome["ledger_status"] != "not_recorded"
            for outcome in ledger_outcomes.values()
        ):
            notices.extend(self._mark_misread(decode.source_sha256, validated.holders))
        channels = []
        for item in decoded:
            outcome = ledger_outcomes.get(item.signal_id)
            reason = None
            if not materialized[item.signal_id]:
                reason = (
                    "not stored: another signal took its id during this import; "
                    "repeat the import to store and record it"
                )
            elif outcome is not None:
                reason = outcome["reason"]
            channels.append(
                ImportedChannel(
                    column=item.import_provenance["column"],
                    position=item.import_provenance["position"],
                    signal_id=item.signal_id if materialized[item.signal_id] else None,
                    materialized=materialized[item.signal_id],
                    samples_digest=item.import_provenance["samples_digest"],
                    sample_count=item.import_provenance["sample_count"],
                    measurement_id=_identity_field(item, "measurement_id"),
                    asset_id=_identity_field(item, "asset_id"),
                    ledger_status=None if outcome is None else outcome["ledger_status"],
                    snapshot_status=(
                        None if outcome is None else outcome["snapshot_status"]
                    ),
                    changed=[] if outcome is None else list(outcome["changed"]),
                    reattributed_from=(
                        None if outcome is None else outcome["reattributed_from"]
                    ),
                    reason=reason,
                )
            )
        self._index_sources(records)
        logger.info(
            "Import %s: %s, %d channel(s), record %s",
            import_id[:12],
            status,
            len(decoded),
            "created" if write.created else "reused",
        )
        return ImportResult(
            status=status,
            import_id=import_id,
            file=result.file,
            record_created=write.created,
            caller_asserted=caller,
            channels=channels,
            notices=notices,
        )

    # -- re-materialization ---------------------------------------------------

    def rematerialize(self, import_id: str, *, overwrite: bool = False) -> ImportResult:
        """Store the channels of a recorded import again, from its record and
        its original file, with no new confirmation.

        Each recorded location passes the path gate under the current import
        roots before any file is touched; the file must have the recorded
        size and SHA-256 before it is decoded, and every channel must
        reproduce its recorded samples digest.

        A channel the store still holds is not stored again. When it shows
        another statement about the source of the shaft speed than the
        record, or one where the record carries none, the stored signal is
        brought in line with the record and a notice names the channel, the
        statement it shows now, and the basis of the speed or the
        ``caller_asserted`` flag when either changed with it.

        Args:
            import_id: The import's identity (64 lowercase hex characters).
            overwrite: Replace stored signals with the same ids.

        Returns:
            The :class:`ImportResult` with status ``rematerialized``.

        Raises:
            ImportRefused: A malformed id, a record without a stored outcome,
                no recorded location that still holds the recorded bytes, a
                samples digest that differs, or an id taken by another signal.
            ImportRecordMissing, ImportRecordDamaged, ImportRecordError: The
                record cannot be found or read.
        """
        _check_import_id(import_id)
        records = self.records
        record = records.read(import_id)
        stored = recorded_channels(record)
        if not stored:
            raise ImportRefused(
                "record_incomplete",
                f"Import {import_id[:12]} has no recorded outcome that stored its "
                f"channels, so there is nothing to restore from it alone. Import "
                f"the file again with validate_signal_import and "
                f"import_signal_file.",
            )
        if any(
            check_result(item.get("provenance")) is None for item in stored.values()
        ):
            # Re-materialization validates nothing: it can restore only a check
            # result the record carries, never present an unchecked import as
            # complete.
            raise ImportRefused(
                "record_predates_row_check",
                f"Import {import_id[:12]} was recorded before the check for rows left "
                f"out of its data range existed, so restoring it from its record "
                f"alone could present a partial acquisition as complete. Nothing was "
                f"stored. Import the file again with validate_signal_import and "
                f"import_signal_file, using the interpretation get_signal_imports "
                f"shows for it; the import keeps this import_id and the signal ids it "
                f"was stored under.",
            )
        locations = record_locations(record)
        runtime = _latest(record, "runtime") or {}
        contract = runtime.get("decoder_contract", DECODER_CONTRACT)
        decoder = get_decoder(contract)
        roots = config.get_import_roots()
        failures: list[str] = []
        decode = None
        source_path: Optional[Path] = None
        for number, location in enumerate(locations, start=1):
            try:
                with open_import_file(
                    location,
                    roots,
                    base=config.DATA_DIR,
                    max_size=config.get_max_signal_size(),
                ) as file:
                    if file.size != record.size_bytes:
                        failures.append(f"location {number} has another size")
                        continue
                    if _sha256_of(file) != record.source_sha256:
                        failures.append(f"location {number} holds other bytes")
                        continue
                    decode = decoder(file, record.interpretation, mode="full")
                    source_path = file.path
            except (PathRefused, TextDecodeError) as refused:
                failures.append(f"location {number}: {refused.code}")
                continue
            break
        if decode is None or source_path is None:
            listed = "; ".join(failures[:_MAX_LISTED_LOCATIONS]) or "none recorded"
            raise ImportRefused(
                "source_unavailable",
                f"Import {import_id[:12]} cannot be restored: no recorded location "
                f"still holds the recorded file ({listed}). get_signal_imports "
                f"lists the recorded locations in this order. Put the original, "
                f"unchanged file back at a recorded location under the data "
                f"directory or a folder listed in PMM_IMPORT_ROOTS, or import it "
                f"again from where it is now.",
            )
        by_column = {entry.column: entry for entry in decode.channels}
        decoded: list[DecodedChannel] = []
        for column, item in sorted(stored.items()):
            entry = by_column.get(column)
            if entry is None or entry.samples_digest != item.get("samples_digest"):
                raise ImportRefused(
                    "determinism_failure",
                    f"Import {import_id[:12]}: channel {column} no longer decodes to "
                    f"its recorded samples digest, although the file's bytes are "
                    f"the recorded ones. Nothing was stored. This build does not "
                    f"reproduce the recorded decode; import the file again.",
                )
            provenance = item.get("provenance")
            decoded.append(
                DecodedChannel(
                    signal_id=item["signal_id"],
                    filepath=source_path,
                    samples=np.asarray(entry.samples, dtype=np.float64),
                    sampling_rate=float(
                        record.interpretation["time_base"]["sampling_rate_hz"]
                    ),
                    signal_unit=next(
                        channel["unit"]
                        for channel in record.interpretation["channels"]
                        if channel["column"] == column
                    ),
                    measurement=item.get("measurement"),
                    import_provenance=dict(provenance) if provenance else {},
                )
            )
        presence = {item.signal_id: self._presence(item) for item in decoded}
        taken = [sid for sid, state in presence.items() if state == "other"]
        if taken and not overwrite:
            raise ImportRefused(
                "signal_id_taken",
                f"Signal id(s) {taken} already hold other signals. Pass "
                f"overwrite=True to replace them. Nothing was stored.",
            )
        notices: list[str] = []
        materialized = self._materialize(decoded, presence, overwrite, notices)
        if any(presence[item.signal_id] != "same" for item in decoded):
            self._append_outcome(
                records, import_id, "rematerialized", decoded, materialized
            )
        # A channel the store still holds may show an earlier statement than
        # the record (another process imported the interpretation again): the
        # restore leaves the stored signal as the record describes it.
        notices.extend(
            _restored_speed_notices(self._align_speed_statements(decoded, presence))
        )
        notices.extend(self._ledger_disagreements(record, decoded, by_column))
        recorded = check_result(decoded[0].import_provenance)
        if recorded is not None and recorded[0]:
            notices.append(_partial_notice(recorded[1]))
        self._index_sources(records)
        return ImportResult(
            status="rematerialized",
            import_id=import_id,
            file=FileText.of(source_path.name, cap=LABEL_CHARS),
            record_created=False,
            caller_asserted=bool(decoded[0].import_provenance.get("caller_asserted")),
            channels=[
                ImportedChannel(
                    column=item.import_provenance.get("column", column),
                    position=position_words(column),
                    signal_id=item.signal_id if materialized[item.signal_id] else None,
                    materialized=materialized[item.signal_id],
                    samples_digest=by_column[column].samples_digest,
                    sample_count=by_column[column].sample_count,
                    measurement_id=_identity_field(item, "measurement_id"),
                    asset_id=_identity_field(item, "asset_id"),
                )
                for column, item in zip(sorted(stored), decoded)
            ],
            notices=notices,
        )

    # -- index ----------------------------------------------------------------

    def list_imports(
        self,
        *,
        file_sha256: Optional[str] = None,
        file_name: Optional[str] = None,
        signal_id: Optional[str] = None,
    ) -> tuple[list[ImportRecordIndexEntry], tuple[str, ...]]:
        """The import index, newest first (see ``ImportRecordStore.list_records``)."""
        return self.records.list_records(
            file_sha256=file_sha256, file_name=file_name, signal_id=signal_id
        )

    def get_import(self, import_id: str) -> ImportRecord:
        """One import record (see ``ImportRecordStore.read``).

        Raises:
            ImportRefused: A malformed id.
            ImportRecordMissing, ImportRecordDamaged, ImportRecordError: As
                the record store raises them.
        """
        _check_import_id(import_id)
        return self.records.read(import_id)

    # -- helpers --------------------------------------------------------------

    def _index_sources(self, records: ImportRecordStore) -> None:
        """Add the missing source index entries. The import is complete
        without them, so a failure is only logged."""
        try:
            records.add_missing_sources()
        except (OSError, ValueError) as exc:
            logger.warning("The import source index was not updated: %s", exc)

    def _record_in_ledger(
        self,
        decoded: list[DecodedChannel],
        materialized: dict[str, bool],
        formats: dict[str, dict[str, Any]],
        holders: Mapping[str, list[str]],
        contract: str,
    ) -> dict[str, dict[str, Any]]:
        """Record every stored, bound channel in the asset ledger, each
        snapshot computed from the samples this import decoded. A ledger
        failure is reported per channel and never undoes the store insert;
        repeating the import records the channels not yet recorded."""
        bound = [
            item
            for item in decoded
            if item.measurement is not None and materialized[item.signal_id]
        ]
        if not bound:
            return {}
        infos = [
            {
                "signal_id": item.signal_id,
                "filepath": str(item.filepath),
                "sampling_rate": item.sampling_rate,
                "signal_unit": item.signal_unit,
                "measurement": {**item.measurement, "declared_by": IMPORT_DECLARED_BY},
                "import_format": formats[item.signal_id],
            }
            for item in bound
        ]
        outcomes = record_measurements(
            infos,
            {item.signal_id: item.samples for item in bound},
            store=self.ledger,
            data_dir=config.DATA_DIR,
            import_refs={
                item.signal_id: {
                    "import_id": item.import_provenance["import_id"],
                    "decoder_contract": contract,
                }
                for item in bound
            },
            holders=holders,
            completeness={
                item.signal_id: {
                    key: item.import_provenance[key] for key in COMPLETENESS_KEYS
                }
                for item in bound
                if all(key in item.import_provenance for key in COMPLETENESS_KEYS)
            },
        )
        return {outcome["signal_id"]: outcome for outcome in outcomes}

    def _mark_misread(
        self, content_sha256: str, holders: Mapping[str, list[str]]
    ) -> list[str]:
        """Mark the entry a direct load recorded from this file before it read
        decimal commas, so that it never counts beside the imported one."""
        direct_holders = holders.get(measurement_id_from_digest(content_sha256, 0), [])
        try:
            marked = mark_unconfirmed_reading(
                content_sha256, store=self.ledger, assets=direct_holders
            )
        except (ValueError, OSError) as exc:
            logger.warning("The direct entry of an import was not marked: %s", exc)
            return [
                f"An earlier entry that a direct load recorded from this file, if "
                f"there is one, could not be marked as not confirmed ({exc}). It "
                f"may still count beside the imported measurement: repeat the "
                f"import to mark it."
            ]
        if marked is None:
            return []
        return [
            f"The earlier entry {marked[0]} of asset '{marked[1]}', which a direct "
            f"load recorded from this file, is marked as not confirmed: it stays in "
            f"the history and no longer counts in baselines, trends or change "
            f"assessments."
        ]

    def _ledger_disagreements(
        self,
        record: ImportRecord,
        decoded: list[DecodedChannel],
        by_column: Mapping[int, Any],
    ) -> list[str]:
        """Where the ledger now records another interpretation of a channel
        than this import: the ledger's declaration stands, and the caller is
        told which channels differ."""
        differing: list[int] = []
        unreadable = False
        views: dict[str, Any] = {}
        for item in decoded:
            identity = item.measurement
            if identity is None:
                continue
            column = int(identity["channel_index"])
            expected = build_import_format(
                record.interpretation,
                column,
                samples_digest=by_column[column].samples_digest,
                sample_count=by_column[column].sample_count,
            )
            asset = identity["asset_id"]
            try:
                if asset not in views:
                    views[asset] = self.ledger.read_view(asset)
            except (LedgerError, OSError):
                unreadable = True
                continue
            slot = views[asset]["measurements"].get(identity["measurement_id"]) or {}
            current = slot.get("current") or {}
            recorded = (current.get("declaration") or {}).get("import_format")
            if recorded is not None and recorded != expected:
                differing.append(column)
        notices = []
        if differing:
            notices.append(
                f"The asset ledger now records another interpretation of the "
                f"channel(s) at indices {differing} than this import, so the "
                f"ledger's declaration stands; the signals restored here carry "
                f"this import's interpretation."
            )
        if unreadable:
            notices.append(
                "The asset ledger could not be read, so the restored channels "
                "were not compared with its declarations."
            )
        return notices

    def _presence(self, item: DecodedChannel) -> Presence:
        """``same`` (this import's channel is stored under its id),
        ``absent`` or ``other`` (another signal holds the id)."""
        try:
            info = self.repository.get_signal_info(item.signal_id)
        except KeyError:
            return "absent"
        stored = info.get("import_provenance") or {}
        return "same" if _same_identity(stored, item.import_provenance) else "other"

    def _align_speed_statements(
        self, decoded: list[DecodedChannel], presence: dict[str, Presence]
    ) -> list[_SpeedChange]:
        """Bring the speed statement of every channel the store already held
        in line with the one its *decoded* item carries, and return what
        changed (see :meth:`_align_speed_statement`). Channels this call
        stored itself carry the statement already."""
        changes = []
        for item in decoded:
            if presence[item.signal_id] != "same":
                continue
            change = self._align_speed_statement(item)
            if change is not None:
                changes.append(change)
        return changes

    def _align_speed_statement(self, item: DecodedChannel) -> Optional[_SpeedChange]:
        """Make the stored signal show the speed statement *item* carries, if
        it shows another one or none, and return what changed.

        The stored signal is not stored again: its samples, file path, load
        time and every other key of its provenance stay as they are. Only the
        statement changes and, with a statement, the basis recorded for the
        speed and, when the statement is caller-asserted, the flag that says
        so (see :func:`_with_speed_statement`).

        The check that the id still holds this channel and the write are one
        step under the store's own lock, so a signal loaded under the id at
        any moment before is found by the check and left alone, and none can
        be loaded in between. The store has no public call for a conditional
        update of what a stored signal shows, so its lock and entries are
        used directly here, and only here.
        """
        repository = self.repository
        with repository._lock:
            entry = repository._store.get(item.signal_id)
            stored = None if entry is None else entry["info"].get("import_provenance")
            if not _same_channel(stored, item.import_provenance):
                return None
            before = speed_reference_of(stored)
            after = speed_reference_of(item.import_provenance)
            if before == after:
                return None
            updated = _with_speed_statement(stored, item.import_provenance)
            entry["info"]["import_provenance"] = updated
        return _SpeedChange(
            signal_id=item.signal_id,
            before=before,
            after=after,
            basis_before=_speed_basis(stored),
            basis_after=_speed_basis(updated),
            caller_before=_caller_asserted(stored),
            caller_after=_caller_asserted(updated),
        )

    def _materialize(
        self,
        decoded: list[DecodedChannel],
        presence: dict[str, Presence],
        overwrite: bool,
        notices: list[str],
    ) -> dict[str, bool]:
        """Insert every channel not already stored, all or none, and say which
        channels are stored afterwards."""
        pending = [item for item in decoded if presence[item.signal_id] != "same"]
        stored = {
            item.signal_id: presence[item.signal_id] == "same" for item in decoded
        }
        for _attempt in range(2):
            if not pending:
                break
            try:
                self.repository.insert_decoded(pending, overwrite=overwrite)
            except SignalIdTaken:
                # A concurrent load took an id after the check: nothing was
                # inserted. Ids now holding this same channel (a concurrent
                # repeat of this import) count as stored; the rest is tried
                # once more only when no other signal holds any of them.
                states = {item.signal_id: self._presence(item) for item in pending}
                for sid, state in states.items():
                    if state == "same":
                        stored[sid] = True
                if any(state == "other" for state in states.values()):
                    notices.append(
                        "Another signal took one of this import's ids while it "
                        "ran, so no channel of it was stored (the store holds "
                        "every channel of an import or none). Repeat the import, "
                        "with overwrite=True or signal_id_prefix=..., to store "
                        "it."
                    )
                    break
                pending = [item for item in pending if states[item.signal_id] != "same"]
                continue
            for item in pending:
                stored[item.signal_id] = True
            break
        return stored

    def _append_outcome(
        self,
        records: ImportRecordStore,
        import_id: str,
        status: ImportStatus,
        decoded: list[DecodedChannel],
        materialized: dict[str, bool],
    ) -> None:
        records.append_event(
            import_id,
            "outcome",
            {
                "status": status,
                "channels": [
                    {
                        "column": item.import_provenance.get("column"),
                        "signal_id": (
                            item.signal_id if materialized[item.signal_id] else None
                        ),
                        "materialized": materialized[item.signal_id],
                        "samples_digest": item.import_provenance.get("samples_digest"),
                        "sample_count": item.import_provenance.get("sample_count"),
                        "measurement": item.measurement,
                        "provenance": item.import_provenance,
                    }
                    for item in decoded
                ],
            },
        )
