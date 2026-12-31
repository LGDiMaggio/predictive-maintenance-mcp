"""
Attestation of a signal import: who confirmed what, on which basis.

ISO 13374 Block 1 (data acquisition). An import *configuration* is an
interpretation (``import_config``: how the bytes become signals) plus an
attestation: the basis the user gave for each value the import writes, the
overrides of file declarations with their reasons, and an optional free-text
``declared_by``. The attestation never enters an identity: re-confirming the
same interpretation through another channel leaves every ``import_id`` and
``measurement_id`` unchanged. It enters only the ``import_digest``, which
binds an import to the exact bytes and configuration that were validated.

This module owns:

- the attestation vocabularies: origins, bases, confirmation channels and
  transports, each defined here once;
- the closed grammar of the field paths a basis or an override names;
- :func:`normalize_configuration`, which returns the canonical form of a
  configuration or refuses it with every problem in one message;
- :func:`import_digest`.

Canonical form (schema ``pmm-text-import-config/1``)::

    {
      "schema": "pmm-text-import-config/1",
      "interpretation": {...},          # import_config canonical form
      "attestation": {
        "schema": "pmm-import-attestation/1",
        "bases": {
          "time_base": {"basis": "user_stated", "line": null,
                        "column": null, "import_id": null,
                        "declaration_version": null},
          "channels[3].unit": {"basis": "user_accepted_file_value",
                               "line": 8, ...}
        },
        "overrides": {"channels[3].unit": "header unit is a typo"},
        "declared_by": "J. Engineer",
        "exclusions": [{"source_sha256": "<64 hex>", "import_id": "<64 hex>",
                        "first_line": 2, "last_line": 101, "rows": 100,
                        "reason": "warm-up before the run"}],
        "speed_reference": {"source": "measured", "accuracy_pct": "0.5"}
      }
    }

``exclusions`` is present only when it acknowledges at least one block of
rows the data range leaves out, so a configuration without one keeps its
canonical form and its ``import_digest``. It enters the digest, never the
``import_id`` it is bound to.

``speed_reference`` is present only when the configuration gives it, for the
same reason. It states where the shaft speed in ``defaults.rpm`` comes from
(``measured`` during this recording, ``nominal`` or ``estimated``) and,
optionally, its accuracy: the stated uncertainty of that speed, plus or minus
that many percent of its value. The import records what is stated and does
not verify it: nothing here derives either value or changes the speed, and no
diagnosis reads them. It enters the digest, never the ``import_id``.

A basis names the user's act, never the server's or the assistant's: a value
the file states, the data derive, an earlier import or the point declaration
holds is accepted only by citing that evidence (a preamble or units line, a
time column, an ``import_id``, a point declaration version), and validation
checks that the configured value equals what the cited evidence holds. A
basis that arrives as an MCP tool argument is recorded as caller-asserted:
it states what the caller claimed, never who the caller is.
"""

import decimal
import re
from collections.abc import Mapping
from typing import Any, Optional

from ..canonical_json import canonical_json, content_hash
from ..file_text import escape_file_text
from ..signal_acquisition.import_config import (
    MAX_FIELDS,
    InterpretationError,
    InterpretationProblem,
    is_import_id,
    normalize_decimal,
    normalize_interpretation,
)
from ..signal_acquisition.measurement import validate_free_text

__all__ = [
    "CONFIGURATION_SCHEMA",
    "ATTESTATION_SCHEMA",
    "ORIGINS",
    "BASES",
    "BASIS_ORIGIN",
    "CONFIRMATION_CHANNELS",
    "SUPPORTED_CHANNELS",
    "CALLER_ASSERTED_CHANNELS",
    "TRANSPORTS",
    "BASIS_CITATIONS",
    "OVERRIDABLE_FIELDS",
    "MAX_EXCLUSIONS",
    "SPEED_SOURCES",
    "MAX_SPEED_ACCURACY_PCT",
    "SPEED_ACCURACY_BOOLEAN_PROBLEM",
    "ConfigurationError",
    "parse_field",
    "is_caller_asserted",
    "check_channel",
    "check_transport",
    "normalize_configuration",
    "import_digest",
]

#: Schema id of the canonical configuration this version writes and reads.
CONFIGURATION_SCHEMA = "pmm-text-import-config/1"

#: Schema id of the canonical attestation.
ATTESTATION_SCHEMA = "pmm-import-attestation/1"

#: Where a configured value comes from: stated in the file, derived from the
#: data, an import profile, an earlier import of the same bytes, the
#: measurement point's declaration, or stated by the user.
ORIGINS: tuple[str, ...] = (
    "file_declared",
    "derived",
    "profile",
    "prior_import",
    "point_declaration",
    "stated",
)

#: The user's act behind a configured value.
BASES: tuple[str, ...] = (
    "user_stated",
    "user_accepted_file_value",
    "user_accepted_derived_value",
    "user_accepted_profile_value",
    "user_accepted_prior_value",
    "user_accepted_point_value",
)

#: The origin each basis attests.
BASIS_ORIGIN: dict[str, str] = {
    "user_stated": "stated",
    "user_accepted_file_value": "file_declared",
    "user_accepted_derived_value": "derived",
    "user_accepted_profile_value": "profile",
    "user_accepted_prior_value": "prior_import",
    "user_accepted_point_value": "point_declaration",
}

#: The citation key each basis requires (None: no citation).
BASIS_CITATIONS: dict[str, Optional[str]] = {
    "user_stated": None,
    "user_accepted_file_value": "line",
    "user_accepted_derived_value": "column",
    "user_accepted_profile_value": None,
    "user_accepted_prior_value": "import_id",
    "user_accepted_point_value": "declaration_version",
}

#: Through which channel a confirmation arrived. The calling adapter sets
#: it; no request field can. ``mcp_elicitation`` is reserved.
CONFIRMATION_CHANNELS: tuple[str, ...] = (
    "mcp_tool_argument",
    "playground_ui",
    "python_api",
    "mcp_elicitation",
)

#: The confirmation channels this version accepts.
SUPPORTED_CHANNELS: tuple[str, ...] = (
    "mcp_tool_argument",
    "playground_ui",
    "python_api",
)

#: Channels whose bases are what the caller claimed: the server cannot tell
#: an assistant's argument from the engineer's words.
CALLER_ASSERTED_CHANNELS: tuple[str, ...] = ("mcp_tool_argument",)

#: The MCP transports a confirmation can arrive over.
TRANSPORTS: tuple[str, ...] = ("stdio", "sse", "streamable-http")

#: Fields an override may name: the stated value contradicts a file
#: declaration, or one the file prints cannot be read or tied to it (a unit
#: token, a printed rate, sensitivity, speed or instant, a time column's
#: unit token), or a time candidate column is left unassessed.
OVERRIDABLE_FIELDS: tuple[str, ...] = (
    "channel_unit",
    "channel_scaling",
    "time_base",
    "time_column",
    "time_column_unit",
    "defaults.rpm",
    "defaults.acquired_at",
)

#: What a configuration may state about where its shaft speed comes from:
#: measured during this recording, the machine's nominal speed, or an
#: estimate.
SPEED_SOURCES: tuple[str, ...] = ("measured", "nominal", "estimated")

#: Largest accuracy a speed reference may state: the uncertainty of the speed,
#: plus or minus that many percent of its value. The import layer has no other
#: percentage, so the bound is the plain one: above 0 and at most 100.
MAX_SPEED_ACCURACY_PCT = 100

#: What a refusal says of an accuracy given as a boolean, after the name of
#: the field. The MCP input model says the same before it reads the value as
#: a number, so a client is told what it sent.
SPEED_ACCURACY_BOOLEAN_PROBLEM = (
    'is a boolean: pass a decimal string such as "0.5", or leave accuracy_pct '
    "out to state no accuracy"
)

_ATTESTATION_FIELDS = (
    "schema",
    "bases",
    "overrides",
    "declared_by",
    "exclusions",
    "speed_reference",
)
_SPEED_REFERENCE_FIELDS = ("source", "accuracy_pct")
_EXCLUSION_FIELDS = (
    "source_sha256",
    "import_id",
    "first_line",
    "last_line",
    "rows",
    "reason",
)
#: Exclusion acknowledgments one configuration may name.
MAX_EXCLUSIONS = 256
_CONFIGURATION_FIELDS = ("schema", "interpretation", "attestation")
_ENTRY_FIELDS = ("basis", "line", "column", "import_id", "declaration_version")
_PLAIN_FIELDS = ("dialect", "data_lines", "time_base", "companion")
_CHANNEL_PARTS = ("unit", "scaling", "dc_policy", "binding")
_DEFAULT_FIELDS = ("acquired_at", "rpm", "load", "operating_state")
_MAX_FIELD_CHARS = 64
#: Every field a full configuration can confirm: the plain fields, the
#: defaults, and each part of a channel on every column a file can hold.
_MAX_BASES = (
    len(_PLAIN_FIELDS) + len(_DEFAULT_FIELDS) + len(_CHANNEL_PARTS) * MAX_FIELDS
)
#: Every override a configuration can name: a column holds a channel (its
#: unit and its scaling) or a time column (listed or left unassessed), plus
#: the time base and the two defaults.
_MAX_OVERRIDES = 2 * MAX_FIELDS + 3
#: Problems one refusal keeps, and the ones its message shows.
_MAX_PROBLEMS = 4096
_SHOWN_PROBLEMS = 40
_LINE_LIMIT = 2**53

_FIELD = re.compile(
    r"(?P<plain>dialect|data_lines|time_base|companion)"
    r"|defaults\.(?P<default>acquired_at|rpm|load|operating_state)"
    r"|channels\[(?P<channel>0|[1-9][0-9]{0,3})\]\.(?P<part>unit|scaling|dc_policy|binding)"
    r"|time_columns\[(?P<time>0|[1-9][0-9]{0,3})\](?P<time_unit>\.time_unit)?"
)

_DIGEST_DOMAIN = "pmm-import-digest/1"

_REMEDY = "Correct every listed field and validate the configuration again."


class ConfigurationError(InterpretationError):
    """A refused configuration: one message, every problem typed.

    The interpretation's problems keep their paths under ``interpretation``;
    the attestation's under ``attestation``. A subclass of
    :class:`~import_config.InterpretationError`, so a caller that handles a
    refused interpretation handles a refused configuration too.
    """

    def __init__(self, problems: list[InterpretationProblem], more: int = 0) -> None:
        shown = problems[:_SHOWN_PROBLEMS]
        hidden = len(problems) - len(shown) + more
        ValueError.__init__(
            self,
            "Invalid import configuration: "
            + "; ".join(f"{p.path} {p.text}" for p in shown)
            + (f"; and {hidden} more problems" if hidden else "")
            + f". {_REMEDY}",
        )
        self.problems = tuple(problems)


def parse_field(path: object) -> Optional[tuple[str, Optional[int]]]:
    """``(kind, column)`` of a field path, or None outside the grammar.

    Kinds: ``dialect``, ``data_lines``, ``time_base``, ``companion``,
    ``defaults.<field>``, ``channel_<part>`` (unit, scaling, dc_policy,
    binding), ``time_column`` and ``time_column_unit``; *column* is the
    physical column of the indexed kinds.
    """
    if not isinstance(path, str) or len(path) > _MAX_FIELD_CHARS:
        return None
    match = _FIELD.fullmatch(path)
    if match is None:
        return None
    if match["plain"]:
        return match["plain"], None
    if match["default"]:
        return f"defaults.{match['default']}", None
    if match["channel"] is not None:
        return f"channel_{match['part']}", int(match["channel"])
    kind = "time_column_unit" if match["time_unit"] else "time_column"
    return kind, int(match["time"])


def is_caller_asserted(channel: str) -> bool:
    """Whether bases from *channel* record only what the caller claimed."""
    return channel in CALLER_ASSERTED_CHANNELS


def check_channel(channel: object) -> str:
    """The confirmation channel an adapter passed.

    Raises:
        ValueError: For a channel outside :data:`SUPPORTED_CHANNELS`
            (``mcp_elicitation`` is reserved for a later version).
    """
    if channel == "mcp_elicitation":
        raise ValueError(
            "confirmation channel 'mcp_elicitation' is reserved: this version "
            "takes confirmations as tool arguments, from the playground or "
            "from the Python API."
        )
    if not isinstance(channel, str) or channel not in SUPPORTED_CHANNELS:
        raise ValueError(
            f"confirmation channel must be one of {list(SUPPORTED_CHANNELS)}; "
            f"the calling adapter sets it."
        )
    return channel


def check_transport(transport: object) -> Optional[str]:
    """The MCP transport a confirmation arrived over, or None.

    Raises:
        ValueError: For a transport outside :data:`TRANSPORTS`.
    """
    if transport is None:
        return None
    if not isinstance(transport, str) or transport not in TRANSPORTS:
        raise ValueError(f"transport must be one of {list(TRANSPORTS)} or None.")
    return transport


def _shown(value: object) -> str:
    if isinstance(value, str):
        text, truncated = escape_file_text(value, cap=48)
        return f"'{text}{'...' if truncated else ''}'"
    if value is None or isinstance(value, (bool, int, float)):
        return repr(value)
    return f"a {type(value).__name__}"


class _Problems:
    """The problems of one refusal, at most :data:`_MAX_PROBLEMS` kept (the
    rest counted), so neither the refusal nor its message grows with an
    unbounded input."""

    def __init__(self) -> None:
        self.items: list[InterpretationProblem] = []
        self.more = 0

    def add(self, path: str, text: str, kind: str = "invalid") -> None:
        if len(self.items) >= _MAX_PROBLEMS:
            self.more += 1
            return
        self.items.append(InterpretationProblem(path, kind, text))

    def refusal(self) -> "ConfigurationError":
        return ConfigurationError(self.items, self.more)


def _free_text(
    field: str, value: object, path: str, problems: _Problems
) -> Optional[str]:
    try:
        return validate_free_text(field, value)
    except ValueError as exc:
        text, truncated = escape_file_text(str(exc), cap=400)
        problems.add(path, f"is refused: {text}{'...' if truncated else ''}")
        return None


def _positive_int(value: object, path: str, problems: _Problems) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int):
        problems.add(path, f"is {_shown(value)}: pass a positive integer")
        return None
    if not 1 <= value < _LINE_LIMIT:
        problems.add(path, f"{value} is out of range: pass a positive integer")
        return None
    return value


def _entry(value: object, path: str, problems: _Problems) -> Optional[dict[str, Any]]:
    """One basis entry: the basis and the one citation it requires."""
    if isinstance(value, str):
        value = {"basis": value}
    if not isinstance(value, Mapping):
        problems.add(
            path,
            f"is {_shown(value)}: pass an object with the keys {list(_ENTRY_FIELDS)}",
        )
        return None
    unknown = [key for key in value if key not in _ENTRY_FIELDS]
    for key in unknown:
        problems.add(
            path,
            f"has the unknown key {_shown(key)}: the allowed keys are "
            f"{list(_ENTRY_FIELDS)}",
            kind="unknown_key",
        )
    basis = value.get("basis")
    if basis is None:
        problems.add(f"{path}.basis", "is required", kind="missing")
        return None
    if basis not in BASES:
        problems.add(f"{path}.basis", f"{_shown(basis)} is not one of {list(BASES)}")
        return None
    if basis == "user_accepted_profile_value":
        problems.add(
            f"{path}.basis",
            "names an import profile, which this version does not offer: state "
            "the value, or accept it from the file, the data, an earlier import "
            "or the point declaration",
        )
        return None
    entry: dict[str, Any] = {key: None for key in _ENTRY_FIELDS}
    entry["basis"] = basis
    required = BASIS_CITATIONS[basis]
    for key in ("line", "column", "import_id", "declaration_version"):
        given = value.get(key)
        if key == required:
            if given is None:
                problems.add(
                    f"{path}.{key}",
                    f"is required by the basis {basis!r}: cite the evidence the "
                    f"accepted value comes from",
                    kind="missing",
                )
                continue
            if key == "import_id":
                if not is_import_id(given):
                    problems.add(
                        f"{path}.import_id",
                        f"{_shown(given)} is not an import_id: pass exactly 64 "
                        f"lowercase hexadecimal characters",
                    )
                    continue
                entry[key] = given
            elif key == "column":
                if isinstance(given, bool) or not isinstance(given, int):
                    problems.add(
                        f"{path}.column", f"is {_shown(given)}: pass an integer"
                    )
                    continue
                if not 0 <= given < 1024:
                    problems.add(f"{path}.column", f"{given} is out of range")
                    continue
                entry[key] = given
            else:
                entry[key] = _positive_int(given, f"{path}.{key}", problems)
        elif given is not None:
            problems.add(
                f"{path}.{key}",
                f"is set but the basis {basis!r} cites no {key}: remove it, or "
                f"name the basis that cites one",
            )
    return entry


def _check_field(
    path: str,
    parsed: tuple[str, Optional[int]],
    interpretation: Optional[Mapping[str, Any]],
    problems: _Problems,
    *,
    for_override: bool,
) -> bool:
    """Whether *path* names a value the interpretation has to confirm."""
    kind, column = parsed
    if interpretation is None:
        return True  # the interpretation's own problems are reported already
    channels = {c["column"]: c for c in interpretation["channels"]}
    if kind.startswith("channel_"):
        channel = channels.get(column)
        if channel is None:
            problems.add(
                path,
                f"names column {column}, which no channel of the interpretation "
                f"reads",
            )
            return False
        part = kind[len("channel_") :]
        if part in ("scaling", "dc_policy") and channel["scaling"] is None:
            problems.add(path, f"names the scaling of column {column}, which has none")
            return False
        if part == "dc_policy" and channel["scaling"]["dc_policy"] is None:
            problems.add(
                path,
                f"names the DC policy of column {column}, which states none: set "
                f"channels' scaling.dc_policy first",
            )
            return False
        if part == "binding" and channel["binding"] is None:
            problems.add(path, f"names the binding of column {column}, which has none")
            return False
    elif kind.startswith("defaults."):
        if interpretation["defaults"][kind[len("defaults.") :]] is None:
            problems.add(
                path, "names a file-level default the interpretation leaves empty"
            )
            return False
    elif kind in ("time_column", "time_column_unit"):
        if column is not None and column >= MAX_FIELDS:
            problems.add(
                path, f"names column {column}, beyond the {MAX_FIELDS} a file holds"
            )
            return False
        if not for_override:
            problems.add(
                path,
                "takes an override (a reason to leave the column unassessed, or "
                "to keep a time column's unit against the file), not a basis",
            )
            return False
        listed = {c["column"] for c in interpretation["time_columns"]}
        if kind == "time_column_unit" and column not in listed:
            problems.add(
                path,
                f"names column {column}, which time_columns does not list; list it "
                f"with its time_unit first",
            )
            return False
        if kind == "time_column" and (column in listed or column in channels):
            problems.add(
                path,
                f"names column {column}, which the interpretation already reads; "
                f"an override leaves only an unlisted time column unassessed",
            )
            return False
    if for_override and kind not in OVERRIDABLE_FIELDS:
        problems.add(
            path,
            f"takes no override: an override is named for a channel's unit or "
            f"scaling, the time base, the rpm or acquisition instant default, a "
            f"time column's unit, or an unlisted time column (fields "
            f"{list(OVERRIDABLE_FIELDS)})",
        )
        return False
    return True


def _normalize_overrides(
    given: object,
    path: str,
    interpretation: Optional[Mapping[str, Any]],
    problems: _Problems,
) -> dict[str, str]:
    """The overrides of an attestation: each names an overridable field and a
    reason, and there are at most :data:`_MAX_OVERRIDES` of them."""
    overrides: dict[str, str] = {}
    if given is None:
        given = {}
    if not isinstance(given, Mapping):
        problems.add(path, f"is {_shown(given)}: pass an object")
        return overrides
    if len(given) > _MAX_OVERRIDES:
        problems.add(path, f"names {len(given)} fields, over {_MAX_OVERRIDES}")
        return overrides
    for field, reason in given.items():
        entry_path = f"{path}[{_shown(field)}]"
        parsed = parse_field(field)
        if parsed is None:
            problems.add(entry_path, "is not a field this version confirms")
            continue
        if parsed[0] == "data_lines":
            problems.add(
                entry_path,
                "takes no override: rows the data range leaves out are acknowledged "
                "in attestation.exclusions, bound to this file, this configuration "
                "and the exact rows",
            )
            continue
        if not _check_field(field, parsed, interpretation, problems, for_override=True):
            continue
        if reason is None:
            problems.add(entry_path, "needs a reason", kind="missing")
            continue
        text = _free_text("override reason", reason, entry_path, problems)
        if text is not None:
            overrides[field] = text
    return overrides


def _line_number(value: object) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 1 <= value < _LINE_LIMIT else None


def _normalize_exclusions(
    given: object, path: str, problems: _Problems
) -> list[dict[str, Any]]:
    """The exclusion acknowledgments of an attestation, sorted by first line.

    Each names the file (``source_sha256``), the interpretation
    (``import_id``), the exact block of rows (``first_line``, ``last_line``,
    ``rows``) and the user's reason; validation decides whether it matches
    what the file and the configuration leave out."""
    if given is None:
        return []
    if not isinstance(given, list):
        problems.add(path, f"is {_shown(given)}: pass a list of objects")
        return []
    if len(given) > MAX_EXCLUSIONS:
        problems.add(path, f"names {len(given)} exclusions, over {MAX_EXCLUSIONS}")
        return []
    kept: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for index, entry in enumerate(given):
        entry_path = f"{path}[{index}]"
        if not isinstance(entry, Mapping):
            problems.add(entry_path, f"is {_shown(entry)}: pass an object")
            continue
        valid = True
        for key in entry:
            if key not in _EXCLUSION_FIELDS:
                problems.add(
                    entry_path, f"has an unknown key {_shown(key)}", kind="unknown_key"
                )
                valid = False
        for key in ("source_sha256", "import_id"):
            if not is_import_id(entry.get(key)):
                problems.add(
                    f"{entry_path}.{key}",
                    "must be 64 lowercase hexadecimal characters",
                    kind="missing" if entry.get(key) is None else "invalid",
                )
                valid = False
        first = _line_number(entry.get("first_line"))
        if first is None:
            problems.add(f"{entry_path}.first_line", "must be an integer, 1 or more")
            valid = False
        last = _line_number(entry.get("last_line"))
        if last is None or (first is not None and last < first):
            problems.add(
                f"{entry_path}.last_line", "must be an integer, not before first_line"
            )
            valid = False
            last = None
        rows = entry.get("rows")
        if (
            isinstance(rows, bool)
            or not isinstance(rows, int)
            or rows < 1
            or (first is not None and last is not None and rows > last - first + 1)
        ):
            problems.add(
                f"{entry_path}.rows",
                "must be an integer from 1 to the number of lines from first_line "
                "to last_line",
            )
            valid = False
        reason: Optional[str] = None
        if entry.get("reason") is None:
            problems.add(f"{entry_path}.reason", "needs a reason", kind="missing")
            valid = False
        else:
            reason = _free_text(
                "reason", entry.get("reason"), f"{entry_path}.reason", problems
            )
            valid = valid and reason is not None
        if not valid or first is None or last is None:
            continue
        if (first, last) in seen:
            problems.add(entry_path, f"names lines {first} to {last} twice")
            continue
        seen.add((first, last))
        kept.append(
            {
                "source_sha256": entry["source_sha256"],
                "import_id": entry["import_id"],
                "first_line": first,
                "last_line": last,
                "rows": rows,
                "reason": reason,
            }
        )
    return sorted(kept, key=lambda item: (item["first_line"], item["last_line"]))


def _normalize_speed_reference(
    given: object,
    path: str,
    interpretation: Optional[Mapping[str, Any]],
    bases: Mapping[str, Mapping[str, Any]],
    problems: _Problems,
) -> Optional[dict[str, Any]]:
    """The speed reference of an attestation, or None when none is given.

    It states the source of the shaft speed in ``defaults.rpm`` and,
    optionally, its accuracy: the stated uncertainty of that speed, plus or
    minus that many percent of its value (a decimal string above 0 and at
    most :data:`MAX_SPEED_ACCURACY_PCT`, with no default). It is refused
    without a ``defaults.rpm`` to describe, and a speed accepted from the
    measurement point's declaration, which holds the point's nominal speed,
    can only be ``nominal``. Validation applies the same rule to a speed
    accepted from an earlier import, which this pure function cannot read.
    Nothing is derived: an absent accuracy stays absent."""
    if given is None:
        return None
    if not isinstance(given, Mapping):
        problems.add(
            path,
            f"is {_shown(given)}: pass an object with the keys "
            f"{list(_SPEED_REFERENCE_FIELDS)}",
        )
        return None
    for key in given:
        if key not in _SPEED_REFERENCE_FIELDS:
            problems.add(
                path,
                f"has the unknown key {_shown(key)}: the allowed keys are "
                f"{list(_SPEED_REFERENCE_FIELDS)}",
                kind="unknown_key",
            )
    if interpretation is not None and interpretation["defaults"]["rpm"] is None:
        problems.add(
            path,
            "describes a shaft speed, but the interpretation sets no defaults.rpm: "
            "set defaults.rpm to the speed it describes, or remove speed_reference",
        )
    source = given.get("source")
    if source is None:
        problems.add(
            f"{path}.source",
            "is required: state 'measured', 'nominal' or 'estimated'",
            kind="missing",
        )
    elif not isinstance(source, str) or source not in SPEED_SOURCES:
        problems.add(
            f"{path}.source",
            f"{_shown(source)} is not one of {list(SPEED_SOURCES)}: state whether "
            f"the speed was measured during this recording, is the machine's "
            f"nominal speed, or is an estimate",
        )
        source = None
    elif (
        source != "nominal"
        and (bases.get("defaults.rpm") or {}).get("basis")
        == "user_accepted_point_value"
    ):
        problems.add(
            f"{path}.source",
            f"{_shown(source)} cannot describe a speed accepted from the "
            f"measurement point's declaration, which holds the point's nominal "
            f"speed: state 'nominal', or state the speed itself with the basis "
            f"'user_stated' for 'defaults.rpm'",
        )
        source = None
    accuracy: Optional[str] = None
    accuracy_path = f"{path}.accuracy_pct"
    if isinstance(given.get("accuracy_pct"), bool):
        # A boolean is not a number: it gets its own words, not the ones the
        # decimal rule has for a JSON number.
        problems.add(accuracy_path, SPEED_ACCURACY_BOOLEAN_PROBLEM)
    elif given.get("accuracy_pct") is not None:
        try:
            accuracy = normalize_decimal(
                given["accuracy_pct"], field="speed_reference.accuracy_pct"
            )
        except ValueError as exc:
            text, truncated = escape_file_text(str(exc), cap=600)
            problems.add(
                accuracy_path, f"is refused: {text}{'...' if truncated else ''}"
            )
        else:
            stated = decimal.Decimal(accuracy)
            if stated <= 0:
                problems.add(
                    accuracy_path, f"{_shown(accuracy)} must be greater than zero"
                )
            elif stated > MAX_SPEED_ACCURACY_PCT:
                problems.add(
                    accuracy_path,
                    f"{_shown(accuracy)} is over {MAX_SPEED_ACCURACY_PCT}: state the "
                    f"uncertainty of the shaft speed as plus or minus a percentage "
                    f"of its value, above 0 and at most {MAX_SPEED_ACCURACY_PCT}",
                )
    if source is None:
        return None
    return {"source": source, "accuracy_pct": accuracy}


def _normalize_attestation(
    value: object,
    interpretation: Optional[Mapping[str, Any]],
    problems: _Problems,
) -> Optional[dict[str, Any]]:
    path = "attestation"
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        problems.add(path, f"is {_shown(value)}: pass an object")
        return None
    for key in value:
        if key not in _ATTESTATION_FIELDS:
            problems.add(
                path,
                f"has the unknown key {_shown(key)}: the allowed keys are "
                f"{list(_ATTESTATION_FIELDS)}",
                kind="unknown_key",
            )
    schema = value.get("schema", ATTESTATION_SCHEMA)
    if schema != ATTESTATION_SCHEMA:
        problems.add(
            f"{path}.schema",
            f"{_shown(schema)} is not {ATTESTATION_SCHEMA!r}, the only schema this "
            f"version reads",
        )
    bases: dict[str, dict[str, Any]] = {}
    given_bases = value.get("bases")
    if given_bases is None:
        given_bases = {}
    if not isinstance(given_bases, Mapping):
        problems.add(f"{path}.bases", f"is {_shown(given_bases)}: pass an object")
    elif len(given_bases) > _MAX_BASES:
        problems.add(
            f"{path}.bases", f"names {len(given_bases)} fields, over {_MAX_BASES}"
        )
    else:
        for field, entry_value in given_bases.items():
            entry_path = f"{path}.bases[{_shown(field)}]"
            parsed = parse_field(field)
            if parsed is None:
                problems.add(
                    entry_path,
                    "is not a field this version confirms: name 'dialect', "
                    "'data_lines', 'time_base', 'companion', 'defaults.<field>' or "
                    "'channels[<column>].<unit|scaling|dc_policy|binding>'",
                )
                continue
            entry = _entry(entry_value, entry_path, problems)
            if entry is not None and _check_field(
                field, parsed, interpretation, problems, for_override=False
            ):
                bases[field] = entry
    overrides = _normalize_overrides(
        value.get("overrides"), f"{path}.overrides", interpretation, problems
    )
    declared_by = value.get("declared_by")
    if declared_by is not None:
        declared_by = _free_text(
            "declared_by", declared_by, f"{path}.declared_by", problems
        )
    exclusions = _normalize_exclusions(
        value.get("exclusions"), f"{path}.exclusions", problems
    )
    speed_reference = _normalize_speed_reference(
        value.get("speed_reference"),
        f"{path}.speed_reference",
        interpretation,
        bases,
        problems,
    )
    canonical: dict[str, Any] = {
        "schema": ATTESTATION_SCHEMA,
        "bases": dict(sorted(bases.items())),
        "overrides": dict(sorted(overrides.items())),
        "declared_by": declared_by,
    }
    if exclusions:
        # Absent when empty, so every configuration without acknowledgments
        # keeps its canonical attestation and its import_digest.
        canonical["exclusions"] = exclusions
    if speed_reference is not None:
        # Absent when not given, for the same reason: a configuration that
        # states no speed reference keeps its canonical attestation, its
        # import_digest and what its import records.
        canonical["speed_reference"] = speed_reference
    return canonical


def normalize_configuration(configuration: object) -> dict[str, Any]:
    """Return the canonical form of an import configuration.

    Pure function. Idempotent: the canonical form normalizes to itself.

    Args:
        configuration: A mapping in the shape of the module docstring.

    Returns:
        ``{"schema", "interpretation", "attestation"}``, each canonical.

    Raises:
        ConfigurationError: Every problem of the interpretation (paths under
            ``interpretation.``) and of the attestation, in one message: an
            unknown key, a missing required value, a basis outside the
            vocabulary or without the citation it requires, an import profile
            basis (not offered in this version), a field path outside the
            grammar or naming a value the interpretation does not hold, an
            override on a field that takes none or without a reason, a
            speed reference without a ``defaults.rpm``, with a source outside
            :data:`SPEED_SOURCES`, with an accuracy that is not a decimal
            string above 0 and at most :data:`MAX_SPEED_ACCURACY_PCT`, or
            that calls a speed accepted from the point declaration anything
            but ``nominal`` (validation extends this to a speed accepted from
            an earlier import), and free text the measurement contract's
            single rule refuses.
    """
    problems = _Problems()
    if not isinstance(configuration, Mapping):
        problems.add(
            "configuration",
            f"is {_shown(configuration)}: pass an object with the keys "
            f"{list(_CONFIGURATION_FIELDS)}",
        )
        raise problems.refusal()
    for key in configuration:
        if key not in _CONFIGURATION_FIELDS:
            problems.add(
                "configuration",
                f"has the unknown key {_shown(key)}: the allowed keys are "
                f"{list(_CONFIGURATION_FIELDS)}",
                kind="unknown_key",
            )
    schema = configuration.get("schema")
    if schema is None:
        problems.add("schema", "is required", kind="missing")
    elif schema != CONFIGURATION_SCHEMA:
        problems.add(
            "schema",
            f"{_shown(schema)} is not {CONFIGURATION_SCHEMA!r}, the only schema "
            f"this version reads",
        )
    interpretation: Optional[dict[str, Any]] = None
    if configuration.get("interpretation") is None:
        problems.add("interpretation", "is required", kind="missing")
    else:
        try:
            interpretation = normalize_interpretation(configuration["interpretation"])
        except InterpretationError as exc:
            for problem in exc.problems:
                problems.add(
                    f"interpretation.{problem.path}", problem.text, problem.kind
                )
    attestation = _normalize_attestation(
        configuration.get("attestation"), interpretation, problems
    )
    if problems.items:
        raise problems.refusal()
    return {
        "schema": CONFIGURATION_SCHEMA,
        "interpretation": interpretation,
        "attestation": attestation,
    }


def import_digest(
    import_id: str,
    attestation: Mapping[str, Any],
    *,
    channel: str,
    transport: Optional[str],
) -> str:
    """SHA-256 (64 hex) binding an import to what was validated.

    Covers the ``import_id`` (the file's bytes and the interpretation), the
    canonical attestation, and the confirmation channel and transport, so an
    import through another channel, or with another basis or override,
    validates again first. Canonical JSON escapes non-ASCII free text (a
    declared deviation from RFC 8785, as in the ledger).

    Raises:
        ValueError: For a malformed ``import_id``, channel or transport.
    """
    if not is_import_id(import_id):
        raise ValueError("import_id must be 64 lowercase hexadecimal characters.")
    payload = {
        "domain": _DIGEST_DOMAIN,
        "import_id": import_id,
        "attestation": dict(attestation),
        "channel": check_channel(channel),
        "transport": check_transport(transport),
    }
    canonical_json(payload)  # refuses a value that is not plain JSON
    return content_hash(payload)
