"""Tests for the speed reference of a signal import.

An import configuration may state where its shaft speed (``defaults.rpm``)
comes from and how accurate it is, in ``attestation.speed_reference``. The
import stores what is stated and shows it with the stored signal; it never
guesses a value, never changes the speed, and no diagnosis reads it.

Files are synthesized into a sandboxed data directory and go through the real
path gate, strict decoder and validation. The reference values pinned below
were computed by the code as it was before the block existed: a configuration
without the block must keep them.
"""

import copy
import hashlib
import inspect
from pathlib import Path
from typing import Any, Optional

import import_corpus as corpus
import numpy as np
import pytest
from mcp import Client

from predictive_maintenance_mcp import config
from predictive_maintenance_mcp.asset_ledger.store import (
    EVENT_MEASUREMENT_POINT_DECLARED,
    LedgerStore,
    LedgerWriteError,
    make_event,
)
from predictive_maintenance_mcp.canonical_json import canonical_json, content_hash
from predictive_maintenance_mcp.mcp_tools import acquisition_tools
from predictive_maintenance_mcp.mcp_tools.import_tools import _record_view
from predictive_maintenance_mcp.signal_acquisition.repository import (
    DecodedChannel,
    SignalRepository,
    get_repository,
)
from predictive_maintenance_mcp.signal_import import (
    ConfigurationError,
    ImportRefused,
    SignalImportService,
    normalize_configuration,
    validate_import,
)
from predictive_maintenance_mcp.signal_import.attestation import SPEED_SOURCES
from predictive_maintenance_mcp.signal_import.records import ImportRecordStore
from predictive_maintenance_mcp.signal_import.service import _same_channel
from predictive_maintenance_mcp.signal_import.validation import (
    _history as history_module,
)

RATE = 25600
RPM = "1480"
ASSET = "P-101"
POINT = "motor_de_h"
ACQUIRED = "2026-08-20T11:42:00+00:00"

# What the code computed for `configuration()` and `speed_file()` before the
# speed reference existed.
REFERENCE_IMPORT_ID = "9c717ef5b6fa00941fda4bd8e96c3077695ae8c48b96d003f6f5f715d80e098f"
REFERENCE_DIGEST = "3599d78a8b8afe8446f6744b2329e79b84e51b1297a9e18afcff879972b53081"
REFERENCE_DIGEST_MCP = (
    "bc27cfc1bd290daefd14be78e0356f49919189f52e8457da38cdf29aba77f35b"
)
REFERENCE_ATTESTATION = (
    '{"bases":{"channels[1].unit":{"basis":"user_stated","column":null,'
    '"declaration_version":null,"import_id":null,"line":null},"defaults.rpm":'
    '{"basis":"user_stated","column":null,"declaration_version":null,'
    '"import_id":null,"line":null},"time_base":{"basis":"user_stated",'
    '"column":null,"declaration_version":null,"import_id":null,"line":null}},'
    '"declared_by":null,"overrides":{},"schema":"pmm-import-attestation/1"}'
)
REFERENCE_CONFIGURATION_HASH = (
    "974afa199c816cc624eaef30db3a3be9539217e747cd33e1111f8f9b8817b7b1"
)
REFERENCE_PROVENANCE_HASH = (
    "293250a27d6dda9643d0c2ec170592dd20136bfff0ef028e36cc7516ae02aaad"
)
REFERENCE_ATTESTATION_EVENT_HASH = (
    "22723ff9be8d6b4ab39afbca2b8b0ac313de2a68df8635854ca4e88a1be64dd4"
)
REFERENCE_OUTCOME_EVENT_HASH = (
    "528d37eb053b5ed8258c0fdfd9f2c054e3a76f6cdf128752a5d83ec62f47406c"
)
REFERENCE_SPEED_STATEMENT = "The shaft speed is 1480 rpm, as stated."

MEASURED = {"source": "measured", "accuracy_pct": "0.5"}
SHOWN_MEASURED = {"rpm": RPM, "source": "measured", "accuracy_pct": "0.5"}
NOT_VERIFIED = (
    " The import records this statement as given: the server does not verify it, "
    "it does not change the speed, and no diagnosis reads it yet."
)
RESTATED_NOTICE = (
    "This interpretation was imported before, and its import record or its "
    "stored channels carried another stated source or accuracy of the shaft "
    "speed, or none. The record and the stored channels carry what this "
    "configuration states."
)
WITHDRAWN_NOTICE = (
    "This interpretation was imported before, and its import record or its "
    "stored channels carried a stated source of the shaft speed. This "
    "configuration states none, and neither the record nor the stored channels "
    "carry one."
)
UPDATED_NOTICE = (
    "This interpretation was imported before with another result, or none, of the "
    "check for rows left out of the data range; its stored channels and its import "
    "record now carry the current result."
)
CALLER_ASSERTED_SENTENCE = (
    " The caller_asserted flag changed with it, from false to true: the "
    "statement shown now is caller-asserted."
)
REMEDY = " Correct every listed field and validate the configuration again."
DECIMAL_HELP = (
    'pass a decimal string such as "25600" or "10.2" (numbers are kept as '
    "strings, so an identity never depends on how a float prints)"
)
NOT_PLAIN = (
    "is not a plain decimal number (digits, one optional '.', an optional "
    "exponent such as 'e4'; no spaces, no thousands separators, no NaN or "
    "Infinity): " + DECIMAL_HELP
)
NO_SPEED = (
    "attestation.speed_reference describes a shaft speed, but the "
    "interpretation sets no defaults.rpm: set defaults.rpm to the speed it "
    "describes, or remove speed_reference"
)
SCHEMA_DESCRIPTION = (
    "What the user states about the shaft speed in defaults.rpm: where it comes "
    "from and, optionally, how accurate it is. source is 'measured' (measured "
    "during this recording), 'nominal' (the machine's nominal speed) or "
    "'estimated'. accuracy_pct is the stated uncertainty of that speed: plus or "
    'minus that many percent of its value, so "0.5" means the speed is stated to '
    "be within 0.5 percent of defaults.rpm. It is a decimal string above 0 and at "
    "most 100, and it has no default. Allowed only when defaults.rpm is set. A "
    "speed accepted from the measurement point's declaration, directly or through "
    "an earlier import that took it from there, can only be 'nominal'. The server "
    "records this statement as given and does not verify it; it shows it with the "
    "stored signal and the import record. It never guesses either value and never "
    "changes the speed, and no diagnosis reads them yet. Never send a source or "
    "an accuracy the user did not give."
)
NOMINAL_REMEDY = (
    " State 'nominal', or state the speed itself with the basis 'user_stated' "
    "for 'defaults.rpm'."
)


def rows(count: int) -> list[str]:
    return [f"{row / RATE:.6f},{corpus.sample(row, 0):.6f}" for row in range(count)]


def interpretation(rpm: Optional[str] = RPM) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema": "pmm-text-import/1",
        "dialect": {
            "encoding": "utf-8",
            "delimiter": ",",
            "decimal": ".",
            "header_line": 1,
        },
        "data_lines": {"first": 2},
        "time_base": {"source": "stated", "sampling_rate_hz": "25600"},
        "time_columns": [{"column": 0, "time_unit": "s"}],
        "channels": [
            {"column": 1, "role": "vibration", "quantity": "acceleration", "unit": "g"}
        ],
    }
    if rpm is not None:
        base["defaults"] = {"rpm": rpm}
    return base


def configuration(
    speed_reference: Any = None, *, rpm: Optional[str] = RPM
) -> dict[str, Any]:
    """The reference configuration; with *speed_reference*, the same one plus
    the block."""
    bases: dict[str, Any] = {
        "time_base": {"basis": "user_stated"},
        "channels[1].unit": {"basis": "user_stated"},
    }
    if rpm is not None:
        bases["defaults.rpm"] = {"basis": "user_stated"}
    attestation: dict[str, Any] = {"bases": bases, "overrides": {}}
    if speed_reference is not None:
        attestation["speed_reference"] = speed_reference
    return {
        "schema": "pmm-text-import-config/1",
        "interpretation": interpretation(rpm),
        "attestation": attestation,
    }


def bound_configuration(speed_reference: Any, *, rpm: str = RPM) -> dict[str, Any]:
    """The reference configuration with its channel bound to a measurement
    point of an asset, so the import also records it in the asset ledger."""
    conf = configuration(speed_reference, rpm=rpm)
    conf["interpretation"]["defaults"].update(asset_id=ASSET, acquired_at=ACQUIRED)
    conf["interpretation"]["channels"][0]["binding"] = {
        "measurement_point_id": POINT,
        "direction": "horizontal",
    }
    conf["attestation"]["bases"].update(
        {
            "defaults.acquired_at": {"basis": "user_stated"},
            "channels[1].binding": {"basis": "user_stated"},
        }
    )
    return conf


def point_configuration(source: str) -> dict[str, Any]:
    """A bound channel whose speed is accepted from its measurement point's
    declaration (nominal speed 1490 rpm, version 1)."""
    conf = bound_configuration({"source": source}, rpm="1490")
    conf["attestation"]["bases"]["defaults.rpm"] = {
        "basis": "user_accepted_point_value",
        "declaration_version": 1,
    }
    return conf


def declare_point() -> None:
    """Declare the measurement point `point_configuration` binds, version 1,
    with the nominal speed 1490 rpm."""
    LedgerStore(config.get_ledger_dir()).append(
        ASSET,
        make_event(
            EVENT_MEASUREMENT_POINT_DECLARED,
            ASSET,
            {
                "measurement_point_id": POINT,
                "declaration_version": 1,
                "expected_signal_unit": "g",
                "expected_direction": "horizontal",
                "nominal_rpm": 1490.0,
                "changed": [],
            },
        ),
    )


def refusal(conf: dict[str, Any]) -> str:
    with pytest.raises(ConfigurationError) as refused:
        normalize_configuration(conf)
    return str(refused.value)


def one_problem(text: str) -> str:
    return f"Invalid import configuration: {text}.{REMEDY}"


@pytest.fixture
def write(sandbox_data_dir):
    def _write(name: str, data: bytes) -> Path:
        path = sandbox_data_dir / name
        path.write_bytes(data)
        return path

    return _write


@pytest.fixture
def repo():
    return SignalRepository()


@pytest.fixture
def service(repo):
    return SignalImportService(repo)


def speed_file(write) -> Path:
    return write("speed.csv", corpus.lines_to_bytes(["time [s],acc [g]"] + rows(400)))


def ready(path: Path, conf: dict[str, Any], **kwargs: Any):
    result = validate_import(str(path), conf, channel="python_api", **kwargs)
    assert result.outcome == "ready", [i.message for i in result.issues]
    return result


def run(service, path: Path, conf: dict[str, Any], **kwargs: Any):
    result = ready(path, conf)
    return service.import_(
        str(path),
        conf,
        result.import_digest,
        channel="python_api",
        transport=None,
        **kwargs,
    )


def run_as_tool_caller(service, path: Path, conf: dict[str, Any], **kwargs: Any):
    """The import as the MCP adapter runs it: through the channel whose
    confirmations are recorded as caller-asserted."""
    validated = validate_import(
        str(path), conf, channel="mcp_tool_argument", transport="stdio"
    )
    assert validated.outcome == "ready", [i.message for i in validated.issues]
    return service.import_(
        str(path),
        conf,
        validated.import_digest,
        channel="mcp_tool_argument",
        transport="stdio",
        **kwargs,
    )


def kinds(record) -> list[str]:
    return [event.kind for event in record.events]


def events(record, kind: str) -> list[dict[str, Any]]:
    return [event.payload for event in record.events if event.kind == kind]


def speed_statement(result) -> str:
    (statement,) = [s for s in result.statements if s.field == "defaults.rpm"]
    return statement.text


def shown(repo, outcome) -> Any:
    info = repo.get_signal_info(outcome.channels[0].signal_id)
    return info["import_provenance"].get("speed_reference")


# ---------------------------------------------------------------------------
# The canonical form: absent when not given, so nothing recorded changes
# ---------------------------------------------------------------------------


class TestCanonicalForm:
    def test_without_the_block_the_canonical_form_is_the_reference(self):
        canonical = normalize_configuration(configuration())
        assert "speed_reference" not in canonical["attestation"]
        assert canonical_json(canonical["attestation"]) == REFERENCE_ATTESTATION
        assert content_hash(canonical) == REFERENCE_CONFIGURATION_HASH

    def test_an_explicit_null_is_the_absent_block(self):
        conf = configuration()
        conf["attestation"]["speed_reference"] = None
        canonical = normalize_configuration(conf)
        assert canonical_json(canonical["attestation"]) == REFERENCE_ATTESTATION

    def test_the_block_is_normalized_and_normalizes_to_itself(self):
        canonical = normalize_configuration(
            configuration({"source": "measured", "accuracy_pct": "0.50"})
        )
        assert canonical["attestation"]["speed_reference"] == MEASURED
        assert normalize_configuration(canonical) == canonical
        without = copy.deepcopy(canonical)
        del without["attestation"]["speed_reference"]
        assert canonical_json(without["attestation"]) == REFERENCE_ATTESTATION

    @pytest.mark.parametrize("source", SPEED_SOURCES)
    def test_each_source_is_accepted_without_an_accuracy(self, source):
        canonical = normalize_configuration(configuration({"source": source}))
        assert canonical["attestation"]["speed_reference"] == {
            "source": source,
            "accuracy_pct": None,
        }

    def test_the_sources_are_the_three_the_guide_names(self):
        assert SPEED_SOURCES == ("measured", "nominal", "estimated")

    @pytest.mark.parametrize(
        "given,canonical",
        [("100", "100"), ("1e-3", "0.001"), ("2.50", "2.5"), ("+5", "5")],
    )
    def test_an_accuracy_above_zero_up_to_100_is_kept_as_a_decimal_string(
        self, given, canonical
    ):
        conf = configuration({"source": "estimated", "accuracy_pct": given})
        block = normalize_configuration(conf)["attestation"]["speed_reference"]
        assert block == {"source": "estimated", "accuracy_pct": canonical}

    def test_the_interpretation_and_its_speed_are_untouched(self):
        plain = normalize_configuration(configuration())
        stated = normalize_configuration(configuration(MEASURED))
        assert stated["interpretation"] == plain["interpretation"]
        assert stated["interpretation"]["defaults"]["rpm"] == RPM


class TestRefusals:
    @pytest.mark.parametrize(
        "source,shown_as",
        [
            ("tachometer", "'tachometer'"),
            ("Measured", "'Measured'"),
            ("", "''"),
            (1, "1"),
            (["measured"], "a list"),
        ],
    )
    def test_a_source_outside_the_three_is_refused_naming_them(self, source, shown_as):
        assert refusal(configuration({"source": source})) == one_problem(
            f"attestation.speed_reference.source {shown_as} is not one of "
            f"['measured', 'nominal', 'estimated']: state whether the speed was "
            f"measured during this recording, is the machine's nominal speed, or "
            f"is an estimate"
        )

    @pytest.mark.parametrize("block", [{}, {"accuracy_pct": "0.5"}, {"source": None}])
    def test_a_block_without_a_source_is_refused(self, block):
        assert refusal(configuration(block)) == one_problem(
            "attestation.speed_reference.source is required: state 'measured', "
            "'nominal' or 'estimated'"
        )

    @pytest.mark.parametrize(
        "accuracy,text",
        [
            (
                0.5,
                "is refused: speed_reference.accuracy_pct is a JSON number: "
                + DECIMAL_HELP,
            ),
            (
                5,
                "is refused: speed_reference.accuracy_pct is a JSON number: "
                + DECIMAL_HELP,
            ),
            (
                True,
                'is a boolean: pass a decimal string such as "0.5", or leave '
                "accuracy_pct out to state no accuracy",
            ),
            (
                False,
                'is a boolean: pass a decimal string such as "0.5", or leave '
                "accuracy_pct out to state no accuracy",
            ),
            ("0", "'0' must be greater than zero"),
            ("0.000", "'0' must be greater than zero"),
            ("-1", "'-1' must be greater than zero"),
            (
                "100.1",
                "'100.1' is over 100: state the uncertainty of the shaft speed as "
                "plus or minus a percentage of its value, above 0 and at most 100",
            ),
            (
                "1e30",
                "'1000000000000000000000000000000' is over 100: state the "
                "uncertainty of the shaft speed as plus or minus a percentage of "
                "its value, above 0 and at most 100",
            ),
        ],
    )
    def test_an_accuracy_that_is_not_a_percentage_above_zero_is_refused(
        self, accuracy, text
    ):
        conf = configuration({"source": "measured", "accuracy_pct": accuracy})
        assert refusal(conf) == one_problem(
            f"attestation.speed_reference.accuracy_pct {text}"
        )

    @pytest.mark.parametrize(
        "accuracy,text",
        [
            ("abc", f"'abc' {NOT_PLAIN}"),
            ("NaN", f"'NaN' {NOT_PLAIN}"),
            ("Infinity", f"'Infinity' {NOT_PLAIN}"),
            ("-inf", f"'-inf' {NOT_PLAIN}"),
            ("0,5", f"'0,5' {NOT_PLAIN}"),
            ("1 %", f"'1 %' {NOT_PLAIN}"),
            ("", f"'' {NOT_PLAIN}"),
            (
                "1e31",
                "'1e31' is out of range: its magnitude must lie between 1e-30 and "
                "1e30",
            ),
        ],
    )
    def test_an_accuracy_that_is_not_a_finite_decimal_is_refused(self, accuracy, text):
        conf = configuration({"source": "measured", "accuracy_pct": accuracy})
        assert refusal(conf) == one_problem(
            f"attestation.speed_reference.accuracy_pct is refused: "
            f"speed_reference.accuracy_pct {text}"
        )

    def test_an_unknown_key_is_refused(self):
        conf = configuration({"source": "measured", "tolerance": "1"})
        assert refusal(conf) == one_problem(
            "attestation.speed_reference has the unknown key 'tolerance': the "
            "allowed keys are ['source', 'accuracy_pct']"
        )

    @pytest.mark.parametrize("block,shown_as", [("measured", "'measured'"), (5, "5")])
    def test_a_block_that_is_not_an_object_is_refused(self, block, shown_as):
        assert refusal(configuration(block)) == one_problem(
            f"attestation.speed_reference is {shown_as}: pass an object with the "
            f"keys ['source', 'accuracy_pct']"
        )

    def test_a_block_without_a_speed_is_refused(self):
        assert refusal(configuration(MEASURED, rpm=None)) == one_problem(NO_SPEED)

    def test_a_null_speed_is_no_speed(self):
        conf = configuration({"source": "nominal"}, rpm=None)
        conf["interpretation"]["defaults"] = {"rpm": None}
        assert refusal(conf) == one_problem(NO_SPEED)

    @pytest.mark.parametrize("source", ["measured", "estimated"])
    def test_a_point_nominal_speed_is_never_measured_or_estimated(self, source):
        assert refusal(point_configuration(source)) == one_problem(
            f"attestation.speed_reference.source '{source}' cannot describe a "
            f"speed accepted from the measurement point's declaration, which "
            f"holds the point's nominal speed: state 'nominal', or state the "
            f"speed itself with the basis 'user_stated' for 'defaults.rpm'"
        )

    def test_a_point_nominal_speed_called_nominal_is_accepted(self):
        canonical = normalize_configuration(point_configuration("nominal"))
        assert canonical["attestation"]["speed_reference"] == {
            "source": "nominal",
            "accuracy_pct": None,
        }

    def test_every_problem_of_the_block_is_in_one_message(self):
        message = refusal(
            configuration({"source": "guess", "accuracy_pct": "0"}, rpm=None)
        )
        assert message == (
            f"Invalid import configuration: {NO_SPEED}; "
            "attestation.speed_reference.source 'guess' is not one of "
            "['measured', 'nominal', 'estimated']: state whether the speed was "
            "measured during this recording, is the machine's nominal speed, or "
            "is an estimate; attestation.speed_reference.accuracy_pct '0' must be "
            f"greater than zero.{REMEDY}"
        )


# ---------------------------------------------------------------------------
# Validation: the identity is untouched, the digest binds the block
# ---------------------------------------------------------------------------


class TestValidation:
    def test_without_the_block_import_id_and_digest_are_the_reference(self, write):
        path = speed_file(write)
        result = ready(path, configuration())
        assert result.import_id == REFERENCE_IMPORT_ID
        assert result.import_digest == REFERENCE_DIGEST
        assert speed_statement(result) == REFERENCE_SPEED_STATEMENT
        over_mcp = validate_import(
            str(path), configuration(), channel="mcp_tool_argument", transport="stdio"
        )
        assert over_mcp.import_digest == REFERENCE_DIGEST_MCP

    def test_the_block_changes_the_digest_and_never_the_import_id(self, write):
        path = speed_file(write)
        result = ready(path, configuration(MEASURED))
        assert result.import_id == REFERENCE_IMPORT_ID
        assert result.import_digest != REFERENCE_DIGEST
        other = ready(path, configuration({"source": "measured", "accuracy_pct": "1"}))
        assert other.import_id == REFERENCE_IMPORT_ID
        assert other.import_digest not in (REFERENCE_DIGEST, result.import_digest)

    @pytest.mark.parametrize(
        "block,sentence",
        [
            (
                MEASURED,
                " The configuration states that this speed was measured during "
                "this recording, with an uncertainty of plus or minus 0.5 % of its "
                "value.",
            ),
            (
                {"source": "nominal"},
                " The configuration states that this speed is the machine's "
                "nominal speed, and states no uncertainty for it.",
            ),
            (
                {"source": "estimated", "accuracy_pct": "10"},
                " The configuration states that this speed is an estimate, with "
                "an uncertainty of plus or minus 10 % of its value.",
            ),
        ],
    )
    def test_the_speed_statement_says_what_is_stated_and_what_it_is_not(
        self, write, block, sentence
    ):
        result = ready(speed_file(write), configuration(block))
        assert speed_statement(result) == (
            REFERENCE_SPEED_STATEMENT + sentence + NOT_VERIFIED
        )

    def test_a_point_nominal_speed_validates_as_nominal_only(self, write, ledger_dir):
        path = speed_file(write)
        declare_point()
        accepted = ready(path, point_configuration("nominal"))
        assert speed_statement(accepted) == (
            "The shaft speed is 1490 rpm, accepted from the measurement point's "
            "declaration (point declaration version 1). The configuration states "
            "that this speed is the machine's nominal speed, and states no "
            "uncertainty for it." + NOT_VERIFIED
        )
        with pytest.raises(ConfigurationError) as refused:
            validate_import(
                str(path), point_configuration("measured"), channel="python_api"
            )
        assert str(refused.value) == one_problem(
            "attestation.speed_reference.source 'measured' cannot describe a "
            "speed accepted from the measurement point's declaration, which "
            "holds the point's nominal speed: state 'nominal', or state the "
            "speed itself with the basis 'user_stated' for 'defaults.rpm'"
        )


# ---------------------------------------------------------------------------
# A speed accepted from an earlier import comes from where that import took it
# ---------------------------------------------------------------------------


def citing(conf: dict[str, Any], import_id: str, source: str) -> dict[str, Any]:
    """*conf* with its speed accepted from the earlier import *import_id* and
    the source *source* stated for it."""
    cited = copy.deepcopy(conf)
    cited["attestation"]["bases"]["defaults.rpm"] = {
        "basis": "user_accepted_prior_value",
        "import_id": import_id,
    }
    cited["attestation"]["speed_reference"] = {"source": source}
    return cited


def speed_issues(result) -> list[tuple[str, str, Optional[str], str]]:
    return [
        (issue.code, issue.effect, issue.field, issue.message)
        for issue in result.issues
        if issue.message.startswith("The speed reference")
    ]


def point_origin_issue(source: str, import_id: str) -> tuple[str, str, str, str]:
    return (
        "basis_mismatch",
        "invalid",
        "defaults.rpm",
        f"The speed reference states the source '{source}', but the shaft speed "
        f"is accepted from an earlier import (import {import_id[:12]}) that took "
        f"it from a measurement point's declaration, which holds the point's "
        f"nominal speed.{NOMINAL_REMEDY}",
    )


def unknown_origin_issue(source: str, import_id: str) -> tuple[str, str, str, str]:
    return (
        "basis_mismatch",
        "invalid",
        "defaults.rpm",
        f"The speed reference states the source '{source}', but the shaft speed "
        f"is accepted from an earlier import (import {import_id[:12]}), and the "
        f"import records read in this validation do not show where that import "
        f"took it, so it may be a measurement point's nominal speed."
        f"{NOMINAL_REMEDY}",
    )


class TestSpeedOrigin:
    @pytest.mark.parametrize("source", ["measured", "estimated"])
    def test_a_point_speed_cited_through_its_import_is_still_nominal_only(
        self, write, service, ledger_dir, source
    ):
        """The speed is imported once from the point declaration as nominal.
        Citing that import for the same speed does not make it anything else."""
        path = speed_file(write)
        declare_point()
        first = run(service, path, point_configuration("nominal"))
        again = citing(point_configuration("nominal"), first.import_id, source)
        result = validate_import(str(path), again, channel="python_api")
        assert result.import_id == first.import_id
        assert result.outcome == "invalid"
        assert result.import_digest is None
        assert speed_issues(result) == [point_origin_issue(source, first.import_id)]
        with pytest.raises(ImportRefused) as refused:
            service.import_(
                str(path), again, "0" * 64, channel="python_api", transport=None
            )
        assert refused.value.code == "validate_again"

    def test_the_cited_point_speed_called_nominal_is_accepted(
        self, write, repo, service, ledger_dir
    ):
        path = speed_file(write)
        declare_point()
        first = run(service, path, point_configuration("nominal"))
        again = citing(point_configuration("nominal"), first.import_id, "nominal")
        assert speed_issues(ready(path, again)) == []
        assert run(service, path, again).notices == []
        assert shown(repo, first) == {
            "rpm": "1490",
            "source": "nominal",
            "accuracy_pct": None,
        }

    def test_the_origin_is_followed_through_a_chain_of_citations(
        self, write, service, ledger_dir
    ):
        """A second interpretation of the same bytes takes the speed from the
        first import, and a configuration cites the second one."""
        path = speed_file(write)
        declare_point()
        first = run(service, path, point_configuration("nominal"))
        second_conf = citing(configuration(rpm="1490"), first.import_id, "nominal")
        second = run(service, path, second_conf, signal_id_prefix="second")
        assert second.import_id != first.import_id
        third = citing(configuration(rpm="1490"), second.import_id, "measured")
        result = validate_import(str(path), third, channel="python_api")
        assert result.outcome == "invalid"
        assert speed_issues(result) == [
            point_origin_issue("measured", second.import_id)
        ]

    def test_a_stated_speed_cited_through_its_import_takes_any_source(
        self, write, repo, service
    ):
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        again = citing(configuration(), first.import_id, "estimated")
        assert speed_issues(ready(path, again)) == []
        run(service, path, again)
        assert shown(repo, first) == {
            "rpm": RPM,
            "source": "estimated",
            "accuracy_pct": None,
        }

    def test_one_confirmation_from_a_point_is_enough_to_keep_it_nominal(
        self, write, service, ledger_dir
    ):
        """The cited import holds two confirmations of the same speed: one
        states it, one takes it from the point declaration. A citation names
        the import, not one confirmation, so the stricter one decides."""
        path = speed_file(write)
        declare_point()
        stated = bound_configuration({"source": "measured"}, rpm="1490")
        first = run(service, path, stated)
        run(service, path, point_configuration("nominal"))
        again = citing(point_configuration("nominal"), first.import_id, "measured")
        result = validate_import(str(path), again, channel="python_api")
        assert speed_issues(result) == [point_origin_issue("measured", first.import_id)]

    @pytest.mark.parametrize(
        "damage",
        [
            pytest.param(b'{"not": "an event"}\n', id="a line that is no event"),
            pytest.param(b'{"schema": "pmm-import-rec', id="a torn last line"),
        ],
    )
    def test_an_origin_the_records_do_not_show_is_refused_not_accepted(
        self, write, service, damage
    ):
        """A later line of the cited record cannot be read, or its last line
        was never finished, so one of its confirmations may be missing: where
        its speed comes from is not established."""
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        again = citing(configuration(), first.import_id, "measured")
        assert speed_issues(ready(path, again)) == []
        record = config.get_import_dir() / "records" / f"{first.import_id}.jsonl"
        with open(record, "ab") as handle:
            handle.write(damage)
        result = validate_import(str(path), again, channel="python_api")
        assert result.outcome == "invalid"
        assert speed_issues(result) == [
            unknown_origin_issue("measured", first.import_id)
        ]
        nominal = citing(configuration(), first.import_id, "nominal")
        assert speed_issues(ready(path, nominal)) == []

    def test_a_citation_of_no_recorded_import_is_refused(self, write):
        path = speed_file(write)
        again = citing(configuration(), "ab" * 32, "measured")
        result = validate_import(str(path), again, channel="python_api")
        assert result.outcome == "invalid"
        assert speed_issues(result) == [unknown_origin_issue("measured", "ab" * 32)]

    @pytest.mark.parametrize("found", ["when the records are sized", "while reading"])
    def test_records_not_read_in_full_are_refused_not_accepted(
        self, write, service, monkeypatch, found
    ):
        """One record of these bytes holds more than a validation reads per
        file, so the records are not compared at all: where the cited import
        took its speed is not established, although that import's own record
        was within the bound and, in the second case, already read."""
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        other_conf = configuration(MEASURED)
        other_conf["interpretation"]["defaults"]["operating_state"] = "steady"
        other_conf["attestation"]["bases"]["defaults.operating_state"] = {
            "basis": "user_stated"
        }
        second = run(service, path, other_conf, signal_id_prefix="second")
        cited, larger = sorted([first.import_id, second.import_id])
        again = citing(
            other_conf if cited == second.import_id else configuration(),
            cited,
            "measured",
        )
        assert speed_issues(ready(path, again)) == []

        records = config.get_import_dir() / "records"
        with open(records / f"{larger}.jsonl", "ab") as handle:
            handle.write(b" " * 4096 + b"\n")
        limit = (records / f"{cited}.jsonl").stat().st_size
        assert (records / f"{larger}.jsonl").stat().st_size > limit
        monkeypatch.setattr(history_module, "HISTORY_FILE_BYTES_LIMIT", limit)
        if found == "while reading":
            # The directory was sized before the larger record grew.
            entries = history_module._file_entries
            monkeypatch.setattr(
                history_module,
                "_file_entries",
                lambda directory, names: [
                    (name, 1, regular) for name, _, regular in entries(directory, names)
                ],
            )
        result = validate_import(str(path), again, channel="python_api")
        assert result.outcome == "invalid"
        assert result.import_digest is None
        assert speed_issues(result) == [unknown_origin_issue("measured", cited)]
        (incomplete,) = [i for i in result.issues if i.code == "history_incomplete"]
        assert incomplete.message.startswith(
            f"The import record {larger[:12]} holds more than the {limit} bytes one "
            f"validation reads per file, so earlier imports of these bytes were "
            f"not compared."
        )

    @pytest.mark.parametrize("origin", ["stated", "a point declaration"])
    def test_a_record_that_cites_itself_is_followed_once(
        self, write, service, ledger_dir, origin
    ):
        """The same interpretation is imported twice: first with its speed
        stated or taken from the point, then with the speed accepted from
        that import, which is the record itself. Its citation of itself adds
        nothing and ends there; the first confirmation decides."""
        path = speed_file(write)
        declare_point()
        base = (
            bound_configuration({"source": "nominal"}, rpm="1490")
            if origin == "stated"
            else point_configuration("nominal")
        )
        first = run(service, path, base)
        again = run(service, path, citing(base, first.import_id, "nominal"))
        assert again.import_id == first.import_id
        bases = [
            attested["attestation"]["bases"]["defaults.rpm"]
            for attested in events(service.get_import(first.import_id), "attestation")
        ]
        assert [entry["basis"] for entry in bases] == [
            "user_stated" if origin == "stated" else "user_accepted_point_value",
            "user_accepted_prior_value",
        ]
        assert bases[1]["import_id"] == first.import_id
        result = validate_import(
            str(path), citing(base, first.import_id, "measured"), channel="python_api"
        )
        assert speed_issues(result) == (
            []
            if origin == "stated"
            else [point_origin_issue("measured", first.import_id)]
        )
        assert result.outcome == ("ready" if origin == "stated" else "invalid")

    def test_citations_that_only_lead_back_to_each_other_are_refused(self, write):
        """A record whose only confirmation accepts the speed from the record
        itself: the server never writes one, and following it ends without an
        origin, so the source is refused."""
        path = speed_file(write)
        conf = citing(configuration(), REFERENCE_IMPORT_ID, "measured")
        canonical = normalize_configuration(conf)
        data = path.read_bytes()
        store = ImportRecordStore(config.get_import_dir())
        written = store.write_interpretation(
            hashlib.sha256(data).hexdigest(), len(data), canonical["interpretation"]
        )
        assert written.import_id == REFERENCE_IMPORT_ID
        store.append_event(
            written.import_id, "attestation", {"attestation": canonical["attestation"]}
        )
        result = validate_import(str(path), conf, channel="python_api")
        assert result.outcome == "invalid"
        assert speed_issues(result) == [
            unknown_origin_issue("measured", REFERENCE_IMPORT_ID)
        ]

    @pytest.mark.parametrize("named", [None, ["not", "an", "id"], {"import": "id"}])
    def test_a_recorded_citation_that_names_no_import_is_refused(
        self, write, service, named
    ):
        """A confirmation of the cited record accepts the speed from an
        earlier import and names none (a line the server never writes): the
        origin is not established, whatever stands in place of the id."""
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        again = citing(configuration(), first.import_id, "measured")
        assert speed_issues(ready(path, again)) == []
        ImportRecordStore(config.get_import_dir()).append_event(
            first.import_id,
            "attestation",
            {
                "attestation": {
                    "bases": {
                        "defaults.rpm": {
                            "basis": "user_accepted_prior_value",
                            "import_id": named,
                        }
                    }
                }
            },
        )
        result = validate_import(str(path), again, channel="python_api")
        assert result.outcome == "invalid"
        assert speed_issues(result) == [
            unknown_origin_issue("measured", first.import_id)
        ]

    def test_a_cited_import_that_confirmed_no_speed_is_refused(self, write, service):
        """The cited import is of the same bytes and sets no shaft speed, so
        its confirmation names no basis for one: it shows no origin."""
        path = speed_file(write)
        without_speed = run(service, path, configuration(rpm=None))
        again = citing(configuration(), without_speed.import_id, "measured")
        result = validate_import(str(path), again, channel="python_api")
        assert result.import_id != without_speed.import_id
        assert result.outcome == "invalid"
        assert speed_issues(result) == [
            unknown_origin_issue("measured", without_speed.import_id)
        ]


# ---------------------------------------------------------------------------
# Import, restore and a second import with another statement
# ---------------------------------------------------------------------------


class TestImport:
    def test_without_the_block_what_is_stored_is_the_reference(
        self, write, repo, service
    ):
        outcome = run(service, speed_file(write), configuration())
        assert outcome.import_id == REFERENCE_IMPORT_ID
        assert outcome.notices == []
        provenance = repo.get_signal_info(outcome.channels[0].signal_id)[
            "import_provenance"
        ]
        assert "speed_reference" not in provenance
        assert content_hash(provenance) == REFERENCE_PROVENANCE_HASH
        record = service.get_import(outcome.import_id)
        (attested,) = events(record, "attestation")
        assert "speed_reference" not in attested["attestation"]
        assert attested["import_digest"] == REFERENCE_DIGEST
        assert content_hash(attested) == REFERENCE_ATTESTATION_EVENT_HASH
        (stored,) = events(record, "outcome")
        assert content_hash(stored) == REFERENCE_OUTCOME_EVENT_HASH
        view = _record_view(record)
        assert view.speed_reference is None
        assert [a.speed_reference for a in view.attestations] == [None]

    def test_the_block_is_stored_with_the_signal_and_the_record(
        self, write, repo, service
    ):
        outcome = run(service, speed_file(write), configuration(MEASURED))
        assert outcome.status == "imported"
        assert outcome.notices == []
        assert shown(repo, outcome) == SHOWN_MEASURED
        record = service.get_import(outcome.import_id)
        (attested,) = events(record, "attestation")
        assert attested["attestation"]["speed_reference"] == MEASURED
        (stored,) = events(record, "outcome")
        assert stored["channels"][0]["provenance"]["speed_reference"] == SHOWN_MEASURED
        assert record.interpretation["defaults"]["rpm"] == RPM
        view = _record_view(record)
        assert view.speed_reference.model_dump() == SHOWN_MEASURED
        assert [a.speed_reference.model_dump() for a in view.attestations] == [
            SHOWN_MEASURED
        ]

    def test_only_the_speed_reference_differs_from_the_reference_provenance(
        self, write, repo, service
    ):
        outcome = run(service, speed_file(write), configuration(MEASURED))
        provenance = repo.get_signal_info(outcome.channels[0].signal_id)[
            "import_provenance"
        ]
        assert provenance.pop("speed_reference") == SHOWN_MEASURED
        assert content_hash(provenance) == REFERENCE_PROVENANCE_HASH

    def test_a_repeat_with_the_same_block_writes_nothing(self, write, repo, service):
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        record = service.get_import(first.import_id)
        info = repo.get_signal_info(first.channels[0].signal_id)
        again = run(service, path, configuration(MEASURED))
        assert again.status == "already_imported"
        assert again.notices == []
        assert kinds(service.get_import(first.import_id)) == kinds(record)
        assert repo.get_signal_info(first.channels[0].signal_id) == info

    def test_restoring_an_import_keeps_the_block(self, write, repo, service):
        first = run(service, speed_file(write), configuration(MEASURED))
        recorded = repo.get_signal_info(first.channels[0].signal_id)[
            "import_provenance"
        ]
        repo.clear_all()
        restored = service.rematerialize(first.import_id)
        assert restored.status == "rematerialized"
        info = repo.get_signal_info(first.channels[0].signal_id)
        assert info["import_provenance"]["speed_reference"] == SHOWN_MEASURED
        assert info["import_provenance"] == recorded
        another_process = SignalRepository()
        SignalImportService(another_process).rematerialize(first.import_id)
        assert shown(another_process, first) == SHOWN_MEASURED

    @pytest.mark.parametrize(
        "second,expected",
        [
            (
                {"source": "measured", "accuracy_pct": "2"},
                {"rpm": RPM, "source": "measured", "accuracy_pct": "2"},
            ),
            (
                {"source": "estimated", "accuracy_pct": "0.5"},
                {"rpm": RPM, "source": "estimated", "accuracy_pct": "0.5"},
            ),
            (
                {"source": "measured"},
                {"rpm": RPM, "source": "measured", "accuracy_pct": None},
            ),
        ],
    )
    def test_a_second_import_with_another_statement_updates_the_stored_signal(
        self, write, repo, service, second, expected
    ):
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        before = kinds(service.get_import(first.import_id))
        assert shown(repo, first) == SHOWN_MEASURED
        again = run(service, path, configuration(second))
        assert again.status == "already_imported"
        assert again.import_id == first.import_id
        assert [c.signal_id for c in again.channels] == [
            c.signal_id for c in first.channels
        ]
        assert again.notices == [RESTATED_NOTICE]
        assert shown(repo, first) == expected
        assert repo.signal_count == 1
        record = service.get_import(first.import_id)
        assert kinds(record) == before + ["attestation", "outcome"]
        view = _record_view(record)
        assert view.speed_reference.model_dump() == expected
        assert [a.speed_reference.model_dump() for a in view.attestations] == [
            SHOWN_MEASURED,
            expected,
        ]

    def test_a_first_statement_reaches_a_signal_stored_without_one(
        self, write, repo, service
    ):
        path = speed_file(write)
        first = run(service, path, configuration())
        assert shown(repo, first) is None
        again = run(service, path, configuration(MEASURED))
        assert again.notices == [RESTATED_NOTICE]
        assert shown(repo, first) == SHOWN_MEASURED

    def test_a_second_import_without_the_block_withdraws_it(self, write, repo, service):
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        again = run(service, path, configuration())
        assert again.notices == [WITHDRAWN_NOTICE]
        provenance = repo.get_signal_info(first.channels[0].signal_id)[
            "import_provenance"
        ]
        assert "speed_reference" not in provenance
        assert content_hash(provenance) == REFERENCE_PROVENANCE_HASH
        assert _record_view(service.get_import(first.import_id)).speed_reference is None

    def test_returning_to_an_earlier_statement_appends_only_an_outcome(
        self, write, repo, service
    ):
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        run(service, path, configuration({"source": "estimated"}))
        before = kinds(service.get_import(first.import_id))
        back = run(service, path, configuration(MEASURED))
        assert back.notices == [RESTATED_NOTICE]
        assert shown(repo, first) == SHOWN_MEASURED
        record = service.get_import(first.import_id)
        assert kinds(record) == before + ["outcome"]
        assert _record_view(record).speed_reference.model_dump() == SHOWN_MEASURED

    def test_a_second_statement_after_eviction_is_stored_and_restored(
        self, write, repo, service
    ):
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        repo.clear_all()
        second = {"source": "nominal", "accuracy_pct": "3"}
        again = run(service, path, configuration(second))
        expected = {"rpm": RPM, **second}
        assert again.notices == [RESTATED_NOTICE]
        assert shown(repo, first) == expected
        repo.clear_all()
        service.rematerialize(first.import_id)
        assert shown(repo, first) == expected

    def test_a_store_behind_the_record_is_brought_up_to_date(
        self, write, repo, service
    ):
        """Two servers share the import records and each has its own signal
        store: the record already carries the second statement when the first
        server, whose store still shows the first, imports it."""
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        second = {"source": "estimated", "accuracy_pct": "5"}
        expected = {"rpm": RPM, **second}
        other_repo = SignalRepository()
        run(SignalImportService(other_repo), path, configuration(second))
        assert shown(other_repo, first) == expected
        record = service.get_import(first.import_id)
        assert _record_view(record).speed_reference.model_dump() == expected
        assert shown(repo, first) == SHOWN_MEASURED
        again = run(service, path, configuration(second))
        assert again.notices == [RESTATED_NOTICE]
        assert shown(repo, first) == expected
        # The record carried the statement already: it gets no new line.
        assert kinds(service.get_import(first.import_id)) == kinds(record)

    def test_the_asset_ledger_and_the_measurement_carry_nothing_of_it(
        self, write, repo, service
    ):
        path = speed_file(write)
        plain = run(service, path, bound_configuration(None))
        assert plain.channels[0].ledger_status == "recorded"
        signal_id = plain.channels[0].signal_id
        measurement = repo.get_signal_info(signal_id)["measurement"]
        ledger = {
            item.name: item.read_bytes()
            for item in sorted(config.get_ledger_dir().rglob("*"))
            if item.is_file()
        }
        stated = run(service, path, bound_configuration(MEASURED))
        assert stated.notices == [RESTATED_NOTICE]
        assert stated.channels[0].ledger_status == "already_recorded"
        info = repo.get_signal_info(signal_id)
        assert info["import_provenance"]["speed_reference"] == SHOWN_MEASURED
        assert info["measurement"] == measurement
        assert info["measurement"]["rpm"] == 1480.0
        assert "speed_reference" not in info["measurement"]
        after = {
            item.name: item.read_bytes()
            for item in sorted(config.get_ledger_dir().rglob("*"))
            if item.is_file()
        }
        assert after == ledger
        assert all(b"speed_reference" not in data for data in after.values())

    def test_a_taken_id_refuses_the_second_import(self, write, repo, service):
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        signal_id = first.channels[0].signal_id
        repo.load_signal(str(other_file(write)), signal_id=signal_id, overwrite=True)
        with pytest.raises(ImportRefused) as refused:
            run(service, path, configuration({"source": "estimated"}))
        assert refused.value.code == "signal_id_taken"
        assert repo.get_signal_info(signal_id)["import_provenance"] is None


def other_file(write) -> Path:
    """A plain one-column file that `load_signal` reads."""
    return write(
        "other.csv",
        corpus.lines_to_bytes([f"{corpus.sample(r, 5):.6f}" for r in range(300)]),
    )


def after_materializing(monkeypatch, service, action) -> None:
    """Run *action* once, right after *service* has stored its channels and
    before it brings their speed statements up to date: the moment another
    caller can take a signal id the import has just found to be its own."""
    materialize = service._materialize

    def materialize_then_act(*args: Any, **kwargs: Any):
        stored = materialize(*args, **kwargs)
        action()
        return stored

    monkeypatch.setattr(service, "_materialize", materialize_then_act)


class _LockWithReleaseHook:
    """The store's lock, with one action run right after its next release:
    what another thread does when it is the next to get the lock."""

    def __init__(self, lock: Any) -> None:
        self._lock = lock
        self.after_release: Any = None

    def __enter__(self) -> Any:
        return self._lock.__enter__()

    def __exit__(self, *exc: Any) -> Any:
        result = self._lock.__exit__(*exc)
        action, self.after_release = self.after_release, None
        if action is not None:
            action()
        return result


class TestUpdateOfAStoredSignal:
    """A second import with another statement updates a signal the store
    already holds: the statement and what goes with it (the basis recorded
    for the speed, and the caller-asserted flag when the statement is
    caller-asserted), and nothing else."""

    def test_an_update_changes_the_statement_and_what_goes_with_it_only(
        self, write, repo, service
    ):
        """The second configuration comes from another location of the same
        bytes, through another confirmation channel and with another
        declared_by: none of it reaches the stored signal, except that the
        statement it shows now is caller-asserted."""
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        signal_id = first.channels[0].signal_id
        before = repo.get_signal_info(signal_id)
        samples = np.array(repo.get_signal(signal_id))
        moved = write("moved.csv", path.read_bytes())
        second = configuration({"source": "estimated", "accuracy_pct": "5"})
        second["attestation"]["declared_by"] = "J. Engineer"
        expected_block = {"rpm": RPM, "source": "estimated", "accuracy_pct": "5"}
        validated = validate_import(
            str(moved), second, channel="mcp_tool_argument", transport="stdio"
        )
        assert validated.outcome == "ready"
        again = service.import_(
            str(moved),
            second,
            validated.import_digest,
            channel="mcp_tool_argument",
            transport="stdio",
        )
        assert again.status == "already_imported"
        assert again.notices == [RESTATED_NOTICE + CALLER_ASSERTED_SENTENCE]
        after = repo.get_signal_info(signal_id)
        assert before["import_provenance"]["caller_asserted"] is False
        expected = copy.deepcopy(before)
        expected["import_provenance"]["speed_reference"] = expected_block
        expected["import_provenance"]["caller_asserted"] = True
        assert after == expected
        assert after["filepath"] == before["filepath"]
        assert Path(after["filepath"]).name == "speed.csv"
        assert after["load_timestamp"] == before["load_timestamp"]
        provenance = after["import_provenance"]
        assert provenance["confirmation_channel"] == "python_api"
        assert provenance["transport"] is None
        assert provenance["bases"] == before["import_provenance"]["bases"]
        assert provenance["overrides"] == before["import_provenance"]["overrides"]
        assert np.array_equal(repo.get_signal(signal_id), samples)
        assert repo.signal_count == 1

    def test_the_record_repeats_its_outcome_with_the_new_statement_and_its_flag(
        self, write, repo, service
    ):
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        second = configuration({"source": "estimated", "accuracy_pct": "5"})
        run_as_tool_caller(service, path, second)
        earlier, latest = events(service.get_import(first.import_id), "outcome")
        expected = copy.deepcopy(earlier)
        expected["status"] = "already_imported"
        expected["channels"][0]["provenance"]["speed_reference"] = {
            "rpm": RPM,
            "source": "estimated",
            "accuracy_pct": "5",
        }
        assert earlier["channels"][0]["provenance"]["caller_asserted"] is False
        expected["channels"][0]["provenance"]["caller_asserted"] = True
        assert latest == expected
        # A restore after the store is emptied gives the same signal back.
        signal_id = first.channels[0].signal_id
        held = repo.get_signal_info(signal_id)["import_provenance"]
        repo.clear_all()
        service.rematerialize(first.import_id)
        assert repo.get_signal_info(signal_id)["import_provenance"] == held

    def test_the_basis_of_the_speed_moves_with_the_statement_and_is_named(
        self, write, repo, service, ledger_dir
    ):
        """The first import takes the speed from the point declaration, so it
        is nominal. The second states the same speed itself and calls it
        measured: the stored signal never shows a point speed as measured."""
        path = speed_file(write)
        declare_point()
        first = run(service, path, point_configuration("nominal"))
        signal_id = first.channels[0].signal_id
        before = repo.get_signal_info(signal_id)
        bases = before["import_provenance"]["bases"]
        assert bases["defaults.rpm"] == "user_accepted_point_value"
        stated = bound_configuration({"source": "measured"}, rpm="1490")
        again = run(service, path, stated)
        assert again.import_id == first.import_id
        assert again.notices == [
            RESTATED_NOTICE + " The basis recorded for the shaft speed changed "
            "with it, from 'user_accepted_point_value' to 'user_stated'."
        ]
        expected = copy.deepcopy(before)
        expected["import_provenance"]["speed_reference"] = {
            "rpm": "1490",
            "source": "measured",
            "accuracy_pct": None,
        }
        expected["import_provenance"]["bases"]["defaults.rpm"] = "user_stated"
        assert repo.get_signal_info(signal_id) == expected
        latest = events(service.get_import(first.import_id), "outcome")[-1]
        assert latest["channels"][0]["provenance"] == expected["import_provenance"]

    @pytest.mark.parametrize(
        "other", ["a loaded signal", "a channel of another import"]
    )
    def test_another_signal_under_the_id_is_never_replaced_by_the_update(
        self, write, repo, service, monkeypatch, other
    ):
        """The id is taken after the import found its own channel under it and
        before it updates the statement: the update leaves that signal alone."""
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        signal_id = first.channels[0].signal_id
        taken: dict[str, Any] = {}

        def take_the_id() -> None:
            if other == "a loaded signal":
                repo.load_signal(
                    str(other_file(write)), signal_id=signal_id, overwrite=True
                )
            else:
                data = [f"{r / RATE:.6f},{corpus.sample(r, 3):.6f}" for r in range(400)]
                file = write(
                    "second.csv", corpus.lines_to_bytes(["time [s],acc [g]"] + data)
                )
                conf = configuration({"source": "nominal"})
                SignalImportService(repo).import_(
                    str(file),
                    conf,
                    ready(file, conf).import_digest,
                    channel="python_api",
                    transport=None,
                    overwrite=True,
                    signal_id_prefix=signal_id.removesuffix("_c1"),
                )
            taken["info"] = repo.get_signal_info(signal_id)
            taken["samples"] = np.array(repo.get_signal(signal_id))

        after_materializing(monkeypatch, service, take_the_id)
        run(service, path, configuration({"source": "estimated"}))
        holder = (taken["info"]["import_provenance"] or {}).get("import_id")
        assert holder != first.import_id
        assert repo.get_signal_info(signal_id) == taken["info"]
        assert np.array_equal(repo.get_signal(signal_id), taken["samples"])
        assert repo.signal_count == 1

    def test_no_signal_can_be_loaded_between_the_check_and_the_update(
        self, write, repo, service, monkeypatch
    ):
        """Another thread gets the store's lock as soon as the update's first
        locked step ends. The check and the write are that one step, so the
        signal it loads under the id is never written to."""
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        signal_id = first.channels[0].signal_id
        other = other_file(write)
        lock = _LockWithReleaseHook(repo._lock)
        monkeypatch.setattr(repo, "_lock", lock)
        taken: dict[str, Any] = {}

        def take_the_id() -> None:
            repo.load_signal(str(other), signal_id=signal_id, overwrite=True)
            taken["info"] = repo.get_signal_info(signal_id)

        def arm() -> None:
            lock.after_release = take_the_id

        after_materializing(monkeypatch, service, arm)
        run(service, path, configuration({"source": "estimated"}))
        assert taken["info"]["import_provenance"] is None
        assert repo.get_signal_info(signal_id) == taken["info"]


class TestRestoreOfAStoredSignal:
    """Restoring an import leaves a signal the store still holds as the
    record describes it."""

    def test_a_restore_brings_the_stored_statement_in_line_with_the_record(
        self, write, repo, service
    ):
        """Another server with its own signal store imports the interpretation
        again with another statement. Until the restore, this store shows one
        statement and the import record another."""
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        signal_id = first.channels[0].signal_id
        second = {"source": "estimated", "accuracy_pct": "5"}
        expected_block = {"rpm": RPM, **second}
        run(SignalImportService(SignalRepository()), path, configuration(second))
        before = repo.get_signal_info(signal_id)
        record = service.get_import(first.import_id)
        assert before["import_provenance"]["speed_reference"] == SHOWN_MEASURED
        assert _record_view(record).speed_reference.model_dump() == expected_block

        restored = service.rematerialize(first.import_id)
        assert restored.status == "rematerialized"
        assert restored.notices == [
            f"Stored channel(s) ['{signal_id}'] showed another stated source or "
            f"accuracy of the shaft speed than the import record, or none; they "
            f"now show the record's statement: source 'estimated', an uncertainty "
            f"of plus or minus 5 % of the speed value."
        ]
        expected = copy.deepcopy(before)
        expected["import_provenance"]["speed_reference"] = expected_block
        assert repo.get_signal_info(signal_id) == expected
        assert kinds(service.get_import(first.import_id)) == kinds(record)
        assert service.rematerialize(first.import_id).notices == []

    def test_a_restore_removes_a_statement_the_record_no_longer_carries(
        self, write, repo, service
    ):
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        signal_id = first.channels[0].signal_id
        run(SignalImportService(SignalRepository()), path, configuration())
        before = repo.get_signal_info(signal_id)
        restored = service.rematerialize(first.import_id)
        assert restored.notices == [
            f"Stored channel(s) ['{signal_id}'] showed a stated source of the shaft "
            f"speed, and the import record carries none; they no longer show one."
        ]
        expected = copy.deepcopy(before)
        del expected["import_provenance"]["speed_reference"]
        assert repo.get_signal_info(signal_id) == expected
        assert content_hash(expected["import_provenance"]) == REFERENCE_PROVENANCE_HASH

    def test_a_restore_gives_a_first_statement_to_a_signal_stored_without_one(
        self, write, repo, service
    ):
        path = speed_file(write)
        first = run(service, path, configuration())
        signal_id = first.channels[0].signal_id
        run(
            SignalImportService(SignalRepository()),
            path,
            configuration({"source": "nominal"}),
        )
        restored = service.rematerialize(first.import_id)
        assert restored.notices == [
            f"Stored channel(s) ['{signal_id}'] showed another stated source or "
            f"accuracy of the shaft speed than the import record, or none; they "
            f"now show the record's statement: source 'nominal', no stated "
            f"uncertainty."
        ]
        assert shown(repo, first) == {
            "rpm": RPM,
            "source": "nominal",
            "accuracy_pct": None,
        }

    def test_a_restore_never_writes_to_another_signal_under_the_id(
        self, write, repo, service, monkeypatch
    ):
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        signal_id = first.channels[0].signal_id
        run(
            SignalImportService(SignalRepository()),
            path,
            configuration({"source": "estimated"}),
        )
        taken: dict[str, Any] = {}

        def take_the_id() -> None:
            repo.load_signal(
                str(other_file(write)), signal_id=signal_id, overwrite=True
            )
            taken["info"] = repo.get_signal_info(signal_id)

        after_materializing(monkeypatch, service, take_the_id)
        restored = service.rematerialize(first.import_id)
        assert restored.notices == []
        assert repo.get_signal_info(signal_id) == taken["info"]

    def test_a_restore_names_a_basis_of_the_speed_that_changed(
        self, write, repo, service, ledger_dir
    ):
        """This store holds the channel with a point speed called nominal.
        Another server states the same speed itself and calls it measured.
        The restore brings the statement and the basis here together, and
        says both."""
        path = speed_file(write)
        declare_point()
        first = run(service, path, point_configuration("nominal"))
        signal_id = first.channels[0].signal_id
        stated = bound_configuration({"source": "measured"}, rpm="1490")
        elsewhere = run(SignalImportService(SignalRepository()), path, stated)
        assert elsewhere.import_id == first.import_id
        before = repo.get_signal_info(signal_id)
        bases = before["import_provenance"]["bases"]
        assert bases["defaults.rpm"] == "user_accepted_point_value"
        assert before["import_provenance"]["speed_reference"]["source"] == "nominal"

        restored = service.rematerialize(first.import_id)
        assert restored.notices == [
            f"Stored channel(s) ['{signal_id}'] showed another stated source or "
            f"accuracy of the shaft speed than the import record, or none; they "
            f"now show the record's statement: source 'measured', no stated "
            f"uncertainty. The basis recorded for the shaft speed changed with "
            f"it, from 'user_accepted_point_value' to 'user_stated'."
        ]
        expected = copy.deepcopy(before)
        expected["import_provenance"]["speed_reference"] = {
            "rpm": "1490",
            "source": "measured",
            "accuracy_pct": None,
        }
        expected["import_provenance"]["bases"]["defaults.rpm"] = "user_stated"
        assert repo.get_signal_info(signal_id) == expected
        assert service.rematerialize(first.import_id).notices == []


class TestCallerAssertedStatement:
    """A statement that a tool caller asserted is never shown under an
    earlier confirmation that was not caller-asserted: updating the statement
    of a stored signal with one sets its caller_asserted flag, and no later
    statement sets it back."""

    SECOND = {"source": "estimated", "accuracy_pct": "5"}
    EXPECTED = {"rpm": RPM, "source": "estimated", "accuracy_pct": "5"}

    def flags(self, repo, service, first) -> tuple[Any, Any]:
        """caller_asserted as the stored signal and the record's latest
        outcome show it."""
        stored = repo.get_signal_info(first.channels[0].signal_id)
        latest = events(service.get_import(first.import_id), "outcome")[-1]
        return (
            stored["import_provenance"]["caller_asserted"],
            latest["channels"][0]["provenance"]["caller_asserted"],
        )

    def test_a_statement_a_tool_caller_asserted_sets_the_flag_and_says_so(
        self, write, repo, service
    ):
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        assert first.caller_asserted is False
        assert self.flags(repo, service, first) == (False, False)
        again = run_as_tool_caller(service, path, configuration(self.SECOND))
        assert again.caller_asserted is True
        assert again.notices == [RESTATED_NOTICE + CALLER_ASSERTED_SENTENCE]
        assert shown(repo, first) == self.EXPECTED
        assert self.flags(repo, service, first) == (True, True)

    def test_no_later_statement_sets_the_flag_back(self, write, repo, service):
        path = speed_file(write)
        first = run_as_tool_caller(service, path, configuration(MEASURED))
        assert self.flags(repo, service, first) == (True, True)
        again = run(service, path, configuration(self.SECOND))
        assert again.caller_asserted is False
        assert again.notices == [RESTATED_NOTICE]
        assert shown(repo, first) == self.EXPECTED
        assert self.flags(repo, service, first) == (True, True)
        withdrawn = run(service, path, configuration())
        assert withdrawn.notices == [WITHDRAWN_NOTICE]
        assert self.flags(repo, service, first) == (True, True)

    def test_a_tool_caller_who_withdraws_the_statement_sets_no_flag(
        self, write, repo, service
    ):
        """With no statement left to show, nothing a caller asserted is shown
        under the earlier confirmation."""
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        again = run_as_tool_caller(service, path, configuration())
        assert again.notices == [WITHDRAWN_NOTICE]
        assert shown(repo, first) is None
        assert self.flags(repo, service, first) == (False, False)
        provenance = repo.get_signal_info(first.channels[0].signal_id)[
            "import_provenance"
        ]
        assert content_hash(provenance) == REFERENCE_PROVENANCE_HASH

    def test_the_basis_and_the_flag_are_both_named_when_both_change(
        self, write, repo, service, ledger_dir
    ):
        path = speed_file(write)
        declare_point()
        first = run(service, path, point_configuration("nominal"))
        stated = bound_configuration({"source": "measured"}, rpm="1490")
        again = run_as_tool_caller(service, path, stated)
        assert again.notices == [
            RESTATED_NOTICE + " The basis recorded for the shaft speed changed "
            "with it, from 'user_accepted_point_value' to 'user_stated'."
            + CALLER_ASSERTED_SENTENCE
        ]
        assert self.flags(repo, service, first) == (True, True)

    def test_a_restore_sets_the_flag_the_record_carries_and_says_so(
        self, write, repo, service
    ):
        """Another server, with its own signal store, takes the second
        statement from a tool caller. Until the restore this store shows the
        first statement, which no caller asserted."""
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        signal_id = first.channels[0].signal_id
        other_repo = SignalRepository()
        run_as_tool_caller(
            SignalImportService(other_repo), path, configuration(self.SECOND)
        )
        before = repo.get_signal_info(signal_id)
        assert before["import_provenance"]["caller_asserted"] is False
        restored = service.rematerialize(first.import_id)
        assert restored.notices == [
            f"Stored channel(s) ['{signal_id}'] showed another stated source or "
            f"accuracy of the shaft speed than the import record, or none; they "
            f"now show the record's statement: source 'estimated', an uncertainty "
            f"of plus or minus 5 % of the speed value." + CALLER_ASSERTED_SENTENCE
        ]
        expected = copy.deepcopy(before)
        expected["import_provenance"]["speed_reference"] = self.EXPECTED
        expected["import_provenance"]["caller_asserted"] = True
        assert repo.get_signal_info(signal_id) == expected
        assert service.rematerialize(first.import_id).notices == []


class TestOrderOfTheTwoWrites:
    """A repeat that changes the statement appends the record's outcome
    first and updates the stored signal after it, so the store is never ahead
    of the record."""

    def test_a_failed_outcome_append_leaves_the_stored_signal_as_it_was(
        self, write, repo, service, monkeypatch
    ):
        path = speed_file(write)
        first = run(service, path, configuration(MEASURED))
        signal_id = first.channels[0].signal_id
        before = repo.get_signal_info(signal_id)
        recorded = kinds(service.get_import(first.import_id))
        second = {"source": "estimated", "accuracy_pct": "5"}
        append = ImportRecordStore.append_event
        attempts: list[str] = []

        def failing_outcome(self, import_id: str, kind: str, payload: Any) -> str:
            attempts.append(kind)
            if kind == "outcome":
                raise LedgerWriteError("Short write while appending the outcome.")
            return append(self, import_id, kind, payload)

        with monkeypatch.context() as patched:
            patched.setattr(ImportRecordStore, "append_event", failing_outcome)
            with pytest.raises(LedgerWriteError) as failed:
                run(service, path, configuration(second))
        assert str(failed.value) == "Short write while appending the outcome."
        assert attempts == ["attestation", "outcome"]
        # The store shows what the record's latest outcome carries.
        assert repo.get_signal_info(signal_id) == before
        record = service.get_import(first.import_id)
        assert kinds(record) == recorded + ["attestation"]
        assert _record_view(record).speed_reference.model_dump() == SHOWN_MEASURED
        assert service.rematerialize(first.import_id).notices == []
        assert repo.get_signal_info(signal_id) == before
        # Repeating the import completes it.
        again = run(service, path, configuration(second))
        assert again.notices == [RESTATED_NOTICE]
        assert shown(repo, first) == {"rpm": RPM, **second}
        record = service.get_import(first.import_id)
        assert kinds(record) == recorded + ["attestation", "outcome"]
        assert _record_view(record).speed_reference.model_dump() == {
            "rpm": RPM,
            **second,
        }


# ---------------------------------------------------------------------------
# Several channels: a store that holds only some of them, or holds them with
# an earlier statement
# ---------------------------------------------------------------------------


def pair_file(write) -> Path:
    data = [
        f"{r / RATE:.6f},{corpus.sample(r, 0):.6f},{corpus.sample(r, 1):.6f}"
        for r in range(400)
    ]
    return write(
        "pair.csv", corpus.lines_to_bytes(["time [s],acc_a [g],acc_b [g]"] + data)
    )


def pair_configuration(speed_reference: Any = None) -> dict[str, Any]:
    """The reference configuration with a second channel in column 2."""
    conf = configuration(speed_reference)
    conf["interpretation"]["channels"].append(
        {"column": 2, "role": "vibration", "quantity": "acceleration", "unit": "g"}
    )
    conf["attestation"]["bases"]["channels[2].unit"] = {"basis": "user_stated"}
    return conf


def shown_by_id(repo, signal_id: str) -> Any:
    return repo.get_signal_info(signal_id)["import_provenance"].get("speed_reference")


class TestSeveralChannels:
    SECOND = {"source": "estimated", "accuracy_pct": "5"}
    EXPECTED = {"rpm": RPM, "source": "estimated", "accuracy_pct": "5"}

    def partly_stale(self, write, repo, service):
        """Two channels imported with one statement; another server imports
        them again with another one, and this store drops the second channel.
        The store then holds one channel, with the earlier statement."""
        path = pair_file(write)
        first = run(service, path, pair_configuration(MEASURED))
        kept, dropped = (channel.signal_id for channel in first.channels)
        run(
            SignalImportService(SignalRepository()),
            path,
            pair_configuration(self.SECOND),
        )
        assert repo.clear_signal(dropped)
        assert shown_by_id(repo, kept) == SHOWN_MEASURED
        return path, first, kept, dropped

    def test_every_channel_carries_the_statement(self, write, repo, service):
        first = run(service, pair_file(write), pair_configuration(MEASURED))
        assert [shown_by_id(repo, c.signal_id) for c in first.channels] == [
            SHOWN_MEASURED,
            SHOWN_MEASURED,
        ]
        view = _record_view(service.get_import(first.import_id))
        assert view.speed_reference.model_dump() == SHOWN_MEASURED

    def test_a_restore_into_a_partly_stale_store(self, write, repo, service):
        _, first, kept, dropped = self.partly_stale(write, repo, service)
        kept_before = repo.get_signal_info(kept)
        restored = service.rematerialize(first.import_id)
        assert [c.materialized for c in restored.channels] == [True, True]
        assert restored.notices == [
            f"Stored channel(s) ['{kept}'] showed another stated source or "
            f"accuracy of the shaft speed than the import record, or none; they "
            f"now show the record's statement: source 'estimated', an uncertainty "
            f"of plus or minus 5 % of the speed value."
        ]
        assert shown_by_id(repo, kept) == self.EXPECTED
        assert shown_by_id(repo, dropped) == self.EXPECTED
        kept_before["import_provenance"]["speed_reference"] = self.EXPECTED
        assert repo.get_signal_info(kept) == kept_before

    def test_an_import_into_a_partly_stale_store(self, write, repo, service):
        path, first, kept, dropped = self.partly_stale(write, repo, service)
        kept_before = repo.get_signal_info(kept)
        again = run(service, path, pair_configuration(self.SECOND))
        assert again.status == "already_imported"
        assert [c.signal_id for c in again.channels] == [kept, dropped]
        assert again.notices == [RESTATED_NOTICE]
        assert shown_by_id(repo, kept) == self.EXPECTED
        assert shown_by_id(repo, dropped) == self.EXPECTED
        kept_before["import_provenance"]["speed_reference"] = self.EXPECTED
        assert repo.get_signal_info(kept) == kept_before
        view = _record_view(service.get_import(first.import_id))
        assert view.speed_reference.model_dump() == self.EXPECTED

    @pytest.mark.parametrize(
        "column_1,column_2",
        [
            (SHOWN_MEASURED, {"rpm": RPM, "source": "estimated", "accuracy_pct": None}),
            (SHOWN_MEASURED, None),
            (None, SHOWN_MEASURED),
        ],
    )
    def test_a_record_whose_channels_disagree_shows_no_single_statement(
        self, write, repo, service, column_1, column_2
    ):
        """An outcome whose channels carry different statements, or only one
        of which carries one, is not shown as one statement of the import."""
        first = run(service, pair_file(write), pair_configuration(MEASURED))
        (outcome,) = events(service.get_import(first.import_id), "outcome")
        differing = copy.deepcopy(outcome)
        for channel, block in zip(differing["channels"], (column_1, column_2)):
            if block is None:
                del channel["provenance"]["speed_reference"]
            else:
                channel["provenance"]["speed_reference"] = block
        ImportRecordStore(config.get_import_dir()).append_event(
            first.import_id, "outcome", differing
        )
        view = _record_view(service.get_import(first.import_id))
        assert view.speed_reference is None
        assert [a.speed_reference.model_dump() for a in view.attestations] == [
            SHOWN_MEASURED
        ]
        # A restore gives each stored channel what the record carries for it.
        service.rematerialize(first.import_id)
        assert [shown_by_id(repo, c.signal_id) for c in first.channels] == [
            column_1,
            column_2,
        ]


# ---------------------------------------------------------------------------
# Which stored signal is a channel of an import: one comparison, two uses
# ---------------------------------------------------------------------------

IDENTITY = {"import_id": "ab" * 32, "samples_digest": "cd" * 32, "column": 1}


def channel_item(provenance: Any) -> DecodedChannel:
    return DecodedChannel(
        signal_id="held",
        filepath=Path("held.csv"),
        samples=np.linspace(-1.0, 1.0, 64),
        sampling_rate=float(RATE),
        signal_unit="g",
        measurement=None,
        import_provenance=provenance,
    )


class TestChannelIdentity:
    """The import decides whether a stored signal is its own channel in two
    places: before it stores (same, other, absent) and before it updates a
    speed statement. Both compare the import, the samples and the column; the
    update also requires that the stored signal shows an import at all."""

    @pytest.mark.parametrize(
        "stored,wanted,presence,updatable",
        [
            pytest.param(
                {**IDENTITY, "unit": "g", "caller_asserted": False},
                IDENTITY,
                "same",
                True,
                id="the same import, samples and column",
            ),
            pytest.param(
                IDENTITY,
                {**IDENTITY, "import_id": "ef" * 32},
                "other",
                False,
                id="another import",
            ),
            pytest.param(
                IDENTITY,
                {**IDENTITY, "samples_digest": "01" * 32},
                "other",
                False,
                id="other samples",
            ),
            pytest.param(
                IDENTITY,
                {**IDENTITY, "column": 2},
                "other",
                False,
                id="another column",
            ),
            pytest.param(
                {"import_id": IDENTITY["import_id"]},
                IDENTITY,
                "other",
                False,
                id="a stored signal that shows only the import",
            ),
            pytest.param(
                {key: IDENTITY[key] for key in ("import_id", "samples_digest")},
                {key: IDENTITY[key] for key in ("import_id", "samples_digest")},
                "same",
                True,
                id="no column on either side",
            ),
            pytest.param(
                None, IDENTITY, "other", False, id="a signal that was not imported"
            ),
            pytest.param(IDENTITY, {}, "other", False, id="an empty provenance"),
            pytest.param(
                {},
                {},
                "same",
                False,
                id="an empty provenance on both sides",
            ),
            pytest.param(
                None,
                {},
                "same",
                False,
                id="an empty provenance and a signal that was not imported",
            ),
            pytest.param(
                {"samples_digest": IDENTITY["samples_digest"], "column": 1},
                {"samples_digest": IDENTITY["samples_digest"], "column": 1},
                "same",
                False,
                id="no import on either side",
            ),
        ],
    )
    def test_the_two_uses_agree_except_on_a_signal_that_shows_no_import(
        self, repo, service, stored, wanted, presence, updatable
    ):
        repo.insert_decoded([channel_item(stored)])
        info = repo.get_signal_info("held")
        assert info["import_provenance"] == stored
        item = channel_item(wanted)
        assert service._presence(item) == presence
        assert _same_channel(info["import_provenance"], wanted) is updatable
        # The update acts on that answer: a statement reaches the stored
        # signal only when it is this channel and shows its import.
        stating = channel_item({**wanted, "speed_reference": SHOWN_MEASURED})
        changed = service._align_speed_statement(stating)
        assert (changed is not None) is updatable
        after = repo.get_signal_info("held")["import_provenance"]
        if updatable:
            assert after == {**stored, "speed_reference": SHOWN_MEASURED}
        else:
            assert after == stored

    def test_an_id_that_holds_nothing_is_absent(self, service):
        item = channel_item(IDENTITY)
        assert service._presence(item) == "absent"
        assert service._align_speed_statement(item) is None


# ---------------------------------------------------------------------------
# The three tools, as a client sees them
# ---------------------------------------------------------------------------


@pytest.fixture
def clean_store():
    store = get_repository()
    store.clear_all()
    yield store
    store.clear_all()


def server():
    from predictive_maintenance_mcp.server import mcp

    return mcp


async def ok(client: Client, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    result = await client.call_tool(name, arguments, read_timeout_seconds=300)
    assert not result.is_error, result.content
    return result.structured_content


async def refused_text(client: Client, name: str, arguments: dict[str, Any]) -> str:
    result = await client.call_tool(name, arguments, read_timeout_seconds=300)
    assert result.is_error, result.structured_content
    return result.content[0].text


async def import_over_mcp(client: Client, path: Path, conf: dict[str, Any]):
    validated = await ok(
        client, "validate_signal_import", {"filepath": str(path), "config": conf}
    )
    assert validated["outcome"] == "ready", validated["required_confirmations"]
    imported = await ok(
        client,
        "import_signal_file",
        {
            "filepath": str(path),
            "config": conf,
            "import_digest": validated["import_digest"],
        },
    )
    return validated, imported


class TestTools:
    @pytest.mark.anyio
    async def test_the_three_tools_show_the_source_and_the_accuracy(
        self, write, clean_store
    ):
        path = speed_file(write)
        async with Client(server(), mode="legacy") as client:
            validated, imported = await import_over_mcp(
                client, path, configuration(MEASURED)
            )
            assert validated["import_id"] == REFERENCE_IMPORT_ID
            (statement,) = [
                s for s in validated["statements"] if s["field"] == "defaults.rpm"
            ]
            assert statement["text"] == (
                "The shaft speed is 1480 rpm, as stated, as the caller asserted "
                "(not verified as the user's own act). The configuration states "
                "that this speed was measured during this recording, with an "
                "uncertainty of plus or minus 0.5 % of its value." + NOT_VERIFIED
            )
            signal_id = imported["channels"][0]["signal_id"]

            info = await ok(client, "get_signal_info", {"signal_id": signal_id})
            assert info["import_provenance"]["speed_reference"] == SHOWN_MEASURED

            listed = await ok(client, "list_signals", {"scope": "memory"})
            (entry,) = [s for s in listed["signals"] if s["signal_id"] == signal_id]
            assert entry["import_provenance"]["speed_reference"] == SHOWN_MEASURED

            record = (
                await ok(
                    client, "get_signal_imports", {"import_id": imported["import_id"]}
                )
            )["record"]
            assert record["speed_reference"] == SHOWN_MEASURED
            assert record["interpretation"]["defaults"]["rpm"] == RPM
            assert [a["speed_reference"] for a in record["attestations"]] == [
                SHOWN_MEASURED
            ]

            # A second import with another accuracy: the three tools follow.
            second = {"source": "measured", "accuracy_pct": "2"}
            expected = {"rpm": RPM, **second}
            _, again = await import_over_mcp(client, path, configuration(second))
            assert again["status"] == "already_imported"
            assert again["notices"] == [RESTATED_NOTICE]
            info = await ok(client, "get_signal_info", {"signal_id": signal_id})
            assert info["import_provenance"]["speed_reference"] == expected
            listed = await ok(client, "list_signals", {"scope": "memory"})
            assert [
                s["import_provenance"]["speed_reference"] for s in listed["signals"]
            ] == [expected]
            record = (
                await ok(
                    client, "get_signal_imports", {"import_id": imported["import_id"]}
                )
            )["record"]
            assert record["speed_reference"] == expected

            # After a restart of the store, a restore by import_id shows it.
            clean_store.clear_all()
            restored = await ok(
                client, "import_signal_file", {"import_id": imported["import_id"]}
            )
            assert restored["status"] == "rematerialized"
            info = await ok(client, "get_signal_info", {"signal_id": signal_id})
            assert info["import_provenance"]["speed_reference"] == expected

    @pytest.mark.anyio
    async def test_without_the_block_the_tools_show_none(self, write, clean_store):
        path = speed_file(write)
        async with Client(server(), mode="legacy") as client:
            validated, imported = await import_over_mcp(client, path, configuration())
            assert validated["import_digest"] == REFERENCE_DIGEST_MCP
            signal_id = imported["channels"][0]["signal_id"]
            info = await ok(client, "get_signal_info", {"signal_id": signal_id})
            assert "speed_reference" not in info["import_provenance"]
            record = (
                await ok(
                    client, "get_signal_imports", {"import_id": imported["import_id"]}
                )
            )["record"]
            assert record["speed_reference"] is None
            assert [a["speed_reference"] for a in record["attestations"]] == [None]

    @pytest.mark.anyio
    async def test_a_recorded_statement_without_a_source_is_shown_as_none(
        self, write, clean_store
    ):
        """An import record is a file, and a line of it may not be one the
        server wrote. A confirmation whose speed reference names no source
        states nothing that can be shown: the record view shows none for it
        and keeps the statement of the stored channels."""
        path = speed_file(write)
        async with Client(server(), mode="legacy") as client:
            _, imported = await import_over_mcp(client, path, configuration(MEASURED))
            import_id = imported["import_id"]
            store = ImportRecordStore(config.get_import_dir())
            (attested,) = events(store.read(import_id), "attestation")
            unreadable = copy.deepcopy(attested)
            unreadable["attestation"]["speed_reference"] = {"accuracy_pct": "0.5"}
            store.append_event(import_id, "attestation", unreadable)
            record = (await ok(client, "get_signal_imports", {"import_id": import_id}))[
                "record"
            ]
        assert [a["speed_reference"] for a in record["attestations"]] == [
            SHOWN_MEASURED,
            None,
        ]
        assert record["speed_reference"] == SHOWN_MEASURED

    @pytest.mark.anyio
    async def test_a_recorded_channel_without_a_provenance_states_nothing(
        self, write, clean_store
    ):
        """The record's latest outcome holds a channel with no provenance (a
        line the server does not write). It shows no statement and no check
        result, and importing again records both."""
        path = speed_file(write)
        async with Client(server(), mode="legacy") as client:
            _, imported = await import_over_mcp(client, path, configuration(MEASURED))
            import_id = imported["import_id"]
            signal_id = imported["channels"][0]["signal_id"]
            store = ImportRecordStore(config.get_import_dir())
            (outcome,) = events(store.read(import_id), "outcome")
            bare = copy.deepcopy(outcome)
            del bare["channels"][0]["provenance"]
            store.append_event(import_id, "outcome", bare)
            record = (await ok(client, "get_signal_imports", {"import_id": import_id}))[
                "record"
            ]
            assert record["speed_reference"] is None
            assert record["acquisition_completeness"] is None

            _, again = await import_over_mcp(client, path, configuration(MEASURED))
            assert again["status"] == "already_imported"
            assert again["notices"] == [UPDATED_NOTICE, RESTATED_NOTICE]
            record = (await ok(client, "get_signal_imports", {"import_id": import_id}))[
                "record"
            ]
            assert record["speed_reference"] == SHOWN_MEASURED
            assert record["acquisition_completeness"] == {
                "partial_acquisition": False,
                "excluded_rows": [],
            }
            info = await ok(client, "get_signal_info", {"signal_id": signal_id})
            assert info["import_provenance"]["speed_reference"] == SHOWN_MEASURED

    @pytest.mark.anyio
    async def test_the_refusals_reach_a_client_in_the_servers_words(
        self, write, clean_store
    ):
        path = speed_file(write)
        refused = "Error executing tool validate_signal_import: "
        accuracy = "attestation.speed_reference.accuracy_pct"
        async with Client(server(), mode="legacy") as client:
            for conf, expected in (
                (
                    configuration({"source": "measured", "accuracy_pct": 0.5}),
                    f"{accuracy} is refused: speed_reference.accuracy_pct is a "
                    f"JSON number: {DECIMAL_HELP}",
                ),
                (
                    configuration({"source": "measured", "accuracy_pct": "0"}),
                    f"{accuracy} '0' must be greater than zero",
                ),
                (
                    configuration({"source": "measured", "accuracy_pct": "250"}),
                    f"{accuracy} '250' is over 100: state the uncertainty of the "
                    f"shaft speed as plus or minus a percentage of its value, above "
                    f"0 and at most 100",
                ),
                (configuration(MEASURED, rpm=None), NO_SPEED),
            ):
                text = await refused_text(
                    client,
                    "validate_signal_import",
                    {"filepath": str(path), "config": conf},
                )
                assert text == refused + one_problem(expected)
        assert clean_store.signal_count == 0

    @pytest.mark.anyio
    async def test_a_source_outside_the_three_is_refused_by_the_input_schema(
        self, write, clean_store
    ):
        """The input schema lists the three sources, so the framework refuses
        another one before the server reads the configuration; its message is
        the framework's and names the field and the three values."""
        path = speed_file(write)
        async with Client(server(), mode="legacy") as client:
            text = await refused_text(
                client,
                "validate_signal_import",
                {
                    "filepath": str(path),
                    "config": configuration({"source": "tachometer"}),
                },
            )
        assert text.startswith(
            "Error executing tool validate_signal_import: 1 validation error for "
            "validate_signal_importArguments\n"
            "config.attestation.speed_reference.source\n"
            "  Input should be 'measured', 'nominal' or 'estimated' "
        )
        assert clean_store.signal_count == 0

    @pytest.mark.anyio
    @pytest.mark.parametrize("value", [True, False])
    async def test_a_boolean_accuracy_is_called_a_boolean_over_mcp(
        self, write, clean_store, value
    ):
        """The input model reads a number where it can: without its own
        refusal, true would reach the server as the integer 1."""
        path = speed_file(write)
        conf = configuration({"source": "measured", "accuracy_pct": value})
        async with Client(server(), mode="legacy") as client:
            text = await refused_text(
                client,
                "validate_signal_import",
                {"filepath": str(path), "config": conf},
            )
        assert text.startswith(
            "Error executing tool validate_signal_import: 1 validation error for "
            "validate_signal_importArguments\n"
            "config.attestation.speed_reference.accuracy_pct\n"
            "  Value error, accuracy_pct is a boolean: pass a decimal string such "
            'as "0.5", or leave accuracy_pct out to state no accuracy '
        )
        assert clean_store.signal_count == 0

    @pytest.mark.anyio
    async def test_the_input_schema_describes_the_block(self):
        async with Client(server(), mode="legacy") as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        for name in ("validate_signal_import", "import_signal_file"):
            definitions = tools[name].input_schema["$defs"]
            block = definitions["SpeedReferenceInput"]
            assert set(block["properties"]) == {"source", "accuracy_pct"}
            assert block["additionalProperties"] is False
            assert "speed_reference" in definitions["AttestationInput"]["properties"]
            # The three sources are listed, as the bases are.
            assert block["properties"]["source"]["anyOf"] == [
                {"enum": list(SPEED_SOURCES), "type": "string"},
                {"type": "null"},
            ]
            # The accuracy is typed like every other decimal of the
            # configuration, the shaft speed included.
            assert (
                block["properties"]["accuracy_pct"]["anyOf"]
                == definitions["DefaultsInput"]["properties"]["rpm"]["anyOf"]
            )
            description = " ".join(block["description"].split())
            assert description == SCHEMA_DESCRIPTION
        assert "speed_reference" not in str(tools["load_signal"].input_schema)

    @pytest.mark.anyio
    async def test_the_block_changes_only_the_speed_source_a_diagnosis_states(
        self, write, clean_store
    ):
        """One recording, imported without the block, then with it on the
        stored signal, then with it into an emptied store: the diagnosis reads
        the shaft speed of the measurement and returns the same result each
        time, except that its severity block repeats the stated source. The
        provenance the signal shows differs too."""
        path = write(
            "run.csv", corpus.lines_to_bytes(["time [s],acc [g]"] + rows(8192))
        )
        plain, stated = bound_configuration(None), bound_configuration(MEASURED)
        async with Client(server(), mode="legacy") as client:

            async def diagnoses(signal_id: str) -> list[dict[str, Any]]:
                return [
                    await ok(client, "diagnose_vibration", arguments)
                    for arguments in (
                        {"signal_id": signal_id},
                        {"signal_id": signal_id, "rpm": 1480.0},
                    )
                ]

            _, imported = await import_over_mcp(client, path, plain)
            signal_id = imported["channels"][0]["signal_id"]
            without = await diagnoses(signal_id)
            info_without = await ok(client, "get_signal_info", {"signal_id": signal_id})
            assert "speed_reference" not in info_without["import_provenance"]
            assert await diagnoses(signal_id) == without

            # The one field that may differ; every other value stays pinned.
            with_source = copy.deepcopy(without)
            for diagnosis in with_source:
                severity = diagnosis["iso_severity"]
                assert severity["operating_speed_source"] == "not_stated"
                severity["operating_speed_source"] = MEASURED["source"]

            _, again = await import_over_mcp(client, path, stated)
            assert again["notices"] == [RESTATED_NOTICE]
            info_with = await ok(client, "get_signal_info", {"signal_id": signal_id})
            assert info_with["import_provenance"].pop("speed_reference") == (
                SHOWN_MEASURED
            )
            assert info_with == info_without
            assert await diagnoses(signal_id) == with_source

            clean_store.clear_all()
            await import_over_mcp(client, path, stated)
            fresh = await ok(client, "get_signal_info", {"signal_id": signal_id})
            assert fresh["import_provenance"]["speed_reference"] == SHOWN_MEASURED
            assert await diagnoses(signal_id) == with_source
        assert "speed_reference" not in canonical_json(without)


#: What `load_signal` took and what a loaded signal showed before the speed
#: reference existed. A parameter or a key added for it would change these.
LOAD_SIGNAL_PARAMETERS = (
    "ctx",
    "filepath",
    "signal_id",
    "sampling_rate",
    "signal_unit",
    "overwrite",
    "sample_format",
    "byte_order",
    "n_channels",
    "channel_index",
    "header_offset",
    "scale_factor",
)
LOADED_SIGNAL_KEYS = {
    "signal_id",
    "filepath",
    "load_timestamp",
    "shape",
    "num_samples",
    "sampling_rate",
    "duration_s",
    "size_bytes",
    "signal_unit",
    "source_metadata",
    "raw_format",
    "measurement",
    "companion_warning",
    "import_provenance",
}


class TestLoadSignalIsUnchanged:
    def test_load_signal_takes_exactly_the_parameters_it_took_before(self):
        parameters = inspect.signature(acquisition_tools.load_signal).parameters
        assert tuple(parameters) == LOAD_SIGNAL_PARAMETERS

    def test_a_loaded_signal_shows_exactly_the_keys_it_showed_before(self, write, repo):
        info = repo.load_signal(str(other_file(write)), signal_id="plain")
        assert set(info) == LOADED_SIGNAL_KEYS
        assert info["import_provenance"] is None
        assert info["source_metadata"] == {}
        assert info["measurement"] is None
