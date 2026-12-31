"""End to end: the speed source an import states reaches the bearing check.

A text file is imported through the real import service (path gate, strict
decoder, validation, the channel of an MCP tool caller) into the repository
the diagnostics tools read. The configuration states where its shaft speed
comes from (``attestation.speed_reference``). The import records that speed as
the decimal text of the configuration ("1480"); the bearing check is given a
number. The block ``speed_check`` must name the stated source when the check
runs at exactly that speed, and ``not_stated`` otherwise.
"""

from __future__ import annotations

from typing import Any, Optional
from unittest.mock import AsyncMock

import import_corpus as corpus
import pytest

from test_import_speed_reference import (  # noqa: F401  (write is a fixture)
    RPM,
    configuration,
    rows,
    run_as_tool_caller,
    write,
)
from predictive_maintenance_mcp.mcp_tools import diagnostics_tools
from predictive_maintenance_mcp.mcp_tools.diagnostics_tools import (
    declared_speed_source,
    resolve_signal,
    stored_rpm,
)
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository
from predictive_maintenance_mcp.signal_import import SignalImportService

#: 2 s at the sampling rate the reference configuration states (25600 Hz).
ROWS = 51200
#: Explicit frequencies: the route needs no catalog and no geometry.
FREQUENCIES = {"BPFO": 88.4, "BPFI": 133.6}


@pytest.fixture
def imported(write):  # noqa: F811  (the imported fixture)
    """Import one file into the tools' repository; returns the signal id of
    its channel. ``speed_reference=None`` imports it without the block."""
    repo = get_repository()
    repo.clear_all()

    def run(speed_reference: Optional[dict[str, Any]]) -> str:
        path = write(
            "imported_speed.csv",
            corpus.lines_to_bytes(["time [s],acc [g]"] + rows(ROWS)),
        )
        outcome = run_as_tool_caller(
            SignalImportService(repo), path, configuration(speed_reference)
        )
        return outcome.channels[0].signal_id

    yield run
    repo.clear_all()


def _check(signal_id: str, rpm: float):
    return diagnostics_tools.check_bearing_faults(
        ctx=AsyncMock(), signal_id=signal_id, rpm=rpm, frequencies=FREQUENCIES
    )


class TestImportedSpeedSource:
    def test_the_import_records_the_speed_as_decimal_text(self, imported):
        # The fact the reading rule rests on: a text, not a number.
        _, info = resolve_signal(imported({"source": "measured"}))
        assert info.import_provenance["speed_reference"]["rpm"] == RPM == "1480"
        assert info.import_provenance["speed_reference"]["source"] == "measured"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", ["measured", "nominal", "estimated"])
    async def test_the_stated_source_is_named_at_the_stated_speed(
        self, imported, source
    ):
        signal_id = imported({"source": source, "accuracy_pct": "0.5"})
        result = await _check(signal_id, rpm=1480.0)
        assert result.speed_check is not None
        assert result.speed_check.declared_rpm == 1480.0
        assert result.speed_check.declared_source == source

    @pytest.mark.asyncio
    async def test_another_speed_than_the_stated_one_has_no_stated_source(
        self, imported
    ):
        signal_id = imported({"source": "measured"})
        result = await _check(signal_id, rpm=1500.0)
        assert result.speed_check.declared_rpm == 1500.0
        assert result.speed_check.declared_source == "not_stated"

    @pytest.mark.asyncio
    async def test_an_import_without_the_block_states_no_source(self, imported):
        signal_id = imported(None)
        result = await _check(signal_id, rpm=1480.0)
        assert result.speed_check.declared_source == "not_stated"

    def test_the_rule_reads_the_stored_signal_as_the_import_wrote_it(self, imported):
        _, info = resolve_signal(imported({"source": "estimated"}))
        assert declared_speed_source(info, 1480.0) == "estimated"
        assert declared_speed_source(info, 1480) == "estimated"
        assert declared_speed_source(info, 1480.5) == "not_stated"

    def test_a_baseline_reads_its_speed_from_the_import(self, imported):
        # An unbound import has no "measurement" object: the speed a baseline
        # states for itself is the one of its speed reference.
        _, info = resolve_signal(imported({"source": "measured"}))
        assert info.measurement is None
        assert stored_rpm(info) == 1480.0
        assert isinstance(stored_rpm(info), float)
