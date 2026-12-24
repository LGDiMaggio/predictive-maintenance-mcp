"""How a bearing's identity reaches the integrated diagnosis and the bearing check.

An engineer or an agent that knows a bearing only from the manufacturer's
geometry passes that geometry to diagnose_vibration, instead of borrowing a
designation. These tests pin four things:

- the explicit-geometry route of diagnose_vibration gives the bearing summary
  that check_bearing_faults gives for the same geometry, and an explicit
  geometry takes precedence over the designation a measurement point declares;
- a designation passed together with a complete geometry is refused by both
  tools before any analysis, naming both geometries, while every other
  combination of routes keeps the refusal it has;
- every bearing summary echoes the geometry its expected frequencies were
  computed from, with its provenance;
- no published tool description and no plugin skill offers an example
  designation, and the not-in-catalog remedy never suggests another bearing's.

The expected texts are composed here from the approved wording, never from the
code under test. A refusal is read through a helper that catches ValueError
only, so a refusal that is no longer raised fails on the guard's own assertion
and any other exception still surfaces.
"""

import re
from pathlib import Path
from typing import Any, Optional, get_args
from unittest.mock import AsyncMock

import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer

from _golden_signals import BPFO_6205_1800, FS, golden_signals, load_golden_signals
from test_diagnostics_tools import (  # noqa: F401  (data_dir is a fixture)
    _declare_point,
    _write_identified_signal,
    data_dir,
)
from test_tool_contracts import MIN_TOOLS, build_server, list_public_tools
from predictive_maintenance_mcp.decision_support import diagnosis_pipeline
from predictive_maintenance_mcp.diagnostics import bearing_analyzer
from predictive_maintenance_mcp.diagnostics.bearing_analyzer import (
    check_all_bearing_faults,
    check_frequency_set,
)
from predictive_maintenance_mcp.diagnostics.bearing_catalog import lookup_bearing
from predictive_maintenance_mcp.document_reader import calculate_bearing_frequencies
from predictive_maintenance_mcp.mcp_tools import diagnostics_tools
from predictive_maintenance_mcp.models import (
    BearingCheckOutcome,
    BearingFaultsSummary,
    DiagnosisParameterSource,
    DiagnosisResult,
)
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILLS = REPO_ROOT / "plugin" / "skills"

# --- The approved wording -----------------------------------------------------

#: The Args entries of the four geometry parameters of diagnose_vibration.
GEOMETRY_ARGS = {
    "num_balls": (
        "num_balls: Number of rolling elements, for the explicit-geometry route. Pass "
        "it with ball_diameter_mm and pitch_diameter_mm, taken from the bearing "
        "manufacturer's data for this machine and never estimated. The geometry route "
        "and bearing_id are alternatives: passing both is refused."
    ),
    "ball_diameter_mm": (
        "ball_diameter_mm: Ball or roller diameter Bd in mm (explicit-geometry route)."
    ),
    "pitch_diameter_mm": (
        "pitch_diameter_mm: Pitch circle diameter Pd in mm (explicit-geometry route)."
    ),
    "contact_angle_deg": (
        "contact_angle_deg: Contact angle in degrees (explicit-geometry route; default "
        "0.0)."
    ),
}
#: The bearing_id Args entry of diagnose_vibration.
BEARING_ID_ARG = (
    "bearing_id: Bearing designation documented for this machine (nameplate, drawing "
    "or maintenance record), checked only when it is in the bearing catalog (see "
    "bearing_check). Optional: the point's declared bearing_id. Do not pass an example "
    "or a guessed designation: when only the geometry is known, pass num_balls, "
    "ball_diameter_mm and pitch_diameter_mm instead. An explicit geometry takes "
    "precedence over the point's declared bearing_id."
)
#: The condensed Args entries of diagnose_vibration (server-text truncation
#: unit), so the description fits the length a client passes. The rules stay:
#: never estimated, no example or guessed designation, both routes refused.
DIAGNOSE_GEOMETRY_ARGS = {
    "num_balls": (
        "num_balls: Number of rolling elements, from the bearing manufacturer's data, "
        "never estimated. Geometry and bearing_id are alternatives: passing both is "
        "refused."
    ),
    "ball_diameter_mm": GEOMETRY_ARGS["ball_diameter_mm"],
    "pitch_diameter_mm": GEOMETRY_ARGS["pitch_diameter_mm"],
    "contact_angle_deg": GEOMETRY_ARGS["contact_angle_deg"],
}
DIAGNOSE_BEARING_ID_ARG = (
    "bearing_id: Bearing designation documented for this machine (nameplate, drawing "
    "or maintenance record), used only when in the catalog. Do not pass an example or "
    "a guessed designation: with only the geometry, pass num_balls, ball_diameter_mm "
    "and pitch_diameter_mm."
)
#: The entry it replaces.
BEARING_ID_ARG_BEFORE = (
    "bearing_id: Bearing designation for fault detection, checked only\n            "
    "when it is in the bearing catalog (see bearing_check). Optional:\n            the "
    "point's declared bearing_id."
)
#: What 'not_requested' means.
NOT_REQUESTED = (
    "'not_requested' (no bearing_id, no geometry and no fault_orders anywhere)"
)
#: The wording it replaces.
NOT_REQUESTED_BEFORE = (
    "'not_requested' (no bearing_id and no\n    fault_orders anywhere)"
)
#: How a refusal names a bearing geometry.
GEOMETRY_PHRASE = (
    "{n} rolling elements, ball diameter {bd:.2f} mm, pitch diameter {pd:.2f} mm and "
    "contact angle {ca:.1f} degrees"
)
#: The refusal of a catalogued designation passed with a geometry.
IN_CATALOG = (
    "Both a bearing designation and a bearing geometry were given, so the check did "
    "not run. The catalog geometry for {designation} is {catalog_geometry}; the "
    "geometry given is {given_geometry}. {agreement} The server verified neither "
    "against the machine. Pass only the source documented for this machine: bearing_id "
    "for a designation from its nameplate or records, or num_balls, ball_diameter_mm, "
    "pitch_diameter_mm and contact_angle_deg from the bearing manufacturer's data."
)
AGREE = "They agree."
DIFFER = "They differ."
#: The refusal of an uncatalogued designation passed with a geometry.
NOT_IN_CATALOG = (
    "Both a bearing designation and a bearing geometry were given, so the check did "
    "not run. {designation} is not in the bearing catalog, so the server has no "
    "geometry for it; the geometry given is {given_geometry}. The server verified "
    "neither against the machine. Pass only the source documented for this machine: "
    "num_balls, ball_diameter_mm, pitch_diameter_mm and contact_angle_deg from the "
    "bearing manufacturer's data, or bearing_id for a designation in the catalog."
)
#: Start of the refusal every other combination of routes keeps.
GENERIC_START = "Provide exactly ONE expected-frequency route"
#: The description of bearing_geometry.
ECHO_DESCRIPTION = (
    "The bearing geometry the expected frequencies were computed from, and its "
    "provenance: num_balls, ball_diameter_mm, pitch_diameter_mm, contact_angle_deg and "
    "provenance, 'catalog' (the catalog entry's geometry; its citation is in source) "
    "or 'explicit_geometry' (the geometry given). None for the explicit-frequencies "
    "route. The server checked neither against the machine."
)
#: The provenance and parameter source of a geometry given to the call.
EXPLICIT_GEOMETRY = "explicit_geometry"
#: How the parameter_sources description names that source.
PARAMETER_SOURCE_FRAGMENT = "'explicit_geometry' (the geometry given), "
#: The approved wording of each published description that offered an example.
EXAMPLE_TEXTS = {
    "check_bearing_faults": (
        "bearing_id: Bearing designation documented for this machine (nameplate, "
        "drawing or maintenance record), for the catalog route. Do not pass an example "
        "or a guessed designation: when only the geometry is known, pass num_balls, "
        "ball_diameter_mm and pitch_diameter_mm."
    ),
    "search_bearing_catalog": (
        "bearing_id: Bearing designation as documented for this machine, with or "
        "without a manufacturer prefix (prefixes are resolved)"
    ),
    "search_documentation": '(e.g. "bearing geometry", "maintenance interval pump")',
    "extract_manual_specs": "Extracts bearing designations, operating speeds",
    "calculate_bearing_characteristic_frequencies": (
        ">>> # Geometry from the bearing manufacturer's data (example values) at 1797 "
        "RPM"
    ),
    "generate_envelope_report": (
        ">>> # Bearing frequencies computed for YOUR bearing and rpm (example values "
        "at 1797 RPM)"
    ),
}
#: The not-in-catalog remedy's sentence about the catalog search.
REMEDY_SENTENCE = (
    "in case the same bearing is listed there under an alias of this designation; "
    "never pass a different bearing's designation. Otherwise pass the geometry from "
    "the bearing manufacturer's data, never estimated, to diagnose_vibration "
    "(num_balls=..., ball_diameter_mm=..., pitch_diameter_mm=..., "
    "contact_angle_deg=...), or check "
)
#: The fragment it replaces.
REMEDY_BEFORE = "in case the bearing is there under another one. Otherwise check "

#: The remedy of a designation the catalog lacks, as the pipeline words it; the
#: sentence about the catalog search is the approved one.
REMEDY_TEMPLATE = (
    "The bearing check of this diagnosis runs only for a designation in the "
    "bearing catalog. search_bearing_catalog(bearing_id={designation}) lists the "
    "designations the catalog holds, {sentence}the bearing with {call}, "
    "num_balls=..., ball_diameter_mm=..., pitch_diameter_mm=..., "
    "contact_angle_deg=...), taking the geometry from the bearing manufacturer's "
    "data and never estimating it, or with {call}, frequencies={{'BPFO': ..., "
    "'BPFI': ..., 'BSF': ..., 'FTF': ...}}) giving its characteristic frequencies "
    "in Hz."
)

#: A concrete bearing designation: a manufacturer prefix with a number, or a
#: number of the common ball, cylindrical-roller or spherical-roller series.
DESIGNATION = re.compile(
    r"\b(?:SKF|FAG|NSK|NTN|Timken)\s*\d|\b6[0-3]\d{2}\b|\bNU\d{3,4}\b|\b22\d{3}\b"
)

#: Exact substrings a published description or a skill may hold although the
#: pattern matches them. Empty: no example designation is offered anywhere.
ALLOWED: tuple[str, ...] = ()

# --- Signals and geometries ---------------------------------------------------

RPM = 1800.0
SIGNAL_ID = "golden_bearing"
#: The golden bearing signal: a carrier modulated at the BPFO of the catalog
#: 6205 geometry at 1800 rpm, sampled at 10 kHz.
GOLDEN_BEARING = golden_signals()[SIGNAL_ID]

#: The catalog 6205 geometry, given explicitly.
CATALOG_GEOMETRY = {
    "num_balls": 9,
    "ball_diameter_mm": 7.94,
    "pitch_diameter_mm": 39.04,
}
#: The same geometry at a 15 degree contact angle.
ANGLED = {**CATALOG_GEOMETRY, "contact_angle_deg": 15.0}
#: A geometry no catalog entry has.
OTHER = {
    "num_balls": 8,
    "ball_diameter_mm": 6.75,
    "pitch_diameter_mm": 28.50,
    "contact_angle_deg": 0.0,
}
#: A geometry that misses the pitch diameter.
PARTIAL = {"num_balls": 9, "ball_diameter_mm": 7.94}
#: The four expected-frequency labels of a bearing check.
LABELS = ("BPFO", "BPFI", "BSF", "FTF")
TOOLS = ["check_bearing_faults", "diagnose_vibration"]


# --- Helpers ------------------------------------------------------------------


async def _refusal(call) -> Optional[str]:
    """The message of the ValueError an awaited call raises, or None when it
    returns. Any other exception propagates."""
    try:
        await call
    except ValueError as exc:
        return str(exc)
    return None


def _refusal_of(fn, **kwargs) -> Optional[str]:
    """The message of the ValueError a call raises, or None when it returns."""
    try:
        fn(**kwargs)
    except ValueError as exc:
        return str(exc)
    return None


async def _outcome(call) -> tuple[Any, Optional[str]]:
    """The result of an awaited call, or None and the message of the
    ValueError it raised."""
    try:
        return await call, None
    except ValueError as exc:
        return None, str(exc)


def _tool(name: str, **arguments):
    """One call of a diagnostics tool (a coroutine), with a mock context."""
    return getattr(diagnostics_tools, name)(ctx=AsyncMock(), **arguments)


async def _summary(tool: str, **route) -> Optional[BearingFaultsSummary]:
    """The bearing summary a tool gives on the golden bearing signal."""
    result = await _tool(tool, signal_id=SIGNAL_ID, rpm=RPM, **route)
    return result if tool == "check_bearing_faults" else result.bearing_faults


def _geometry(num_balls, ball_diameter_mm, pitch_diameter_mm, contact_angle_deg=0.0):
    return GEOMETRY_PHRASE.format(
        n=num_balls, bd=ball_diameter_mm, pd=pitch_diameter_mm, ca=contact_angle_deg
    )


def _catalog_entry(designation: str) -> dict:
    entry = lookup_bearing(designation)
    assert entry is not None, f"{designation} is not in the catalog"
    return {
        "num_balls": entry["num_balls"],
        "ball_diameter_mm": entry["ball_diameter_mm"],
        "pitch_diameter_mm": entry["pitch_diameter_mm"],
        "contact_angle_deg": entry.get("contact_angle_deg", 0.0),
    }


def _in_catalog_refusal(designation: str, given: dict, agreement: str) -> str:
    return IN_CATALOG.format(
        designation=repr(designation),
        catalog_geometry=_geometry(**_catalog_entry(designation)),
        given_geometry=_geometry(**given),
        agreement=agreement,
    )


def _expected_remedy(designation: str, rpm: float, signal_id: str) -> str:
    call = f"check_bearing_faults(signal_id={signal_id!r}, rpm={rpm:.10g}"
    return REMEDY_TEMPLATE.format(
        designation=repr(designation), sentence=REMEDY_SENTENCE, call=call
    )


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _offers(text: str) -> list[str]:
    """Every designation the pattern finds in *text* outside the allowlist."""
    for allowed in ALLOWED:
        text = text.replace(allowed, "")
    return [match.group(0) for match in DESIGNATION.finditer(text)]


def _skill_files() -> list[Path]:
    return sorted(path for path in SKILLS.rglob("*") if path.is_file())


# --- Fixtures -----------------------------------------------------------------


@pytest.fixture
def golden_repo(data_dir, tmp_path):
    """The repository holding the golden signals; no model is loaded from the
    checkout (data_dir points every model directory at an empty one)."""
    repo = get_repository()
    repo.clear_all()
    folder = tmp_path / "golden"
    folder.mkdir()
    load_golden_signals(repo, folder)
    yield repo
    repo.clear_all()


@pytest.fixture
def analysis_calls(monkeypatch) -> list[str]:
    """Signal lookups and pipeline runs of the tools, recorded by name; each
    call still reaches the real function."""
    calls: list[str] = []
    for name in ("resolve_signal", "_diagnose_vibration"):
        real = getattr(diagnostics_tools, name)

        def recorder(*args, _real=real, _name=name, **kwargs):
            calls.append(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(diagnostics_tools, name, recorder)
    return calls


@pytest.fixture(scope="module")
def listing() -> dict[str, dict]:
    """Every tool as a client lists it, by name."""
    return {tool["name"]: tool for tool in list_public_tools(build_server())}


# --- The two tools agree on a geometry ----------------------------------------


class TestToolParity:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("angle", [0.0, 15.0], ids=["angle_0", "angle_15"])
    async def test_both_geometry_routes_give_the_same_summary(self, golden_repo, angle):
        geometry = {**CATALOG_GEOMETRY, "contact_angle_deg": angle}
        by_check = await _tool(
            "check_bearing_faults", signal_id=SIGNAL_ID, rpm=RPM, **geometry
        )
        by_diagnosis = await _tool(
            "diagnose_vibration", signal_id=SIGNAL_ID, rpm=RPM, **geometry
        )
        assert by_diagnosis.bearing_check.status == "assessed"
        assert by_diagnosis.bearing_faults is not None
        assert by_diagnosis.bearing_faults == by_check


# --- A designation with a geometry --------------------------------------------


class TestDesignationWithGeometry:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", TOOLS)
    async def test_a_different_geometry_is_refused_naming_both_and_they_differ(
        self, golden_repo, analysis_calls, tool
    ):
        message = await _refusal(
            _tool(tool, signal_id=SIGNAL_ID, rpm=RPM, bearing_id="6205", **OTHER)
        )
        assert message == _in_catalog_refusal("6205", OTHER, DIFFER)
        assert analysis_calls == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", TOOLS)
    async def test_a_matching_geometry_is_refused_with_they_agree(
        self, golden_repo, tool
    ):
        given = {
            **CATALOG_GEOMETRY,
            "ball_diameter_mm": 7.944,
            "contact_angle_deg": 0.04,
        }
        # Within the tolerance, and rendered exactly as the catalog geometry.
        assert _geometry(**given) == _geometry(**_catalog_entry("6205"))
        message = await _refusal(
            _tool(tool, signal_id=SIGNAL_ID, rpm=RPM, bearing_id="6205", **given)
        )
        assert message == _in_catalog_refusal("6205", given, AGREE)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "change",
        [
            {"ball_diameter_mm": 7.96},
            {"ball_diameter_mm": 7.92},
            {"pitch_diameter_mm": 39.06},
            {"pitch_diameter_mm": 39.02},
            {"contact_angle_deg": 0.2},
            {"contact_angle_deg": -0.2},
            {"num_balls": 10},
            {"ball_diameter_mm": 7.950001},
            {"pitch_diameter_mm": 39.050001},
            {"contact_angle_deg": 0.100001},
        ],
        ids=[
            "ball_diameter",
            "ball_diameter_below",
            "pitch_diameter",
            "pitch_diameter_below",
            "contact_angle",
            "contact_angle_below",
            "num_balls",
            "ball_diameter_just_over",
            "pitch_diameter_just_over",
            "contact_angle_just_over",
        ],
    )
    async def test_a_value_outside_the_tolerance_differs(self, golden_repo, change):
        given = {**CATALOG_GEOMETRY, "contact_angle_deg": 0.0, **change}
        message = await _refusal(
            _tool(
                "check_bearing_faults",
                signal_id=SIGNAL_ID,
                rpm=RPM,
                bearing_id="6205",
                **given,
            )
        )
        assert message == _in_catalog_refusal("6205", given, DIFFER)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "change",
        [
            {"ball_diameter_mm": 7.95},
            {"ball_diameter_mm": 7.93},
            {"pitch_diameter_mm": 39.05},
            {"pitch_diameter_mm": 39.03},
            {"contact_angle_deg": 0.1},
            {"pitch_diameter_mm": 39.044},
        ],
        ids=[
            "ball_diameter_at_bound",
            "ball_diameter_at_bound_below",
            "pitch_diameter_at_bound",
            "pitch_diameter_at_bound_below",
            "contact_angle_at_bound",
            "pitch_diameter_within",
        ],
    )
    async def test_the_tolerance_is_inclusive_at_its_bound(self, golden_repo, change):
        """A difference of exactly one tolerance agrees; the cases just over it
        are in test_a_value_outside_the_tolerance_differs."""
        given = {**CATALOG_GEOMETRY, "contact_angle_deg": 0.0, **change}
        message = await _refusal(
            _tool(
                "check_bearing_faults",
                signal_id=SIGNAL_ID,
                rpm=RPM,
                bearing_id="6205",
                **given,
            )
        )
        assert message == _in_catalog_refusal("6205", given, AGREE)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", TOOLS)
    async def test_an_uncatalogued_designation_gets_the_not_in_catalog_form(
        self, golden_repo, tool
    ):
        assert lookup_bearing("ZZ9999") is None
        message = await _refusal(
            _tool(tool, signal_id=SIGNAL_ID, rpm=RPM, bearing_id="ZZ9999", **OTHER)
        )
        assert message == NOT_IN_CATALOG.format(
            designation=repr("ZZ9999"), given_geometry=_geometry(**OTHER)
        )

    @pytest.mark.asyncio
    async def test_both_tools_refuse_with_the_same_text(self, golden_repo):
        messages = [
            await _refusal(
                _tool(tool, signal_id=SIGNAL_ID, rpm=RPM, bearing_id="6205", **OTHER)
            )
            for tool in TOOLS
        ]
        assert messages[0] is not None
        assert messages[0] == messages[1]

    @pytest.mark.asyncio
    async def test_diagnose_vibration_refuses_before_any_analysis(
        self, golden_repo, analysis_calls
    ):
        message = await _refusal(
            _tool(
                "diagnose_vibration",
                signal_id=SIGNAL_ID,
                rpm=RPM,
                bearing_id="6205",
                **OTHER,
            )
        )
        assert message == _in_catalog_refusal("6205", OTHER, DIFFER)
        assert analysis_calls == []

    @pytest.mark.asyncio
    async def test_diagnose_vibration_reports_the_route_shape_before_the_speed(
        self, golden_repo
    ):
        """The designation and incomplete-geometry refusals come before the
        speed is validated, as check_bearing_faults reports the route shape
        first."""
        designation = await _refusal(
            _tool(
                "diagnose_vibration",
                signal_id=SIGNAL_ID,
                rpm=0.0,
                bearing_id="6205",
                **OTHER,
            )
        )
        assert designation == _in_catalog_refusal("6205", OTHER, DIFFER)
        reference = await _refusal(
            _tool("check_bearing_faults", signal_id=SIGNAL_ID, rpm=RPM, **PARTIAL)
        )
        assert reference is not None
        incomplete = await _refusal(
            _tool("diagnose_vibration", signal_id=SIGNAL_ID, rpm=0.0, **PARTIAL)
        )
        assert incomplete == reference

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "route",
        [
            {"frequencies": {"BPFO": BPFO_6205_1800}, **CATALOG_GEOMETRY},
            {
                "bearing_id": "6205",
                "frequencies": {"BPFO": BPFO_6205_1800},
                **CATALOG_GEOMETRY,
            },
            {"bearing_id": "6205", "frequencies": {"BPFO": BPFO_6205_1800}},
            {"bearing_id": "6205", **PARTIAL},
        ],
        ids=[
            "frequencies_and_geometry",
            "all_three",
            "designation_and_frequencies",
            "designation_and_partial_geometry",
        ],
    )
    async def test_other_route_combinations_keep_the_generic_refusal(
        self, golden_repo, route
    ):
        message = await _refusal(
            _tool("check_bearing_faults", signal_id=SIGNAL_ID, rpm=RPM, **route)
        )
        assert message is not None
        assert message.startswith(GENERIC_START)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "designation",
        [{}, {"bearing_id": "6205"}],
        ids=["without_designation", "with_designation"],
    )
    async def test_incomplete_geometry_gets_the_same_refusal_in_both_tools(
        self, golden_repo, analysis_calls, designation
    ):
        reference = await _refusal(
            _tool("check_bearing_faults", signal_id=SIGNAL_ID, rpm=RPM, **PARTIAL)
        )
        assert reference is not None
        assert reference.startswith(
            "Incomplete bearing geometry: missing pitch_diameter_mm"
        )
        analysis_calls.clear()
        message = await _refusal(
            _tool(
                "diagnose_vibration",
                signal_id=SIGNAL_ID,
                rpm=RPM,
                **designation,
                **PARTIAL,
            )
        )
        assert message == reference
        assert analysis_calls == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", TOOLS)
    async def test_the_refusal_reaches_an_mcp_client(self, tool):
        server = MCPServer("geometry-route")
        diagnostics_tools.register(server)
        arguments = {
            "signal_id": "__not_loaded__",
            "rpm": RPM,
            "bearing_id": "6205",
            **OTHER,
        }
        async with Client(server, mode="legacy") as client:
            result = await client.call_tool(tool, arguments, read_timeout_seconds=30)
        text = " ".join(c.text for c in result.content if c.type == "text")
        assert result.is_error
        assert _in_catalog_refusal("6205", OTHER, DIFFER) in text


# --- No bearing information ---------------------------------------------------


class TestNoBearingInformation:
    @pytest.mark.asyncio
    async def test_no_bearing_information_is_still_not_requested(self, golden_repo):
        result = await _tool("diagnose_vibration", signal_id=SIGNAL_ID, rpm=RPM)
        assert result.bearing_check.model_dump() == {
            "status": "not_requested",
            "reason_code": None,
            "reason": None,
            "remedy": None,
        }
        assert result.parameter_sources["bearing_id"] == "none"
        assert result.bearing_faults is None


# --- A designation the catalog lacks ------------------------------------------


class TestUnknownDesignation:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "designation", ["ZZ9999", "105"], ids=["unknown", "case_105"]
    )
    async def test_an_unknown_designation_is_not_computed_and_offers_no_example(
        self, golden_repo, designation
    ):
        expected = _expected_remedy(designation, RPM, SIGNAL_ID)
        through_tool = await _tool(
            "diagnose_vibration", signal_id=SIGNAL_ID, rpm=RPM, bearing_id=designation
        )
        through_library = diagnosis_pipeline.diagnose_vibration(
            signal=GOLDEN_BEARING,
            fs=FS,
            rpm=RPM,
            signal_id=SIGNAL_ID,
            bearing_id=designation,
        )
        for check in (
            through_tool.bearing_check.model_dump(),
            through_library["bearing_check"],
        ):
            assert (check["status"], check["reason_code"]) == (
                "not_computed",
                "not_in_catalog",
            )
            assert check["remedy"] == expected
            assert _offers(check["remedy"]) == []
            assert REMEDY_BEFORE not in check["remedy"]


# --- The geometry echo ----------------------------------------------------------


class TestGeometryEcho:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", TOOLS)
    async def test_the_catalog_route_echoes_the_catalog_geometry(
        self, golden_repo, tool
    ):
        expected = {**_catalog_entry("6205"), "provenance": "catalog"}
        assert expected == {
            "num_balls": 9,
            "ball_diameter_mm": 7.94,
            "pitch_diameter_mm": 39.04,
            "contact_angle_deg": 0.0,
            "provenance": "catalog",
        }
        analyzed = check_all_bearing_faults(GOLDEN_BEARING, FS, "6205", RPM)
        assert analyzed.get("bearing_geometry") == expected
        summary = await _summary(tool, bearing_id="6205")
        assert summary is not None
        assert summary.bearing_geometry is not None
        assert summary.bearing_geometry.model_dump() == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", TOOLS)
    async def test_the_geometry_route_echoes_the_geometry_given(
        self, golden_repo, tool
    ):
        summary = await _summary(tool, **ANGLED)
        assert summary is not None
        assert summary.bearing_geometry is not None
        assert summary.bearing_geometry.model_dump() == {
            **ANGLED,
            "provenance": EXPLICIT_GEOMETRY,
        }

    @pytest.mark.asyncio
    async def test_the_frequencies_route_echoes_none(self, golden_repo):
        analyzed = check_frequency_set(
            GOLDEN_BEARING, FS, {"BPFO": BPFO_6205_1800}, RPM
        )
        assert "bearing_geometry" in analyzed
        assert analyzed["bearing_geometry"] is None
        summary = await _summary(
            "check_bearing_faults", frequencies={"BPFO": BPFO_6205_1800}
        )
        assert summary.bearing_geometry is None

    @pytest.mark.parametrize("route", ["catalog", "geometry"])
    def test_the_echo_is_the_geometry_the_frequencies_came_from(self, route):
        if route == "catalog":
            summary = check_all_bearing_faults(GOLDEN_BEARING, FS, "6205", RPM)
        else:
            summary = bearing_analyzer.check_bearing_faults_from_geometry(
                GOLDEN_BEARING, FS, rpm=RPM, **ANGLED
            )
        echo = summary.get("bearing_geometry")
        assert echo is not None
        recomputed = calculate_bearing_frequencies(
            num_balls=echo["num_balls"],
            ball_diameter_mm=echo["ball_diameter_mm"],
            pitch_diameter_mm=echo["pitch_diameter_mm"],
            contact_angle_deg=echo["contact_angle_deg"],
            shaft_speed_rpm=RPM,
        )
        assert {k: summary["bearing_frequencies"][k] for k in LABELS} == {
            k: recomputed[k] for k in LABELS
        }


# --- An explicit geometry and the measurement point ---------------------------


class TestPointPrecedence:
    async def _diagnose_with_point(self, data_dir, repo, **declaration):
        _write_identified_signal(data_dir, "m_geometry", rpm=1500)
        repo.load_signal("m_geometry.csv")
        _declare_point(**declaration)
        result, refusal = await _outcome(
            _tool("diagnose_vibration", signal_id="m_geometry", **OTHER)
        )
        assert refusal is None
        assert result.parameter_sources["bearing_id"] == EXPLICIT_GEOMETRY
        assert result.bearing_id is None
        assert result.bearing_check.status == "assessed"
        summary = result.bearing_faults
        assert summary is not None
        assert summary.bearing_id is None
        assert summary.bearing_geometry is not None
        assert summary.bearing_geometry.model_dump() == {
            **OTHER,
            "provenance": EXPLICIT_GEOMETRY,
        }
        reference = await _tool(
            "check_bearing_faults", signal_id="m_geometry", rpm=1500.0, **OTHER
        )
        assert summary.bearing_frequencies == reference.bearing_frequencies

    @pytest.mark.asyncio
    async def test_an_explicit_geometry_wins_over_the_point_designation(
        self, data_dir, golden_repo
    ):
        await self._diagnose_with_point(data_dir, golden_repo)

    @pytest.mark.asyncio
    async def test_an_explicit_geometry_wins_over_point_fault_orders(
        self, data_dir, golden_repo
    ):
        await self._diagnose_with_point(
            data_dir,
            golden_repo,
            bearing_id=None,
            fault_orders={"BPFO": 3.585, "BPFI": 5.415},
        )


# --- The library ----------------------------------------------------------------


class TestLibraryRoute:
    def test_the_library_runs_the_geometry_route(self, data_dir):
        result = diagnosis_pipeline.diagnose_vibration(
            signal=GOLDEN_BEARING, fs=FS, rpm=RPM, signal_id=SIGNAL_ID, **ANGLED
        )
        assert result["bearing_check"]["status"] == "assessed"
        assert result["bearing_id"] is None
        summary = result["bearing_faults"]
        assert summary is not None
        assert summary.get("source") == "user-provided geometry"
        assert summary.get("bearing_geometry") == {
            **ANGLED,
            "provenance": EXPLICIT_GEOMETRY,
        }

    def test_the_library_geometry_route_degrades_on_an_empty_envelope_band(
        self, data_dir
    ):
        """At a sampling rate that leaves the envelope band empty, the geometry
        route degrades as the catalog route does, and its reason names the
        geometry given instead of a designation."""
        fs = 1000.0
        signal = GOLDEN_BEARING[::10]
        catalog = diagnosis_pipeline.diagnose_vibration(
            signal=signal, fs=fs, rpm=RPM, signal_id=SIGNAL_ID, bearing_id="6205"
        )["bearing_check"]
        result = diagnosis_pipeline.diagnose_vibration(
            signal=signal, fs=fs, rpm=RPM, signal_id=SIGNAL_ID, **CATALOG_GEOMETRY
        )
        check = result["bearing_check"]
        assert check["status"] == "not_computed"
        assert check["reason_code"] == "envelope_band_unusable"
        assert check["reason"] == (
            f"At fs={fs:g} Hz the envelope band of the bearing check, from 500 Hz "
            f"to just below the Nyquist frequency ({fs / 2:g} Hz), is empty, so no "
            f"envelope spectrum could be computed for the bearing geometry given."
        )
        assert check["remedy"] == catalog["remedy"]
        assert result["bearing_faults"] is None
        assert catalog["reason"].endswith(
            "no envelope spectrum could be computed for bearing '6205'."
        )

    def test_the_library_refuses_a_designation_with_a_geometry(self, data_dir):
        message = _refusal_of(
            diagnosis_pipeline.diagnose_vibration,
            signal=GOLDEN_BEARING,
            fs=FS,
            rpm=RPM,
            signal_id=SIGNAL_ID,
            bearing_id="6205",
            **OTHER,
        )
        assert message == _in_catalog_refusal("6205", OTHER, DIFFER)

    @pytest.mark.asyncio
    async def test_the_library_refuses_an_incomplete_geometry(self, golden_repo):
        reference = await _refusal(
            _tool("check_bearing_faults", signal_id=SIGNAL_ID, rpm=RPM, **PARTIAL)
        )
        assert reference is not None
        # Without its own refusal the library would go on to compute with a
        # missing diameter and fail with another exception; record any
        # exception as a message, so that case fails on the assertion below.
        try:
            diagnosis_pipeline.diagnose_vibration(
                signal=GOLDEN_BEARING,
                fs=FS,
                rpm=RPM,
                signal_id=SIGNAL_ID,
                **PARTIAL,
            )
            message = None
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
        assert message == f"ValueError: {reference}"

    def test_the_library_geometry_route_refuses_a_too_short_signal(self):
        """The geometry route keeps the catalog route's refusal of a signal too
        short for the envelope filter, word for word."""

        def outcome(**route):
            try:
                diagnosis_pipeline.diagnose_vibration(
                    signal=GOLDEN_BEARING[:20], fs=FS, rpm=RPM, **route
                )
            except Exception as exc:
                return f"{type(exc).__name__}: {exc}"
            return None

        reference = outcome(bearing_id="6205")
        assert reference is not None and "needs at least 28 samples" in reference
        assert outcome(**CATALOG_GEOMETRY) == reference


# --- No example designation is offered ----------------------------------------


class TestDescriptionGuard:
    def test_no_published_tool_description_offers_a_designation(self, listing):
        assert len(listing) >= MIN_TOOLS
        offers = [
            f"{name}: {found!r}"
            for name, tool in sorted(listing.items())
            for found in _offers(tool.get("description") or "")
        ]
        assert offers == []

    def test_no_plugin_skill_offers_a_designation(self):
        files = _skill_files()
        assert sum(path.name == "SKILL.md" for path in files) >= 9
        offers = [
            f"{path.relative_to(REPO_ROOT).as_posix()}: {found!r}"
            for path in files
            for found in _offers(path.read_text(encoding="utf-8"))
        ]
        assert offers == []

    def test_the_allowlist_has_no_dead_entry(self, listing):
        texts = [tool.get("description") or "" for tool in listing.values()]
        texts += [path.read_text(encoding="utf-8") for path in _skill_files()]
        dead = [entry for entry in ALLOWED if not any(entry in t for t in texts)]
        assert dead == []

    def test_the_pattern_matches_designations_and_not_measurements(self):
        for text in ("6205", "SKF 6205-2RS", "NU206", "22210", "FAG 7205"):
            assert DESIGNATION.search(text) is not None, text
        for text in ("1797", "107.36", "39.04", "350.0"):
            assert DESIGNATION.search(text) is None, text


# --- The published schema and texts -------------------------------------------


class TestSchemaAndTexts:
    def test_bearing_geometry_follows_source_with_the_approved_description(self):
        schema = BearingFaultsSummary.model_json_schema()
        names = list(schema["properties"])
        assert "bearing_geometry" in names
        assert names.index("bearing_geometry") == names.index("source") + 1
        assert "bearing_geometry" not in schema.get("required", [])
        assert schema["properties"]["bearing_geometry"].get("description") == (
            ECHO_DESCRIPTION
        )
        geometry = schema.get("$defs", {}).get("BearingGeometry")
        assert geometry is not None
        assert list(geometry["properties"]) == [
            "num_balls",
            "ball_diameter_mm",
            "pitch_diameter_mm",
            "contact_angle_deg",
            "provenance",
        ]
        assert geometry["properties"]["provenance"].get("enum") == [
            "catalog",
            EXPLICIT_GEOMETRY,
        ]

    def test_parameter_sources_name_explicit_geometry(self):
        assert get_args(DiagnosisParameterSource)[-1] == EXPLICIT_GEOMETRY
        description = DiagnosisResult.model_fields["parameter_sources"].description
        assert f"bearing_id only: {PARAMETER_SOURCE_FRAGMENT}'none' (no bearing" in (
            description
        )

    def test_bearing_check_status_uses_the_approved_not_requested_text(self):
        description = BearingCheckOutcome.model_fields["status"].description
        assert NOT_REQUESTED in description
        assert "'not_requested' (no bearing information" not in description

    def test_the_diagnose_vibration_description_carries_the_approved_texts(
        self, listing
    ):
        text = _collapsed(listing["diagnose_vibration"]["description"])
        for entry in DIAGNOSE_GEOMETRY_ARGS.values():
            assert _collapsed(entry) in text
        assert _collapsed(DIAGNOSE_BEARING_ID_ARG) in text
        assert _collapsed(NOT_REQUESTED) in text
        assert _collapsed(BEARING_ID_ARG_BEFORE) not in text
        assert _collapsed(NOT_REQUESTED_BEFORE) not in text

    def test_the_example_descriptions_carry_the_approved_texts(self, listing):
        for tool, after in EXAMPLE_TEXTS.items():
            assert _collapsed(after) in _collapsed(listing[tool]["description"]), tool

    def test_the_diagnose_vibration_input_schema_has_the_four_parameters(self, listing):
        schema = listing["diagnose_vibration"]["inputSchema"]
        properties = schema["properties"]
        assert properties["num_balls"]["anyOf"] == [
            {"type": "integer"},
            {"type": "null"},
        ]
        for name in ("ball_diameter_mm", "pitch_diameter_mm"):
            assert properties[name]["anyOf"] == [{"type": "number"}, {"type": "null"}]
        for name in ("num_balls", "ball_diameter_mm", "pitch_diameter_mm"):
            assert properties[name].get("default") is None
        assert properties["contact_angle_deg"]["type"] == "number"
        assert properties["contact_angle_deg"]["default"] == 0.0
        assert schema["required"] == ["signal_id"]
