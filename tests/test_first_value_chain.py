"""A seeded synthetic chain that reaches one verifiable result without real data.

The chain uses only registered tools and the server's own signal generator, in
the order a first session takes:

1. generate a 25 Hz tone with a fixed seed, declared as acceleration in g;
2. analyse its spectrum;
3. assess its ISO severity, which has one known answer for this seed;
4. ask for a diagnosis without a shaft speed (refused, with remedies);
5. diagnose it at the speed the generator documents for the tone;
6. withhold the unit on a byte-identical copy (severity refused, with a
   remedy, while the spectrum still runs);
7. read the shaft-order evidence, where a pattern that is not observed is not
   reported as health.

Only structured fields are pinned: statuses and reason codes declared in the
tools' output schemas, parameter sources, the declared-unit requirement, one
numeric answer within a stated tolerance, the presence of the reason and
remedy fields of a refusal block, and, for the two refusals raised as errors
(which carry no structured fields), the signal they name and the tool and
parameter names their remedy gives. No server sentence, verdict text,
evidence grade, recommendation or action is pinned. No bearing check runs on a
generated signal: the generator's impulse rate is not tied to any shaft speed
or bearing geometry, so a bearing result on it could be an artifact of the
generator.
"""

import math
import shutil
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from mcp.server.mcpserver import MCPServer

from predictive_maintenance_mcp.mcp_tools import register_all
from predictive_maintenance_mcp.models import ISOSeverityRefusal
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository

# Fixed inputs of the chain. The tone's speed is the one the generator
# documents for it (a 25 Hz tone, 1500 rpm); no other generated signal has a
# documented speed, so no other signal is given one.
FS_HZ = 10_000.0
DURATION_S = 10.0
NOISE_G = 0.1
TONE_SEED = 101
TONE_HZ = 25.0
TONE_RPM = 1500.0

# Tolerance for the dominant line of a spectrum, fixed here and never read from
# the result under test: one bin of analyze_fft's default leading 1.0 s
# segment (sampling rate / segment samples = 1.0 Hz), the tolerance other
# analyze_fft tests in this suite use for a pure tone.
FFT_PEAK_TOLERANCE_HZ = 1.0

# Known severity answer for this seed: the RMS velocity the server reports for
# the tone over the 10-1000 Hz band, rounded to two decimals, and the
# tolerance that rounding implies.
KNOWN_RMS_VELOCITY_MM_S = 44.10
KNOWN_ANSWER_TOLERANCE_MM_S = 0.005

# Independent check of the same value from formulas only, so the pin above is
# not just a copy of the code's output. A 1 g sine at f Hz integrates to a
# velocity amplitude of g / (2 pi f), and its RMS is that over sqrt(2).
# White noise of standard deviation NOISE_G spreads its variance evenly up to
# Nyquist; integrated to velocity over 10-1000 Hz it adds in quadrature.
STANDARD_GRAVITY_M_S2 = 9.80665
ANALYTIC_TOLERANCE_REL = 0.005


def _analytic_rms_velocity_mm_s() -> float:
    g_mm_s2 = STANDARD_GRAVITY_M_S2 * 1000.0
    tone = g_mm_s2 / (2.0 * math.pi * TONE_HZ) / math.sqrt(2.0)
    noise_psd = (NOISE_G * g_mm_s2) ** 2 / (FS_HZ / 2.0)
    noise_var = noise_psd * (1.0 / 10.0 - 1.0 / 1000.0) / (2.0 * math.pi) ** 2
    return math.sqrt(tone**2 + noise_var)


# ISO 10816-3:2009 zone boundaries for machine group 2 on a rigid support,
# the defaults of the severity and diagnosis tools.
GROUP2_RIGID_BOUNDARIES_MM_S = {"AB": 1.4, "BC": 2.8, "CD": 4.5}

# The four units a caller may declare; a refusal's remedy names each of them.
DECLARABLE_UNITS = ("'g'", "'m/s2'", "'mm/s'", "'m/s'")


@pytest.fixture(scope="module")
def tools():
    mcp = MCPServer("first-value-chain")
    register_all(mcp)
    return {t.name: t.fn for t in mcp._tool_manager._tools.values()}


@pytest.fixture
def ctx():
    return AsyncMock()


@pytest.fixture
def chain(sandbox_data_dir, tmp_path, monkeypatch):
    """Empty signal and model folders, and a clean repository.

    The model folder is emptied for the diagnosis pipeline too, so a model
    trained in a developer's checkout cannot add an anomaly verdict here.
    """
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    for target in (
        "predictive_maintenance_mcp.mcp_tools.diagnostics_tools.MODELS_DIR",
        "predictive_maintenance_mcp.decision_support.diagnosis_pipeline.MODELS_DIR",
    ):
        monkeypatch.setattr(target, models_dir)
    repo = get_repository()
    repo.clear_all()
    yield sandbox_data_dir
    repo.clear_all()


async def _generate_tone(tools, ctx):
    return await tools["generate_test_signal"](
        signal_type="imbalance",
        duration=DURATION_S,
        sampling_rate=FS_HZ,
        noise_level=NOISE_G,
        random_seed=TONE_SEED,
        ctx=ctx,
    )


async def _unit_withheld_copy(tools, ctx, signals_dir: Path, tone) -> str:
    """Load the tone's exact bytes again, without a companion declaring a unit."""
    copy = signals_dir / "tone_unit_withheld.csv"
    shutil.copyfile(tone.filepath, copy)
    assert copy.read_bytes() == Path(tone.filepath).read_bytes()
    info = await tools["load_signal"](
        ctx=ctx, filepath=copy.name, signal_id="tone_unit_withheld", sampling_rate=FS_HZ
    )
    assert info.signal_unit is None
    return info.signal_id


# ---------------------------------------------------------------------------
# 1. Generation: declared unit, seeded, reproducible
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_generated_tone_declares_its_unit_and_its_seed(tools, chain, ctx):
    tone = await _generate_tone(tools, ctx)

    assert tone.signal_unit == "g"
    assert tone.sampling_rate == FS_HZ
    assert tone.num_samples == int(FS_HZ * DURATION_S)
    assert tone.source_metadata["generator"] == "generate_test_signal"
    assert tone.source_metadata["signal_unit"] == "g"
    assert tone.source_metadata["random_seed"] == TONE_SEED


@pytest.mark.asyncio
async def test_the_same_seed_gives_the_same_samples_and_the_same_severity(
    tools, chain, ctx
):
    first = await _generate_tone(tools, ctx)
    second = await _generate_tone(tools, ctx)

    assert first.signal_id != second.signal_id
    assert Path(first.filepath).read_bytes() == Path(second.filepath).read_bytes()

    sev_first = await tools["assess_severity"](ctx=ctx, signal_id=first.signal_id)
    sev_second = await tools["assess_severity"](ctx=ctx, signal_id=second.signal_id)
    assert sev_first.rms_velocity_mm_s == sev_second.rms_velocity_mm_s


# ---------------------------------------------------------------------------
# 2. Analysis
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_spectrum_peaks_at_the_generated_tone(tools, chain, ctx):
    tone = await _generate_tone(tools, ctx)

    fft = await tools["analyze_fft"](ctx=ctx, signal_id=tone.signal_id)

    assert abs(fft.peak_frequency - TONE_HZ) <= FFT_PEAK_TOLERANCE_HZ


# ---------------------------------------------------------------------------
# 3. Severity: the known answer
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_severity_reproduces_the_known_velocity_answer(tools, chain, ctx):
    tone = await _generate_tone(tools, ctx)

    sev = await tools["assess_severity"](ctx=ctx, signal_id=tone.signal_id)

    assert sev.status == "assessed"
    assert sev.original_unit == "g"
    assert sev.unit_conversion_performed is True
    assert sev.rms_velocity_mm_s == pytest.approx(
        KNOWN_RMS_VELOCITY_MM_S, abs=KNOWN_ANSWER_TOLERANCE_MM_S
    )
    assert sev.rms_velocity_mm_s == pytest.approx(
        _analytic_rms_velocity_mm_s(), rel=ANALYTIC_TOLERANCE_REL
    )
    assert sev.boundaries == GROUP2_RIGID_BOUNDARIES_MM_S
    assert sev.zone == "D"


# ---------------------------------------------------------------------------
# 4. Declared-unit requirement
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_severity_without_a_declared_unit_is_refused_with_a_remedy(
    tools, chain, ctx
):
    tone = await _generate_tone(tools, ctx)
    withheld = await _unit_withheld_copy(tools, ctx, chain, tone)

    with pytest.raises(ValueError) as refusal:
        await tools["assess_severity"](ctx=ctx, signal_id=withheld)

    message = str(refusal.value)
    assert f"'{withheld}'" in message
    assert "load_signal(" in message
    assert "signal_unit=" in message
    for unit in DECLARABLE_UNITS:
        assert unit in message


@pytest.mark.asyncio
async def test_declaring_the_unit_on_a_copy_of_the_same_bytes_gives_the_same_answer(
    tools, chain, ctx
):
    tone = await _generate_tone(tools, ctx)
    copy = chain / "tone_unit_declared.csv"
    shutil.copyfile(tone.filepath, copy)

    declared = await tools["load_signal"](
        ctx=ctx,
        filepath=copy.name,
        signal_id="tone_unit_declared",
        sampling_rate=FS_HZ,
        signal_unit="g",
    )
    assert declared.signal_unit == "g"

    sev = await tools["assess_severity"](ctx=ctx, signal_id=declared.signal_id)
    original = await tools["assess_severity"](ctx=ctx, signal_id=tone.signal_id)
    assert sev.rms_velocity_mm_s == original.rms_velocity_mm_s
    assert sev.rms_velocity_mm_s == pytest.approx(
        KNOWN_RMS_VELOCITY_MM_S, abs=KNOWN_ANSWER_TOLERANCE_MM_S
    )


# ---------------------------------------------------------------------------
# 5. Diagnosis
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_diagnosis_without_a_shaft_speed_is_refused_with_three_remedies(
    tools, chain, ctx
):
    tone = await _generate_tone(tools, ctx)

    with pytest.raises(ValueError) as refusal:
        await tools["diagnose_vibration"](ctx=ctx, signal_id=tone.signal_id)

    message = str(refusal.value)
    assert f"'{tone.signal_id}'" in message
    # The three ways to provide a speed: the call, the companion's measurement
    # object, and the measurement point's declaration.
    assert "rpm=" in message
    assert '"measurement"' in message
    assert "declare_measurement_point(" in message


@pytest.mark.asyncio
async def test_a_diagnosis_at_the_documented_speed_reports_its_sources(
    tools, chain, ctx
):
    tone = await _generate_tone(tools, ctx)
    sev = await tools["assess_severity"](ctx=ctx, signal_id=tone.signal_id)

    diag = await tools["diagnose_vibration"](
        ctx=ctx, signal_id=tone.signal_id, rpm=TONE_RPM
    )

    assert diag.parameter_sources == {
        "rpm": "explicit",
        "bearing_id": "none",
        "machine_group": "default",
        "support_type": "default",
    }
    assert diag.iso_severity.status == "assessed"
    assert diag.iso_severity.rms_velocity_mm_s == sev.rms_velocity_mm_s
    assert diag.iso_severity.zone == sev.zone
    assert abs(diag.fft_summary["peak_frequency_hz"] - TONE_HZ) <= FFT_PEAK_TOLERANCE_HZ
    # No bearing was named, so no bearing check ran and no bearing result exists.
    assert diag.bearing_check.status == "not_requested"
    assert diag.bearing_faults is None


@pytest.mark.asyncio
async def test_a_diagnosis_without_a_declared_unit_withholds_severity_only(
    tools, chain, ctx
):
    tone = await _generate_tone(tools, ctx)
    withheld = await _unit_withheld_copy(tools, ctx, chain, tone)

    diag = await tools["diagnose_vibration"](ctx=ctx, signal_id=withheld, rpm=TONE_RPM)

    iso = diag.iso_severity
    assert isinstance(iso, ISOSeverityRefusal)
    assert iso.status == "refused"
    assert iso.signal_id == withheld
    assert iso.reason.strip()
    assert iso.remedy.strip()
    # A refusal carries no zone, so no zone can be read from it as a health
    # verdict, and the severity tool itself withholds a verdict on the same
    # signal.
    assert "zone" not in iso.model_dump()
    with pytest.raises(ValueError):
        await tools["assess_severity"](ctx=ctx, signal_id=withheld)
    # The spectrum does not need the unit and still runs.
    assert abs(diag.fft_summary["peak_frequency_hz"] - TONE_HZ) <= FFT_PEAK_TOLERANCE_HZ


# ---------------------------------------------------------------------------
# 6. Shaft-order evidence: not observed is not health
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shaft_order_patterns_not_observed_are_not_reported_as_health(
    tools, chain, ctx
):
    tone = await _generate_tone(tools, ctx)

    result = await tools["assess_shaft_fault_evidence"](
        ctx=ctx, signal_ids=[tone.signal_id], rpm=TONE_RPM
    )

    # Every status and reason code below is a declared value of this tool's
    # output schema; no statement or summary sentence is read.
    assert result.experimental is True
    assert result.limitations
    by_family = {h.family: h for h in result.hypotheses}
    assert set(by_family) == {"unbalance", "misalignment", "looseness", "resonance"}

    # The tone's 1x line is an observed pattern, and it still attributes no
    # fault: the direction is undeclared and the attribution is not validated.
    unbalance = by_family["unbalance"]
    assert unbalance.status == "inconclusive"
    assert unbalance.pattern_observed is True
    assert set(unbalance.reasons) == {
        "direction_undeclared",
        "level_not_evaluable",
        "attribution_not_validated",
    }

    # Absent patterns are "not observed", which does not exclude the fault.
    for family in ("misalignment", "looseness"):
        assert by_family[family].status == "not_observed"
        assert by_family[family].pattern_observed is False

    assert by_family["resonance"].status == "not_assessable_from_record"
    assert by_family["resonance"].pattern_observed is None
