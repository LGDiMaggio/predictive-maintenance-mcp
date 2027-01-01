"""Tests for the DAQ settings-file adapter (``examples/adapters/daq_ini``)."""

import json
import struct
from unittest.mock import AsyncMock

from mcp.server.mcpserver import MCPServer
import numpy as np
import pytest

from examples.adapters.daq_ini import ini_to_companion as adapter
from predictive_maintenance_mcp.mcp_tools.acquisition_tools import register
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository


@pytest.fixture
def pair(tmp_path):
    """A four-frame, two-channel capture and its settings file."""
    capture, config = tmp_path / "cap.bin", tmp_path / "cap.ini"
    capture.write_bytes(struct.pack("<8f", *range(8)))
    config.write_text(adapter.EXAMPLE_INI, encoding="utf-8")
    return capture, config


@pytest.mark.asyncio
async def test_example_loads_without_declared_parameters(sandbox_data_dir):
    assert adapter.main(["--example", str(sandbox_data_dir / "daq")]) == 0

    server = MCPServer("test-daq-ini-adapter")
    register(server)
    load = {t.name: t.fn for t in server._tool_manager._tools.values()}["load_signal"]
    repo = get_repository()
    t = np.arange(2560) / 25600
    expected = {
        0: np.sin(2 * np.pi * 50 * t),
        1: 0.5 * np.sin(2 * np.pi * 120 * t),
    }
    try:
        for channel, samples in expected.items():
            override = {"channel_index": channel} if channel else {}
            info = await load(
                ctx=AsyncMock(),
                filepath="daq/daq_example.bin",
                signal_id=f"daq_ini_{channel}",
                **override,
            )
            assert (info.sampling_rate, info.signal_unit) == (25600, "g")
            np.testing.assert_allclose(
                repo.get_signal(f"daq_ini_{channel}"), samples, atol=1e-6
            )
    finally:
        for channel in expected:
            repo.clear_signal(f"daq_ini_{channel}")


def test_settings_map_to_the_declaration(pair):
    capture, config = pair
    text = adapter.EXAMPLE_INI.replace("FLOAT32_LE", "FLOAT32_BE")
    config.write_text(text.replace("unit = g", "unit = m/s^2"), encoding="utf-8")
    companion = adapter.write_companion(capture, config, channel=1)
    assert companion.name == "cap_metadata.json"
    assert json.loads(companion.read_text(encoding="utf-8")) == {
        "sampling_rate": 25600.0,
        "signal_unit": "m/s2",
        "sample_format": "float32",
        "byte_order": "big",
        "n_channels": 2,
        "channel_index": 1,
        "header_offset": 0,
        "channel_names": ["motor_de_h", "motor_de_v"],
        "daq_model": "EXAMPLE-DAQ-2",
        "daq_serial": "000123",
    }


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("FLOAT32_LE", "INT24_LE", "unsupported data_type 'INT24_LE'"),
        ("unit = g", "unit = mil", "unsupported unit in"),
        ("sample_rate_hz = 25600", "", "no 'sample_rate_hz'"),
        ("= 25600", "= nan", "must be above zero"),
        ("= 25600", "= 25,600", "could not convert"),
        ("channels = 2", "channels = 0", "must be 1 or more"),
        ("channels = 2", "channels = 3", "no unit in"),
        ("[acquisition]", "[other]", "no 'acquisition'"),
        ("motor_de_v\nunit = g", "motor_de_v\nunit = mm/s", "different units"),
    ],
)
def test_unusable_settings_are_refused(pair, old, new, message):
    capture, config = pair
    assert old in adapter.EXAMPLE_INI
    config.write_text(adapter.EXAMPLE_INI.replace(old, new), encoding="utf-8")
    with pytest.raises(adapter.AdapterError, match=message):
        adapter.write_companion(capture, config)
    assert not capture.with_name("cap_metadata.json").exists()


@pytest.mark.parametrize("size", [0, 4, 30])
def test_capture_that_does_not_fit_the_channel_count_is_refused(pair, size):
    capture, config = pair
    capture.write_bytes(bytes(size))
    with pytest.raises(adapter.AdapterError, match="whole number of 8-byte frames"):
        adapter.write_companion(capture, config)


def test_existing_companion_is_kept_unless_forced(pair, capsys):
    capture, config = pair
    companion = capture.with_name("cap_metadata.json")
    companion.write_text("{}", encoding="utf-8")
    args = [str(capture), "--config", str(config)]
    assert adapter.main(args) == 1
    assert "already exists" in capsys.readouterr().err
    assert companion.read_text(encoding="utf-8") == "{}"
    assert adapter.main([*args, "--force"]) == 0
    assert json.loads(companion.read_text(encoding="utf-8"))["n_channels"] == 2
