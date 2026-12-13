import base64
import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import pytest
from mcp.server.mcpserver import MCPServer

from examples.adapters.mqtt_capture import bridge
from examples.adapters.mqtt_capture.bridge import Collector
from predictive_maintenance_mcp.mcp_tools.acquisition_tools import register
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository


def message(**fields):
    return json.dumps({"capture_id": "burst-1", **fields}).encode()


def metadata(**overrides):
    return message(
        **(
            {
                "sample_format": "float32",
                "sample_count": 4,
                "sampling_rate": 25600,
                "signal_unit": "g",
            }
            | overrides
        )
    )


def chunk(index, *values, **overrides):
    data = struct.pack("<" + "f" * len(values), *values)
    return message(
        **(
            {"index": index, "total": 2, "data_b64": base64.b64encode(data).decode()}
            | overrides
        )
    )


class BridgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)
        self.now = 0
        self.bridge = Collector(self.output, ttl=5, clock=lambda: self.now)

    def test_out_of_order_duplicate_and_metadata_last(self):
        part_1 = chunk(1, 1.25, 3.5)
        for part in (part_1, part_1, chunk(0, 0.5, -2)):
            self.assertIsNone(self.bridge.accept("chunk", part))
        self.assertEqual(list(self.output.iterdir()), [])
        capture = self.bridge.accept("metadata", metadata(), retained=True)
        self.assertEqual(
            struct.unpack("<4f", capture.read_bytes()), (0.5, -2, 1.25, 3.5)
        )
        companion = capture.with_name(capture.stem + "_metadata.json")
        self.assertEqual(
            json.loads(companion.read_text()),
            {
                "sample_format": "float32",
                "sampling_rate": 25600,
                "signal_unit": "g",
                "byte_order": "little",
            },
        )
        self.assertIsNone(self.bridge.accept("chunk", part_1))

    def test_missing_chunk_expiry(self):
        self.bridge.accept("metadata", metadata())
        self.bridge.accept("chunk", chunk(0, 1.0, 2.0))
        self.now = 6
        self.assertIsNone(self.bridge.accept("chunk", chunk(1, 3.0, 4.0)))
        self.assertEqual(list(self.output.iterdir()), [])

    def test_conflicting_duplicate_drops_burst(self):
        self.bridge.accept("metadata", metadata())
        self.bridge.accept("chunk", chunk(0, 1.0, 2.0))
        with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
            self.bridge.accept("chunk", chunk(0, 2.0, 3.0))
        self.assertIsNone(self.bridge.accept("chunk", chunk(1, 3.0, 4.0)))
        self.assertEqual(list(self.output.iterdir()), [])

    def test_metadata_conflict_drops_burst(self):
        self.bridge.accept("metadata", metadata())
        with self.assertRaisesRegex(ValueError, "conflicting metadata"):
            self.bridge.accept("metadata", metadata(sampling_rate=12800))
        self.assertIsNone(self.bridge.accept("chunk", chunk(0, 1, 2)))
        self.assertIsNone(self.bridge.accept("chunk", chunk(1, 3, 4)))
        self.assertEqual(list(self.output.iterdir()), [])

    def test_counts_do_not_match(self):
        self.bridge.accept("metadata", metadata(sample_count=3))
        self.bridge.accept("chunk", chunk(0, 1, 2))
        with self.assertRaisesRegex(ValueError, "byte count"):
            self.bridge.accept("chunk", chunk(1, 3, 4))
        self.assertEqual(list(self.output.iterdir()), [])

    def test_array_mapping_and_big_endian(self):
        bridge = Collector(
            self.output, fields={"capture_id": "id", "values": "samples"}
        )
        meta = json.loads(metadata(sample_format="float64", byte_order="big"))
        meta["id"] = meta.pop("capture_id")
        bridge.accept("metadata", json.dumps(meta).encode())
        item = {"id": "burst-1", "index": 0, "total": 1, "samples": [1, -2, 3.25, 4]}
        path = bridge.accept("chunk", json.dumps(item).encode())
        self.assertEqual(struct.unpack(">4d", path.read_bytes()), (1, -2, 3.25, 4))

    def test_retained_chunk_is_ignored(self):
        self.bridge.accept("metadata", metadata())
        self.bridge.accept("chunk", chunk(0, 1, 2), retained=True)
        self.bridge.accept("chunk", chunk(1, 3, 4))
        self.assertEqual(list(self.output.iterdir()), [])

    def test_nonfinite_raw_data_is_rejected(self):
        self.bridge.accept("metadata", metadata())
        self.bridge.accept("chunk", chunk(0, 1, 2))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.bridge.accept("chunk", chunk(1, float("nan"), 4))
        self.assertEqual(list(self.output.iterdir()), [])

    def test_invalid_id_and_bounds(self):
        with self.assertRaisesRegex(ValueError, "invalid capture ID"):
            self.bridge.accept("metadata", metadata(capture_id="../escape"))
        self.bridge.accept("metadata", metadata())
        with self.assertRaises(ValueError):
            self.bridge.accept("chunk", chunk(0, 1, 2, total=5000))
        self.assertEqual(list(self.output.iterdir()), [])

    def test_json_recursion_rejection_preserves_in_progress_capture(self):
        self.bridge.accept("metadata", metadata())
        self.bridge.accept("chunk", chunk(0, 1, 2))
        part = chunk(1, 3, 4)
        with patch.object(bridge.json, "loads", side_effect=RecursionError):
            with self.assertRaisesRegex(ValueError, "too deeply nested"):
                self.bridge.accept("chunk", part)
        self.assertEqual(list(self.output.iterdir()), [])
        capture = self.bridge.accept("chunk", part)
        self.assertEqual(struct.unpack("<4f", capture.read_bytes()), (1, 2, 3, 4))

    def test_failed_data_publication_rolls_back_metadata(self):
        self.bridge.accept("metadata", metadata())
        self.bridge.accept("chunk", chunk(0, 1, 2))
        link = os.link

        def fail_data(src, dest):
            if dest.suffix == ".bin":
                raise OSError("simulated failure")
            link(src, dest)

        with patch.object(bridge.os, "link", side_effect=fail_data):
            with self.assertRaises(bridge.PublicationError) as caught:
                self.bridge.accept("chunk", chunk(1, 3, 4))
        self.assertEqual(caught.exception.capture_id, "burst-1")
        self.assertEqual(list(self.output.iterdir()), [])


TOPICS = {"captures/chunk": "chunk", "captures/metadata": "metadata"}


def dispatch(collector, kind, payload, *, retain=False):
    bridge.handle_message(
        collector,
        TOPICS,
        SimpleNamespace(topic=f"captures/{kind}", payload=payload, retain=retain),
    )


def test_main_stops_on_write_failure(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(
        "sys.argv",
        [
            "bridge.py",
            "--chunks-topic",
            "captures/chunk",
            "--metadata-topic",
            "captures/metadata",
            "--output",
            str(tmp_path),
        ],
    )
    client = Mock()
    after_failure = Mock()

    def make_client(collector, _chunks_topic, _metadata_topic):
        def run_loop():
            dispatch(collector, "metadata", metadata())
            dispatch(collector, "chunk", chunk(0, 1, 2))
            dispatch(collector, "chunk", chunk(1, 3, 4))
            after_failure()

        client.loop_forever.side_effect = run_loop
        return client

    monkeypatch.setattr(bridge, "mqtt_client", make_client)
    monkeypatch.setattr(
        bridge,
        "_publish",
        Mock(side_effect=PermissionError(13, "private path or value")),
    )
    assert bridge.main() == 1
    after_failure.assert_not_called()
    client.disconnect.assert_called_once()
    assert list(tmp_path.iterdir()) == []
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert errors == ["could not publish capture burst-1 (PermissionError, errno=13)"]
    assert "private path or value" not in caplog.text


def test_callback_does_not_swallow_unexpected_errors():
    collector = Mock()
    collector.accept.side_effect = RuntimeError("unexpected")
    with pytest.raises(RuntimeError, match="unexpected"):
        dispatch(collector, "chunk", b"{}")


@pytest.mark.asyncio
async def test_callback_capture_loads_through_registered_mcp_tool(
    sandbox_data_dir, caplog
):
    out = sandbox_data_dir / "mqtt"
    collector = Collector(out)
    dispatch(collector, "metadata", metadata(), retain=True)
    dispatch(collector, "chunk", chunk(1, 1.25, 3.5))
    dispatch(collector, "chunk", b'{"private":')
    assert "rejected MQTT payload" in caplog.text
    assert "private" not in caplog.text
    assert list(out.iterdir()) == []
    dispatch(collector, "chunk", chunk(0, 0.5, -2.0))

    server = MCPServer("test-mqtt-adapter")
    register(server)
    tools = {tool.name: tool.fn for tool in server._tool_manager._tools.values()}
    repo = get_repository()
    signal_id = "mqtt_adapter_fixture"
    try:
        result = await tools["load_signal"](
            ctx=AsyncMock(), filepath="mqtt/capture-burst-1.bin", signal_id=signal_id
        )
        assert result.sampling_rate == 25600
        assert result.signal_unit == "g"
        assert repo.get_signal(signal_id).tolist() == [0.5, -2.0, 1.25, 3.5]
    finally:
        repo.clear_signal(signal_id)
