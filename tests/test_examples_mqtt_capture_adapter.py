import base64
import json
import os
from pathlib import Path
import random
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
                "byte_order": "little",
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
        self.assertNotIn("burst-1", self.bridge.pending)
        self.assertIsNone(self.bridge.accept("chunk", chunk(1, 3.0, 4.0)))
        self.assertEqual(list(self.output.iterdir()), [])

    def test_metadata_conflict_drops_burst(self):
        self.bridge.accept("metadata", metadata())
        with self.assertRaisesRegex(ValueError, "conflicting metadata"):
            self.bridge.accept("metadata", metadata(sampling_rate=12800))
        self.assertNotIn("burst-1", self.bridge.pending)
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
        collector = Collector(
            self.output, fields={"capture_id": "id", "values": "samples"}
        )
        meta = json.loads(metadata(sample_format="float64", byte_order="big"))
        meta["id"] = meta.pop("capture_id")
        collector.accept("metadata", json.dumps(meta).encode())
        item = {"id": "burst-1", "index": 0, "total": 1, "samples": [1, -2, 3.25, 4]}
        path = collector.accept("chunk", json.dumps(item).encode())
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

    def test_real_deeply_nested_payload_rejected_without_breaking_in_flight(self):
        self.bridge.accept("metadata", metadata())
        self.bridge.accept("chunk", chunk(0, 1, 2))
        nested = b"[" * 100_000 + b"]" * 100_000
        with self.assertRaises(ValueError):
            self.bridge.accept("chunk", nested)
        capture = self.bridge.accept("chunk", chunk(1, 3, 4))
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

    def test_limits_enforce_errors_while_in_flight_capture_completes(self):
        now = 0
        collector = Collector(
            self.output,
            ttl=5,
            max_active=2,
            max_bytes=16,
            clock=lambda: now,
        )
        # Start a valid capture in flight (4 float32 samples = 16 bytes)
        collector.accept("metadata", metadata(capture_id="good-1"))
        collector.accept("chunk", chunk(0, 1.0, 2.0, capture_id="good-1"))

        # 1. Message size limit (> 2 * max_bytes + 2048)
        oversized = b'{"capture_id":"oversize","pad":"' + b"x" * 2100 + b'"}'
        with self.assertRaisesRegex(ValueError, "message exceeds size limit"):
            collector.accept("metadata", oversized)

        # 2. Sample count cap (max_bytes // 4 == 4 for float32)
        with self.assertRaisesRegex(ValueError, r"expected an integer in \[1, 4\]"):
            collector.accept(
                "metadata", metadata(capture_id="too-many-samples", sample_count=5)
            )

        # 3. Array length limit (max_bytes // 8 == 2)
        with self.assertRaisesRegex(ValueError, "invalid or oversized sample array"):
            collector.accept(
                "chunk",
                message(capture_id="big-array", index=0, total=1, values=[1, 2, 3]),
            )

        # 4. Buffer limit (two 12-byte chunks = 24 > 16)
        collector.accept("chunk", chunk(0, 1, 2, 3, capture_id="big-buf"))
        with self.assertRaisesRegex(ValueError, "capture exceeds buffer limit"):
            collector.accept("chunk", chunk(1, 4, 5, 6, capture_id="big-buf"))
        self.assertNotIn("big-buf", collector.pending)

        # 5. Captures in flight limit (max_active=2: good-1 + good-2 fill slots)
        collector.accept("metadata", metadata(capture_id="good-2"))
        with self.assertRaisesRegex(ValueError, "too many captures in flight"):
            collector.accept("metadata", metadata(capture_id="overflow-1"))
        # Later chunk for refused capture is dropped silently without taking a slot
        self.assertIsNone(
            collector.accept("chunk", chunk(0, 1, 2, capture_id="overflow-1"))
        )

        # Already in-flight capture still completes cleanly
        capture = collector.accept("chunk", chunk(1, 3.0, 4.0, capture_id="good-1"))
        self.assertEqual(struct.unpack("<4f", capture.read_bytes()), (1, 2, 3, 4))

    def test_blocked_table_evicts_oldest_and_expires(self):
        now = 0
        collector = Collector(
            self.output,
            ttl=5,
            max_active=1,
            max_blocked=2,
            clock=lambda: now,
        )
        collector.accept("metadata", metadata(capture_id="active-1"))
        for idx in (1, 2, 3):
            with self.assertRaisesRegex(ValueError, "too many captures in flight"):
                collector.accept("metadata", metadata(capture_id=f"refused-{idx}"))
        # Oldest ("refused-1") evicted when "refused-3" arrived
        self.assertEqual(list(collector.blocked.keys()), ["refused-2", "refused-3"])
        now = 6
        collector._expire(now)
        self.assertEqual(collector.blocked, {})

    def test_seeded_multi_producer_recovers_within_one_ttl(self):
        rng = random.Random(2026)
        now = 0.0
        ttl = 5.0
        collector = Collector(self.output, ttl=ttl, max_active=2, clock=lambda: now)

        def send(at, kind, payload):
            nonlocal now
            now = at
            return collector.accept(kind, payload)

        holders = ["holding-0", "holding-1"]
        refused = ["refused-0", "refused-1"]
        for cid in holders:
            send(0, "metadata", metadata(capture_id=cid))
        self.assertEqual(len(collector.pending), collector.max_active)

        # Declarations are refused while holders fill the table. Delayed
        # fragments from these producers cannot complete without declarations.
        for cid in refused:
            with self.assertRaisesRegex(ValueError, "too many captures in flight"):
                send(0.9, "metadata", metadata(capture_id=cid))
        for cid in holders:
            self.assertIsNotNone(
                send(1, "chunk", chunk(0, 1, 2, 3, 4, capture_id=cid, total=1))
            )
        rng.shuffle(refused)
        for offset, cid in enumerate(refused):
            send(1.2 + offset * 0.1, "chunk", chunk(0, 1, 2, capture_id=cid))
        end_of_bad_traffic = now

        # Normal offered load fits exactly in two active slots. On the old
        # code, both delayed fragments squat for a full TTL, refusing every
        # legitimate attempt before this deadline.
        recovered = set()
        for tick in range(2, 6):
            ids = [f"valid-{producer}-{tick}" for producer in range(2)]
            events = [
                (kind, body)
                for cid in ids
                for kind, body in (
                    ("metadata", metadata(capture_id=cid)),
                    ("chunk", chunk(0, 1, 2, capture_id=cid)),
                    ("chunk", chunk(1, 3, 4, capture_id=cid)),
                )
            ]
            rng.shuffle(events)
            for offset, (kind, body) in enumerate(events):
                try:
                    result = send(tick + offset * 0.05, kind, body)
                except ValueError:
                    continue
                if result and now <= end_of_bad_traffic + ttl:
                    self.assertEqual(
                        struct.unpack("<4f", result.read_bytes()), (1, 2, 3, 4)
                    )
                    recovered.add(result.stem)

        self.assertEqual(
            recovered,
            {
                f"capture-valid-{producer}-{tick}"
                for tick in range(2, 6)
                for producer in range(2)
            },
        )
        self.assertEqual(collector.pending, {})


TOPICS = {"captures/chunk": "chunk", "captures/metadata": "metadata"}


def dispatch(collector, kind, payload, *, retain=False):
    bridge.handle_message(
        collector,
        TOPICS,
        SimpleNamespace(topic=f"captures/{kind}", payload=payload, retain=retain),
    )


def test_discarded_and_refused_captures_logged_once_without_payload(tmp_path, caplog):
    now = 0
    collector = Collector(tmp_path, ttl=5, max_active=1, clock=lambda: now)
    with caplog.at_level("WARNING", logger="mqtt-capture"):
        dispatch(collector, "metadata", metadata(capture_id="c-1"))
        # Conflicting metadata discards c-1 and logs once
        dispatch(
            collector,
            "metadata",
            metadata(capture_id="c-1", sampling_rate=12800),
        )
        # Follow-up messages for discarded c-1 are silently dropped
        dispatch(collector, "chunk", chunk(0, 1, 2, capture_id="c-1"))
        dispatch(collector, "chunk", chunk(1, 3, 4, capture_id="c-1"))

        # Fill the single slot, then trigger a refused capture
        dispatch(collector, "metadata", metadata(capture_id="c-2"))
        dispatch(collector, "metadata", metadata(capture_id="c-3"))
        dispatch(collector, "chunk", chunk(0, 1, 2, capture_id="c-3"))

    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warnings == [
        "rejected capture c-1: conflicting metadata",
        "refused capture c-3: too many captures in flight",
    ]


@pytest.mark.parametrize("metadata_first", [True, False])
def test_binary_requires_declared_byte_order(tmp_path, metadata_first):
    collector = Collector(tmp_path)
    fields = json.loads(metadata())
    del fields["byte_order"]
    inputs = [
        ("metadata", json.dumps(fields).encode()),
        ("chunk", chunk(0, 1, 2, 3, 4, total=1)),
    ]
    if not metadata_first:
        inputs.reverse()
    assert collector.accept(*inputs[0]) is None
    with pytest.raises(ValueError, match="explicit byte_order"):
        collector.accept(*inputs[1])
    assert not collector.pending
    assert not list(tmp_path.iterdir())


def test_explicit_big_endian_binary_and_array_default(tmp_path):
    collector = Collector(tmp_path, fields={"byte_order": "order"})

    def declaration(cid, **overrides):
        values = json.loads(metadata(capture_id=cid))
        del values["byte_order"]
        return json.dumps(values | overrides).encode()

    expected = (0.5, -2.0, 1.25, 3.5)
    for cid, payload, order, fmt in (
        (
            "be",
            {"data_b64": base64.b64encode(struct.pack(">4f", *expected)).decode()},
            {"order": "big"},
            ">4f",
        ),
        ("array", {"values": expected}, {}, "<4f"),
    ):
        collector.accept("metadata", declaration(cid, **order))
        capture = collector.accept(
            "chunk", message(capture_id=cid, index=0, total=1, **payload)
        )
        assert struct.unpack(fmt, capture.read_bytes()) == expected
        sidecar = capture.with_name(capture.stem + "_metadata.json")
        assert json.loads(sidecar.read_text())["byte_order"] == order.get(
            "order", "little"
        )


def test_invalid_traffic_shares_warning_budget_and_reports_counts(tmp_path, caplog):
    now = 0.0
    collector = Collector(tmp_path, ttl=5, max_active=1, clock=lambda: now)
    with caplog.at_level("WARNING", logger="mqtt-capture"):
        for _ in range(100):
            dispatch(collector, "chunk", b"private-not-json")
        for idx in range(100):
            dispatch(
                collector,
                "metadata",
                metadata(capture_id=f"bad-{idx}", sampling_rate=-1),
            )
        dispatch(collector, "metadata", metadata(capture_id="held"))
        dispatch(collector, "metadata", metadata(capture_id="refused"))
        now = 5
        dispatch(collector, "chunk", b"private-not-json")
        assert len(caplog.records) == 5
        assert "private" not in caplog.text
        now = 60
        dispatch(collector, "chunk", b"private-not-json")
        assert len(caplog.records) == 7
        assert (
            "payload=96, rejected=100, refused=1, expired=1"
            in caplog.records[-2].message
        )
        assert "rejected MQTT payload" in caplog.records[-1].message


def test_main_refuses_credentials_without_tls_for_remote_host(tmp_path, monkeypatch):
    monkeypatch.setenv("MQTT_USERNAME", "sensor-user")
    monkeypatch.setenv("MQTT_PASSWORD", "super-secret-pw")
    monkeypatch.setattr(
        "sys.argv",
        [
            "bridge.py",
            "--host",
            "broker.example.com",
            "--chunks-topic",
            "captures/chunk",
            "--metadata-topic",
            "captures/metadata",
            "--output",
            str(tmp_path),
        ],
    )
    make_client = Mock()
    monkeypatch.setattr(bridge, "mqtt_client", make_client)
    with pytest.raises(SystemExit) as exc:
        bridge.main()
    assert exc.value.code == 2
    make_client.assert_not_called()


def test_main_allows_credentials_on_loopback_or_with_explicit_opt_in(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MQTT_USERNAME", "sensor-user")
    monkeypatch.setenv("MQTT_PASSWORD", "super-secret-pw")
    for extra_args in (
        ["--host", "127.0.0.1"],
        ["--host", "broker.example.com", "--allow-insecure-auth"],
    ):
        client = Mock()
        monkeypatch.setattr(bridge, "mqtt_client", Mock(return_value=client))
        monkeypatch.setattr(
            "sys.argv",
            [
                "bridge.py",
                *extra_args,
                "--chunks-topic",
                "captures/chunk",
                "--metadata-topic",
                "captures/metadata",
                "--output",
                str(tmp_path),
            ],
        )
        assert bridge.main() == 0
        client.username_pw_set.assert_called_once_with("sensor-user", "super-secret-pw")
        client.connect.assert_called_once()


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
            for _ in range(20):
                dispatch(collector, "chunk", b"not-json")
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
