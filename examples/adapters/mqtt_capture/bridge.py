"""Receive MQTT vibration bursts and publish complete captures for load_signal."""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass, field
import ipaddress
import json
import logging
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import time

LOG = logging.getLogger("mqtt-capture")
FORMATS = {"float32": "f", "float64": "d"}
ENDIAN = {"little": "<", "big": ">"}
UNITS = {"g", "m/s2", "mm/s", "m/s"}
CAPTURE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}\Z")
MAX_CHUNKS = 4096
MAX_BLOCKED = 1024
WARNING_INTERVAL = 60.0
WARNING_BURST = 5
WARNING_COUNTER_MAX = 2**31 - 1
DEFAULT_FIELDS = {
    "capture_id": "capture_id",
    "index": "index",
    "total": "total",
    "data_b64": "data_b64",
    "values": "values",
    "sample_count": "sample_count",
    "sampling_rate": "sampling_rate",
    "signal_unit": "signal_unit",
    "sample_format": "sample_format",
    "byte_order": "byte_order",
}


class PublicationError(OSError):
    """A complete, valid capture could not be published."""

    def __init__(self, capture_id, cause):
        self.capture_id = capture_id
        self.cause = cause
        super().__init__(f"could not publish capture {capture_id}")


class _CaptureRejected(ValueError):
    """Internal marker for a capture rejection already handled with its ID."""


def _is_loopback_host(host: str) -> bool:
    stripped = host.strip().lower()
    if stripped.startswith("[") and stripped.endswith("]"):
        stripped = stripped[1:-1]
    if stripped.rstrip(".") == "localhost":
        return True
    try:
        return ipaddress.ip_address(stripped).is_loopback
    except ValueError:
        return False


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _int(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"expected an integer in [{low}, {high}]")
    return value


def _number(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


def _rejection_reason(exc: Exception) -> str:
    if isinstance(exc, KeyError):
        return "missing required field"
    if isinstance(exc, OverflowError):
        return "numeric value out of range"
    if isinstance(exc, struct.error):
        return "invalid binary sample data"
    if isinstance(exc, TypeError):
        return "invalid field type"
    return str(exc) or "invalid capture payload"


@dataclass
class _Burst:
    deadline: float
    metadata: dict | None = None
    total: int | None = None
    chunks: dict[int, tuple[str, bytes]] = field(default_factory=dict)
    size: int = 0


class Collector:
    """Bounded, single-writer reassembler; transport handling is independent."""

    def __init__(
        self,
        directory,
        fields=None,
        *,
        ttl=30.0,
        max_active=16,
        max_bytes=4 * 1024 * 1024,
        max_blocked=MAX_BLOCKED,
        clock=time.monotonic,
    ):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if (
            not math.isfinite(ttl)
            or ttl <= 0
            or max_active < 1
            or max_bytes < 8
            or max_blocked < 1
        ):
            raise ValueError("limits and TTL must be positive")
        self.fields = DEFAULT_FIELDS | (fields or {})
        if (
            self.fields.keys() != DEFAULT_FIELDS.keys()
            or not all(isinstance(v, str) and v for v in self.fields.values())
            or len(set(self.fields.values())) != len(self.fields)
        ):
            raise ValueError(
                "field overrides must map known keys to unique nonempty names"
            )
        self.ttl = ttl
        self.max_active = max_active
        self.max_bytes = max_bytes
        self.max_blocked = max_blocked
        self.clock = clock
        self.pending: dict[str, _Burst] = {}
        self.blocked: dict[str, float] = {}
        self._warning_deadline = None
        self._warning_count = 0
        self._suppressed = dict.fromkeys(
            ("payload", "rejected", "refused", "expired"), 0
        )

    def warn(self, category, message, *args):
        """Share a bounded warning budget across all invalid-input paths."""
        now = self.clock()
        if self._warning_deadline is None or now >= self._warning_deadline:
            if any(self._suppressed.values()):
                LOG.warning(
                    "suppressed MQTT warnings (payload=%d, rejected=%d, refused=%d, expired=%d; counts capped)",
                    *(self._suppressed[key] for key in self._suppressed),
                )
            self._warning_deadline = now + WARNING_INTERVAL
            self._warning_count = 0
            for key in self._suppressed:
                self._suppressed[key] = 0
        if self._warning_count < WARNING_BURST:
            LOG.warning(message, *args)
            self._warning_count += 1
        else:
            self._suppressed[category] = min(
                self._suppressed[category] + 1, WARNING_COUNTER_MAX
            )

    def _expire(self, now):
        for key in list(self.pending):
            if self.pending[key].deadline <= now:
                self.pending.pop(key)
                self.warn("expired", "dropped expired capture %s", key)
        for key in list(self.blocked):
            if self.blocked[key] <= now:
                del self.blocked[key]

    def _block(self, key, now, *, verb=None, reason=None):
        self.pending.pop(key, None)
        if key in self.blocked:
            return
        while len(self.blocked) >= self.max_blocked:
            self.blocked.pop(next(iter(self.blocked)))
        self.blocked[key] = now + self.ttl
        if verb is not None and reason is not None:
            self.warn(verb, "%s capture %s: %s", verb, key, reason)

    def _metadata(self, msg, get):
        fmt, unit = get("sample_format"), get("signal_unit")
        order_field = self.fields["byte_order"]
        order = msg.get(order_field)
        rate = _number(get("sampling_rate"))
        if (
            fmt not in FORMATS
            or unit not in UNITS
            or (order_field in msg and order not in ENDIAN)
            or rate <= 0
        ):
            raise ValueError("unsupported or invalid signal declaration")
        width = struct.calcsize(FORMATS[fmt])
        count = _int(get("sample_count"), 1, self.max_bytes // width)
        return {
            "sample_format": fmt,
            "sampling_rate": rate,
            "signal_unit": unit,
            "byte_order": order,
            "sample_count": count,
        }

    def _chunk(self, msg, get, state):
        total = _int(get("total"), 1, MAX_CHUNKS)
        index = _int(get("index"), 0, total - 1)
        if state.total is not None and state.total != total:
            raise ValueError("inconsistent chunk count")
        state.total = total
        has_binary = self.fields["data_b64"] in msg
        has_array = self.fields["values"] in msg
        if has_binary == has_array:
            raise ValueError("provide exactly one chunk payload")
        if has_binary:
            mode = "binary"
            raw_b64 = get("data_b64")
            if not isinstance(raw_b64, str):
                raise ValueError("invalid base64 chunk payload")
            try:
                data = base64.b64decode(raw_b64, validate=True)
            except ValueError as exc:
                raise ValueError("invalid base64 chunk payload") from exc
        else:
            mode = "array"
            values = get("values")
            if not isinstance(values, list) or len(values) > self.max_bytes // 8:
                raise ValueError("invalid or oversized sample array")
            data = b"".join(struct.pack(">d", _number(value)) for value in values)
        if not data:
            raise ValueError("empty chunk")
        if state.chunks and next(iter(state.chunks.values()))[0] != mode:
            raise ValueError("mixed chunk encodings in one capture")
        prior = state.chunks.get(index)
        if prior is not None:
            if prior != (mode, data):
                raise ValueError("conflicting duplicate chunk")
            return
        if state.size + len(data) > self.max_bytes:
            raise ValueError("capture exceeds buffer limit")
        state.chunks[index] = (mode, data)
        state.size += len(data)

    def accept(self, kind, payload, *, retained=False):
        """Accept one JSON MQTT payload. Return a path only after publication."""
        now = self.clock()
        self._expire(now)
        if kind not in ("metadata", "chunk"):
            raise ValueError("unexpected topic type")
        if kind == "chunk" and retained:
            return None
        if len(payload) > 2 * self.max_bytes + 2048:
            raise ValueError("message exceeds size limit")
        try:
            msg = json.loads(payload, object_pairs_hook=_unique_object)
        except RecursionError as exc:
            raise ValueError("JSON payload is too deeply nested") from exc
        if not isinstance(msg, dict):
            raise ValueError("payload must be a JSON object")

        def get(name):
            return msg[self.fields[name]]

        key = get("capture_id")
        if not isinstance(key, str) or not CAPTURE_ID.fullmatch(key):
            raise ValueError("invalid capture ID")
        target = self.directory / f"capture-{key}.bin"
        if target.exists() or key in self.blocked:
            return None
        if key not in self.pending:
            if len(self.pending) >= self.max_active:
                reason = "too many captures in flight"
                self._block(key, now, verb="refused", reason=reason)
                raise _CaptureRejected(reason)
            self.pending[key] = _Burst(now + self.ttl)
        state = self.pending[key]
        try:
            if kind == "metadata":
                meta = self._metadata(msg, get)
                if state.metadata is not None and state.metadata != meta:
                    raise ValueError("conflicting metadata")
                state.metadata = meta
            else:
                self._chunk(msg, get, state)
            if (
                state.metadata is not None
                and state.metadata["byte_order"] is None
                and state.chunks
                and next(iter(state.chunks.values()))[0] == "binary"
            ):
                raise ValueError("binary captures require explicit byte_order")
            if state.metadata is None or len(state.chunks) != state.total:
                return None
            data, meta = self._assemble(state)
        except (ValueError, TypeError, KeyError, OverflowError, struct.error) as exc:
            reason = _rejection_reason(exc)
            self._block(key, now, verb="rejected", reason=reason)
            raise _CaptureRejected(reason) from exc
        try:
            _publish(target, data, meta)
        except OSError as exc:
            self._block(key, now)
            raise PublicationError(key, exc) from exc
        del self.pending[key]
        return target

    def _assemble(self, state):
        meta = state.metadata.copy()
        count = meta.pop("sample_count")
        # Only array captures can reach assembly without a declared byte order.
        if meta["byte_order"] is None:
            meta["byte_order"] = "little"
        fmt = ENDIAN[meta["byte_order"]] + FORMATS[meta["sample_format"]]
        width = struct.calcsize(fmt)
        data = b"".join(state.chunks[index][1] for index in range(state.total))
        if state.chunks[0][0] == "array":
            if len(data) != 8 * count:
                raise ValueError("sample count does not match metadata")
            data = b"".join(
                struct.pack(fmt, x) for (x,) in struct.iter_unpack(">d", data)
            )
        if len(data) != width * count:
            raise ValueError("byte count does not match metadata")
        if not all(math.isfinite(x) for (x,) in struct.iter_unpack(fmt, data)):
            raise ValueError("capture contains non-finite samples")
        return data, meta


def _publish(target, data, metadata):
    # Temp paths are on the same filesystem and do not have raw file suffixes.
    # Publish metadata first; the final .bin is the commit point.
    sidecar = target.with_name(target.stem + "_metadata.json")
    with tempfile.TemporaryDirectory(prefix=".mqtt-", dir=target.parent) as tmp:
        staged_data = Path(tmp) / "capture"
        staged_meta = Path(tmp) / "metadata"
        for path, raw in (
            (staged_data, data),
            (staged_meta, (json.dumps(metadata, allow_nan=False) + "\n").encode()),
        ):
            with path.open("wb") as file:
                file.write(raw)
                file.flush()
                os.fsync(file.fileno())
        os.link(staged_meta, sidecar)
        try:
            os.link(staged_data, target)
        except OSError:
            sidecar.unlink()
            raise


def handle_message(collector, topics, message):
    kind = topics.get(message.topic)
    if kind is None:
        return
    try:
        path = collector.accept(kind, message.payload, retained=message.retain)
    except _CaptureRejected:
        return
    except (ValueError, TypeError, KeyError, OverflowError, struct.error) as exc:
        collector.warn("payload", "rejected MQTT payload: %s", type(exc).__name__)
    else:
        if path is not None:
            LOG.info("published %s", path.name)


def mqtt_client(collector, chunks_topic, metadata_topic):
    import paho.mqtt.client as mqtt

    topics = {chunks_topic: "chunk", metadata_topic: "metadata"}
    if len(topics) != 2 or any(not t or "+" in t or "#" in t for t in topics):
        raise ValueError("configure two distinct, exact MQTT topics")
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, clean_session=True)
    client.suppress_exceptions = False

    def on_connect(connection, _data, _flags, reason, _properties):
        if reason.is_failure:
            LOG.error("broker refused the connection: %s", reason)
            return
        result, _mid = connection.subscribe([(topic, 1) for topic in topics])
        if result != mqtt.MQTT_ERR_SUCCESS:
            LOG.error("could not send subscription request: %s", result)

    def on_subscribe(_connection, _data, _mid, reasons, _properties):
        if any(reason.is_failure for reason in reasons):
            LOG.error("broker rejected at least one topic subscription")

    def on_message(_connection, _data, message):
        handle_message(collector, topics, message)

    client.on_connect = on_connect
    client.on_subscribe = on_subscribe
    client.on_message = on_message
    return client


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int)
    parser.add_argument("--tls", action="store_true", help="use system trusted CAs")
    parser.add_argument(
        "--allow-insecure-auth",
        action="store_true",
        help="allow sending MQTT credentials without TLS to a non-loopback host",
    )
    parser.add_argument("--chunks-topic", required=True)
    parser.add_argument("--metadata-topic", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--field-map", type=Path, help="JSON object of field overrides")
    parser.add_argument("--ttl", type=float, default=30)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    fields = (
        json.loads(args.field_map.read_text(encoding="utf-8")) if args.field_map else {}
    )
    if not isinstance(fields, dict):
        parser.error("field map must be a JSON object")
    username, password = os.getenv("MQTT_USERNAME"), os.getenv("MQTT_PASSWORD")
    if password is not None and username is None:
        parser.error("MQTT_PASSWORD requires MQTT_USERNAME")
    if (
        username is not None
        and not args.tls
        and not args.allow_insecure_auth
        and not _is_loopback_host(args.host)
    ):
        parser.error(
            "refusing to send MQTT credentials without --tls to a non-loopback host "
            "(pass --allow-insecure-auth on a trusted network)"
        )
    collector = Collector(args.output, fields, ttl=args.ttl)
    client = mqtt_client(collector, args.chunks_topic, args.metadata_topic)
    if username is not None:
        client.username_pw_set(username, password)
    if args.tls:
        client.tls_set()
    client.connect(args.host, args.port or (8883 if args.tls else 1883))
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        pass
    except PublicationError as exc:
        LOG.error(
            "could not publish capture %s (%s, errno=%s)",
            exc.capture_id,
            type(exc.cause).__name__,
            exc.cause.errno,
        )
        return 1
    finally:
        client.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
