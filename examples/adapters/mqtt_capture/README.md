# MQTT vibration capture adapter

Run this read-only subscriber next to a trusted MQTT broker or gateway. It
reassembles finite vibration bursts into headerless files accepted by
`load_signal`. The MCP server does not connect to the broker and needs no new
dependency. This is a reference adapter for a declared message format, not a
driver for a specific sensor.

## Run

From the repository root, in a Python 3.11+ environment:

```sh
python -m pip install -r examples/adapters/mqtt_capture/requirements.txt
python examples/adapters/mqtt_capture/bridge.py \
  --chunks-topic lab/vibration/chunks \
  --metadata-topic lab/vibration/metadata \
  --output data/signals/mqtt
```

Use `--host` and `--port` for a different broker. Use `--tls` and the system
trust store for remote brokers. If authentication is needed, set
`MQTT_USERNAME` and `MQTT_PASSWORD` in the environment; do not put credentials
in the topic names or command arguments. The adapter refuses to send
credentials without `--tls` to a non-loopback host (`localhost`, `127.0.0.0/8`,
or `::1`). On an isolated, trusted plant network where TLS is not used, pass
`--allow-insecure-auth` explicitly to opt in.

Configure two distinct, exact topics; MQTT topic wildcards (`+` or `#`) are
not supported. If the broker cannot be reached when the adapter starts, the
adapter exits with an error. After the first successful connection, the
MQTT client reconnects automatically. If the broker refuses the connection,
for example because of wrong credentials, the adapter logs an error and the
client keeps retrying. If the broker refuses a subscription, the adapter
logs an error and keeps running; the subscription is not retried until the
next reconnect.

### Message contract

Send UTF-8 JSON objects with a unique `capture_id` per acquisition. IDs are
1–80 lowercase ASCII characters: letters, digits, underscores and hyphens,
starting with a letter or digit. Never reuse an ID for a different acquisition.
On the metadata topic, send one declaration per capture:

```json
{"capture_id":"burst-001","sample_count":4,"sampling_rate":25600,"signal_unit":"g","sample_format":"float32","byte_order":"little"}
```

On the chunks topic, send zero-based `index` values with the same `total`
in every chunk. These example messages may arrive in either order:

```json
{"capture_id":"burst-001","index":1,"total":2,"values":[1.25,3.5]}
{"capture_id":"burst-001","index":0,"total":2,"values":[0.5,-2.0]}
```

Use either `values` or `data_b64` (base64-encoded raw bytes) throughout a
capture. Both support single-channel `float32` and `float64`, with little or
big endian bytes. Metadata for a `data_b64` capture must explicitly declare
`byte_order` as `little` or `big`; without it the capture is rejected. For
`values`, `byte_order` is optional and defaults to little endian. Supported units are `g`, `m/s2`, `mm/s`, and `m/s`. Binary
payloads must already be calibrated into the declared unit. The adapter does not
guess calibration or infer a unit. For flat vendor payloads, pass
`--field-map path/to/fields.json` with overrides such as
`{"capture_id":"burstId","index":"part","values":"samples"}`. Field names must
be unique; nested/vendor-specific envelopes need normalization upstream.

### Delivery, security, and files

- **Publisher trust:** Any client able to publish on the chunks or metadata
  topic is trusted: it can create captures that `load_signal` reads as
  measurements, discard captures in flight, or occupy all active slots. Limit
  publishing on both topics to the acquisition producers with broker ACLs.
- The subscriber requests QoS 1 with a clean session. Publish at QoS 1 for
  at-least-once delivery while connected. Duplicate chunks are expected.
  Missing chunks are not recovered during a disconnect; replay a full capture
  with its original ID if the producer supports it.
- Metadata may arrive before or after chunks. Retained metadata is safe only
  with a unique, immutable capture ID. A single retained topic holds only the
  most recent declaration. Do not retain chunks; retained replays are ignored.
- A capture is emitted only when all declared chunk indexes and matching metadata
  are present and the sample count and values validate. A completed ID is not
  rewritten.
- **Invalid messages and discarded captures:** Messages that cannot be parsed
  or mapped to a valid capture ID (malformed or deeply nested JSON, oversized
  messages, missing or invalid `capture_id`, retained chunks, or messages for
  an already published or blocked ID) are skipped without affecting other
  captures in flight. An invalid message that carries the `capture_id` of a
  new or pending capture (invalid or conflicting metadata, conflicting
  duplicate chunk, inconsistent chunk count, mixed encodings, non-finite
  samples, or buffer/count limit violation) discards that whole capture
  immediately and frees its active slot. Rejection, refusal and expiry details
  share a warning budget with malformed payloads: at most five individual
  warnings per 60-second window, followed by a summary of suppressed counts
  by category at the next warning event after the window. Publication errors
  are always logged.
  Refused captures (when all 16 active slots are full) and rejected capture IDs
  are remembered outside the active slot table in a bounded table (up to 1,024
  IDs, oldest evicted first) until their TTL expires, so later messages for
  those IDs are dropped silently without taking a slot. Once a capture is
  discarded or refused, resending corrected messages under the same ID is
  ignored; the producer must start a new acquisition with a fresh `capture_id`.
- Incomplete captures occupy one of 16 active slots until their TTL expires
  (30 seconds from the first message by default, configurable via `--ttl`).
  The adapter checks expiry on the next received message. Each capture is
  limited to 4 MiB and 4,096 chunks. Array payloads use eight buffer bytes per
  sample regardless of the declared output format, so their maximum is 524,288
  samples per capture. Each MQTT message has a JSON size limit of 8 MiB plus
  2 KiB, checked before its capture ID is read. Split large array captures
  into multiple chunks; the encoded size depends on how the numbers are
  written. These are application limits, not broker packet-size limits.
- Use one writer per output directory on a local filesystem that supports hard
  links (such as ext4 or NTFS). The companion is published before the final
  `.bin`. A process crash between those steps can leave an orphan companion,
  but never a partially written capture. With the adapter stopped, remove an
  orphan companion before replaying that ID. Existing files are never
  overwritten. If writing a complete capture fails, the adapter logs the
  capture ID and exits nonzero rather than dropping later captures while
  appearing healthy.

Read the finished capture with
`load_signal(filepath="mqtt/capture-burst-001.bin")`. For a different server
data directory, adjust `--output` and the relative path together.

## Run the adapter tests

```sh
python -m pytest tests/test_examples_mqtt_capture_adapter.py
```
