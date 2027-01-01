"""Write the companion JSON of a headerless float32 capture from its DAQ settings file.

The DAQ unit in this example dumps interleaved float32 samples without a header and
keeps the acquisition settings in an INI file. This script translates those settings
into the ``<stem>_metadata.json`` that ``load_signal`` reads, so the capture loads
without any declared parameter. Standard library only; nothing is imported from the
server, and the samples are never read or changed.
"""

from __future__ import annotations

import argparse
import configparser
import json
import math
from pathlib import Path
import struct
import sys

# Vendor spelling -> declaration value. Anything else is refused, never guessed.
DATA_TYPES = {
    "FLOAT32_LE": ("float32", "little"),
    "FLOAT32_BE": ("float32", "big"),
}
UNITS = {"g": "g", "m/s^2": "m/s2", "mm/s": "mm/s", "m/s": "m/s"}
RAW_SUFFIXES = {".bin", ".raw", ".dat"}
FLOAT32_BYTES = 4

EXAMPLE_INI = """\
[device]
model = EXAMPLE-DAQ-2
serial = 000123

[acquisition]
sample_rate_hz = 25600
data_type = FLOAT32_LE
channels = 2

[channel0]
name = motor_de_h
unit = g

[channel1]
name = motor_de_v
unit = g
"""


class AdapterError(ValueError):
    """The settings cannot be translated into a declaration."""


def _lookup(table: dict, value: str, what: str):
    if value not in table:
        raise AdapterError(
            f"unsupported {what} '{value}'; this adapter knows {', '.join(table)}"
        )
    return table[value]


def read_declaration(config_path: Path, channel: int = 0) -> dict:
    """Translate the DAQ settings file into the declaration for one channel."""
    config = configparser.ConfigParser(interpolation=None)
    try:
        with config_path.open(encoding="utf-8-sig") as file:
            config.read_file(file)
        acquisition = config["acquisition"]
        rate_text = acquisition["sample_rate_hz"]
        data_type = acquisition["data_type"]
        channels_text = acquisition["channels"]
    except KeyError as exc:
        raise AdapterError(f"{config_path.name} has no {exc.args[0]!r}") from exc
    except (configparser.Error, UnicodeDecodeError) as exc:
        raise AdapterError(f"{config_path.name} is not a readable INI file") from exc

    try:
        rate = float(rate_text)
        n_channels = int(channels_text)
    except ValueError as exc:
        raise AdapterError(f"{config_path.name}: {exc}") from exc
    if not math.isfinite(rate) or rate <= 0:
        raise AdapterError(f"sample_rate_hz must be above zero, got {rate_text}")
    if n_channels < 1:
        raise AdapterError(f"channels must be 1 or more, got {channels_text}")
    if not 0 <= channel < n_channels:
        raise AdapterError(f"channel {channel} is not in 0..{n_channels - 1}")

    sample_format, byte_order = _lookup(DATA_TYPES, data_type, "data_type")
    units, names = [], []
    for index in range(n_channels):
        section = f"channel{index}"
        if not config.has_option(section, "unit"):
            raise AdapterError(f"{config_path.name} has no unit in [{section}]")
        units.append(_lookup(UNITS, config[section]["unit"], f"unit in [{section}]"))
        names.append(config[section].get("name", section))
    # One companion declares one unit, whichever channel is loaded from the file.
    if len(set(units)) > 1:
        raise AdapterError(
            f"channels have different units ({', '.join(units)}); "
            "export them to separate files"
        )

    return {
        "sampling_rate": rate,
        "signal_unit": units[channel],
        "sample_format": sample_format,
        "byte_order": byte_order,
        "n_channels": n_channels,
        "channel_index": channel,
        "header_offset": 0,
        # Not decode parameters: the server keeps these under source_metadata.
        "channel_names": names,
        "daq_model": config.get("device", "model", fallback=None),
        "daq_serial": config.get("device", "serial", fallback=None),
    }


def write_companion(
    capture: Path, config_path: Path, *, channel: int = 0, force: bool = False
) -> Path:
    """Write ``<stem>_metadata.json`` next to *capture* and return its path."""
    if capture.suffix.lower() not in RAW_SUFFIXES:
        raise AdapterError(f"{capture.name} is not a .bin, .raw or .dat file")
    declaration = read_declaration(config_path, channel)
    size = capture.stat().st_size
    frame = FLOAT32_BYTES * declaration["n_channels"]
    if size == 0 or size % frame:
        raise AdapterError(
            f"{capture.name} has {size} bytes, not a whole number of {frame}-byte "
            f"frames ({declaration['n_channels']} float32 channels); "
            "check that these settings belong to this capture"
        )
    companion = capture.with_name(f"{capture.stem}_metadata.json")
    text = json.dumps(declaration, indent=2, allow_nan=False) + "\n"
    with companion.open("w" if force else "x", encoding="utf-8") as file:
        file.write(text)
    return companion


def write_example(directory: Path) -> tuple[Path, Path]:
    """Write a 0.1 s synthetic two-channel capture and its settings file.

    Channel 0 is a 50 Hz sine of 1 g, channel 1 a 120 Hz sine of 0.5 g.
    """
    directory.mkdir(parents=True, exist_ok=True)
    capture, config_path = directory / "daq_example.bin", directory / "daq_example.ini"
    rate = 25600
    samples = []
    for n in range(rate // 10):
        t = n / rate
        samples.append(math.sin(2 * math.pi * 50 * t))
        samples.append(0.5 * math.sin(2 * math.pi * 120 * t))
    with config_path.open("x", encoding="utf-8") as file:
        file.write(EXAMPLE_INI)
    with capture.open("xb") as file:
        file.write(struct.pack(f"<{len(samples)}f", *samples))
    return capture, config_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, nargs="?", help=".bin, .raw or .dat file")
    parser.add_argument("--config", type=Path, help="settings file of the capture")
    parser.add_argument("--channel", type=int, default=0, help="0-based, default 0")
    parser.add_argument("--force", action="store_true", help="replace the companion")
    parser.add_argument(
        "--example", type=Path, metavar="DIR", help="write a synthetic example to DIR"
    )
    args = parser.parse_args(argv)
    if (args.example is None) == (args.capture is None):
        parser.error("give a capture with --config, or --example DIR")
    if args.capture is not None and args.config is None:
        parser.error("--config is required with a capture")
    try:
        capture, config_path = args.capture, args.config
        if args.example is not None:
            capture, config_path = write_example(args.example)
        companion = write_companion(
            capture, config_path, channel=args.channel, force=args.force
        )
    except FileExistsError as exc:
        print(f"error: {exc.filename} already exists", file=sys.stderr)
        return 1
    except (AdapterError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {companion}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
