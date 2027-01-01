# DAQ settings-file adapter

`ini_to_companion.py` is a small worked example for DAQ units that write headerless float32 captures and keep the acquisition settings in a separate INI file. It reads the settings and writes the companion `<stem>_metadata.json` next to the capture, so `load_signal` needs no declared parameter. It uses the standard library only and never reads or changes the samples.

The INI layout is defined for this example and is not a real vendor's format. To support your device, change `read_declaration` and the two tables above it.

## Run

Write a synthetic capture, its settings file and the companion, from the repository root:

```sh
python examples/adapters/daq_ini/ini_to_companion.py --example data/signals/daq_example
```

Then load it with `load_signal(filepath="daq_example/daq_example.bin")`. For the second channel, add `channel_index=1`.

For your own capture:

```sh
python examples/adapters/daq_ini/ini_to_companion.py data/signals/pump_01.bin --config pump_01.ini
```

`--channel` sets the channel that loads by default (0 if omitted). An existing companion is kept unless you pass `--force`.

## What it declares

| Setting | Companion key | Accepted values |
|---------|---------------|-----------------|
| `[acquisition] sample_rate_hz` | `sampling_rate` | number above zero, in Hz |
| `[acquisition] data_type` | `sample_format`, `byte_order` | `FLOAT32_LE`, `FLOAT32_BE` |
| `[acquisition] channels` | `n_channels` | 1 or more, interleaved |
| `[channelN] unit` | `signal_unit` | `g`, `m/s^2`, `mm/s`, `m/s` |

Channel names and the device model and serial number are kept as `channel_names`, `daq_model` and `daq_serial`, which the server returns under `source_metadata`.

## Limitations

- An unknown data type or unit is refused, not guessed.
- All channels of one file must have the same unit, because a companion declares one unit per file.
- The samples must already be in the declared unit. The adapter applies no calibration.
- The file size is checked against the channel count. A wrong sampling rate or unit in the settings file cannot be detected.
- No `measurement` object is written, so the load is not recorded in the asset history. The [STWIN.box adapter](../stwinbox/README.md) shows how to declare one.

## Run the tests

```sh
python -m pytest tests/test_examples_daq_ini_adapter.py
```
