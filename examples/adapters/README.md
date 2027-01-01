# Adapter examples

The server loads headerless captures (`.bin`, `.raw`, `.dat`) only with an explicit declaration: sample format, sampling rate, unit and channel layout. An adapter is a script that reads those values from wherever your device keeps them and writes them to `<stem>_metadata.json` next to the capture. It runs before the server is involved and imports nothing from it.

| Example | Reads | Start here if |
|---------|-------|---------------|
| [`daq_ini`](daq_ini/README.md) | a DAQ settings file (INI) | you want the smallest example to copy |
| [`stwinbox`](stwinbox/README.md) | STWIN.box acquisition folders and CSV windows | you also want to record measurements in the asset history |
| [`mqtt_capture`](mqtt_capture/README.md) | vibration bursts from an MQTT broker | your captures arrive over the network |

The [Adapter Guide](../../docs/ADAPTER_GUIDE.md) is the full contract. To contribute an adapter, see [Write an Adapter](../../CONTRIBUTING.md#write-an-adapter).
