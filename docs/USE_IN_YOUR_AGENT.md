# Use It in Your Own Agent

Give your agent or application engineering tools for machine data: vibration severity, spectra, change since a reference, anomaly screening, time estimates and manual search. Your code calls the tools and reads structured results. The server runs on your computer and needs no AI model of its own.

This page is about *using* the server. To add tools to it, see the [Developer's Quickstart](QUICKSTART_DEVELOPER.md).

## 1. Install

```bash
pip install predictive-maintenance-mcp==0.14.0
```

Pin the version. Before version 1.0 a tool can still change, and the [changelog](../CHANGELOG.md) names every change.

## 2. Make a first call

```python
import asyncio
import os
import sys
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client

project = Path("machine-data").resolve()
project.mkdir(exist_ok=True)

server = StdioServerParameters(
    command=sys.executable,
    args=["-m", "predictive_maintenance_mcp"],
    env={**os.environ, "PDM_PROJECT_DIR": str(project)},
)


async def main():
    async with Client(stdio_client(server)) as client:
        signal = await client.call_tool(
            "generate_test_signal", {"signal_type": "imbalance", "random_seed": 101}
        )
        signal_id = signal.structured_content["signal_id"]

        answer = await client.call_tool("assess_severity", {"signal_id": signal_id})
        severity = answer.structured_content.get("result", answer.structured_content)
        print(severity["rms_velocity_mm_s"], severity["zone"], severity["threshold_provenance"])


asyncio.run(main())
```

The signal is synthetic, so the result says nothing about a real machine. This example keeps its files in `machine-data`.

`load_signal` can also open a file anywhere on this computer if it gets the absolute path. Check the paths before you let a model choose them.

## 3. Read the result, or what is missing

Every tool returns structured data, so your code does not have to read prose. Part of a severity result:

```json
{
  "rms_velocity_mm_s": 3.3792,
  "zone": "C",
  "zone_description": "Unsatisfactory for long-term operation.",
  "machine_group": 2,
  "support_type": "rigid"
}
```

**Speed and machine class change the result.** `diagnose_vibration` takes them from the recording and from the declared measuring point, and says under `parameter_sources` where each value came from. `assess_severity` takes only the speed from there: pass `machine_group` and `support_type`, or it uses group 2 and a rigid support. Without any speed it uses the default evaluation band, 10 to 1000 Hz, and says so in `frequency_range`. A machine below 600 rpm can then read far too low.

When something needed is missing, a call either returns `is_error`, or answers with a `status` such as `insufficient_history` or `refused`. Check both, and pass the message to the user as a question. With no unit declared, for example, `assess_severity` returns `is_error` and the message ends with:

> Re-load with load_signal(filepath=..., signal_unit='g'|'m/s2'|'mm/s'|'m/s', overwrite=True) or add a 'signal_unit' field to the companion _metadata.json.

## 4. Follow a machine over time

[`follow_a_point.py`](../examples/own_agent/follow_a_point.py) is a complete small program. For each new recording it rates the severity, compares it with earlier measurements of the same point, and prints one JSON object. What it could not answer is listed with the reason. Run it from a scheduler, or let your agent call it.

```json
{
  "recording": "demo/m3.csv",
  "severity": {"rms_velocity_mm_s": 3.3792, "zone": "C", "...": "..."},
  "change": {
    "classification": "unconfirmed_single_acquisition",
    "direction": "increase",
    "next_check": "Repeat the measurement in the same operating conditions.",
    "...": "..."
  },
  "sources": {"rpm": "measurement", "machine_group": "point", "support_type": "point"},
  "not_answered": []
}
```

The history is kept in a file on your computer. It is experimental and has been tested on synthetic, steady-speed sequences only.

To collect recordings from a sensor, start from the [MQTT capture example](../examples/adapters/mqtt_capture/README.md) or write a small [adapter](ADAPTER_GUIDE.md).

## 5. Give the tools to a model

Do not send all the tools at once. The full list is about 140,000 characters of names, descriptions and input schemas. These six are about 28,000 and cover severity, spectrum, diagnosis and change:

```python
STARTER = {
    "load_signal", "assess_severity", "analyze_fft",
    "diagnose_vibration", "declare_measurement_point", "assess_asset_change",
}


async def tools_for_model(client):
    listed = await client.list_tools()
    return [
        {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema}
        for tool in listed.tools
        if tool.name in STARTER
    ]
```

Most model interfaces accept these three values under names of their own. Add the server's instructions, `client.instructions`, to your system prompt: they tell the model how to report the results.

Your model replies with the name of a tool and its arguments. Run the call, send the text back, and repeat until the model answers in words:

```python
import json


async def run_tool(client, name, arguments):
    """Run the call the model asked for and return the text it reads next."""
    if name not in STARTER:
        return f"There is no tool named {name}."
    answer = await client.call_tool(name, arguments)
    if answer.is_error:
        return answer.content[0].text
    return json.dumps(answer.structured_content)
```

Send a refusal back as well. It says what is missing, so the model can ask the person.

| To add | Tools |
|---|---|
| Unusual recordings | `train_anomaly_model`, `predict_anomalies` |
| Time to a limit, projection | `estimate_rul`, `forecast_asset_indicator` |
| Machine manuals | `search_documentation`, `extract_manual_specs` |
| Exports with headers or several channels | `inspect_signal_file`, `validate_signal_import`, `import_signal_file` |
| Reports | `generate_diagnostic_report` |

The [Tool Catalog](TOOL_CATALOG.md) lists every tool and its state.

## 6. Keep the answers sound

- **Show the server's own sentences.** They state the limits together with the result.
- **A bearing line is not damage.** Healthy bearings can show the same lines. Do not turn a match into a fault or a repair order.
- **Let a person declare the healthy reference.** Ask before calling `declare_healthy_baseline`.
- **Keep measured and projected values apart.** Never pass a projection to `estimate_rul` or `assess_severity`.
- **Do not stop a machine or open a work order automatically.** No part has been validated on machines in operation.

## 7. Deploy

The example starts the server as a local process, and recordings are read on that computer. The results go to whatever model you connect. For access over a network, read [HTTPS Deployment](DEPLOYMENT.md) first: by default, a server reached from another machine does not read signal files.

Setup is documented for Claude Desktop and Claude Code. Other clients and local models have not been verified.
