"""Follow one measuring point from your own program or agent.

Give it one new recording. It starts the predictive-maintenance-mcp server on this computer, loads the recording,
rates its severity, compares it with the earlier measurements of the same point, and prints one JSON object that a
person, a scheduler or an agent can act on.

It needs no AI model. Every number in the output comes from the server.

    python follow_a_point.py PROJECT_FOLDER FILE

PROJECT_FOLDER is the server's folder; recordings are in PROJECT_FOLDER/data/signals.
FILE is the path of the recording inside that folder. Its companion FILE_metadata.json states the sampling rate, the
unit, and a "measurement" object with the machine, the point, the time and the shaft speed.

What could not be answered is listed under "not_answered". The exit code is 1 if the recording was not rated.
"""

import asyncio
import json
import os
import sys

from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client


class NotAnswered(Exception):
    """The server refused a call, or something it needs is missing."""


async def ask(client: Client, tool: str, **arguments) -> dict:
    """Call one tool and return its structured result."""
    answer = await client.call_tool(tool, arguments)
    if answer.is_error:
        raise NotAnswered(" ".join(getattr(part, "text", "") for part in answer.content))
    content = answer.structured_content or {}
    return content.get("result", content)


async def examine(client: Client, filepath: str, report: dict) -> None:
    """Fill the report from two calls: load the recording, then diagnose it."""
    signal = await ask(client, "load_signal", filepath=filepath)
    point = signal["measurement"]
    if not point:
        raise NotAnswered(signal["companion_warning"] or "The companion file needs a 'measurement' object.")
    if point["ledger_status"] == "not_recorded":
        report["not_answered"].append(f"The recording was not added to the history: {point['reason']}")

    # Speed and machine class come from the recording and from the declared point; "sources" says which.
    result = await ask(client, "diagnose_vibration", signal_id=signal["signal_id"])
    report["sources"] = {key: result["parameter_sources"][key] for key in ("rpm", "machine_group", "support_type")}

    severity = result["iso_severity"]
    if severity["status"] == "assessed":
        keys = ("rms_velocity_mm_s", "zone", "zone_description", "machine_group", "support_type")
        report["severity"] = {key: severity[key] for key in keys}
    else:
        report["not_answered"].append(f"{severity['reason']} {severity['remedy']}")

    # The history describes the latest usable recording, which need not be this one.
    history = result["asset_history"]
    if history["status"] == "assessed" and history["this_record"] == "latest":
        keys = ("classification", "direction", "criterion", "statement")
        report["change"] = {key: history[key] for key in keys} | {"next_check": history["suggested_verification"]}
    else:
        report["not_answered"].append(history["statement"])


async def follow(project: str, filepath: str) -> dict:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "predictive_maintenance_mcp"],
        env={**os.environ, "PDM_PROJECT_DIR": os.path.abspath(project)},
    )
    report: dict = {"recording": filepath, "severity": None, "change": None, "sources": None, "not_answered": []}
    async with Client(stdio_client(server)) as client:
        try:
            await examine(client, filepath, report)
        except NotAnswered as problem:
            report["not_answered"].append(str(problem))
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3 or not os.path.isdir(sys.argv[1]):
        sys.exit(__doc__)
    result = asyncio.run(follow(sys.argv[1], sys.argv[2]))
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["severity"] else 1)
