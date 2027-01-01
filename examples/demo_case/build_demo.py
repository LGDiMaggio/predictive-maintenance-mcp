"""Build the pump example: one measuring point of a pump motor, measured four times.

SYNTHETIC DATA, NOT A REAL MACHINE. The four signals are generated here from a fixed seed.

The script writes the signals and their companion files into a new folder, starts the predictive-maintenance-mcp
server over stdio as any MCP client does, and saves every tool call with its result in demo-result.json, next to the
reports the server writes. Run it from the repository root:

    uv sync --locked
    uv run python examples/demo_case/build_demo.py --out FOLDER
"""

import argparse
import asyncio
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client

FS = 12800.0  # sampling rate, Hz
DURATION = 10.0  # s
RPM = 1480.0  # shaft speed declared with each measurement
SEED = 20261209
ASSET, POINT = "demo-pump-01", "motor-de-h"
MACHINE = {"machine_group": 2, "support_type": "rigid"}  # 15 to 300 kW
# time of measurement, and amplitude of the once-per-revolution component in g
MEASUREMENTS = [
    ("2026-03-02T09:00:00+01:00", 0.034),
    ("2026-04-06T09:00:00+02:00", 0.036),
    ("2026-05-04T09:00:00+02:00", 0.035),
    ("2026-11-30T09:00:00+01:00", 0.075),
]


def make_signal(rng: np.random.Generator, amplitude: float) -> np.ndarray:
    """Components at one and two times the shaft speed plus broadband noise, in g."""
    t = np.arange(int(FS * DURATION)) / FS
    shaft = 2 * np.pi * RPM / 60.0
    signal = amplitude * np.sin(shaft * t + rng.uniform(0, 2 * np.pi))
    signal += 0.25 * amplitude * np.sin(2 * shaft * t + rng.uniform(0, 2 * np.pi))
    return signal + rng.normal(0.0, 0.02, t.size)


def write_signals(folder: Path) -> None:
    rng = np.random.default_rng(SEED)
    for i, (acquired_at, amplitude) in enumerate(MEASUREMENTS):
        np.savetxt(folder / f"m{i}.csv", make_signal(rng, amplitude), fmt="%.6e")
        companion = {
            "sampling_rate": FS,
            "signal_unit": "g",
            "description": "SYNTHETIC demonstration signal",
            "measurement": {
                "asset_id": ASSET,
                "measurement_point_id": POINT,
                "acquired_at": acquired_at,
                "rpm": RPM,
                "direction": "horizontal",
                "sensor_id": "demo-accel-1",
                "declared_by": "demo script",
            },
        }
        (folder / f"m{i}_metadata.json").write_text(
            json.dumps(companion, indent=1), encoding="utf-8"
        )


async def run(project: Path) -> list[dict]:
    """Drive the server through the whole example and return every call with its result."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PMM_", "PDM_"))}
    env["PDM_PROJECT_DIR"] = str(project)
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "predictive_maintenance_mcp"], env=env
    )
    point = {"asset_id": ASSET, "measurement_point_id": POINT}
    calls: list[dict] = []

    async with Client(stdio_client(server)) as client:

        async def call(step: str, tool: str, **arguments):
            answer = await client.call_tool(tool, arguments)
            result = answer.structured_content or [
                getattr(part, "text", None) for part in answer.content
            ]
            if isinstance(result, dict) and set(result) == {"result"}:
                result = result["result"]
            calls.append(
                {
                    "step": step,
                    "tool": tool,
                    "arguments": arguments,
                    "is_error": bool(answer.is_error),
                    "result": result,
                }
            )
            if answer.is_error:
                raise SystemExit(f"{tool} returned an error: {result}")
            return result

        await call(
            "declare_point", "declare_measurement_point", **point, **MACHINE,
            expected_signal_unit="g", nominal_rpm=RPM, expected_direction="horizontal", declared_by="demo script",
        )  # fmt: skip
        ids = []
        for i in range(len(MEASUREMENTS)):
            loaded = await call(
                f"load_{i}", "load_signal", filepath=f"demo/m{i}.csv", signal_id=f"m{i}"
            )
            ids.append(loaded["measurement"]["measurement_id"])
        await call(
            "baseline",
            "declare_healthy_baseline",
            **point,
            measurement_ids=ids[:3],
            declared_by="demo script",
        )
        await call("change", "assess_asset_change", **point)
        for i in range(len(MEASUREMENTS)):
            await call(f"severity_{i}", "assess_severity", signal_id=f"m{i}", rpm=RPM, **MACHINE)
        await call("spectrum", "analyze_fft", signal_id="m3")
        await call("diagnosis", "diagnose_vibration", signal_id="m3")
        await call(
            "anomaly_train",
            "train_anomaly_model",
            healthy_signal_ids=["m0", "m1", "m2"],
            model_name="demo_reference",
        )
        await call(
            "anomaly_score",
            "predict_anomalies",
            signal_id="m3",
            model_name="demo_reference",
        )
        await call(
            "spectrum_report",
            "generate_fft_report",
            signal_id="m3",
            max_freq=500.0,
            rpm=RPM,
        )
        await call("severity_report", "generate_iso_report", signal_id="m3")
        await call(
            "report",
            "generate_diagnostic_report",
            signal_id="m3",
            rpm=RPM,
            baseline_signal_id="m0",
        )
        await call("history", "get_asset_history", asset_id=ASSET)
    return calls


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the synthetic pump example.")
    parser.add_argument(
        "--out", required=True, type=Path, help="a new folder for the example"
    )
    out = parser.parse_args().out.resolve()
    project = out / "server-project"
    signals = project / "data" / "signals" / "demo"
    signals.mkdir(parents=True, exist_ok=False)
    write_signals(signals)

    record = {
        "synthetic": True,
        "seed": SEED,
        "fs_hz": FS,
        "duration_s": DURATION,
        "rpm": RPM,
        "measurements": MEASUREMENTS,
        "calls": asyncio.run(run(project)),
    }
    (out / "demo-result.json").write_text(
        json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    for report in (project / "reports").glob("*"):
        shutil.copy2(report, out / report.name)
    print("Every tool call and result:", out / "demo-result.json")
    print(
        "Reports to open in a browser:",
        *sorted(path.name for path in out.glob("*.html")),
    )


if __name__ == "__main__":
    main()
