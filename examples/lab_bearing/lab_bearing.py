"""Check one laboratory bearing in three states and save what the server returned for the website.

The recordings are bearing 6 of the University of Ottawa dataset UORED-VAFCLS, version 5, by Mert Sehri and Patrick
Dumond, https://doi.org/10.17632/y2px5tg92h.5, licensed CC BY 4.0. They are not part of this repository. Download
H_6_0.mat, O_6_1.mat and O_6_2.mat from the dataset page into one folder and run, from the repository root:

    uv run python examples/lab_bearing/lab_bearing.py FOLDER docs/demo/lab-bearing.json

The bearing, its three recordings and the way to read the result were fixed before any file was opened: the check can
tell the healthy recording from the faulty one only if the healthy one shows no line of the bearing. It shows them, so
the result is inconclusive. The saved file holds the server's results and no data of the dataset.
"""

import asyncio
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client
from scipy.io import loadmat

# state, file and the checksum the dataset page publishes
RECORDINGS = [
    ("healthy", "H_6_0.mat", "09dbaf7edb17dfea0101dbec17bc40f48ee2b566c8fd11369c69b24dd8bf7a62"),
    ("developing", "O_6_1.mat", "7933278ee81fd798ea46530ea4beec73f63854f320bc2342138aa7d7c9c70b05"),
    ("faulty", "O_6_2.mat", "c4bf0c1a8677c88e52a99e920358d99487df6c0700355e9d73426d93992aa947"),
]  # fmt: skip
FS, NOMINAL_RPM = 42000.0, 1750.0
# published for the bearing, except the contact angle, which is an assumption
GEOMETRY = {
    "num_balls": 8,
    "ball_diameter_mm": 6.77,
    "pitch_diameter_mm": 28.5,
    "contact_angle_deg": 0.0,
}


def shaft_speed(x: np.ndarray) -> float:
    """The speed of the strongest line within 5 % of the nominal speed, in rpm.

    The speed column of these files holds one value and then zeros, so the speed is estimated from the vibration.
    """
    padded = 4 * x.size
    power = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(x.size), padded)) ** 2
    step = 60 * FS / padded
    low, high = int(np.ceil(NOMINAL_RPM * 0.95 / step)), int(NOMINAL_RPM * 1.05 / step)
    i = low + int(np.argmax(power[low : high + 1]))
    a, b, c = np.log(power[i - 1 : i + 2])
    return float((i + 0.5 * (a - c) / (a - 2 * b + c)) * step)


def acceleration(path: Path, checksum: str) -> np.ndarray:
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise SystemExit(f"{path.name} is not the published file")
    table = next(
        v for v in loadmat(path).values() if getattr(v, "shape", None) == (420000, 5)
    )
    return table[:, 0].astype(float)


async def check(project: Path, speeds: dict[str, float]) -> tuple[str, dict[str, dict]]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PMM_", "PDM_"))}
    env["PDM_PROJECT_DIR"] = str(project)
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "predictive_maintenance_mcp"], env=env
    )
    results = {}
    async with Client(stdio_client(server)) as client:
        for state, rpm in speeds.items():
            for tool, arguments in (
                (
                    "load_signal",
                    {
                        "filepath": f"{state}.npy",
                        "sampling_rate": FS,
                        "signal_unit": "m/s2",
                    },
                ),
                ("check_bearing_faults", {"rpm": rpm, **GEOMETRY}),
            ):
                answer = await client.call_tool(tool, {"signal_id": state, **arguments})
                if answer.is_error:
                    raise SystemExit(f"{tool} failed for {state}: {answer.content}")
            results[state] = answer.structured_content.get(
                "result", answer.structured_content
            )
        return client.server_info.version, results


def main() -> None:
    folder, target = Path(sys.argv[1]), Path(sys.argv[2])
    speeds = {}
    with tempfile.TemporaryDirectory() as project:
        signals = Path(project) / "data" / "signals"
        signals.mkdir(parents=True)
        for state, name, checksum in RECORDINGS:
            x = acceleration(folder / name, checksum)
            speeds[state] = shaft_speed(x)
            np.save(signals / f"{state}.npy", x)
        version, results = asyncio.run(check(Path(project), speeds))

    record = {
        "data": "UORED-VAFCLS version 5, Mert Sehri and Patrick Dumond, https://doi.org/10.17632/y2px5tg92h.5, CC BY 4.0",
        "server_version": version,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "sampling_rate_hz": FS,
        "geometry": GEOMETRY,
        "recordings": [
            {
                "state": state,
                "file": name,
                "sha256": checksum,
                "estimated_rpm": round(speeds[state], 1),
                "lines": {
                    line["fault_type_canonical"]: {
                        "state": line["state"],
                        "peak_hz": line["line_peak_hz"],
                        "level_db": round(line["level_db"], 1),
                    }
                    for line in results[state]["fault_checks"]
                },
                "assessment": results[state]["overall_assessment"],
            }
            for state, name, checksum in RECORDINGS
        ],
    }
    target.write_text(
        json.dumps(record, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print("Saved:", target, "from server version", version)


if __name__ == "__main__":
    main()
