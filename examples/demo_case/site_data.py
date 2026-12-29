"""Write the results the website shows: a saved copy of the pump example and more answers of the same server.

SYNTHETIC DATA, NOT A REAL MACHINE. Every number and sentence the pages show as a result comes from the server's own
answers. This script copies them and rounds them. It generates the waveform samples again from the example's seed.

It writes one data file for the charts and three reports under ``docs/demo``. It also fills these elements of the pages,
so the results can be read without JavaScript:

- ``data-v="name"``: one value or one sentence
- ``data-wave="0"``: the drawn waveform of one measurement
- ``data-call="step"`` and ``data-json="step"``: one call, and the part of its answer that ``SHOWN`` selects

Build the example first, then run this script from the repository root:

    uv run python examples/demo_case/build_demo.py --out pump-example
    uv run python examples/demo_case/site_data.py pump-example docs

``--reuse`` fills the pages again from the answers of the last run, without starting the server.

The laboratory bearing has a program of its own, ``examples/lab_bearing/lab_bearing.py``, because its recordings are
not in this repository. This script reads what that program saved in ``docs/demo/lab-bearing.json``.
"""

import asyncio
import html
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_demo import FS, MEASUREMENTS, RPM, SEED, make_signal  # noqa: E402

WAVEFORM_S = 0.2  # seconds of each waveform kept for the charts
DRAWN_S, DRAWN_G = (
    0.16,
    0.16,
)  # width and half height of the waveforms drawn into the pages
SPECTRUM_HZ = 125
BAR_END = 4.5  # mm/s at the right end of the two bars on the home page
CATALOG_BEARING = "6205"
CLASSES = [(1, "rigid"), (1, "flexible"), (2, "rigid"), (2, "flexible")]
STARTER = {
    "load_signal", "assess_severity", "analyze_fft",
    "diagnose_vibration", "declare_measurement_point", "assess_asset_change",
}  # fmt: skip

# A saved report can be opened on its own, so it carries the label too and stays out of search results.
LABEL = (
    '<p style="margin:0;padding:12px 16px;background:#172a46;color:#fff;text-align:center;'
    'font:500 16px/1.4 sans-serif">Synthetic data, not a real machine. Saved copy from the '
    '<a style="color:#fff" href="../index.html">pump demo</a>.</p>'
)
NOT_INDEXED = '<meta name="robots" content="noindex">\n'

# Twelve weekly velocity readings in mm/s along a known line, 1.6 + 0.12 per week, with noise.
# They are the readings of docs/QUICKSTART_ENGINEER.md, so both pages show the same estimate.
# The line reaches the limit of 4.5 mm/s 13.17 weeks after the last reading.
LIMIT_MM_S = 4.5
WEEKS = list(range(12))
READINGS = [1.52, 1.72, 1.83, 1.94, 2.05, 2.22, 2.36, 2.43, 2.50, 2.66, 2.81, 2.93]
KNOWN_WEEKS = round((LIMIT_MM_S - 1.6) / 0.12 - WEEKS[-1], 2)

# Hourly velocity readings in mm/s of an invented fan whose load follows the day. This recipe, the seed and the
# method were fixed before the first run. The server receives seven days; the day after them is kept back, and the
# page shows it next to the projection, whatever the agreement is.
FORECAST_START = datetime(2026, 12, 1, tzinfo=timezone.utc)
HISTORY_H, AHEAD_H = 7 * 24, 24


def hourly_readings() -> list[float]:
    hours = np.arange(HISTORY_H + AHEAD_H)
    cycle = 2.0 + 0.4 * np.sin(2 * np.pi * (hours - 8) / 24)
    return [
        round(float(v), 2)
        for v in cycle + np.random.default_rng(SEED).normal(0.0, 0.1, hours.size)
    ]


REPORTS = {
    "diagnostic": "diagnostic_report_*.html",
    "severity": "iso_20816_*.html",
    "spectrum": "fft_spectrum_*.html",
}

# The parts of an answer the developer page shows. What is left out appears as "...": "...".
SHOWN = {
    "severity": {
        "status": True, "rms_velocity_mm_s": True, "zone": True, "zone_description": True, "boundaries": True,
        "frequency_range": True, "original_unit": True, "machine_group": True, "support_type": True,
    },
    "severity_short": {"rms_velocity_mm_s": True, "zone": True, "zone_description": True},
    "change": {
        "status": True,
        "reference": {"kind": True, "count": True, "health_declared": True},
        "derived": {"deltas": {"iso_velocity": True}},
        "assessed": {"classification": True, "direction": True, "indicators_driving": True},
        "suggested_verification": True,
    },
    "diagnosis": {
        "fft_summary": {"peak_frequency_hz": True},
        "iso_severity": {"status": True, "rms_velocity_mm_s": True, "zone": True},
        "bearing_check": {"status": True},
        "evidence_strength": True,
        "parameter_sources": True,
    },
    "time_estimate": {
        "status": True, "method": True, "num_measurements": True, "rul": True, "time_unit": True,
        "failure_threshold": True, "fit_r_squared": True, "extrapolation_ratio": True, "message": True,
    },
    "forecast": {
        "status": True, "backend": True, "unit": True, "forecast_start": True, "p10": True, "p50": True, "p90": True,
        "warnings": True, "interpretation": True,
    },
    "catalog": {
        "designation": True, "type": True, "num_balls": True, "ball_diameter_mm": True, "pitch_diameter_mm": True,
        "contact_angle_deg": True, "reference_frequency_factors": True, "source": True,
    },
}  # fmt: skip


async def more_calls(project: Path) -> dict:
    """Calls the example does not make. Two of them are meant to be refused.

    What load_signal and generate_fft_report return is not saved, because it holds paths of this computer.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PMM_", "PDM_"))}
    env["PDM_PROJECT_DIR"] = str(project)
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "predictive_maintenance_mcp"], env=env
    )
    calls: list[dict] = []

    async with Client(stdio_client(server)) as client:

        async def ask(tool: str, arguments: dict) -> tuple[bool, dict | str]:
            answer = await client.call_tool(tool, arguments)
            if answer.is_error:
                return True, " ".join(
                    getattr(part, "text", "") for part in answer.content
                )
            result = answer.structured_content or {}
            return False, result.get("result", result)

        async def call(step: str, tool: str, **arguments):
            is_error, result = await ask(tool, arguments)
            calls.append(
                {
                    "step": step,
                    "tool": tool,
                    "arguments": arguments,
                    "is_error": is_error,
                    "result": result,
                }
            )
            return result

        names = [f"m{i}" for i in range(len(MEASUREMENTS))]
        for name in (*names, "no_unit", "no_speed"):
            await ask(
                "load_signal", {"filepath": f"demo/{name}.csv", "signal_id": name}
            )
        curves = {}
        for name in names:
            _, report = await ask(
                "generate_fft_report", {"signal_id": name, "max_freq": 500.0}
            )
            curves[name] = spectrum_points(
                Path(report["file_path"]).read_text(encoding="utf-8")
            )
            await call(f"lines_{name}", "analyze_fft", signal_id=name)
            for group, support in CLASSES:
                await call(
                    f"class_{name}_{group}_{support}", "assess_severity",
                    signal_id=name, rpm=RPM, machine_group=group, support_type=support,
                )  # fmt: skip
        await call("statistics", "analyze_statistics", signal_id="m3")
        bearing = await call(
            "catalog", "search_bearing_catalog", bearing_id=CATALOG_BEARING
        )
        geometry = {
            k: bearing[k]
            for k in (
                "num_balls",
                "ball_diameter_mm",
                "pitch_diameter_mm",
                "contact_angle_deg",
            )
        }
        await call(
            "bearing_frequencies",
            "calculate_bearing_characteristic_frequencies",
            **geometry,
            rpm=RPM,
        )
        await call(
            "time_estimate", "estimate_rul", failure_threshold=LIMIT_MM_S,
            timestamps=[float(week) for week in WEEKS], feature_values=READINGS, time_unit="weeks",
        )  # fmt: skip
        await call(
            "forecast", "forecast_asset_indicator",
            observed_at=[f"{FORECAST_START + timedelta(hours=h):%Y-%m-%dT%H:%M}Z" for h in range(HISTORY_H)],
            values=hourly_readings()[:HISTORY_H], indicator="velocity RMS", unit="mm/s", resolution="1h",
            horizon_steps=AHEAD_H, backend="seasonal_naive", season_length_steps=24,
        )  # fmt: skip
        await call("refusal_unit", "assess_severity", signal_id="no_unit")
        await call("refusal_speed", "diagnose_vibration", signal_id="no_speed")

        # the first program of docs/USE_IN_YOUR_AGENT.md, and what it prints
        _, signal = await ask(
            "generate_test_signal", {"signal_type": "imbalance", "random_seed": 101}
        )
        _, first = await ask("assess_severity", {"signal_id": signal["signal_id"]})
        printed = f"{first['rms_velocity_mm_s']} {first['zone']} {first['threshold_provenance']}"

        sizes = {"all": 0, "starter": 0}
        for tool in (await client.list_tools()).tools:
            size = (
                len(tool.name)
                + len(tool.description or "")
                + len(json.dumps(tool.input_schema))
            )
            sizes["all"] += size
            sizes["starter"] += size if tool.name in STARTER else 0
        version = client.server_info.version

    refused = [c["step"] for c in calls if c["is_error"]]
    if refused != ["refusal_unit", "refusal_speed"]:
        raise SystemExit(f"expected exactly two refusals, got {refused}")
    return {
        "version": version,
        "calls": calls,
        "curves": curves,
        "printed": printed,
        "tool_list": sizes,
    }


def spectrum_points(report: str) -> list[int]:
    """The curve the server drew in a spectrum report: tenths of a dB below its highest line, every 0.1 Hz."""
    block = re.search(
        r"(?:const|var|let)\s+spectrum\s*=\s*\{(.*?)\};", report, re.S
    ).group(1)
    x, y = (
        json.loads(re.search(rf"{axis}:\s*(\[.*?\])", block, re.S).group(1))
        for axis in "xy"
    )
    points = [(f, level) for f, level in zip(x, y) if f <= SPECTRUM_HZ]
    if any(abs(f - (i + 1) / 10) > 0.001 for i, (f, _) in enumerate(points)):
        raise SystemExit("the spectrum is not on the 0.1 Hz grid the page draws")
    return [round(level * 10) for _, level in points]


def without_clock(result: dict) -> dict:
    """A projection without what the server says about its own clock, which is different at every run.

    The readings end on a fixed day, so a later run adds the warning that the projected hours have passed. Its code is
    kept and its text, which counts the hours, is marked as left out.
    """
    clock = {"issued_at", "steps_since_last_observation", "forecast_steps_already_past"}
    warnings = [
        {"code": w["code"], "...": "..."} if w["code"] == "stale_history" else w
        for w in result["warnings"]
    ]
    return {k: v for k, v in result.items() if k not in clock} | {"warnings": warnings}


def first_match(pattern: str, text: str) -> str:
    return re.search(pattern, text).group()


def page_values(data: dict, printed: str, lab: dict) -> dict[str, str]:
    """The text of each ``data-v`` element."""
    calls = {c["step"]: c["result"] for c in data["answers"]}
    now, before, stats = data["severity"], data["reference"], calls["statistics"]
    bearing, lines, estimate = (
        calls["catalog"],
        calls["bearing_frequencies"],
        calls["time_estimate"],
    )
    diagnosis, deltas, iso_change = (
        data["diagnosis"],
        data["change"]["deltas"],
        data["change"]["iso_change"],
    )
    ahead = calls["forecast"]
    date = datetime.strptime(data["provenance"]["date"], "%Y-%m-%d")
    values = {
        "date": f"{date.day} {date:%B %Y}",
        "version": data["provenance"]["version"],
        "now": f"{now['rms_velocity_mm_s']:.2f}",
        "ref": f"{before['iso_velocity']['mean']:.2f}",
        "pct": f"{deltas['iso_velocity']['delta_pct']:.0f}\u00a0%",
        "onexPct": f"{deltas['one_x']['delta_pct']:.0f}\u00a0%",
        "zone": now["zone"],
        "zoneText": now["zone_description"],
        "zoneRefText": data["measurements"][0]["classes"]["2-rigid"][
            "zone_description"
        ],
        "verify": data["change"]["suggested_verification"],
        "onex": f"{data['spectrum']['peaks'][0]:.1f}",
        "onexText": first_match(r"Its dominance does not[^.]*\.", diagnosis),
        "narrow": first_match(r"Narrowing these down[^.]*\.", diagnosis),
        "cause": first_match(r"Establishing a cause[^.]*\.", diagnosis),
        "inspect": data["first_action"],
        "segments": str(data["anomaly"]["segments"]),
        "outside": str(data["anomaly"]["outside"]),
        "calls": str(len(data["calls"])),
        "weeks": f"{estimate['rul']:.1f}",
        "weeksKnown": f"{data['time_estimate']['known_weeks']:.1f}",
        "limit": f"{LIMIT_MM_S:g}",
        "fcLow": f"{min(ahead['p10']):.2f}",
        "fcHigh": f"{max(ahead['p90']):.2f}",
        "fcInside": str(data["forecast"]["inside"]),
        "fcAhead": str(AHEAD_H),
        "fcNot": first_match(r"It is not a fault.*", ahead["interpretation"]),
        "changeAbs": f"{iso_change['delta_mm_s']:.2f}",
        "changeLimit": f"{iso_change['threshold_mm_s']:.2f}",
        "labVersion": lab["server_version"],
        "labRpm": f"{np.mean([r['estimated_rpm'] for r in lab['recordings']]):.0f}",
        "labText": first_match(
            r"These lines show that.*?can have them too\.",
            lab["recordings"][0]["assessment"],
        ),
        "estimateCaution": first_match(r"Caution: .*", estimate["message"]),
        "refusalUnit": first_match(
            r"signal unit not declared.*?amplitude\.", calls["refusal_unit"]
        ),
        "catName": f"{bearing['designation']}, {bearing['type'].lower()}",
        "catBalls": str(bearing["num_balls"]),
        "catPitch": f"{bearing['pitch_diameter_mm']} mm",
        "catSource": bearing["source"].split(" (http")[0],
        "printedValue": printed.split(" Zone ")[0],
        "printedNote": printed[len(printed.split(" Zone ")[0]) + 1 :],
        "printedFirst": printed[len(printed.split(" Zone ")[0]) + 1 :].split(". ")[0]
        + ".",
        "tokensAll": f"{round(data['tool_list']['all'], -4) // 4:,}",
        "tokensStarter": f"{round(data['tool_list']['starter'], -3) // 4:,}",
        "listAll": f"{round(data['tool_list']['all'], -4):,}",
        "listStarter": f"{round(data['tool_list']['starter'], -3):,}",
    }
    for recording in lab["recordings"]:
        for line, found in recording["lines"].items():
            values[f"lab-{recording['state']}-{line}"] = (
                f"{found['level_db']:.1f}\u00a0dB"
            )
    for i, measurement in enumerate(data["measurements"]):
        values[f"vel{i}"] = f"{measurement['iso_velocity']:.2f}"
        values[f"zone{i}"] = measurement["zone"]
    for key, answer in data["measurements"][3]["classes"].items():
        values[f"zone-{key}"] = answer["zone"]
        values[f"limits-{key}"] = " / ".join(
            f"{answer['boundaries'][b]:g}" for b in ("AB", "BC", "CD")
        )
    for key, name, digits in (("rms", "rms", 4), ("peak", "peak", 3), ("crest", "crest_factor", 2),
                              ("kurt", "kurtosis", 2)):  # fmt: skip
        values[f"{key}Ref"] = f"{before[name]['mean']:.{digits}f}".replace(
            "-", "\u2212"
        )
        values[f"{key}Now"] = f"{stats[name]:.{digits}f}".replace("-", "\u2212")
    lines_g = [m["lines_g"][0] for m in data["measurements"]]
    values |= {"onexRef": f"{np.mean(lines_g[:3]):.3f}", "onexNow": f"{lines_g[3]:.3f}"}
    for key in ("rms", "peak", "crest_factor"):
        values[f"d_{key}"] = f"{deltas[key]['delta_pct']:+.0f}\u00a0%".replace(
            "-", "\u2212"
        )
    for key, name in (("fShaft", "shaft_freq_hz"), ("fOuter", "BPFO"), ("fInner", "BPFI"), ("fBall", "BSF"),
                      ("fCage", "FTF")):  # fmt: skip
        values[key] = f"{lines[name]:.1f} Hz"
    return values


def shown(result: dict, wanted: dict) -> dict:
    """The wanted part of an answer, with numbers rounded to four decimals."""
    part = {}
    for key, inside in wanted.items():
        value = short(result[key])
        part[key] = shown(value, inside) if isinstance(inside, dict) else value
        if isinstance(value, float):
            part[key] = round(value, 4)
        elif inside is True and isinstance(value, dict):
            part[key] = {
                k: round(v, 4) if isinstance(v, float) else v for k, v in value.items()
            }
    return part if len(wanted) == len(result) else {**part, "...": "..."}


def code(text: str) -> str:
    """JSON or a call as HTML: names, strings and numbers can have their own color."""
    kinds = re.compile(
        r'("(?:[^"\\]|\\.)*")(\s*:)?|\b(true|false|null)\b|(-?\b\d[\d.eE+-]*)'
    )

    def mark(m: re.Match) -> str:
        if m[1] and m[2]:
            return f'<span class="k">{html.escape(m[1], quote=False)}</span>{m[2]}'
        kind = "s" if m[1] else "n"
        return f'<span class="{kind}">{html.escape(m[0], quote=False)}</span>'

    out, last = "", 0
    for m in kinds.finditer(text):
        out += html.escape(text[last : m.start()], quote=False) + mark(m)
        last = m.end()
    return out + html.escape(text[last:], quote=False)


def short(value):
    """A long list as its first two items and what is left out."""
    return [*value[:2], "..."] if isinstance(value, list) and len(value) > 12 else value


def call_text(call: dict) -> str:
    """One call as the Python line that makes it."""
    arguments = json.dumps(call["arguments"], ensure_ascii=False)
    if len(arguments) < 58:
        return f'answer = await client.call_tool(\n    "{call["tool"]}", {arguments}\n)'
    pairs = ",\n        ".join(
        f"{json.dumps(k)}: {json.dumps(short(v))}" for k, v in call["arguments"].items()
    )
    return f'answer = await client.call_tool(\n    "{call["tool"]}",\n    {{\n        {pairs},\n    }},\n)'


def answer_text(call: dict) -> str:
    if call["is_error"]:
        part = {"is_error": True, "content": [{"type": "text", "text": call["result"]}]}
    else:
        part = shown(call["result"], SHOWN[call["step"]])
    text = json.dumps(part, ensure_ascii=False, indent=2)
    # a short list reads better on one line
    return re.sub(
        r"\[\n[^\[\]{}]{1,60}\n\s*\]",
        lambda m: re.sub(r"\s*\n\s*", " ", m[0]).replace("[ ", "[").replace(" ]", "]"),
        text,
    )


def wave_path(signal: np.ndarray) -> str:
    """The first part of a waveform as an SVG path in a box of 1000 by 200, every second sample."""
    kept = signal[: int(FS * DRAWN_S)][::2]
    x = np.linspace(0, 1000, kept.size)
    y = 100 - kept / DRAWN_G * 100
    return "M" + "L".join(f"{a:.0f} {b:.0f}" for a, b in zip(x, y))


def fill(
    page: str, values: dict[str, str], waves: list[str], calls: dict[str, dict]
) -> str:
    """The page with every marked element filled. A name without a value is an error."""
    text = re.compile(r'(<(\w+)\b[^>]*\bdata-v="([\w-]+)"[^>]*>)[^<]*(</\2>)')
    page = text.sub(
        lambda m: m[1] + html.escape(values[m[3]], quote=False) + m[4], page
    )
    letter = re.compile(
        r'(?<=data-z=")\w("[^>]*>(?:<span class="vh">[^<]*</span>)?(?:<span data-v="zone\d">)?)([A-D])<'
    )
    page = letter.sub(
        lambda m: f"{m[2]}{m[1]}{m[2]}<", page
    )  # the color of a zone follows its letter
    page = re.sub(
        r'(<path\b[^>]*\bdata-wave="(\d)" d=")[^"]*',
        lambda m: m[1] + waves[int(m[2])],
        page,
    )
    # a bar as long as its value, on a scale that ends where zone D starts
    page = re.sub(
        r'(data-width="(\w+)" style="width:)[^"]*',
        lambda m: f"{m[1]}{float(values[m[2]]) / BAR_END:.1%}",
        page,
    )
    for name, write in (("call", call_text), ("json", answer_text)):
        block = re.compile(
            rf'(<pre\b[^>]*\bdata-{name}="(\w+)"[^>]*>).*?(</pre>)', re.S
        )
        page = block.sub(
            lambda m, write=write: m[1] + code(write(calls[m[2]])) + m[3], page
        )
    return page


def ask_server(run: Path) -> dict:
    """Start the server in a temporary copy of the example's folder and make the extra calls."""
    with tempfile.TemporaryDirectory() as folder:
        project = Path(folder) / "server-project"
        signal_folder = project / "data" / "signals" / "demo"
        shutil.copytree(
            run / "server-project" / "data" / "signals" / "demo", signal_folder
        )
        stated = {"sampling_rate": FS, "description": "SYNTHETIC demonstration signal"}
        for name, companion in (
            ("no_unit", stated),
            ("no_speed", {**stated, "signal_unit": "g"}),
        ):
            shutil.copyfile(signal_folder / "m3.csv", signal_folder / f"{name}.csv")
            (signal_folder / f"{name}_metadata.json").write_text(
                json.dumps(companion), encoding="utf-8"
            )
        answers = asyncio.run(more_calls(project))
    answers["date"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return answers


def main() -> None:
    reuse = "--reuse" in sys.argv
    run, site = (Path(a).resolve() for a in sys.argv[1:] if a != "--reuse")
    out, saved = site / "demo", run / "site-answers.json"
    if not reuse:
        saved.write_text(json.dumps(ask_server(run)), encoding="utf-8")
    more = json.loads(saved.read_text(encoding="utf-8"))
    record = json.loads((run / "demo-result.json").read_text(encoding="utf-8"))
    results = {call["step"]: call["result"] for call in record["calls"]}
    lab = json.loads((out / "lab-bearing.json").read_text(encoding="utf-8"))

    (out / "reports").mkdir(parents=True, exist_ok=True)
    for name, pattern in REPORTS.items():
        report = sorted(run.glob(pattern))[-1].read_text(encoding="utf-8")
        labeled = report.replace("<body>", "<body>\n" + LABEL, 1).replace(
            "</head>", NOT_INDEXED + "</head>", 1
        )
        (out / "reports" / f"{name}-report.html").write_text(
            labeled, encoding="utf-8", newline="\n"
        )

    signals = [
        make_signal(rng, a)
        for rng in [np.random.default_rng(SEED)]
        for _, a in MEASUREMENTS
    ]
    for c in more["calls"]:
        if c["step"] == "forecast":
            c["result"] = without_clock(c["result"])
    extra = {c["step"]: c["result"] for c in more["calls"]}
    if not np.isclose(
        np.sqrt(np.mean(signals[3] ** 2)), extra["statistics"]["rms"], rtol=1e-4
    ):
        raise SystemExit(
            "the waveform generated here is not the signal the server analyzed"
        )

    kept = int(FS * WAVEFORM_S)
    change, score = results["change"], results["anomaly_score"]
    readings, ahead = hourly_readings(), extra["forecast"]
    followed = zip(readings[HISTORY_H:], ahead["p10"], ahead["p90"])
    history = {m["signal_id"]: m for m in results["history"]["asset"]["measurements"]}
    judged = ("rms_velocity_mm_s", "zone", "zone_description", "boundaries")
    data = {
        "synthetic": True,
        "provenance": {"version": more["version"], "date": more["date"], "seed": SEED,
                       "sampling_rate_hz": record["fs_hz"], "duration_s": record["duration_s"]},
        "machine": {"rpm": record["rpm"], "shaft_hz": round(record["rpm"] / 60, 2)},
        "measurements": [
            {
                "acquired_at": history[f"m{i}"]["acquired_at"],
                "iso_velocity": results[f"severity_{i}"]["rms_velocity_mm_s"],
                "zone": results[f"severity_{i}"]["zone"],
                "wave_mg": [round(float(v) * 1000) for v in signals[i][:kept]],
                "level_db10": more["curves"][f"m{i}"],
                "lines_g": [round(p["amplitude"], 5) for p in extra[f"lines_m{i}"]["top_peaks"][:2]],
                "classes": {f"{g}-{s}": {k: extra[f"class_m{i}_{g}_{s}"][k] for k in judged} for g, s in CLASSES},
            }
            for i in range(len(MEASUREMENTS))
        ],
        "reference": change["observed"]["reference_statistics"],
        "change": {"deltas": change["derived"]["deltas"], "classification": change["assessed"]["classification"],
                   "iso_change": change["derived"]["iso_change"],
                   "suggested_verification": change["suggested_verification"]},
        "severity": {k: results["severity_3"][k] for k in (*judged, "machine_group", "support_type",
                                                           "frequency_range")},
        "diagnosis": results["diagnosis"]["overall_diagnosis"],
        "first_action": first_match(r"An inspection of the machine[^<]*?deadline\.",
                                    (out / "reports" / "diagnostic-report.html").read_text(encoding="utf-8")),
        "anomaly": {"segments": score["num_segments"], "outside": score["anomaly_count"]},
        "spectrum": {"peaks": results["spectrum_report"]["peak_frequencies"]},
        "time_estimate": {"weeks": WEEKS, "readings": READINGS, "limit": LIMIT_MM_S, "known_weeks": KNOWN_WEEKS},
        "forecast": {"start": f"{FORECAST_START:%Y-%m-%d}", "history": HISTORY_H, "readings": readings,
                     "inside": sum(low <= value <= high for value, low, high in followed)},
        "tool_list": more["tool_list"],
        "calls": [
            {"tool": c["tool"], "arguments": {k: "..." if k == "measurement_ids" else v for k, v in c["arguments"].items()}}
            for c in record["calls"]
        ],
        "answers": [
            {**c, "arguments": {k: "..." if k == "observed_at" else short(v) for k, v in c["arguments"].items()}}
            if c["step"] == "forecast" else c
            for c in more["calls"] if not c["step"].startswith(("class_", "lines_"))
        ],
    }  # fmt: skip
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (out / "site-data.js").write_text(
        f"window.SITE_DATA = {text};\n", encoding="utf-8", newline="\n"
    )

    calls = {c["step"]: c for c in more["calls"]} | {
        c["step"]: {**c, "is_error": False} for c in record["calls"]
    }
    for name in ("severity", "severity_short"):
        calls[name] = calls["severity_3"] | {"step": name}
    values, waves = page_values(data, more["printed"], lab), [
        wave_path(s) for s in signals
    ]
    for page in (*site.glob("*.html"), out / "index.html"):
        filled = fill(page.read_text(encoding="utf-8"), values, waves, calls)
        page.write_text(filled, encoding="utf-8", newline="\n")
    print("Saved results:", site, "from server version", more["version"])


if __name__ == "__main__":
    main()
