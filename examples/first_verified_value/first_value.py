"""First verified value: a seeded synthetic signal, through the real server, to a checked result.

SYNTHETIC DATA. The signal comes from the server's own seeded test-signal generator. A
known answer on it shows that the local chain runs and reproduces a fixed result; it does
not show that a diagnosis is correct on a real machine.

The launcher starts the predictive-maintenance-mcp server over stdio, as an MCP client
does, and calls its tools on a seeded 25 Hz test tone: it loads the tone with a declared
unit, reads its spectrum, assesses its severity, diagnoses it at the speed the generator
documents, and asks twice for something the server must refuse (a severity with no
declared unit, a diagnosis with no shaft speed). It writes two files:

* ``evidence.json``, the one canonical record: the call log, the values the checks read,
  and the provenance. It validates against ``evidence.schema.json``.
* ``summary.md``, a readable summary rendered from ``evidence.json`` alone.

It then checks the record against the known answer pinned below (the pins of the seeded
chain test, ``tests/test_first_value_chain.py``) and exits 0 only if every check passes.

Usage::

    python first_value.py [--out FOLDER]     run; FOLDER must be new or empty
                                             (default: a new temporary folder)
    python first_value.py --verify EVIDENCE  check a record against the known answer
    python first_value.py --compare A B      compare two records, ignoring the
                                             declared volatile fields
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Callable

import anyio
import jsonschema  # type: ignore[import-untyped]  # a dependency of mcp; no stubs
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client

HERE = Path(__file__).resolve().parent
SCHEMA_FILE = HERE / "evidence.schema.json"
EVIDENCE_FILE = "evidence.json"
SUMMARY_FILE = "summary.md"
PACKAGE = "predictive-maintenance-mcp"
SERVER_COMMAND = "predictive-maintenance-mcp"
RECORD_TYPE = "pmm-first-verified-value"
SCHEMA_VERSION = "1"
RUN_TIMEOUT_S = 600

SYNTHETIC_LABEL = (
    "SYNTHETIC DATA. The signal in this run comes from the server's seeded test-signal "
    "generator. It is not a measurement from a real machine."
)
NOT_FIELD_VALIDATION = (
    "NOT A FIELD VALIDATION. A known answer on a synthetic signal shows that the local "
    "chain runs and reproduces a fixed result. It does not show that a diagnosis is "
    "correct on a real machine."
)
LABELS = {
    "synthetic_data": SYNTHETIC_LABEL,
    "not_field_validation": NOT_FIELD_VALIDATION,
}

GENERATOR: dict[str, Any] = {
    "signal_type": "imbalance",
    "duration": 10.0,
    "sampling_rate": 10000.0,
    "noise_level": 0.1,
    "random_seed": 101,
}
TONE_HZ = 25.0
RPM = 1500.0
DECLARED_UNIT = "g"
DECLARED_ID = "first_value_tone_unit_declared"
WITHHELD_ID = "first_value_tone_unit_withheld"

KNOWN_ANSWER: dict[str, Any] = {
    "rms_velocity_mm_s": 44.10,
    "rms_tolerance_mm_s": 0.005,
    "zone": "D",
    "zone_boundaries_mm_s": {"AB": 1.4, "BC": 2.8, "CD": 4.5},
    "spectrum_peak_hz": TONE_HZ,
    "spectrum_peak_tolerance_hz": 1.0,
}
PARAMETER_SOURCES = {
    "rpm": "explicit",
    "bearing_id": "none",
    "machine_group": "default",
    "support_type": "default",
}
UNIT_REMEDY = ("load_signal(", "signal_unit=", "'g'", "'m/s2'", "'mm/s'", "'m/s'")
RPM_REMEDY = ("rpm=", '"measurement"', "declare_measurement_point(")

DECLARED_LOAD = {
    "filepath": f"{DECLARED_ID}.csv",
    "signal_id": DECLARED_ID,
    "sampling_rate": GENERATOR["sampling_rate"],
    "signal_unit": DECLARED_UNIT,
}
WITHHELD_LOAD = {
    "filepath": f"{WITHHELD_ID}.csv",
    "signal_id": WITHHELD_ID,
    "sampling_rate": GENERATOR["sampling_rate"],
}
PLAN: list[tuple[str, str, dict[str, Any], str]] = [
    ("generate", "generate_test_signal", GENERATOR, "result"),
    ("load_declared", "load_signal", DECLARED_LOAD, "result"),
    ("spectrum", "analyze_fft", {"signal_id": DECLARED_ID}, "result"),
    ("severity", "assess_severity", {"signal_id": DECLARED_ID}, "result"),
    (
        "diagnosis",
        "diagnose_vibration",
        {"signal_id": DECLARED_ID, "rpm": RPM},
        "result",
    ),
    (
        "diagnosis_without_rpm",
        "diagnose_vibration",
        {"signal_id": DECLARED_ID},
        "refusal",
    ),
    ("load_withheld", "load_signal", WITHHELD_LOAD, "result"),
    ("severity_without_unit", "assess_severity", {"signal_id": WITHHELD_ID}, "refusal"),
]
# The generate call's arguments are the inputs check's, so a changed seed fails only there.
PLAN_ARGUMENTS = {step: args for step, _, args, _ in PLAN if step != "generate"}
EXPECTED_STATUS = {"result": "ok", "refusal": "tool_error"}

INPUTS: dict[str, Any] = {
    "generator": GENERATOR,
    "tone_hz": TONE_HZ,
    "rpm": RPM,
    "rpm_source": "the speed the generator documents for its 25 Hz tone",
    "declared_unit": DECLARED_UNIT,
    "declared_unit_source": (
        "the signal_unit argument of load_signal, on a copy with no companion metadata"
    ),
}
ASSUMPTIONS = [
    "The generator documents its 25 Hz tone as a 1500 rpm shaft speed; the diagnosis is "
    "given that speed.",
    "The unit is declared by the caller as g. The server never infers a unit from "
    "amplitude.",
    "Severity uses the server's default machine group and support type; the diagnosis "
    "reports both as defaults.",
    "The tolerances are fixed in the launcher and never read from a result.",
]
LIMITATIONS = [
    "No bearing check runs: the generator's patterns are not tied to any bearing "
    "geometry, so a bearing result on them could be an artifact of the generator.",
    "No fault type is stated. The generator calls this pattern `imbalance`; that is the "
    "name of a test pattern, not a finding.",
    "Zone D is the expected answer for the generated amplitude (a 1 g tone at 25 Hz), "
    "not a statement about any machine.",
    "This run demonstrates the local workflow. It is not evidence of diagnostic "
    "performance.",
    "The server's diagnosis text is not copied here: the record keeps the fields the "
    "checks read and the two refusal messages verbatim.",
]

VOLATILE_FIELDS = (
    "/run/started_utc",
    "/run/elapsed_s",
    "/calls/*/elapsed_s",
    "/calls/0/observed/signal_id",
    "/calls/0/observed/file_name",
)
VOLATILE = "<volatile>"


def _signal_info(content: dict[str, Any]) -> dict[str, Any]:
    return {
        "signal_id": content.get("signal_id"),
        "signal_unit": content.get("signal_unit"),
        "sampling_rate": content.get("sampling_rate"),
        "num_samples": content.get("num_samples"),
        "companion_metadata": bool(content.get("source_metadata")),
    }


def _generated(content: dict[str, Any]) -> dict[str, Any]:
    source = content.get("source_metadata") or {}
    return {
        **_signal_info(content),
        "generator": source.get("generator"),
        "random_seed": source.get("random_seed"),
    }


def _diagnosis(content: dict[str, Any]) -> dict[str, Any]:
    iso = content.get("iso_severity") or {}
    return {
        "parameter_sources": content.get("parameter_sources"),
        "iso_status": iso.get("status"),
        "iso_rms_velocity_mm_s": iso.get("rms_velocity_mm_s"),
        "iso_zone": iso.get("zone"),
        "fft_peak_frequency_hz": (content.get("fft_summary") or {}).get(
            "peak_frequency_hz"
        ),
        "bearing_check_status": (content.get("bearing_check") or {}).get("status"),
        "bearing_faults_present": content.get("bearing_faults") is not None,
    }


SEVERITY_FIELDS = (
    "status",
    "rms_velocity_mm_s",
    "zone",
    "boundaries",
    "machine_group",
    "support_type",
    "original_unit",
    "unit_conversion_performed",
    "threshold_provenance",
)

# The record keeps the fields the checks read, never the server's diagnosis prose.
OBSERVERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "generate": _generated,
    "load_declared": _signal_info,
    "load_withheld": _signal_info,
    "spectrum": lambda c: {"peak_frequency_hz": c.get("peak_frequency")},
    "severity": lambda c: {key: c.get(key) for key in SEVERITY_FIELDS},
    "diagnosis": _diagnosis,
}


async def _call(
    client: Client, step: str, tool: str, arguments: dict[str, Any], expect: str
) -> tuple[dict, dict]:
    entry: dict[str, Any] = {
        "step": step,
        "tool": tool,
        "arguments": copy.deepcopy(arguments),
        "expect": expect,
    }
    content: dict[str, Any] = {}
    started = time.perf_counter()
    try:
        result = await client.call_tool(tool, arguments)
    except Exception as exc:
        entry.update(
            status="failed", observed={"exception": f"{type(exc).__name__}: {exc}"}
        )
    else:
        if result.is_error:
            text = "\n".join(getattr(item, "text", "") for item in result.content or [])
            entry.update(status="tool_error", observed={"message": text})
        else:
            content = result.structured_content or {}
            # Tools with a union return type wrap their structured output in "result".
            if set(content) == {"result"} and isinstance(content["result"], dict):
                content = content["result"]
            observe = OBSERVERS.get(step, lambda c: {"result_keys": sorted(c)})
            entry.update(status="ok", observed=observe(content))
    entry["elapsed_s"] = round(time.perf_counter() - started, 3)
    return entry, content


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_generated(generated: Path, signals: Path) -> dict[str, Any]:
    copies = {key: signals / f"{key}.csv" for key in (DECLARED_ID, WITHHELD_ID)}
    for target in copies.values():
        shutil.copyfile(generated, target)
    return {
        "generated_sha256": _sha256(generated),
        "declared_copy_sha256": _sha256(copies[DECLARED_ID]),
        "withheld_copy_sha256": _sha256(copies[WITHHELD_ID]),
        "bytes": generated.stat().st_size,
    }


def _server_executable() -> str:
    """The server entry point installed beside this interpreter, never another one."""
    for folder in (sysconfig.get_path("scripts"), str(Path(sys.executable).parent)):
        found = shutil.which(SERVER_COMMAND, path=folder)
        if found:
            return found
    raise RuntimeError(
        f"{SERVER_COMMAND} is not installed for {sys.executable}; "
        "run `uv sync --locked` first"
    )


def _server_environment(project: Path) -> dict[str, str]:
    """This environment without PMM_ and PDM_ settings, so none changes the answer.

    PDM_PROJECT_DIR then points the server at a fresh, empty project folder, so it sees
    no other signal, trained model or recording.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PMM_", "PDM_"))}
    env["PDM_PROJECT_DIR"] = str(project)
    return env


async def _drive(record: dict[str, Any], project: Path) -> None:
    signals = project / "data" / "signals"
    params = StdioServerParameters(
        command=_server_executable(),
        args=[],
        cwd=str(project),
        env=_server_environment(project),
    )
    log = project.parent / "server-stderr.log"
    with open(log, "w", encoding="utf-8", errors="replace") as errlog:
        with anyio.fail_after(RUN_TIMEOUT_S):
            async with Client(stdio_client(params, errlog=errlog)) as client:
                info = client.server_info
                record["server"].update(
                    name=getattr(info, "name", "") or "",
                    version=getattr(info, "version", "") or "",
                    protocol_version=client.protocol_version or "",
                )
                for number, (step, tool, arguments, expect) in enumerate(PLAN, start=1):
                    entry, content = await _call(client, step, tool, arguments, expect)
                    record["calls"].append(entry)
                    status, seconds = entry["status"], entry["elapsed_s"]
                    shown = _progress_status(record, step, status)
                    print(
                        f"[{number}/{len(PLAN)}] {tool}: {shown} ({seconds} s)",
                        flush=True,
                    )
                    if status != EXPECTED_STATUS[expect]:
                        raise RuntimeError(f"step {step} ended with status {status}")
                    if step != "generate":
                        continue
                    generated = Path(str(content.get("filepath", "")))
                    if not generated.is_absolute():
                        generated = signals / generated
                    inside = generated.resolve().parent == signals.resolve()
                    entry["observed"].update(
                        file_name=generated.name, file_inside_run_folder=inside
                    )
                    if not inside:
                        raise RuntimeError(
                            "the server wrote the generated signal outside this run's folder"
                        )
                    record["signal"] = _copy_generated(generated, signals)


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(HERE), *args],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


def _git_state() -> tuple[str, bool | None]:
    try:
        head = _git("rev-parse", "HEAD")
    except (OSError, subprocess.SubprocessError):
        return "not a git checkout", None
    if head.returncode != 0:
        return "not a git checkout", None
    try:
        status = _git("status", "--porcelain")
    except (OSError, subprocess.SubprocessError):
        return head.stdout.strip(), None
    changes = bool(status.stdout.strip()) if status.returncode == 0 else None
    return head.stdout.strip(), changes


def _provenance() -> dict[str, Any]:
    try:
        dist = metadata.distribution(PACKAGE)
        version = dist.version
        direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
        editable = bool(direct_url.get("dir_info", {}).get("editable"))
    except metadata.PackageNotFoundError:
        version, editable = "not installed", False
    commit, local_changes = _git_state()
    return {
        "package": {"name": PACKAGE, "version": version, "editable_install": editable},
        "git_commit": commit,
        "git_local_changes": local_changes,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "launcher": "examples/first_verified_value/first_value.py",
    }


def _new_record() -> dict[str, Any]:
    return {
        "record_type": RECORD_TYPE,
        "schema_version": SCHEMA_VERSION,
        "labels": dict(LABELS),
        "provenance": _provenance(),
        "inputs": copy.deepcopy(INPUTS),
        "known_answer": copy.deepcopy(KNOWN_ANSWER),
        "assumptions": list(ASSUMPTIONS),
        "limitations": list(LIMITATIONS),
        "server": {
            "command": SERVER_COMMAND,
            "transport": "stdio",
            "name": "",
            "version": "",
            "protocol_version": "",
        },
        "calls": [],
        "signal": {
            "generated_sha256": None,
            "declared_copy_sha256": None,
            "withheld_copy_sha256": None,
            "bytes": None,
        },
        "run": {
            "completed": False,
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "elapsed_s": 0.0,
            "failure": None,
        },
        "volatile_fields": list(VOLATILE_FIELDS),
    }


def _failure_text(exc: BaseException, recorded: int) -> str:
    # anyio's task groups wrap an error raised inside the client session in exception
    # groups; the single error inside is the one worth recording.
    while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc} (calls recorded: {recorded} of {len(PLAN)})"


def run(out: Path) -> int:
    """Drive the server, write the record and its summary, then verify them."""
    out = (
        out.resolve()
    )  # the server runs elsewhere, so its project path must be absolute
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        print(
            f"{out} is not an empty folder; choose a new or empty one.", file=sys.stderr
        )
        return 2
    project = out / "server-project"
    (project / "data" / "signals").mkdir(parents=True)
    print("First verified value: a seeded synthetic signal through the real server.")
    print(
        f"{SYNTHETIC_LABEL}\n{NOT_FIELD_VALIDATION}\nOutput folder: {out}", flush=True
    )

    record = _new_record()
    started = time.perf_counter()
    interrupt: BaseException | None = None
    try:
        anyio.run(_drive, record, project)
    except Exception as exc:  # the failure goes into the record and the summary
        record["run"]["failure"] = _failure_text(exc, len(record["calls"]))
        print(f"Run failed: {record['run']['failure']}", file=sys.stderr)
    except BaseException as exc:
        record["run"]["failure"] = _failure_text(exc, len(record["calls"]))
        interrupt = exc
    else:
        record["run"]["completed"] = True
    record["run"]["elapsed_s"] = round(time.perf_counter() - started, 3)

    evidence = out / EVIDENCE_FILE
    text = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    evidence.write_text(text, encoding="utf-8", newline="\n")
    written = json.loads(evidence.read_text(encoding="utf-8"))
    summary = out / SUMMARY_FILE
    summary.write_text(render_summary(written), encoding="utf-8", newline="\n")
    print(f"Evidence: {evidence}\nSummary:  {summary}")
    if interrupt is not None:
        raise interrupt
    return _report(verify(evidence))


def _shown(value: Any) -> str:
    return "missing" if value is None else str(value)


def _yes_no(value: Any) -> str:
    return "yes" if value else "no"


def render_summary(record: dict) -> str:
    """Render the readable summary from the record alone, so it cannot disagree with it."""
    calls = {call.get("step"): call for call in record.get("calls", [])}

    def show(section: dict, key: str) -> str:
        return _shown(section.get(key))

    def observed(step: str) -> dict:
        return (calls.get(step) or {}).get("observed") or {}

    def status(step: str) -> str:
        found = calls.get(step)
        if found is None:
            return "missing"
        return (
            "refused" if found.get("status") == "tool_error" else show(found, "status")
        )

    labels, known, inputs, provenance, server, signal, run_info = (
        record.get(key, {})
        for key in (
            "labels",
            "known_answer",
            "inputs",
            "provenance",
            "server",
            "signal",
            "run",
        )
    )
    package = provenance.get("package", {})
    severity, spectrum, diagnosis = (
        observed(s) for s in ("severity", "spectrum", "diagnosis")
    )
    bounds = known.get("zone_boundaries_mm_s", {})
    rms = known.get("rms_velocity_mm_s")
    rms_known = (
        "missing"
        if rms is None
        else f"{rms:.2f} ± {known.get('rms_tolerance_mm_s')} mm/s"
    )
    peak_hz = show(known, "spectrum_peak_hz")
    peak_known = f"{peak_hz} ± {show(known, 'spectrum_peak_tolerance_hz')} Hz"
    local = {True: "yes", False: "no"}.get(
        provenance.get("git_local_changes"), "unknown"
    )

    lines = [
        "# First verified value: run summary",
        "",
        f"> {show(labels, 'synthetic_data')}",
        ">",
        f"> {show(labels, 'not_field_validation')}",
        "",
        "## Result",
        "",
        "| Quantity | Known answer | Observed |",
        "|---|---|---|",
        f"| Velocity RMS (severity) | {rms_known} | "
        f"{show(severity, 'rms_velocity_mm_s')} mm/s |",
        f"| Severity zone | {show(known, 'zone')} | {show(severity, 'zone')} |",
        f"| Spectrum peak | {peak_known} | {show(spectrum, 'peak_frequency_hz')} Hz |",
        f"| Diagnosis at {show(inputs, 'rpm')} rpm: velocity RMS and zone | the same as "
        f"severity | {show(diagnosis, 'iso_rms_velocity_mm_s')} mm/s, zone "
        f"{show(diagnosis, 'iso_zone')} |",
        "| Bearing check in the diagnosis | not requested | "
        f"{show(diagnosis, 'bearing_check_status')} |",
        "",
        f"Zone {show(known, 'zone')} is the expected answer for this generated amplitude. "
        "It is not a statement about any machine. The zone boundaries "
        f"(A/B {show(bounds, 'AB')}, B/C {show(bounds, 'BC')}, C/D {show(bounds, 'CD')} "
        "mm/s) are the server's defaults for machine group "
        f"{show(severity, 'machine_group')} on a {show(severity, 'support_type')} support; "
        "evidence.json keeps the server's statement of the standard they come from.",
        "",
        "## Refusals",
        "",
        "| Request | Expected | Status |",
        "|---|---|---|",
        "| Severity of the same bytes, loaded with no declared unit | refused, with a "
        f"remedy | {status('severity_without_unit')} |",
        "| Diagnosis with no shaft speed | refused, with remedies | "
        f"{status('diagnosis_without_rpm')} |",
        "",
        "The server's refusal messages are kept verbatim in evidence.json.",
        "",
        "## Tool calls",
        "",
        f"The launcher started `{show(server, 'command')}` over "
        f"{show(server, 'transport')}. Handshake: server \"{show(server, 'name')}\", "
        f"version \"{show(server, 'version')}\" (as reported), protocol "
        f"{show(server, 'protocol_version')}.",
        "",
        "| # | Tool call | Expected | Status | Time |",
        "|---|---|---|---|---|",
    ]
    for number, call in enumerate(record.get("calls", []), start=1):
        args = ", ".join(f"{k}={v!r}" for k, v in (call.get("arguments") or {}).items())
        lines.append(
            f"| {number} | `{show(call, 'tool')}({args})` | {show(call, 'expect')} | "
            f"{status(call.get('step', ''))} | {show(call, 'elapsed_s')} s |"
        )
    lines += [
        "",
        "## Signal",
        "",
        f"- Generated by the server: sha256 `{show(signal, 'generated_sha256')}`, "
        f"{show(signal, 'bytes')} bytes.",
        "- Copy loaded with the unit declared: sha256 "
        f"`{show(signal, 'declared_copy_sha256')}`.",
        "- Copy loaded with the unit withheld: sha256 "
        f"`{show(signal, 'withheld_copy_sha256')}`.",
        "",
        "## Provenance",
        "",
        f"- Package: {show(package, 'name')} {show(package, 'version')} "
        f"(editable install: {_yes_no(package.get('editable_install'))}).",
        f"- Git commit: {show(provenance, 'git_commit')} (local changes: {local}).",
        f"- Python {show(provenance, 'python')} on {show(provenance, 'platform')}.",
        f"- Generator: seed {_shown((inputs.get('generator') or {}).get('random_seed'))}, "
        "parameters as in the first tool call.",
        f"- Declared unit: {show(inputs, 'declared_unit')}, from "
        f"{show(inputs, 'declared_unit_source')}.",
        f"- Shaft speed for the diagnosis: {show(inputs, 'rpm')} rpm, "
        f"{show(inputs, 'rpm_source')}.",
        f"- Run started {show(run_info, 'started_utc')}, took "
        f"{show(run_info, 'elapsed_s')} s; completed: {_yes_no(run_info.get('completed'))}.",
    ]
    if run_info.get("failure"):
        lines.append(f"- Failure: {run_info['failure']}")
    lines += [
        "",
        "## Assumptions",
        "",
        *(f"- {t}" for t in record.get("assumptions", [])),
    ]
    lines += [
        "",
        "## Limitations",
        "",
        *(f"- {t}" for t in record.get("limitations", [])),
    ]
    lines += [
        "",
        "To check this record against the pinned known answer, from the repository root:",
        "",
        "    python examples/first_verified_value/first_value.py --verify "
        "<folder>/evidence.json",
        "",
    ]
    return "\n".join(lines)


def _entry(record: dict, step: str) -> dict | None:
    matches: list[dict] = [c for c in record.get("calls", []) if c.get("step") == step]
    return matches[0] if len(matches) == 1 else None


def _observed(record: dict, step: str) -> dict:
    return (_entry(record, step) or {}).get("observed") or {}


def _within(value: Any, target: float, tolerance: float) -> bool:
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return is_number and abs(value - target) <= tolerance


def _peak_problems(what: str, peak: Any) -> list[str]:
    target = KNOWN_ANSWER["spectrum_peak_hz"]
    tolerance = KNOWN_ANSWER["spectrum_peak_tolerance_hz"]
    if _within(peak, target, tolerance):
        return []
    return [f"{what} {peak} Hz is not within {tolerance} Hz of {target} Hz"]


def _check_schema(record: dict) -> list[str]:
    schema = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    errors = jsonschema.Draft202012Validator(schema).iter_errors(record)
    return [f"/{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in errors]


def _check_labels(record: dict) -> list[str]:
    problems = []
    if record.get("labels") != LABELS:
        problems.append("the labels are not the synthetic-data and limitation texts")
    if record.get("assumptions") != ASSUMPTIONS:
        problems.append("the assumptions are not the launcher's")
    if record.get("limitations") != LIMITATIONS:
        problems.append("the limitations are not the launcher's")
    return problems


def _check_inputs(record: dict) -> list[str]:
    problems = []
    if record.get("inputs") != INPUTS:
        problems.append("the record's inputs are not the pinned inputs")
    generate = _entry(record, "generate") or {}
    if generate.get("arguments") != GENERATOR:
        problems.append("the generate call's arguments are not the pinned generator")
    seen = generate.get("observed") or {}
    declared = (seen.get("generator"), seen.get("random_seed"), seen.get("signal_unit"))
    if declared != ("generate_test_signal", GENERATOR["random_seed"], DECLARED_UNIT):
        problems.append(
            "the generated signal does not declare the pinned generator, seed and unit"
        )
    return problems


def _check_calls(record: dict) -> list[str]:
    problems = []
    calls = record.get("calls", [])
    sequence = [(c.get("step"), c.get("tool"), c.get("expect")) for c in calls]
    if sequence != [(step, tool, expect) for step, tool, _, expect in PLAN]:
        problems.append("the call sequence is not the planned one")
    for call in calls:
        step = call.get("step")
        if step in PLAN_ARGUMENTS and call.get("arguments") != PLAN_ARGUMENTS[step]:
            problems.append(f"{step}: the arguments are not the planned ones")
        if call.get("status") != EXPECTED_STATUS.get(call.get("expect", "")):
            problems.append(
                f"{step}: status {call.get('status')!r} does not match its expected outcome"
            )
    if (record.get("run") or {}).get("completed") is not True:
        problems.append("the run did not complete")
    if record.get("volatile_fields") != list(VOLATILE_FIELDS):
        problems.append("the volatile fields are not the pinned list")
    return problems


def _check_same_bytes(record: dict) -> list[str]:
    signal = record.get("signal") or {}
    keys = ("generated_sha256", "declared_copy_sha256", "withheld_copy_sha256")
    hashes = {signal.get(key) for key in keys}
    if len(hashes) == 1 and None not in hashes:
        return []
    return ["the loaded copies are not the generated bytes"]


def _check_declared_unit(record: dict) -> list[str]:
    problems = []
    declared = _observed(record, "load_declared")
    withheld = _observed(record, "load_withheld")
    severity = _observed(record, "severity")
    if (declared.get("signal_unit"), declared.get("companion_metadata")) != (
        DECLARED_UNIT,
        False,
    ):
        problems.append(
            "the declared copy does not carry the unit from the load_signal argument alone"
        )
    if (withheld.get("signal_unit"), withheld.get("companion_metadata")) != (
        None,
        False,
    ):
        problems.append("the withheld copy carries a unit")
    if (severity.get("original_unit"), severity.get("unit_conversion_performed")) != (
        DECLARED_UNIT,
        True,
    ):
        problems.append("severity did not start from the declared unit")
    return problems


def _check_spectrum(record: dict) -> list[str]:
    return _peak_problems(
        "the spectrum peak", _observed(record, "spectrum").get("peak_frequency_hz")
    )


def _check_severity(record: dict) -> list[str]:
    problems = []
    if record.get("known_answer") != KNOWN_ANSWER:
        problems.append("the record's known answer is not the pinned one")
    severity = _observed(record, "severity")
    rms, zone = severity.get("rms_velocity_mm_s"), severity.get("zone")
    target, tolerance = (
        KNOWN_ANSWER["rms_velocity_mm_s"],
        KNOWN_ANSWER["rms_tolerance_mm_s"],
    )
    if severity.get("status") != "assessed":
        problems.append("severity was not assessed")
    if not _within(rms, target, tolerance):
        problems.append(
            f"the velocity RMS {rms} mm/s is not {target:.2f} +/- {tolerance} mm/s"
        )
    if zone != KNOWN_ANSWER["zone"]:
        problems.append(f"the zone {zone!r} is not {KNOWN_ANSWER['zone']}")
    if severity.get("boundaries") != KNOWN_ANSWER["zone_boundaries_mm_s"]:
        problems.append("the zone boundaries are not the pinned ones")
    return problems


def _check_diagnosis(record: dict) -> list[str]:
    problems = []
    diagnosis, severity = _observed(record, "diagnosis"), _observed(record, "severity")
    if diagnosis.get("parameter_sources") != PARAMETER_SOURCES:
        problems.append(
            "the diagnosis does not report the explicit rpm and default machine settings"
        )
    iso = (diagnosis.get("iso_rms_velocity_mm_s"), diagnosis.get("iso_zone"))
    agrees = iso == (severity.get("rms_velocity_mm_s"), severity.get("zone"))
    if diagnosis.get("iso_status") != "assessed" or not agrees:
        problems.append(
            "the diagnosis's severity block does not agree with the severity tool"
        )
    problems += _peak_problems(
        "the diagnosis spectrum peak", diagnosis.get("fft_peak_frequency_hz")
    )
    bearing = (
        diagnosis.get("bearing_check_status"),
        diagnosis.get("bearing_faults_present"),
    )
    if bearing != ("not_requested", False):
        problems.append("a bearing check ran or a bearing result exists")
    return problems


def _check_refusal(
    record: dict, step: str, signal_id: str, remedy: tuple[str, ...]
) -> list[str]:
    call = _entry(record, step)
    if call is None:
        return [f"the {step} call is missing"]
    if call.get("status") != "tool_error":
        return [f"{step} was not refused"]
    message = (call.get("observed") or {}).get("message") or ""
    missing = [token for token in (f"'{signal_id}'", *remedy) if token not in message]
    return [f"the refusal does not name {', '.join(missing)}"] if missing else []


def _check_unit_refusal(record: dict) -> list[str]:
    return _check_refusal(record, "severity_without_unit", WITHHELD_ID, UNIT_REMEDY)


def _check_rpm_refusal(record: dict) -> list[str]:
    return _check_refusal(record, "diagnosis_without_rpm", DECLARED_ID, RPM_REMEDY)


def _progress_status(record: dict, step: str, status: str) -> str:
    """What the progress line shows; the record keeps the status itself."""
    check = {
        "severity_without_unit": _check_unit_refusal,
        "diagnosis_without_rpm": _check_rpm_refusal,
    }.get(step)
    return "refused, as expected" if check and not check(record) else status


CHECKS: tuple[tuple[str, Callable[[dict], list[str]]], ...] = (
    ("schema", _check_schema),
    ("labels", _check_labels),
    ("inputs", _check_inputs),
    ("calls", _check_calls),
    ("same_bytes", _check_same_bytes),
    ("declared_unit", _check_declared_unit),
    ("spectrum", _check_spectrum),
    ("severity", _check_severity),
    ("diagnosis", _check_diagnosis),
    ("unit_refusal", _check_unit_refusal),
    ("rpm_refusal", _check_rpm_refusal),
)
CHECK_NAMES = tuple(name for name, _ in CHECKS)


def _check_summary(record: dict, summary: Path) -> tuple[str, str, str]:
    if not summary.exists():
        return ("summary", "SKIP", f"no {SUMMARY_FILE} beside the record")
    try:
        rendered = render_summary(record)
    except Exception as exc:
        print(f"render failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return ("summary", "FAIL", "not the rendering of the record")
    if summary.read_text(encoding="utf-8") != rendered:
        return ("summary", "FAIL", "not the rendering of the record")
    return ("summary", "PASS", "")


def verify(evidence: Path) -> list[tuple[str, str, str]]:
    """Run every check on a record; return (name, PASS|FAIL|SKIP, detail) for each."""
    try:
        record = json.loads(evidence.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [("record", "FAIL", f"cannot read {evidence}: {exc}")]
    results = []
    for name, check in CHECKS:
        try:
            problems = check(record)
        except (
            Exception
        ) as exc:  # a malformed record fails the check, it never crashes verify
            problems = [f"{type(exc).__name__}: {exc}"]
        results.append((name, "FAIL" if problems else "PASS", "; ".join(problems)))
    results.append(_check_summary(record, evidence.with_name(SUMMARY_FILE)))
    return results


def _report(results: list[tuple[str, str, str]]) -> int:
    for name, outcome, detail in results:
        print(f"{outcome} {name}" + (f": {detail}" if detail else ""))
    failed = [name for name, outcome, _ in results if outcome == "FAIL"]
    if failed:
        print(f"NOT VERIFIED: {len(failed)} check(s) failed: {', '.join(failed)}")
        return 1
    passed = sum(outcome == "PASS" for _, outcome, _ in results)
    print(
        f"VERIFIED: {passed} checks passed against the pinned synthetic known answer "
        "(not a field validation)."
    )
    return 0


def _blank(node: Any, parts: list[str]) -> None:
    head, rest = parts[0], parts[1:]
    keys: list[Any]
    if isinstance(node, list) and head == "*":
        keys = list(range(len(node)))
    elif isinstance(node, list):
        keys = [int(head)] if int(head) < len(node) else []
    elif isinstance(node, dict) and head in node:
        keys = [head]
    else:
        keys = []
    for key in keys:
        if rest:
            _blank(node[key], rest)
        else:
            node[key] = VOLATILE


def strip_volatile(record: dict) -> dict:
    """A copy of the record with every declared volatile leaf replaced by a placeholder."""
    stripped = copy.deepcopy(record)
    for pointer in VOLATILE_FIELDS:
        _blank(stripped, pointer.strip("/").split("/"))
    return stripped


def _differences(a: Any, b: Any, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        absent = object()
        return [
            difference
            for key in sorted(set(a) | set(b))
            for difference in _differences(
                a.get(key, absent), b.get(key, absent), f"{path}/{key}"
            )
        ]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [
            difference
            for index, (x, y) in enumerate(zip(a, b))
            for difference in _differences(x, y, f"{path}/{index}")
        ]
    return [] if a == b else [path or "/"]


def compare(first: Path, second: Path) -> int:
    """Print the fields two records differ in, outside the declared volatile fields."""
    a, b = (
        strip_volatile(json.loads(p.read_text(encoding="utf-8")))
        for p in (first, second)
    )
    differences = _differences(a, b)
    if differences:
        print(
            f"DIFFERENT: {len(differences)} field(s) differ outside the declared "
            "volatile fields:"
        )
        print("\n".join(f"  {path}" for path in differences))
        return 1
    print(
        f"IDENTICAL after removing the {len(VOLATILE_FIELDS)} declared volatile fields."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--out",
        type=Path,
        metavar="FOLDER",
        help="where to write the run (new or empty)",
    )
    mode.add_argument(
        "--verify",
        type=Path,
        metavar="EVIDENCE",
        help="check a record against the known answer",
    )
    mode.add_argument(
        "--compare", type=Path, nargs=2, metavar=("A", "B"), help="compare two records"
    )
    args = parser.parse_args(argv)
    if args.verify:
        return _report(verify(args.verify))
    if args.compare:
        return compare(*args.compare)
    return run(args.out or Path(tempfile.mkdtemp(prefix="pmm-first-verified-value-")))


if __name__ == "__main__":
    sys.exit(main())
