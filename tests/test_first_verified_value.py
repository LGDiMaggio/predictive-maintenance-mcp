"""The first verified value launcher, run end to end against the real server.

``examples/first_verified_value/first_value.py`` starts the server through its
stdio entry point (``predictive-maintenance-mcp``), drives one seeded synthetic
signal through the server's own tools, and writes one evidence record
(``evidence.json``) and a summary rendered from it (``summary.md``). These
tests run it the way a user does, twice, and check what it wrote:

* the record is the call log of a real MCP session (the handshake, each call
  with its arguments and status), and the launcher imports no mocking library;
* two runs give the same signal bytes and the same record once the declared
  volatile fields are removed;
* the known answer pinned by the seeded chain test is reproduced, and
  ``--verify`` accepts the record;
* both refusals are recorded with their remedies, no bearing check runs, no
  fault type is stated, and both outputs carry the synthetic-data label and
  the limitation;
* the record carries its provenance and validates against the shipped
  schema, and the summary is a function of the record alone;
* ``--verify`` rejects each mutated record and names exactly the checks the
  mutation breaks, so no check passes, or fails, for the wrong reason.

No recording is read: the server runs with ``PDM_PROJECT_DIR`` set to a fresh
folder inside each run's output folder, so its data folder is empty apart from
the signal it generates.
"""

import ast
import importlib.metadata
import inspect
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import jsonschema
import pytest
import test_first_value_chain as chain

from examples.first_verified_value import first_value as launcher

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "examples" / "first_verified_value" / "first_value.py"
SCHEMA = SCRIPT.with_name("evidence.schema.json")

#: Generous: the server's first start imports the scientific stack, which can
#: take a minute on a cold Windows runner.
RUN_TIMEOUT_S = 900

PLANNED_CALLS = [
    ("generate", "generate_test_signal"),
    ("load_declared", "load_signal"),
    ("spectrum", "analyze_fft"),
    ("severity", "assess_severity"),
    ("diagnosis", "diagnose_vibration"),
    ("diagnosis_without_rpm", "diagnose_vibration"),
    ("load_withheld", "load_signal"),
    ("severity_without_unit", "assess_severity"),
]

#: Fault and health words that the launcher's own text must never use. A word
#: inside backticks quotes a tool argument (the generator names its tone
#: pattern ``imbalance``) and is not a statement.
FAULT_OR_HEALTH_TERMS = re.compile(
    r"\b(unbalance|imbalance|misalignment|looseness|resonance|inner race|"
    r"outer race|rolling element|ball pass|cage|bpfo|bpfi|bsf|ftf|gear|"
    r"healthy|fault[- ]free)\b",
    re.IGNORECASE,
)
DASHES = ("\N{EN DASH}", "\N{EM DASH}")


@dataclass
class Run:
    folder: Path
    exit_code: int
    output: str
    seconds: float

    @property
    def evidence(self) -> Path:
        return self.folder / "evidence.json"

    @property
    def record(self) -> dict:
        """A fresh copy of the record on every access."""
        return json.loads(self.evidence.read_text(encoding="utf-8"))

    @property
    def summary(self) -> str:
        return (self.folder / "summary.md").read_text(encoding="utf-8")


def _launch(*args, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=RUN_TIMEOUT_S,
    )


def _calls(record: dict) -> dict:
    return {call["step"]: call for call in record["calls"]}


def _observed(record: dict, step: str) -> dict:
    return _calls(record)[step]["observed"]


def _failed_checks(output: str) -> set:
    return set(re.findall(r"^FAIL (\w+)", output, flags=re.MULTILINE))


def _prose(text: str) -> str:
    return re.sub(r"`[^`]*`", "", text)


@pytest.fixture(scope="module")
def server_is_this_checkout(tmp_path_factory):
    """The server process must import the package from this checkout.

    The launcher starts the console script, which resolves the package the
    way this interpreter does outside pytest; the conftest pin does not reach
    that process. A shared environment installed from another checkout would
    otherwise make these tests exercise source nobody is editing.
    """
    where = subprocess.run(
        [
            sys.executable,
            "-c",
            "import predictive_maintenance_mcp as p; print(p.__file__)",
        ],
        cwd=tmp_path_factory.mktemp("where"),
        capture_output=True,
        text=True,
        check=True,
    )
    resolved = Path(where.stdout.strip()).resolve()
    if resolved != (REPO_ROOT / "src" / "__init__.py").resolve():
        if os.environ.get("PMM_TEST_ALLOW_INSTALLED") == "1":
            pytest.skip(f"the server would import the package from {resolved}")
        pytest.fail(
            f"the server would import the package from {resolved}, not from this "
            f"checkout's src/; install this checkout into its own environment"
        )


@pytest.fixture(scope="module")
def runs(server_is_this_checkout, tmp_path_factory) -> list:
    """Two runs of the documented launcher command, each in its own folder."""
    base = tmp_path_factory.mktemp("first_verified_value")
    done = []
    for name in ("first", "second"):
        started = time.perf_counter()
        proc = _launch("--out", base / name, cwd=base)
        done.append(
            Run(
                base / name,
                proc.returncode,
                proc.stdout + proc.stderr,
                time.perf_counter() - started,
            )
        )
    return done


# ---------------------------------------------------------------------------
# One launcher command
# ---------------------------------------------------------------------------


def test_the_launcher_exits_zero_with_every_check_passed(runs):
    for run in runs:
        assert run.exit_code == 0, run.output
        for name in (*launcher.CHECK_NAMES, "summary"):
            assert f"PASS {name}" in run.output, run.output
        assert "NOT VERIFIED" not in run.output


@pytest.mark.parametrize("existing", ["used/evidence.json", "used"])
def test_the_launcher_refuses_an_output_path_that_is_not_an_empty_folder(
    tmp_path, existing
):
    keep = tmp_path / existing
    keep.parent.mkdir(exist_ok=True)
    keep.write_text("{}", encoding="utf-8")
    before = sorted(tmp_path.rglob("*"))

    result = _launch("--out", tmp_path / "used", cwd=tmp_path)

    assert result.returncode == 2
    assert keep.read_text(encoding="utf-8") == "{}"
    assert sorted(tmp_path.rglob("*")) == before


def test_a_failed_run_still_writes_a_record_that_does_not_verify(
    server_is_this_checkout, tmp_path, monkeypatch, capsys
):
    """A step whose outcome is not the expected one ends the run, and the
    partial record says why instead of passing for a verified one."""
    monkeypatch.setattr(launcher, "PLAN", [("generate", "no_such_tool", {}, "result")])

    exit_code = launcher.run(tmp_path / "failed")

    assert exit_code == 1
    record = json.loads((tmp_path / "failed" / "evidence.json").read_text("utf-8"))
    assert record["run"]["completed"] is False
    assert record["run"]["failure"].startswith(
        "RuntimeError: step generate ended with status"
    )
    assert [call["tool"] for call in record["calls"]] == ["no_such_tool"]
    summary = (tmp_path / "failed" / "summary.md").read_text("utf-8")
    assert f"- Failure: {record['run']['failure']}" in summary
    assert "FAIL calls" in capsys.readouterr().out


def _first_ctrl_c():
    # The runner's own SIGINT handler cancels the run, which then ends in a bare
    # KeyboardInterrupt.
    signal.raise_signal(signal.SIGINT)


def _ctrl_c_inside_a_call():
    # Raised inside the client session, it leaves the task groups wrapped in
    # exception groups.
    raise KeyboardInterrupt


@pytest.mark.parametrize(
    "ctrl_c",
    [_first_ctrl_c, _ctrl_c_inside_a_call],
    ids=["first-ctrl-c", "ctrl-c-inside-a-call"],
)
def test_an_interrupted_run_writes_the_calls_it_made_then_stops(
    server_is_this_checkout, tmp_path, monkeypatch, ctrl_c
):
    """Ctrl+C during a call still leaves a record of the calls already made, which
    does not verify, and the interrupt still stops the launcher."""
    real_call = launcher._call
    made = []

    async def interrupted_at_the_third_call(client, step, *rest):
        if len(made) == 2:
            ctrl_c()
        made.append(step)
        return await real_call(client, step, *rest)

    monkeypatch.setattr(launcher, "_call", interrupted_at_the_third_call)

    with pytest.raises(BaseException) as raised:
        launcher.run(tmp_path / "interrupted")

    escaped = raised.value
    while isinstance(escaped, BaseExceptionGroup) and len(escaped.exceptions) == 1:
        escaped = escaped.exceptions[0]
    assert type(escaped) is KeyboardInterrupt
    evidence = tmp_path / "interrupted" / "evidence.json"
    assert evidence.is_file(), "the interrupted run wrote no record"
    record = json.loads(evidence.read_text("utf-8"))
    assert record["run"]["completed"] is False
    assert record["run"]["failure"] == (
        f"KeyboardInterrupt:  (calls recorded: 2 of {len(PLANNED_CALLS)})"
    )
    assert [(call["step"], call["status"]) for call in record["calls"]] == [
        ("generate", "ok"),
        ("load_declared", "ok"),
    ]
    results = {
        name: (outcome, detail) for name, outcome, detail in launcher.verify(evidence)
    }
    assert results["calls"][0] == "FAIL"
    assert "the run did not complete" in results["calls"][1]
    assert results["summary"] == ("PASS", "")


def test_the_server_sees_no_local_pmm_or_pdm_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("PMM_RESEARCH_DATA", "1")
    monkeypatch.setenv("PDM_PROJECT_DIR", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("FVV_TEST_KEPT", "kept")

    env = launcher._server_environment(tmp_path / "project")

    assert env["PDM_PROJECT_DIR"] == str(tmp_path / "project")
    assert env["FVV_TEST_KEPT"] == "kept"
    assert [k for k in env if k.startswith(("PMM_", "PDM_"))] == ["PDM_PROJECT_DIR"]


# ---------------------------------------------------------------------------
# A real MCP session
# ---------------------------------------------------------------------------


def test_the_record_is_the_call_log_of_a_real_mcp_session(runs):
    record = runs[0].record

    server = record["server"]
    assert server["command"] == "predictive-maintenance-mcp"
    assert server["transport"] == "stdio"
    # Name, version and protocol come from the handshake, as reported.
    assert server["name"]
    assert server["protocol_version"]
    assert isinstance(server["version"], str)

    assert [(c["step"], c["tool"]) for c in record["calls"]] == PLANNED_CALLS
    for call in record["calls"]:
        assert call["arguments"]
        assert call["status"] == ("ok" if call["expect"] == "result" else "tool_error")


def test_the_launcher_imports_no_mocking_library():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }

    mocking = {"unittest", "mock", "pytest", "pytest_mock", "responses", "respx", "vcr"}
    assert not {name for name in imported if name.split(".")[0] in mocking}
    assert {"mcp", "mcp.client.stdio"} <= imported
    # Standalone: it reaches the server only through MCP, never by import.
    assert not {
        name
        for name in imported
        if name.startswith(("predictive_maintenance_mcp", "test", "src"))
    }


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_two_runs_give_the_same_signal_and_the_same_record(runs):
    first, second = (run.record for run in runs)

    assert first["signal"]["generated_sha256"] == second["signal"]["generated_sha256"]
    assert first["volatile_fields"] == list(launcher.VOLATILE_FIELDS)
    assert launcher.PLAN[0][0] == "generate"  # the /calls/0/ pointers name it
    assert launcher.strip_volatile(first) == launcher.strip_volatile(second)
    # Only the declared leaves are blanked: two run fields, one time per call
    # and the generated signal's timestamped id and file name.
    blanked = json.dumps(launcher.strip_volatile(first)).count('"<volatile>"')
    assert blanked == 2 + len(PLANNED_CALLS) + 2

    compared = _launch(
        "--compare", runs[0].evidence, runs[1].evidence, cwd=runs[0].folder
    )
    assert compared.returncode == 0, compared.stdout


def test_compare_names_a_difference_outside_the_volatile_fields(runs, tmp_path):
    other = runs[1].record
    _observed(other, "severity")["zone"] = "C"
    changed = tmp_path / "evidence.json"
    changed.write_text(json.dumps(other), encoding="utf-8")

    compared = _launch("--compare", runs[0].evidence, changed, cwd=tmp_path)

    assert compared.returncode == 1
    assert "/calls/3/observed/zone" in compared.stdout


def test_compare_names_a_missing_field_and_a_shorter_list():
    first = {"run": {"failure": None}, "calls": [1, 2]}
    second = {"run": {}, "calls": [1]}

    assert launcher._differences(first, second) == ["/calls", "/run/failure"]


# ---------------------------------------------------------------------------
# The known answer
# ---------------------------------------------------------------------------


def test_the_launcher_pins_are_those_of_the_seeded_chain_test():
    known = launcher.KNOWN_ANSWER
    assert known["rms_velocity_mm_s"] == chain.KNOWN_RMS_VELOCITY_MM_S
    assert known["rms_tolerance_mm_s"] == chain.KNOWN_ANSWER_TOLERANCE_MM_S
    assert known["zone_boundaries_mm_s"] == chain.GROUP2_RIGID_BOUNDARIES_MM_S
    assert known["spectrum_peak_hz"] == chain.TONE_HZ
    assert known["spectrum_peak_tolerance_hz"] == chain.FFT_PEAK_TOLERANCE_HZ
    assert launcher.GENERATOR == {
        "signal_type": "imbalance",
        "duration": chain.DURATION_S,
        "sampling_rate": chain.FS_HZ,
        "noise_level": chain.NOISE_G,
        "random_seed": chain.TONE_SEED,
    }
    assert launcher.RPM == chain.TONE_RPM
    assert set(chain.DECLARABLE_UNITS) <= set(launcher.UNIT_REMEDY)


def test_the_known_answer_is_reproduced_and_verify_accepts_the_record(runs):
    record = runs[0].record
    severity = _observed(record, "severity")
    assert severity["status"] == "assessed"
    assert severity["original_unit"] == "g"
    assert severity["rms_velocity_mm_s"] == pytest.approx(
        chain.KNOWN_RMS_VELOCITY_MM_S, abs=chain.KNOWN_ANSWER_TOLERANCE_MM_S
    )
    assert severity["zone"] == "D"
    assert severity["boundaries"] == chain.GROUP2_RIGID_BOUNDARIES_MM_S
    peak = _observed(record, "spectrum")["peak_frequency_hz"]
    assert abs(peak - chain.TONE_HZ) <= chain.FFT_PEAK_TOLERANCE_HZ

    verified = _launch("--verify", runs[0].evidence, cwd=runs[0].folder)

    assert verified.returncode == 0, verified.stdout
    assert not _failed_checks(verified.stdout)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_both_refusals_are_recorded_with_their_remedies(runs):
    calls = _calls(runs[0].record)

    unit = calls["severity_without_unit"]
    assert unit["status"] == "tool_error"
    message = unit["observed"]["message"]
    assert f"'{launcher.WITHHELD_ID}'" in message
    for token in ("load_signal(", "signal_unit=", *chain.DECLARABLE_UNITS):
        assert token in message

    rpm = calls["diagnosis_without_rpm"]
    assert rpm["status"] == "tool_error"
    message = rpm["observed"]["message"]
    assert f"'{launcher.DECLARED_ID}'" in message
    for token in ("rpm=", '"measurement"', "declare_measurement_point("):
        assert token in message

    # The refused copy holds the same bytes as the assessed one: the refusal
    # is about the missing declaration, not about the data.
    signal = runs[0].record["signal"]
    assert signal["withheld_copy_sha256"] == signal["declared_copy_sha256"]
    assert _observed(runs[0].record, "load_withheld")["signal_unit"] is None


def _progress(output: str) -> list:
    """The text each progress line shows for its call, in order."""
    return re.findall(r"^\[\d+/\d+\] \w+: (.+) \([\d.]+ s\)$", output, re.MULTILINE)


def test_the_progress_lines_show_both_expected_refusals_as_expected(runs):
    for run in runs:
        assert _progress(run.output) == [
            *["ok"] * 5,
            "refused, as expected",
            "ok",
            "refused, as expected",
        ]


UNKNOWN_SIGNAL = {"signal_id": "no_such_signal"}


@pytest.mark.parametrize(
    "last_call, shown",
    [
        (("severity", "assess_severity", UNKNOWN_SIGNAL, "result"), "tool_error"),
        (("diagnosis_without_rpm", "list_signals", {}, "refusal"), "ok"),
    ],
    ids=["unexpected-error", "refusal-that-does-not-come"],
)
def test_the_progress_lines_show_any_other_outcome_as_recorded(
    server_is_this_checkout, tmp_path, monkeypatch, capsys, last_call, shown
):
    """The first call is a planned refusal that fails for another reason: the
    server does not know the signal."""
    other_reason = (
        "severity_without_unit",
        "assess_severity",
        UNKNOWN_SIGNAL,
        "refusal",
    )
    monkeypatch.setattr(launcher, "PLAN", [other_reason, last_call])

    assert launcher.run(tmp_path / "other") == 1

    assert _progress(capsys.readouterr().out) == ["tool_error", shown]


# ---------------------------------------------------------------------------
# Qualified interpretation
# ---------------------------------------------------------------------------


def test_no_bearing_claim_and_no_fault_type_and_both_outputs_are_labelled(runs):
    record, summary = runs[0].record, runs[0].summary

    assert all("bearing_id" not in call["arguments"] for call in record["calls"])
    diagnosis = _observed(record, "diagnosis")
    assert diagnosis["bearing_check_status"] == "not_requested"
    assert diagnosis["bearing_faults_present"] is False

    assert record["labels"] == {
        "synthetic_data": launcher.SYNTHETIC_LABEL,
        "not_field_validation": launcher.NOT_FIELD_VALIDATION,
    }
    for label in record["labels"].values():
        assert label in summary

    authored = [
        *record["labels"].values(),
        *record["assumptions"],
        *record["limitations"],
    ]
    for text in (*authored, summary):
        assert not FAULT_OR_HEALTH_TERMS.search(_prose(text)), text
        assert not any(dash in text for dash in DASHES), text
    # The server's diagnosis prose is not copied. The only server sentences in
    # the record are the two refusal messages and the severity tool's
    # statement of where its zone boundaries come from.
    for call in record["calls"]:
        sentences = {
            k for k, v in call["observed"].items() if isinstance(v, str) and " " in v
        }
        allowed = {"message"} if call["expect"] == "refusal" else set()
        if call["step"] == "severity":
            allowed = {"threshold_provenance"}
        assert sentences == allowed, call


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def test_the_record_carries_its_provenance(runs):
    record, summary = runs[0].record, runs[0].summary
    provenance = record["provenance"]

    assert provenance["package"]["name"] == "predictive-maintenance-mcp"
    assert provenance["package"]["version"] == importlib.metadata.version(
        "predictive-maintenance-mcp"
    )
    try:
        head = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        expected_commit = (
            head.stdout.strip() if head.returncode == 0 else "not a git checkout"
        )
    except OSError:  # no git on this machine
        expected_commit = "not a git checkout"
    assert provenance["git_commit"] == expected_commit
    assert provenance["python"] == platform.python_version()
    assert provenance["platform"] == platform.platform()

    inputs = record["inputs"]
    assert inputs["generator"] == launcher.GENERATOR
    assert inputs["declared_unit"] == "g"
    assert inputs["declared_unit_source"]
    assert record["assumptions"] and record["limitations"]

    for shown in (
        provenance["package"]["version"],
        provenance["git_commit"],
        provenance["python"],
        f"random_seed={launcher.GENERATOR['random_seed']}",
        inputs["declared_unit_source"],
    ):
        assert shown in summary, shown


# ---------------------------------------------------------------------------
# One representation
# ---------------------------------------------------------------------------


def test_the_record_validates_against_the_shipped_schema(runs):
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    for run in runs:
        jsonschema.Draft202012Validator(schema).validate(run.record)


def test_the_summary_is_rendered_from_the_record_alone(runs):
    record = runs[0].record
    assert list(inspect.signature(launcher.render_summary).parameters) == ["record"]
    assert launcher.render_summary(record) == runs[0].summary

    # Every section shows what the record holds, not what the launcher pins.
    for section, key, marker in (
        ("labels", "synthetic_data", "MARKER-LABEL"),
        ("known_answer", "zone", "MARKER-ZONE"),
        ("signal", "generated_sha256", "MARKER-SHA"),
        ("provenance", "python", "MARKER-PYTHON"),
        ("inputs", "declared_unit_source", "MARKER-UNIT-SOURCE"),
        ("server", "name", "MARKER-SERVER"),
    ):
        record[section][key] = marker
    record["assumptions"][0] = "MARKER-ASSUMPTION"
    record["limitations"][-1] = "MARKER-LIMITATION"
    _observed(record, "severity")["rms_velocity_mm_s"] = "MARKER-RMS"
    rendered = launcher.render_summary(record)
    for marker in re.findall(r"MARKER-[A-Z-]+", json.dumps(record)):
        assert marker in rendered, marker


# ---------------------------------------------------------------------------
# Verify controls: each mutation fails exactly the checks it breaks
# ---------------------------------------------------------------------------


def _wrong_known_answer(record):
    _observed(record, "severity")["rms_velocity_mm_s"] = 44.20
    _observed(record, "diagnosis")["iso_rms_velocity_mm_s"] = 44.20


def _record_declares_another_known_answer(record):
    _wrong_known_answer(record)
    record["known_answer"]["rms_velocity_mm_s"] = 44.20


def _missing_unit_refusal(record):
    record["calls"] = [
        c for c in record["calls"] if c["step"] != "severity_without_unit"
    ]


def _unit_refusal_without_remedy(record):
    _observed(record, "severity_without_unit")["message"] = "refused"


def _rpm_refusal_without_remedy(record):
    _observed(record, "diagnosis_without_rpm")["message"] = "refused"


def _removed_synthetic_label(record):
    del record["labels"]["synthetic_data"]


def _altered_limitation_label(record):
    record["labels"]["not_field_validation"] = "Validated."


def _changed_seed(record):
    record["inputs"]["generator"]["random_seed"] = 102
    _calls(record)["generate"]["arguments"]["random_seed"] = 102
    _observed(record, "generate")["random_seed"] = 102


def _copy_with_other_bytes(record):
    record["signal"]["withheld_copy_sha256"] = "0" * 64


def _unit_not_declared(record):
    _observed(record, "load_declared")["signal_unit"] = None


def _spectrum_peak_elsewhere(record):
    _observed(record, "spectrum")["peak_frequency_hz"] = 27.5


def _bearing_check_ran(record):
    _observed(record, "diagnosis")["bearing_check_status"] = "completed"


MUTATIONS = [
    pytest.param(_wrong_known_answer, {"severity"}, id="wrong-known-answer"),
    pytest.param(
        _record_declares_another_known_answer, {"severity"}, id="record-own-answer"
    ),
    pytest.param(
        _missing_unit_refusal, {"calls", "unit_refusal"}, id="missing-refusal"
    ),
    pytest.param(
        _unit_refusal_without_remedy, {"unit_refusal"}, id="unit-refusal-no-remedy"
    ),
    pytest.param(
        _rpm_refusal_without_remedy, {"rpm_refusal"}, id="rpm-refusal-no-remedy"
    ),
    pytest.param(
        _removed_synthetic_label, {"schema", "labels"}, id="removed-synthetic-label"
    ),
    pytest.param(_altered_limitation_label, {"labels"}, id="altered-limitation"),
    pytest.param(_changed_seed, {"inputs"}, id="changed-seed"),
    pytest.param(_copy_with_other_bytes, {"same_bytes"}, id="copy-other-bytes"),
    pytest.param(_unit_not_declared, {"declared_unit"}, id="unit-not-declared"),
    pytest.param(_spectrum_peak_elsewhere, {"spectrum"}, id="spectrum-peak-elsewhere"),
    pytest.param(_bearing_check_ran, {"diagnosis"}, id="bearing-check-ran"),
]


def test_every_check_is_broken_by_at_least_one_mutation():
    broken = set().union(*(param.values[1] for param in MUTATIONS))
    assert broken == set(launcher.CHECK_NAMES)


@pytest.mark.parametrize("mutate, failing", MUTATIONS)
def test_verify_rejects_a_mutated_record(runs, tmp_path, mutate, failing):
    record = runs[0].record
    mutate(record)
    mutated = tmp_path / "evidence.json"
    mutated.write_text(json.dumps(record), encoding="utf-8")

    result = _launch("--verify", mutated, cwd=tmp_path)

    assert result.returncode == 1, result.stdout
    assert _failed_checks(result.stdout) == failing, result.stdout


def _set(step, key, value):
    def mutate(record):
        _observed(record, step)[key] = value

    return mutate


def _set_call(step, key, value):
    def mutate(record):
        _calls(record)[step][key] = value

    return mutate


def _replace_in_message(step, old, new):
    def mutate(record):
        observed = _observed(record, step)
        assert old in observed["message"]
        observed["message"] = observed["message"].replace(old, new)

    return mutate


def _both(*mutations):
    def mutate(record):
        for mutation in mutations:
            mutation(record)

    return mutate


def _edit(section, change):
    def mutate(record):
        change(record[section])

    return mutate


#: One condition at a time inside each check, so no condition of a check is
#: decoration. These run in-process through the same verify() the CLI calls.
CONDITIONS = [
    pytest.param(_edit("calls", lambda c: c[3].update(status="failed")), {"calls"}),
    pytest.param(
        _edit("calls", lambda c: c[1]["arguments"].update(signal_unit="m/s2")),
        {"calls"},
    ),
    pytest.param(_edit("run", lambda r: r.update(completed=False)), {"calls"}),
    pytest.param(_edit("volatile_fields", lambda v: v.append("/inputs")), {"calls"}),
    pytest.param(_edit("inputs", lambda i: i.update(rpm=1800.0)), {"inputs"}),
    pytest.param(_set_call("generate", "arguments", {}), {"inputs"}),
    pytest.param(_set("generate", "random_seed", 102), {"inputs"}),
    pytest.param(_set("generate", "signal_unit", "mm/s"), {"inputs"}),
    pytest.param(_set("load_withheld", "signal_unit", "g"), {"declared_unit"}),
    pytest.param(_set("load_declared", "companion_metadata", True), {"declared_unit"}),
    pytest.param(_set("severity", "original_unit", "mm/s"), {"declared_unit"}),
    pytest.param(_set("severity", "status", "refused"), {"severity"}),
    pytest.param(
        _both(_set("severity", "zone", "C"), _set("diagnosis", "iso_zone", "C")),
        {"severity"},
    ),
    pytest.param(
        _set("severity", "boundaries", {"AB": 1.4, "BC": 2.8, "CD": 7.1}), {"severity"}
    ),
    pytest.param(_set("diagnosis", "iso_zone", "C"), {"diagnosis"}),
    pytest.param(_set("diagnosis", "iso_status", "refused"), {"diagnosis"}),
    pytest.param(
        _set("diagnosis", "parameter_sources", {"rpm": "metadata"}), {"diagnosis"}
    ),
    pytest.param(_set("diagnosis", "fft_peak_frequency_hz", 30.0), {"diagnosis"}),
    pytest.param(_set("diagnosis", "bearing_faults_present", True), {"diagnosis"}),
    pytest.param(
        _replace_in_message("severity_without_unit", "'m/s2'", "'other'"),
        {"unit_refusal"},
    ),
    pytest.param(
        _replace_in_message("severity_without_unit", "'first_value_tone", "'other"),
        {"unit_refusal"},
    ),
    pytest.param(
        _replace_in_message("diagnosis_without_rpm", "declare_measurement_point(", "x"),
        {"rpm_refusal"},
    ),
    pytest.param(
        _set_call("diagnosis_without_rpm", "status", "ok"), {"calls", "rpm_refusal"}
    ),
    pytest.param(_edit("limitations", lambda items: items.pop(0)), {"labels"}),
    pytest.param(
        _edit("assumptions", lambda items: items.append("A finding.")), {"labels"}
    ),
    pytest.param(
        _edit("signal", lambda s: s.update(generated_sha256=None)), {"same_bytes"}
    ),
    pytest.param(lambda record: record.update(extra=1), {"schema"}),
]


CONDITION_IDS = [
    "severity-status-failed",
    "declared-load-arguments-changed",
    "run-not-completed",
    "volatile-fields-changed",
    "inputs-rpm-changed",
    "generate-arguments-changed",
    "generated-seed-changed",
    "generated-unit-changed",
    "withheld-copy-has-unit",
    "declared-copy-has-companion",
    "severity-from-other-unit",
    "severity-not-assessed",
    "severity-zone-elsewhere",
    "severity-boundaries-changed",
    "diagnosis-zone-disagrees",
    "diagnosis-not-assessed",
    "diagnosis-sources-changed",
    "diagnosis-peak-elsewhere",
    "bearing-result-present",
    "unit-refusal-unit-list-incomplete",
    "unit-refusal-other-signal",
    "rpm-refusal-no-measurement-point",
    "rpm-refusal-not-refused",
    "limitation-dropped",
    "assumption-added",
    "generated-hash-missing",
    "unknown-field",
]


@pytest.mark.parametrize("mutate, failing", CONDITIONS, ids=CONDITION_IDS)
def test_verify_rejects_each_condition_of_each_check(runs, tmp_path, mutate, failing):
    record = runs[0].record
    mutate(record)
    mutated = tmp_path / "evidence.json"
    mutated.write_text(json.dumps(record), encoding="utf-8")

    results = launcher.verify(mutated)

    assert {name for name, outcome, _ in results if outcome == "FAIL"} == failing


def test_verify_rejects_a_record_it_cannot_read(tmp_path):
    broken = tmp_path / "evidence.json"
    broken.write_text("{not json", encoding="utf-8")

    result = _launch("--verify", broken, cwd=tmp_path)

    assert result.returncode == 1
    assert _failed_checks(result.stdout) == {"record"}


def test_verify_accepts_the_unmutated_record_alone(runs, tmp_path):
    alone = tmp_path / "evidence.json"
    alone.write_bytes(runs[0].evidence.read_bytes())

    result = _launch("--verify", alone, cwd=tmp_path)

    assert result.returncode == 0, result.stdout
    assert not _failed_checks(result.stdout)
    assert "SKIP summary" in result.stdout


def test_verify_rejects_a_summary_that_is_not_the_records_rendering(runs, tmp_path):
    (tmp_path / "evidence.json").write_bytes(runs[0].evidence.read_bytes())
    tampered = runs[0].summary.replace("| D |", "| B |")
    assert tampered != runs[0].summary
    (tmp_path / "summary.md").write_text(tampered, encoding="utf-8")

    result = _launch("--verify", tmp_path / "evidence.json", cwd=tmp_path)

    assert result.returncode == 1
    assert _failed_checks(result.stdout) == {"summary"}


# ---------------------------------------------------------------------------
# Runtime, and no recording read
# ---------------------------------------------------------------------------


def test_the_run_reports_its_runtime_and_reads_only_its_own_signal(runs, capsys):
    for number, run in enumerate(runs, start=1):
        record = run.record
        assert record["run"]["completed"] is True
        assert record["run"]["elapsed_s"] > 0
        assert all(call["elapsed_s"] >= 0 for call in record["calls"])
        with capsys.disabled():  # shown in the CI log of a passing run too
            print(
                f"\nlauncher run {number}: {run.seconds:.1f} s wall, "
                f"{record['run']['elapsed_s']} s recorded"
            )

        generated = _observed(record, "generate")
        assert generated["file_inside_run_folder"] is True
        signals = run.folder / "server-project" / "data" / "signals"
        assert sorted(p.name for p in signals.iterdir()) == sorted(
            [
                generated["file_name"],
                Path(generated["file_name"]).stem + "_metadata.json",
                f"{launcher.DECLARED_ID}.csv",
                f"{launcher.WITHHELD_ID}.csv",
            ]
        )
        loaded = [
            c["arguments"]["filepath"]
            for c in record["calls"]
            if c["tool"] == "load_signal"
        ]
        assert loaded == [f"{launcher.DECLARED_ID}.csv", f"{launcher.WITHHELD_ID}.csv"]
