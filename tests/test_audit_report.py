"""Guards for the audit report builder (``python -m tools.audit report``).

The report job is the last step of the weekly audit. It reads every check's
``pmm-audit-result/1`` file, the suite legs' JUnit XML and ``pip list`` JSON,
and the existing audit issues, then writes ``audit-report.json``,
``audit-report.md`` and ``issue-candidates.md``.

What these tests pin, in the order a reviewer would ask about it:

* de-duplication follows the table in the report module's docstring: one
  finding per fingerprint across variants, ``duplicate-open`` /
  ``regression-of`` / ``suppressed`` against existing issues, security
  findings never suppressed, info or low harmless findings recorded only;
* only issues a maintainer accepted (``report.ACCEPTED_LABEL``) track or
  suppress a finding, and issues closed as duplicates are skipped;
* the builder fails closed (exit 2) on every empty or unreadable input: no
  results, a missing expected check or matrix leg, a check that errored,
  malformed JSON, a JUnit file with no test cases, a known-issues list long
  enough to be truncated;
* the weekly verdict (exit 1) is a failed check, or a present advisory with a
  fix within the declared range, tracked or not: tracking only stops a
  duplicate candidate;
* test-gated upstream findings are resolved from the legs that installed
  the candidate version;
* text from issues and test output cannot shape the rendered Markdown, and
  no waveform-sized numeric array reaches the report;
* in GitHub Actions the command prints one workflow command with the verdict:
  capped, escaped, and naming a fix version only when the report proves it;
* it also writes the same verdict, capped at 255 characters with an end
  marker, as the step output the workflow uses as the next step's name;
* the issue form and the candidate blocks declare the same fields.

``tests/fixtures/audit/report`` holds a trimmed real upstream result, a JUnit
file shaped like pytest's own output (``test_real_pytest_junit_*`` checks the
parser against a fresh pytest run), ``pip list`` JSON per leg, and a
known-issues list in the ``gh issue list --json`` shape.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

from tools.audit import __main__ as audit_main
from tools.audit import deps, report, results, security
from tools.audit.results import Finding, Result

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "audit"
REPORT_FIXTURES = FIXTURES / "report"
TEMPLATE = REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "audit_finding.yml"

#: Fingerprints of the findings in ``junit_sample.xml`` (see known_issues.json).
FP_NAN = results.fingerprint(
    "diagnostic-correctness", "known-defect", "nan-sample-accepted"
)
FP_INF = results.fingerprint(
    "diagnostic-correctness", "known-defect", "sampling-rate-inf-accepted"
)
FP_CONTRACT = results.fingerprint(
    "tool-contract",
    "test-failed",
    "tests/test_tool_contracts.py::test_output_schema_frozen",
)
FP_LEDGER = results.fingerprint(
    "regression",
    "test-failed",
    "tests/test_ledger.py::TestAppend::test_append_is_atomic",
)
FP_DOCS = results.fingerprint(
    "doc-drift",
    "test-failed",
    "tests/test_install_docs.py::test_extras_named_in_docs_exist",
)

FAILURE = '<failure message="AssertionError: boom">trace</failure>'

#: The ``### <label>`` sections a candidate block renders, in order.
CANDIDATE_LABELS = [label for _, label in report.CANDIDATE_FIELDS]


@pytest.fixture(autouse=True)
def _outside_github_actions(monkeypatch):
    """Off by default, so a test that fails in CI prints no verdict line of its
    own into that run's annotations. GITHUB_OUTPUT goes too, so no test writes
    a step output into the CI step that runs it."""
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _result(check, variant, findings=(), status="pass", facts=None, packages=None):
    return Result(
        check=check,
        variant=variant,
        status=status,
        started_at="2026-10-15T00:00:00Z",
        finished_at="2026-10-15T00:00:01Z",
        environment={
            "python": "3.12.11",
            "platform": "linux-x86_64",
            "packages": packages or {"mcp": "2.3.0", "numpy": "2.5.4"},
        },
        facts=facts or {},
        findings=list(findings),
    )


def _finding(
    rule="tool-missing",
    category="tool-contract",
    severity="high",
    subject="analyze_fft",
    title="analyze_fft is not listed by the server",
    classification=None,
    **evidence,
):
    return Finding(
        rule=rule,
        category=category,
        severity=severity,
        subject=subject,
        title=title,
        classification=classification,
        evidence=evidence,
    )


def _advisory(package, advisory, fixable=True, version="2.10.1"):
    return Finding(
        rule="advisory",
        category="security",
        severity="high" if fixable else "medium",
        subject=f"{package} {advisory}",
        title=f"{package} {version} is affected by {advisory}",
        classification="breaking-candidate" if fixable else "review",
        evidence={
            "package": package,
            "advisory": advisory,
            "versions": {"fresh": version, "lock": version},
            "fix_versions": ["99.0.0"],
            "aliases": [f"CVE-2026-{advisory[-4:]}"],
            "seen_in": ["fresh", "lock"],
            "declared": None,
            "fixable_in_range": fixable,
            "excerpt": f"Description of {advisory}.",
        },
    )


def _test_gated(package="numpy", candidates=("2.5.4",)):
    return Finding(
        rule="upstream-minor",
        category="dependency",
        severity="low",
        subject=package,
        title=f"{package} {', '.join(candidates)} is newer than reviewed",
        classification="test-gated",
        evidence={
            "package": package,
            "reviewed": "2.3.3",
            "declared": ">=2.3.3",
            "latest": {"3.12": candidates[-1]},
            "candidates": list(candidates),
            "interpreters": ["3.12"],
        },
    )


def _mcp_review():
    return Finding(
        rule="upstream-minor",
        category="mcp-compat",
        severity="medium",
        subject="mcp 2.4",
        title="mcp 2.4.0 is a new minor over reviewed 2.3.0: review its behavior",
        classification="review",
        evidence={
            "package": "mcp",
            "reviewed": "2.3.0",
            "declared": ">=2.0.0,<3.0.0",
            "candidates": ["2.4.0"],
            "interpreters": ["3.12"],
        },
    )


def _junit_sample():
    """``junit_sample.xml``: failures, an error and audit tripwires."""
    return (REPORT_FIXTURES / "junit_sample.xml").read_text(encoding="utf-8")


def _junit(*cases):
    """JUnit text in pytest's shape from (classname, name, inner XML)."""
    body = "".join(
        f'<testcase classname="{c}" name="{n}" time="0.001">{inner}</testcase>'
        for c, n, inner in cases
    )
    return (
        '<?xml version="1.0" encoding="utf-8"?><testsuites name="pytest tests">'
        f'<testsuite name="pytest" tests="{len(cases)}">{body}</testsuite>'
        "</testsuites>"
    )


PASSING_JUNIT = _junit(("tests.test_ledger", "test_ok", ""))


def _pip_list(**versions):
    return json.dumps(
        [{"name": name.replace("_", "-"), "version": v} for name, v in versions.items()]
    )


def _leg(root, variant, junit_text=PASSING_JUNIT, pip_list=None):
    leg = root / variant
    leg.mkdir(parents=True, exist_ok=True)
    (leg / "junit.xml").write_text(junit_text, encoding="utf-8")
    (leg / "pip-list.json").write_text(
        pip_list if pip_list is not None else _pip_list(numpy="2.5.4", mcp="2.3.0"),
        encoding="utf-8",
    )
    return leg


def _write(root, relative, result):
    return results.write_json(result, root / relative)


def _issue(number, fp, state="OPEN", reason=None, accepted=True):
    """One issue in ``gh issue list --json`` shape; ``accepted`` adds the
    maintainer's acceptance label next to the label the issue form applies."""
    labels = [{"name": "audit"}]
    if accepted:
        labels.append({"name": report.ACCEPTED_LABEL})
    return {
        "number": number,
        "title": f"[Audit] something (pmm-audit:{fp})",
        "state": state,
        "stateReason": reason,
        "body": "Filed from the audit report.",
        "labels": labels,
    }


def _run(tmp_path, results_dir, expect="suite", known=None, extra=()):
    out = tmp_path / "out"
    argv = [
        "report",
        "--results",
        str(results_dir),
        "--out",
        str(out),
        "--expect",
        expect,
    ]
    if known is not None:
        path = tmp_path / "known-issues.json"
        if isinstance(known, (str, Path)) and Path(known).is_file():
            shutil.copyfile(known, path)
        else:
            path.write_text(json.dumps(known), encoding="utf-8")
        argv += ["--known-issues", str(path)]
    argv += list(extra)
    code = audit_main.main(argv)
    return code, out


def _report_json(out):
    return json.loads((out / "audit-report.json").read_text(encoding="utf-8"))


def _md(out, name="audit-report.md"):
    return (out / name).read_text(encoding="utf-8")


def _by_fp(doc):
    return {item["fingerprint"]: item for item in doc["findings"]}


_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def _blocks(candidates_md):
    """The candidate blocks of issue-candidates.md, split on real headings.

    Fence-aware, like a Markdown renderer: a ``## Candidate`` line inside
    fenced evidence does not start a block.
    """
    blocks, fence = [], None
    for line in candidates_md.splitlines():
        match = _FENCE.match(line)
        if fence is None and match:
            if not (match.group(1)[0] == "`" and "`" in match.group(2)):
                fence = (match.group(1)[0], len(match.group(1)))
        elif (
            fence is not None
            and match
            and match.group(1)[0] == fence[0]
            and len(match.group(1)) >= fence[1]
            and not match.group(2).strip()
        ):
            fence = None
        elif fence is None and line.startswith("## Candidate "):
            blocks.append([])
        if blocks:
            blocks[-1].append(line)
    return ["\n".join(block) for block in blocks]


def _headings(block):
    return re.findall(r"(?m)^### (.+?)\s*$", block)


def _outside_fences(text):
    """Lines a CommonMark renderer would not treat as fenced code."""
    kept, fence = [], None
    for line in text.splitlines():
        match = _FENCE.match(line)
        if fence is None:
            if match and not (match.group(1)[0] == "`" and "`" in match.group(2)):
                fence = (match.group(1)[0], len(match.group(1)))
                continue
            kept.append(line)
        elif (
            match
            and match.group(1)[0] == fence[0]
            and len(match.group(1)) >= fence[1]
            and not match.group(2).strip()
        ):
            fence = None
    return kept


def _fenced_bodies(text):
    """Contents of the top-level fenced blocks of ``text``, in order."""
    bodies, fence, current = [], None, []
    for line in text.splitlines():
        match = _FENCE.match(line)
        if fence is None:
            if match:
                fence, current = (match.group(1)[0], len(match.group(1))), []
        elif (
            match
            and match.group(1)[0] == fence[0]
            and len(match.group(1)) >= fence[1]
            and not match.group(2).strip()
        ):
            bodies.append("\n".join(current))
            fence = None
        else:
            current.append(line)
    return bodies


# ---------------------------------------------------------------------------
# JUnit parsing
# ---------------------------------------------------------------------------


class TestJUnit:
    def sample(self):
        return report.parse_junit(
            _junit_sample(), "suite-floors-py3.11", "floors/junit.xml"
        )

    def test_a_leg_with_failures_or_errors_fails_and_counts_its_cases(self):
        run = self.sample()
        assert (run.check, run.variant, run.status) == (
            "suite",
            "suite-floors-py3.11",
            "fail",
        )
        assert run.tests == {
            "total": 10,
            "passed": 2,
            "failures": 3,
            "errors": 1,
            "skipped": 1,
            "xfailed": 3,
        }

    def test_failures_become_findings_keyed_on_the_stable_node_id(self):
        findings = {f.fingerprint: f for f in self.sample().findings}
        assert set(findings) == {FP_CONTRACT, FP_DOCS, FP_LEDGER, FP_NAN, FP_INF}
        contract = findings[FP_CONTRACT]
        assert contract.category == "tool-contract"
        # Parametrized cases of one test are one finding listing the cases.
        assert contract.evidence["cases"] == ["analyze_envelope", "analyze_fft"]
        assert "output schema differs" in contract.title
        assert findings[FP_LEDGER].evidence["outcome"] == "error"
        assert findings[FP_DOCS].category == "doc-drift"

    def test_prefixed_xfail_is_a_finding_and_a_plain_xfail_is_ignored(self):
        findings = {f.fingerprint: f for f in self.sample().findings}
        nan = findings[FP_NAN]
        assert (nan.category, nan.rule, nan.subject) == (
            "diagnostic-correctness",
            "known-defect",
            "nan-sample-accepted",
        )
        assert nan.title.startswith("a CSV with one NaN sample loads")
        assert nan.evidence["test"] == (
            "tests/test_diagnostic_invariants.py::TestInvalidInputs"
            "::test_nan_sample_is_refused"
        )
        assert not any("rounding" in f.title for f in findings.values())

    @pytest.mark.parametrize(
        "module, category",
        [
            ("test_tool_contracts", "tool-contract"),
            ("test_doc_drift", "doc-drift"),
            ("test_install_docs", "doc-drift"),
            ("test_diagnostic_invariants", "diagnostic-correctness"),
            ("test_ledger", "regression"),
            ("test_tool_contracts_extra", "regression"),
        ],
    )
    def test_failure_category_follows_the_test_module(self, module, category):
        text = _junit((f"tests.{module}.TestX", "test_y[a-b]", FAILURE))
        (finding,) = report.parse_junit(text, "leg").findings
        assert finding.category == category
        assert finding.subject == f"tests/{module}.py::TestX::test_y"

    def test_a_collection_error_is_a_finding(self):
        text = _junit(
            ("", "tests.test_doc_drift", '<error message="collection failure"/>')
        )
        run = report.parse_junit(text, "leg")
        (finding,) = run.findings
        assert (finding.category, finding.subject) == (
            "doc-drift",
            "tests/test_doc_drift.py",
        )
        assert run.status == "fail"

    def test_a_passing_leg_has_no_findings(self):
        run = report.parse_junit(PASSING_JUNIT, "leg")
        assert run.status == "pass" and run.findings == []

    def test_zero_test_cases_are_refused(self):
        empty = (
            '<?xml version="1.0"?><testsuites><testsuite name="pytest" tests="0">'
            "</testsuite></testsuites>"
        )
        with pytest.raises(ValueError, match="no test cases"):
            report.parse_junit(empty, "leg")

    def test_text_that_is_not_junit_is_refused(self):
        with pytest.raises(ValueError):
            report.parse_junit("not xml at all", "leg")
        with pytest.raises(ValueError, match="testsuite"):
            report.parse_junit("<html><body/></html>", "leg")

    def test_real_pytest_junit_lifts_only_prefixed_xfails(self, tmp_path):
        tests_dir = tmp_path / "tests"
        tests_dir.mkdir()
        ini = tmp_path / "pytest.ini"
        ini.write_text("[pytest]\n", encoding="utf-8")
        (tests_dir / "test_diagnostic_invariants.py").write_text(
            textwrap.dedent("""
                import pytest

                def test_passes():
                    pass

                @pytest.mark.xfail(
                    strict=True,
                    raises=AssertionError,
                    reason="audit-known-defect: probe-defect: accepts what it "
                    "should refuse",
                )
                def test_known_defect():
                    assert False

                @pytest.mark.xfail(reason="not an audit tripwire")
                def test_plain():
                    assert False
                """),
            encoding="utf-8",
        )
        junit = tmp_path / "junit.xml"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                "-c",
                str(ini),
                "--rootdir",
                str(tmp_path),
                "-q",
                str(tests_dir),
                f"--junitxml={junit}",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        run = report.parse_junit(junit.read_text(encoding="utf-8"), "probe")
        assert [(f.category, f.rule, f.subject) for f in run.findings] == [
            ("diagnostic-correctness", "known-defect", "probe-defect")
        ]
        assert run.findings[0].title == "accepts what it should refuse"
        assert (run.status, run.tests["xfailed"], run.tests["passed"]) == (
            "pass",
            2,
            1,
        )


class TestPipList:
    def test_names_are_normalized(self):
        text = (REPORT_FIXTURES / "pip_list_newest.json").read_text(encoding="utf-8")
        versions = report.parse_pip_list(text)
        assert versions["scikit-learn"] == "1.9.1"
        assert versions["numpy"] == "2.5.4"

    @pytest.mark.parametrize(
        "text", ["", "{}", "[]", '[{"name": "numpy"}]', "not json"]
    )
    def test_malformed_or_empty_listings_are_refused(self, text):
        with pytest.raises(ValueError):
            report.parse_pip_list(text)


# ---------------------------------------------------------------------------
# Upstream join
# ---------------------------------------------------------------------------


class TestUpstreamJoin:
    def test_all_installing_legs_passed_resolves_harmless(self):
        legs = [
            report.Leg("suite", "suite-newest-py3.12", "pass", {"numpy": "2.5.4"}),
            report.Leg("package-smoke", "wheel-macos", "pass", {"numpy": "2.5.4"}),
            # Did not install the candidate: its failure says nothing about it.
            report.Leg("suite", "suite-floors-py3.11", "fail", {"numpy": "2.0.0"}),
        ]
        original = _test_gated()
        resolved = report.resolve_upstream(original, legs)
        assert resolved.classification == "harmless"
        assert resolved.fingerprint == original.fingerprint
        assert [leg["variant"] for leg in resolved.evidence["legs"]] == [
            "suite-newest-py3.12",
            "wheel-macos",
        ]

    def test_one_installing_leg_failed_resolves_breaking_candidate(self):
        legs = [
            report.Leg("suite", "suite-newest-py3.12", "pass", {"numpy": "2.5.4"}),
            report.Leg("package-smoke", "wheel-windows", "fail", {"numpy": "2.5.4"}),
        ]
        resolved = report.resolve_upstream(_test_gated(), legs)
        assert resolved.classification == "breaking-candidate"
        # A breaking-candidate carries the upstream major.minor.
        assert resolved.subject == "numpy 2.5"
        assert resolved.fingerprint == results.fingerprint(
            "dependency", "upstream-minor", "numpy 2.5"
        )
        assert resolved.evidence["failing_legs"] == ["package-smoke/wheel-windows"]

    def test_no_installing_leg_resolves_not_checked(self):
        legs = [report.Leg("suite", "suite-floors-py3.11", "pass", {"numpy": "2.0.0"})]
        resolved = report.resolve_upstream(_test_gated(), legs)
        assert resolved.classification == "not-checked"
        assert resolved.evidence["legs"] == []
        assert resolved.severity == "medium"

    def test_mcp_review_findings_get_the_leg_results_as_evidence(self):
        legs = [
            report.Leg("suite", "suite-newest-py3.12", "fail", {"mcp": "2.4.0"}),
            report.Leg("suite", "suite-floors-py3.11", "pass", {"mcp": "2.0.0"}),
        ]
        original = _mcp_review()
        resolved = report.resolve_upstream(original, legs)
        assert resolved.classification == "review"
        assert resolved.fingerprint == original.fingerprint
        assert resolved.evidence["legs"] == [
            {
                "check": "suite",
                "variant": "suite-newest-py3.12",
                "status": "fail",
                "version": "2.4.0",
            }
        ]

    def test_other_findings_pass_through_unchanged(self):
        finding = _finding()
        assert report.resolve_upstream(finding, []) is finding

    def test_end_to_end_with_suite_and_package_smoke_legs(self, tmp_path):
        res = tmp_path / "results"
        upstream_findings = [
            _test_gated("numpy", ("2.5.4",)),
            _test_gated("scipy", ("1.18.1",)),
            _test_gated("jsonschema", ("4.26.0",)),
            _test_gated("pydantic", ("2.99.0",)),
        ]
        _write(
            res,
            "upstream/upstream.json",
            _result("upstream", "upstream", upstream_findings),
        )
        _leg(
            res,
            "suite-newest-py3.12",
            PASSING_JUNIT,
            _pip_list(numpy="2.5.4", jsonschema="4.26.0"),
        )
        # The package-smoke leg's versions are embedded in its own result.
        _write(
            res,
            "package-smoke-ubuntu/package-smoke.json",
            _result(
                "package-smoke",
                "wheel-ubuntu-py3.12",
                status="fail",
                facts={"installed_versions": {"scipy": "1.18.1", "numpy": "2.5.4"}},
            ),
        )
        code, out = _run(tmp_path, res, expect="upstream,suite,package-smoke")
        by_subject = {f["subject"]: f for f in _report_json(out)["findings"]}
        assert by_subject["numpy 2.5"]["classification"] == "breaking-candidate"
        assert by_subject["scipy 1.18"]["classification"] == "breaking-candidate"
        assert by_subject["jsonschema"]["classification"] == "harmless"
        assert by_subject["pydantic"]["classification"] == "not-checked"
        assert [
            leg["variant"] for leg in by_subject["numpy 2.5"]["evidence"]["legs"]
        ] == [
            "suite-newest-py3.12",
            "wheel-ubuntu-py3.12",
        ]
        # The failed package-smoke leg fails the verdict as well as its job.
        assert code == 1
        assert _report_json(out)["verdict"]["failed_checks"] == [
            "package-smoke (wheel-ubuntu-py3.12)"
        ]

    def test_harmless_resolution_is_recorded_only(self, tmp_path):
        res = tmp_path / "results"
        _write(
            res,
            "upstream/upstream.json",
            _result("upstream", "upstream", [_test_gated("numpy", ("2.5.4",))]),
        )
        _leg(res, "suite-newest-py3.12", PASSING_JUNIT, _pip_list(numpy="2.5.4"))
        code, out = _run(tmp_path, res, expect="upstream,suite")
        (numpy,) = _report_json(out)["findings"]
        assert numpy["classification"] == "harmless"
        assert numpy["decision"]["kind"] == "recorded"
        assert not numpy["candidate"]
        assert f"pmm-audit:{numpy['fingerprint']}" not in _md(
            out, "issue-candidates.md"
        )
        assert code == 0

    def test_recorded_upstream_fixture_joins_against_the_fixture_legs(self, tmp_path):
        res = tmp_path / "results"
        res.mkdir()
        shutil.copyfile(REPORT_FIXTURES / "result_upstream.json", res / "upstream.json")
        _leg(
            res,
            "suite-newest-py3.12",
            PASSING_JUNIT,
            (REPORT_FIXTURES / "pip_list_newest.json").read_text(encoding="utf-8"),
        )
        _leg(
            res,
            "suite-floors-py3.11",
            _junit_sample(),
            (REPORT_FIXTURES / "pip_list_floors.json").read_text(encoding="utf-8"),
        )
        code, out = _run(tmp_path, res, expect="upstream,suite")
        by_subject = {f["subject"]: f for f in _report_json(out)["findings"]}
        # numpy 2.5.4 was installed only by the passing newest leg.
        assert by_subject["numpy"]["classification"] == "harmless"
        assert by_subject["pandas 3.0"]["classification"] == "breaking-candidate"
        # The floors leg runs junit_sample.xml, which has failures.
        assert code == 1


# ---------------------------------------------------------------------------
# De-duplication
# ---------------------------------------------------------------------------


class TestDeduplication:
    def test_two_variants_yield_one_candidate_listing_both(self, tmp_path):
        res = tmp_path / "results"
        missing = _finding()
        _write(
            res, "a/smoke.json", _result("smoke", "checkout-ubuntu-py3.11", [missing])
        )
        _write(
            res, "b/smoke.json", _result("smoke", "checkout-windows-py3.12", [missing])
        )
        code, out = _run(tmp_path, res, expect="smoke")
        (merged,) = _report_json(out)["findings"]
        assert merged["variants"] == [
            "checkout-ubuntu-py3.11",
            "checkout-windows-py3.12",
        ]
        candidates = _md(out, "issue-candidates.md")
        blocks = _blocks(candidates)
        assert len(blocks) == 1
        assert f"(pmm-audit:{missing.fingerprint})" in blocks[0]
        assert "checkout-ubuntu-py3.11" in blocks[0]
        assert "checkout-windows-py3.12" in blocks[0]
        assert code == 0

    def test_fixture_issues_decide_open_completed_and_not_planned(self, tmp_path):
        res = tmp_path / "results"
        sample = _junit_sample()
        _leg(res, "suite-floors-py3.11", sample)
        _leg(res, "suite-newest-py3.12", sample)
        code, out = _run(tmp_path, res, known=REPORT_FIXTURES / "known_issues.json")
        doc = _report_json(out)
        decisions = {fp: f["decision"] for fp, f in _by_fp(doc).items()}
        assert decisions[FP_NAN]["label"] == "duplicate-open #41"
        assert decisions[FP_CONTRACT]["label"] == "regression-of #38"
        assert decisions[FP_LEDGER]["label"] == "suppressed #35"
        # #44 (open) and #39 (closed as not planned) quote these markers, but
        # no maintainer accepted them: they neither track nor suppress.
        assert decisions[FP_DOCS]["label"] == "new"
        assert "#44" in decisions[FP_DOCS]["note"]
        assert report.ACCEPTED_LABEL in decisions[FP_DOCS]["note"]
        assert decisions[FP_INF]["label"] == "new"
        assert "#39" in decisions[FP_INF]["note"]
        assert set(doc["candidates"]) == {FP_CONTRACT, FP_DOCS, FP_INF}

        candidates = _md(out, "issue-candidates.md")
        assert f"pmm-audit:{FP_NAN}" not in candidates
        assert f"pmm-audit:{FP_LEDGER}" not in candidates
        (contract_block,) = [b for b in _blocks(candidates) if FP_CONTRACT in b]
        assert "regression-of #38" in contract_block

        md = _md(out)
        tracked = md.split("## Already tracked", 1)[1].split("\n## ", 1)[0]
        assert "#41" in tracked and f"pmm-audit:{FP_NAN}" in tracked
        suppressed = md.split("## Suppressed", 1)[1].split("\n## ", 1)[0]
        assert "#35" in suppressed and f"pmm-audit:{FP_LEDGER}" in suppressed
        # Merged across both legs.
        assert _by_fp(doc)[FP_NAN]["variants"] == [
            "suite-floors-py3.11",
            "suite-newest-py3.12",
        ]
        # Both legs run junit_sample.xml, which has failures.
        assert code == 1

    def test_issue_text_never_reaches_the_outputs(self, tmp_path):
        res = tmp_path / "results"
        _leg(res, "suite-floors-py3.11", _junit_sample())
        summary = tmp_path / "summary.md"
        _run(
            tmp_path,
            res,
            known=REPORT_FIXTURES / "known_issues.json",
            extra=["--github-summary", str(summary)],
        )
        out = tmp_path / "out"
        for text in (
            _md(out),
            _md(out, "issue-candidates.md"),
            _md(out, "audit-report.json"),
            summary.read_text(encoding="utf-8"),
        ):
            assert "UNTRUSTED-BODY-TEXT" not in text
            assert "IGNORE PREVIOUS" not in text
            assert "onerror" not in text

    def test_info_and_harmless_findings_are_reported_but_not_candidates(self, tmp_path):
        res = tmp_path / "results"
        info = _finding(
            rule="import-location",
            category="install",
            severity="info",
            subject="predictive_maintenance_mcp import location",
            title="predictive_maintenance_mcp imports from the recorded location",
            classification="harmless",
        )
        _write(res, "smoke/smoke.json", _result("smoke", "checkout", [info]))
        code, out = _run(tmp_path, res, expect="smoke")
        doc = _report_json(out)
        (item,) = doc["findings"]
        assert item["decision"]["kind"] == "recorded"
        assert doc["candidates"] == []
        assert info.fingerprint in _md(out)
        assert info.fingerprint not in _md(out, "issue-candidates.md")
        assert code == 0

    def test_decide_prefers_an_open_issue_over_a_closed_one(self):
        fp = _finding().fingerprint
        issues = report.parse_known_issues(
            json.dumps([_issue(5, fp, "CLOSED", "NOT_PLANNED"), _issue(9, fp, "OPEN")])
        )
        decision = report.decide(
            {
                "fingerprint": fp,
                "category": "tool-contract",
                "severity": "high",
                "classification": None,
            },
            issues,
        )
        assert decision["label"] == "duplicate-open #9"

    def _decide(self, *issues, category="tool-contract"):
        return report.decide(
            {
                "fingerprint": _finding().fingerprint,
                "category": category,
                "severity": "high",
                "classification": None,
            },
            report.parse_known_issues(json.dumps(list(issues))),
        )

    def test_an_unaccepted_open_issue_does_not_track_the_finding(self):
        """Anyone can open an issue quoting a marker; only a maintainer's
        label makes it the tracker."""
        fp = _finding().fingerprint
        decision = self._decide(_issue(7, fp, accepted=False))
        assert decision["kind"] == "new" and decision["candidate"]
        assert decision["issue"] is None
        assert "#7" in decision["note"]

    def test_an_issue_its_author_closed_as_not_planned_does_not_suppress(self):
        fp = _finding().fingerprint
        decision = self._decide(_issue(7, fp, "CLOSED", "NOT_PLANNED", accepted=False))
        assert decision["kind"] == "new" and decision["candidate"]

    def test_an_accepted_issue_wins_over_unaccepted_ones(self):
        fp = _finding().fingerprint
        decision = self._decide(
            _issue(9, fp, accepted=False), _issue(4, fp), _issue(12, fp, accepted=False)
        )
        assert decision["label"] == "duplicate-open #4"

    def test_the_acceptance_label_is_case_insensitive_like_github(self):
        fp = _finding().fingerprint
        issue = _issue(4, fp, accepted=False)
        issue["labels"].append({"name": report.ACCEPTED_LABEL.upper()})
        assert self._decide(issue)["label"] == "duplicate-open #4"

    def test_an_issue_without_labels_is_not_accepted(self):
        fp = _finding().fingerprint
        issue = _issue(4, fp)
        del issue["labels"]
        assert self._decide(issue)["kind"] == "new"

    def test_an_issue_closed_as_duplicate_is_not_a_regression(self):
        """A duplicate points at the issue that tracks the finding; it is not
        evidence that the problem was fixed and came back."""
        fp = _finding().fingerprint
        assert self._decide(_issue(7, fp, "CLOSED", "DUPLICATE"))["kind"] == "new"
        decision = self._decide(
            _issue(7, fp, "CLOSED", "DUPLICATE"), _issue(3, fp, "CLOSED", "COMPLETED")
        )
        assert decision["label"] == "regression-of #3"

    def test_a_recorded_only_finding_stays_recorded_despite_an_unaccepted_mention(
        self,
    ):
        harmless = _finding(severity="low", classification="harmless")
        decision = report.decide(
            {
                "fingerprint": harmless.fingerprint,
                "category": harmless.category,
                "severity": "low",
                "classification": "harmless",
            },
            report.parse_known_issues(
                json.dumps([_issue(7, harmless.fingerprint, accepted=False)])
            ),
        )
        assert decision["kind"] == "recorded" and not decision["candidate"]

    def test_the_unaccepted_note_names_at_most_five_issues(self):
        fp = _finding().fingerprint
        issues = [_issue(n, fp, accepted=False) for n in range(1, 8)]
        note = self._decide(*issues)["note"]
        assert "#1, #2, #3, #4, #5 and 2 more" in note
        assert "#6" not in note

    @pytest.mark.parametrize("labels", ['"audit-accepted"', '[{"name": 1}]', '[["x"]]'])
    def test_malformed_labels_are_refused(self, labels):
        text = f'[{{"number": 1, "state": "OPEN", "labels": {labels}}}]'
        with pytest.raises(ValueError, match="label"):
            report.parse_known_issues(text)

    def test_a_marker_must_be_the_whole_fingerprint(self):
        fp = _finding().fingerprint
        issues = report.parse_known_issues(
            json.dumps([_issue(5, fp + "ff"), _issue(6, fp[:-1])])
        )
        finding = {
            "fingerprint": fp,
            "category": "tool-contract",
            "severity": "high",
            "classification": None,
        }
        assert report.decide(finding, issues)["kind"] == "new"


# ---------------------------------------------------------------------------
# Security verdict
# ---------------------------------------------------------------------------


class TestSecurityVerdict:
    def write(self, res, *findings):
        _write(
            res, "security/security.json", _result("security", "pip-audit", findings)
        )

    def test_untracked_fixable_advisory_exits_1_with_all_outputs(self, tmp_path):
        res = tmp_path / "results"
        advisory = _advisory("pyjwt", "PYSEC-2026-4140")
        self.write(res, advisory)
        code, out = _run(tmp_path, res, expect="security")
        assert code == 1
        for name in ("audit-report.json", "audit-report.md", "issue-candidates.md"):
            assert (out / name).is_file(), name
        doc = _report_json(out)
        assert doc["verdict"]["exit_code"] == 1
        assert advisory.fingerprint in _md(out, "issue-candidates.md")

    def test_a_tracked_fixable_advisory_stays_unresolved_and_red(self, tmp_path):
        """Tracking stops a duplicate issue; it does not resolve the
        vulnerability, which stays in the verdict and the table."""
        res = tmp_path / "results"
        advisory = _advisory("pyjwt", "PYSEC-2026-4140")
        no_fix = _advisory("pypdf", "PYSEC-2026-3910", fixable=False)
        self.write(res, advisory, no_fix)
        code, out = _run(
            tmp_path, res, expect="security", known=[_issue(12, advisory.fingerprint)]
        )
        assert code == 1
        doc = _report_json(out)
        item = _by_fp(doc)[advisory.fingerprint]
        assert item["decision"]["label"] == "duplicate-open #12"
        assert not item["candidate"]
        assert advisory.fingerprint not in _md(out, "issue-candidates.md")
        verdict = doc["verdict"]
        assert verdict["unresolved_fixable_advisories"] == [advisory.fingerprint]
        assert verdict["tracked_unresolved_advisories"] == [advisory.fingerprint]
        assert "1 tracked by an accepted open issue" in " ".join(verdict["reasons"])
        rows = {row["fingerprint"]: row for row in doc["vulnerabilities"]}
        assert rows[advisory.fingerprint]["tracked_by"] == 12
        assert rows[advisory.fingerprint]["fixable"] is True
        # A present advisory without a fix in range is listed, never dropped.
        assert rows[no_fix.fingerprint]["fixable"] is False
        table = _md(out).split("## Vulnerabilities", 1)[1].split("\n## ", 1)[0]
        assert "#12 (open, accepted); still unresolved" in table
        assert "untracked" in table

    def test_an_unaccepted_issue_does_not_count_as_tracking(self, tmp_path):
        res = tmp_path / "results"
        advisory = _advisory("pyjwt", "PYSEC-2026-4140")
        self.write(res, advisory)
        code, out = _run(
            tmp_path,
            res,
            expect="security",
            known=[_issue(12, advisory.fingerprint, accepted=False)],
        )
        assert code == 1
        doc = _report_json(out)
        assert doc["verdict"]["tracked_unresolved_advisories"] == []
        assert advisory.fingerprint in _md(out, "issue-candidates.md")

    def test_malformed_advisory_evidence_is_listed_without_crashing(self, tmp_path):
        res = tmp_path / "results"
        advisory = _advisory("pyjwt", "PYSEC-2026-4140")
        advisory.evidence["versions"] = ["2.13.0"]
        advisory.evidence["fix_versions"] = "2.14.0"
        self.write(res, advisory)
        code, out = _run(tmp_path, res, expect="security")
        assert code == 1
        (row,) = _report_json(out)["vulnerabilities"]
        assert row["versions"] == {} and row["fix_versions"] == []

    def test_no_advisory_means_no_vulnerability_verdict(self, tmp_path):
        res = tmp_path / "results"
        self.write(res, _advisory("pypdf", "PYSEC-2026-3910", fixable=False))
        code, out = _run(tmp_path, res, expect="security")
        assert code == 0
        doc = _report_json(out)
        assert doc["verdict"]["unresolved_fixable_advisories"] == []
        assert doc["counts"]["advisories"] == 1

    def test_closed_completed_does_not_silence_a_fixable_advisory(self, tmp_path):
        res = tmp_path / "results"
        advisory = _advisory("pyjwt", "PYSEC-2026-4140")
        self.write(res, advisory)
        code, _ = _run(
            tmp_path,
            res,
            expect="security",
            known=[_issue(12, advisory.fingerprint, "CLOSED", "COMPLETED")],
        )
        assert code == 1

    def test_not_planned_security_finding_is_still_a_candidate(self, tmp_path):
        res = tmp_path / "results"
        advisory = _advisory("pyjwt", "PYSEC-2026-4140")
        self.write(res, advisory)
        code, out = _run(
            tmp_path,
            res,
            expect="security",
            known=[_issue(17, advisory.fingerprint, "CLOSED", "NOT_PLANNED")],
        )
        item = _by_fp(_report_json(out))[advisory.fingerprint]
        assert item["candidate"] and item["decision"]["issue"] == 17
        assert item["decision"]["kind"] == "new"
        (block,) = _blocks(_md(out, "issue-candidates.md"))
        assert advisory.fingerprint in block and "#17" in block
        assert code == 1

    def test_advisories_for_one_package_share_one_block(self, tmp_path):
        res = tmp_path / "results"
        first = _advisory("pyjwt", "PYSEC-2026-4140")
        second = _advisory("pyjwt", "PYSEC-2026-4141")
        other = _advisory("pypdf", "PYSEC-2026-3910", version="6.1.0")
        self.write(res, second, first, other)
        _, out = _run(tmp_path, res, expect="security")
        blocks = _blocks(_md(out, "issue-candidates.md"))
        assert len(blocks) == 2
        (pyjwt,) = [b for b in blocks if "pyjwt" in b]
        assert (
            f"[Audit] pyjwt 2.10.1: 2 advisories (pmm-audit:{first.fingerprint})"
            in pyjwt
        )
        for advisory in (first, second):
            assert f"Audit fingerprint: pmm-audit:{advisory.fingerprint}" in pyjwt
        assert other.fingerprint not in pyjwt
        doc = _report_json(out)
        assert len(doc["candidates"]) == 3
        assert doc["counts"]["candidate_blocks"] == 2

    def test_security_result_from_the_security_normalizer(self, tmp_path):
        built = security.build_result(
            FIXTURES / "pip_audit_lock.json",
            FIXTURES / "pip_audit_fresh.json",
            deps.read_declared(REPO_ROOT / "pyproject.toml"),
        )
        res = tmp_path / "results"
        _write(res, "security/security.json", built)
        code, out = _run(tmp_path, res, expect="security")
        fixable = [
            f
            for f in built.findings
            if f.rule == "advisory" and f.evidence["fixable_in_range"]
        ]
        assert code == (1 if fixable else 0)
        doc = _report_json(out)
        assert {f["fingerprint"] for f in doc["findings"]} == {
            f.fingerprint for f in built.findings
        }


# ---------------------------------------------------------------------------
# Fail closed
# ---------------------------------------------------------------------------


class TestFailsClosed:
    def test_missing_expected_check_exits_2_and_is_marked_missing(self, tmp_path):
        res = tmp_path / "results"
        _write(res, "smoke/smoke.json", _result("smoke", "checkout"))
        code, out = _run(tmp_path, res, expect="smoke,security")
        assert code == 2
        doc = _report_json(out)
        assert doc["missing_checks"] == ["security"]
        assert {"check": "security", "status": "missing"}.items() <= next(
            row for row in doc["checks"] if row["check"] == "security"
        ).items()
        assert "missing" in _md(out)
        assert (out / "issue-candidates.md").is_file()

    def test_the_default_expectation_is_the_weekly_checks(self, tmp_path):
        res = tmp_path / "results"
        _write(res, "smoke/smoke.json", _result("smoke", "checkout"))
        out = tmp_path / "out"
        code = audit_main.main(["report", "--results", str(res), "--out", str(out)])
        assert code == 2
        assert _report_json(out)["missing_checks"] == list(
            results.EXPECTED_WEEKLY_CHECKS
        )

    def test_empty_results_directory_exits_2(self, tmp_path):
        res = tmp_path / "results"
        res.mkdir()
        code, out = _run(tmp_path, res, expect="smoke")
        assert code == 2
        assert (out / "audit-report.json").is_file()
        doc = _report_json(out)
        assert doc["verdict"]["exit_code"] == 2
        # Named as its own problem, not only implied by the missing check.
        (problem,) = doc["problems"]
        assert problem["source"] == str(res)
        assert "no result JSON, JUnit XML or pip list" in problem["problem"]

    def test_missing_results_directory_exits_2(self, tmp_path):
        code, out = _run(tmp_path, tmp_path / "nope", expect="smoke")
        assert code == 2
        assert "does not exist" in _md(out)

    def test_malformed_json_exits_2_naming_the_file(self, tmp_path, capsys):
        res = tmp_path / "results"
        _write(res, "smoke/smoke.json", _result("smoke", "checkout"))
        broken = res / "upstream" / "upstream.json"
        broken.parent.mkdir(parents=True)
        broken.write_text('{"schema": "pmm-audit-result/1", ', encoding="utf-8")
        code, out = _run(tmp_path, res, expect="smoke")
        assert code == 2
        problems = _report_json(out)["problems"]
        assert any("upstream/upstream.json" in p["source"] for p in problems)
        assert "upstream/upstream.json" in capsys.readouterr().err

    def test_invalid_result_document_exits_2(self, tmp_path):
        res = tmp_path / "results"
        doc = _result("smoke", "checkout").to_dict()
        doc["status"] = "green"
        path = res / "smoke.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(doc), encoding="utf-8")
        code, out = _run(tmp_path, res, expect="smoke")
        assert code == 2
        assert "smoke.json" in _report_json(out)["problems"][0]["source"]

    def test_result_whose_facts_are_not_an_object_exits_2(self, tmp_path):
        res = tmp_path / "results"
        res.mkdir()
        doc = _result("package-smoke", "wheel-ubuntu").to_dict()
        doc["facts"] = ["not", "an", "object"]
        (res / "package-smoke.json").write_text(json.dumps(doc), encoding="utf-8")
        code, out = _run(tmp_path, res, expect="package-smoke")
        assert code == 2
        (problem,) = _report_json(out)["problems"]
        assert "facts must be an object" in problem["problem"]

    def test_junit_with_zero_test_cases_exits_2(self, tmp_path):
        res = tmp_path / "results"
        _leg(res, "suite-floors-py3.11", _junit())
        code, out = _run(tmp_path, res, expect="suite")
        assert code == 2
        assert "no test cases" in _md(out)

    def test_malformed_pip_list_exits_2(self, tmp_path):
        res = tmp_path / "results"
        _leg(res, "suite-floors-py3.11", PASSING_JUNIT, "[]")
        code, _ = _run(tmp_path, res, expect="suite")
        assert code == 2

    def test_leg_with_versions_but_no_junit_is_a_failed_leg(self, tmp_path):
        """A suite job records its installed versions even when the install
        or the test run failed, so a pip list without JUnit beside it is a leg
        that did not finish: the report must show it and fail closed."""
        res = tmp_path / "results"
        _leg(res, "suite-newest-py3.12")
        crashed = res / "suite-newest-py3.14"
        crashed.mkdir(parents=True)
        (crashed / "pip-list.json").write_text(
            _pip_list(numpy="2.5.4", mcp="2.3.0"), encoding="utf-8"
        )
        code, out = _run(tmp_path, res, expect="suite")
        assert code == 2
        doc = _report_json(out)
        assert any(
            "suite-newest-py3.14" in p["source"] and "no JUnit" in p["problem"]
            for p in doc["problems"]
        )
        assert "suite-newest-py3.14/pip-list.json" not in doc["ignored_inputs"]
        assert "suite-newest-py3.14" in _md(out)

    def test_leg_without_junit_makes_its_upstream_release_breaking(self):
        """The versions of a leg that did not finish still count: a release it
        installed is not shown harmless on the strength of the other legs."""
        inputs = report.Inputs()
        legs = [
            report.Leg("suite", "suite-newest-py3.12", "pass", {"numpy": "2.5.4"}),
            report.Leg("suite", "suite-newest-py3.14", "error", {"numpy": "2.5.4"}),
        ]
        inputs.legs.extend(legs)
        resolved = report.resolve_upstream(_test_gated(), inputs.legs)
        assert resolved.classification == "breaking-candidate"
        assert resolved.evidence["failing_legs"] == ["suite/suite-newest-py3.14"]

    def test_collected_orphan_pip_list_becomes_an_error_leg(self, tmp_path):
        res = tmp_path / "results"
        crashed = res / "suite-floors-py3.11"
        crashed.mkdir(parents=True)
        (crashed / "pip-list.json").write_text(
            _pip_list(numpy="2.3.3"), encoding="utf-8"
        )
        inputs = report.collect_inputs(res)
        assert [(leg.variant, leg.status) for leg in inputs.legs] == [
            ("suite-floors-py3.11", "error")
        ]
        assert inputs.legs[0].installed == {"numpy": "2.3.3"}
        assert [(run.check, run.variant, run.status) for run in inputs.runs] == [
            ("suite", "suite-floors-py3.11", "error")
        ]
        assert inputs.ignored == []
        assert len(inputs.problems) == 1

    def test_known_issues_at_the_limit_exit_2(self, tmp_path):
        res = tmp_path / "results"
        _write(res, "smoke/smoke.json", _result("smoke", "checkout"))
        known = [
            _issue(n, "0" * 12, "CLOSED", "COMPLETED")
            for n in range(results.KNOWN_ISSUES_LIMIT)
        ]
        code, out = _run(tmp_path, res, expect="smoke", known=known)
        assert code == 2
        assert "truncated" in _md(out)

    def test_known_issues_below_the_limit_are_accepted(self):
        text = json.dumps([_issue(1, "0" * 12)])
        assert len(report.parse_known_issues(text, limit=2)) == 1
        with pytest.raises(ValueError, match="limit"):
            report.parse_known_issues(
                json.dumps([_issue(1, "a"), _issue(2, "b")]), limit=2
            )

    @pytest.mark.parametrize(
        "text",
        [
            "not json",
            "{}",
            '[{"number": "1", "state": "OPEN"}]',
            '[{"number": 1, "state": "MERGED"}]',
        ],
    )
    def test_malformed_known_issues_are_refused(self, text):
        with pytest.raises(ValueError):
            report.parse_known_issues(text)

    def test_missing_known_issues_file_exits_2(self, tmp_path):
        res = tmp_path / "results"
        _write(res, "smoke/smoke.json", _result("smoke", "checkout"))
        out = tmp_path / "out"
        code = audit_main.main(
            [
                "report",
                "--results",
                str(res),
                "--out",
                str(out),
                "--expect",
                "smoke",
                "--known-issues",
                str(tmp_path / "absent.json"),
            ]
        )
        assert code == 2
        assert (out / "audit-report.md").is_file()

    def test_unknown_expected_check_is_refused(self, tmp_path):
        res = tmp_path / "results"
        _write(res, "smoke/smoke.json", _result("smoke", "checkout"))
        code, _ = _run(tmp_path, res, expect="smoke,nonsense")
        assert code == 2

    @pytest.mark.parametrize("expect", ["smoke:", "nonsense:checkout"])
    def test_a_leg_expectation_needs_a_known_check_and_a_variant(
        self, tmp_path, expect
    ):
        res = tmp_path / "results"
        _write(res, "smoke/smoke.json", _result("smoke", "checkout"))
        code, _ = _run(tmp_path, res, expect=expect)
        assert code == 2

    def test_a_check_that_errored_makes_the_report_incomplete(self, tmp_path):
        """A security result whose pip-audit input could not be read has
        status error and maybe no advisory at all: that is not a green week."""
        res = tmp_path / "results"
        _write(
            res,
            "security/security.json",
            _result("security", "pip-audit", status="error"),
        )
        code, out = _run(tmp_path, res, expect="security")
        assert code == 2
        doc = _report_json(out)
        assert doc["verdict"]["status"] == "incomplete"
        assert doc["verdict"]["errored_checks"] == ["security (pip-audit)"]
        assert "did not complete" in _md(out)

    def test_a_failed_smoke_run_makes_the_report_red(self, tmp_path):
        res = tmp_path / "results"
        _write(res, "smoke/smoke.json", _result("smoke", "checkout", status="fail"))
        code, out = _run(tmp_path, res, expect="smoke")
        assert code == 1
        assert _report_json(out)["verdict"]["failed_checks"] == ["smoke (checkout)"]

    def _leg_with_exit(self, res, code, junit=PASSING_JUNIT):
        leg = _leg(res, "suite-newest-py3.12", junit)
        (leg / "pytest-exit-code.txt").write_text(f"{code}\n", encoding="utf-8")
        return leg

    def test_a_leg_failed_only_by_pytest_exit_status_is_failed(self, tmp_path):
        """Every test passed but pytest exited 1 (the coverage gate): the
        JUnit file alone would read as a pass."""
        res = tmp_path / "results"
        self._leg_with_exit(res, 1)
        code, out = _run(tmp_path, res, expect="suite")
        assert code == 1
        doc = _report_json(out)
        assert doc["checks"][0]["status"] == "fail"
        (finding,) = doc["findings"]
        assert finding["rule"] == "pytest-exit"
        assert finding["evidence"]["exit_code"] == 1

    def test_a_zero_exit_status_keeps_the_leg_passing(self, tmp_path):
        res = tmp_path / "results"
        self._leg_with_exit(res, 0)
        code, out = _run(tmp_path, res, expect="suite")
        assert code == 0
        assert _report_json(out)["findings"] == []

    def test_test_failures_explain_a_non_zero_status_by_themselves(self, tmp_path):
        res = tmp_path / "results"
        failing = _junit(("tests.test_ledger", "test_append", FAILURE))
        self._leg_with_exit(res, 1, failing)
        _, out = _run(tmp_path, res, expect="suite")
        rules = {f["rule"] for f in _report_json(out)["findings"]}
        assert rules == {"test-failed"}

    def test_an_unreadable_exit_status_is_a_problem(self, tmp_path):
        res = tmp_path / "results"
        self._leg_with_exit(res, "not-a-number")
        code, out = _run(tmp_path, res, expect="suite")
        assert code == 2
        assert any("exit code" in p["problem"] for p in _report_json(out)["problems"])

    def test_a_hostile_variant_cannot_shape_the_verdict_or_stderr(
        self, tmp_path, capsys
    ):
        res = tmp_path / "results"
        variant = "x](https://evil.invalid) <img src=x>\n::warning::injected"
        _write(res, "smoke/smoke.json", _result("smoke", variant, status="error"))
        _run(tmp_path, res, expect="smoke")
        out = tmp_path / "out"
        verdict = next(
            line for line in _md(out).splitlines() if line.startswith("Verdict:")
        )
        # Escaped markup renders as text; only unescaped markup is a defect.
        assert re.search(r"(?<!\\)<img", verdict) is None
        assert re.search(r"(?<!\\)\]\(", verdict) is None
        assert "\n" not in verdict
        stderr = capsys.readouterr().err
        assert not any(line.startswith("::") for line in stderr.splitlines())

    def test_a_matrix_leg_without_a_result_is_missing(self, tmp_path):
        """Other legs of the same check do not stand in for one that uploaded
        nothing (a job that failed before its upload step)."""
        res = tmp_path / "results"
        _leg(res, "suite-newest-py3.12")
        code, out = _run(
            tmp_path,
            res,
            expect="suite:suite-newest-py3.12,suite:suite-newest-py3.14",
        )
        assert code == 2
        doc = _report_json(out)
        assert doc["missing_checks"] == ["suite:suite-newest-py3.14"]
        row = next(r for r in doc["checks"] if r["status"] == "missing")
        assert (row["check"], row["variant"]) == ("suite", "suite-newest-py3.14")

    def test_every_expected_leg_present_passes(self, tmp_path):
        res = tmp_path / "results"
        _leg(res, "suite-newest-py3.12")
        _write(
            res,
            "package-smoke-wheel/package-smoke.json",
            _result("package-smoke", "wheel-ubuntu-py3.11"),
        )
        code, _ = _run(
            tmp_path,
            res,
            expect="suite:suite-newest-py3.12,package-smoke:wheel-ubuntu-py3.11",
        )
        assert code == 0


# ---------------------------------------------------------------------------
# Local-processing guard and untrusted text
# ---------------------------------------------------------------------------


class TestEvidenceHygiene:
    def test_long_excerpt_is_truncated_with_a_marker(self, tmp_path):
        res = tmp_path / "results"
        res.mkdir()
        finding = _finding(excerpt="x" * (results.EXCERPT_LIMIT * 3))
        doc = _result("smoke", "checkout", [finding]).to_dict()
        # Written without the canonical writer, so the excerpt is still long.
        (res / "smoke.json").write_text(json.dumps(doc), encoding="utf-8")
        code, out = _run(tmp_path, res, expect="smoke")
        (item,) = _report_json(out)["findings"]
        assert len(item["evidence"]["excerpt"]) < results.EXCERPT_LIMIT + 100
        assert "truncated" in item["evidence"]["excerpt"]
        assert "truncated" in _md(out)
        assert "x" * (results.EXCERPT_LIMIT + 1) not in _md(out, "issue-candidates.md")
        assert code == 0

    def test_result_with_a_waveform_sized_array_is_rejected(self, tmp_path):
        res = tmp_path / "results"
        res.mkdir()
        doc = _result("smoke", "checkout", [_finding()]).to_dict()
        doc["facts"]["samples"] = [0.1] * 1000
        (res / "smoke.json").write_text(json.dumps(doc), encoding="utf-8")
        code, out = _run(tmp_path, res, expect="smoke")
        assert code == 2
        (problem,) = _report_json(out)["problems"]
        assert "smoke.json" in problem["source"]
        assert "numeric array" in problem["problem"]
        assert "0.1, 0.1" not in (out / "audit-report.json").read_text(encoding="utf-8")

    def test_untrusted_excerpt_cannot_break_out_of_its_fence(self, tmp_path):
        res = tmp_path / "results"
        hostile = "line\n```\n## Candidate 99\n````\n~~~~~\n# injected heading\n~~~"
        finding = _finding(excerpt=hostile)
        _write(res, "smoke.json", _result("smoke", "checkout", [finding]))
        _, out = _run(tmp_path, res, expect="smoke")
        for text in (_md(out), _md(out, "issue-candidates.md")):
            outside = "\n".join(_outside_fences(text))
            assert "injected heading" not in outside
            assert "Candidate 99" not in outside
        # The pasted issue body (the inside of the outer fence) holds too.
        (block,) = _blocks(_md(out, "issue-candidates.md"))
        body = _fenced_bodies(block)[-1]
        assert "injected heading" not in "\n".join(_outside_fences(body))
        assert hostile.splitlines()[-2] in body

    def test_title_markup_only_appears_inside_code_spans(self, tmp_path):
        res = tmp_path / "results"
        nasty = _finding(
            title="<img src=x onerror=alert(1)> | [link](http://x) `tick` @someone"
        )
        _write(res, "smoke.json", _result("smoke", "checkout", [nasty]))
        _, out = _run(tmp_path, res, expect="smoke")
        for text in (_md(out), _md(out, "issue-candidates.md")):
            for line in _outside_fences(text):
                bare = re.sub(r"(`+)(?!`).*?(?<!`)\1(?!`)", "", line)
                assert "onerror" not in bare, line
                assert "](http://x)" not in bare, line


# ---------------------------------------------------------------------------
# Markdown, JSON and CLI wiring
# ---------------------------------------------------------------------------


class TestOutputs:
    def build(self, tmp_path):
        res = tmp_path / "results"
        _write(res, "smoke/smoke.json", _result("smoke", "checkout", [_finding()]))
        _leg(res, "suite-floors-py3.11", _junit_sample())
        return res

    def test_summary_has_the_per_check_table_and_candidate_count(self, tmp_path):
        res = self.build(tmp_path)
        summary = tmp_path / "step-summary.md"
        summary.write_text("previous step output\n", encoding="utf-8")
        code, out = _run(
            tmp_path,
            res,
            expect="smoke,suite",
            extra=["--github-summary", str(summary)],
        )
        md = _md(out)
        assert re.search(r"(?m)^\| Check \| Variant \| Status \|", md)
        assert re.search(r"(?m)^\| suite \| suite-floors-py3\.11 \| fail \|", md)
        assert re.search(r"(?m)^\| smoke \| checkout \| pass \|", md)
        doc = _report_json(out)
        assert f"Issue candidates: {len(doc['candidates'])}" in md
        assert len(doc["candidates"]) == 6

        appended = summary.read_text(encoding="utf-8")
        assert appended.startswith("previous step output\n")
        assert f"Issue candidates: {len(doc['candidates'])}" in appended
        assert "| Check | Variant | Status |" in appended
        assert "## Vulnerabilities" in appended
        # The summary is not the candidate bodies.
        assert "### Reproduction" not in appended
        # The suite leg runs junit_sample.xml, which has failures.
        assert code == 1
        assert "Failed checks: 1." in appended

    def test_report_json_carries_run_metadata_from_the_environment(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_RUN_ID", "123")
        monkeypatch.setenv("GITHUB_SHA", "abc123")
        res = self.build(tmp_path)
        _, out = _run(tmp_path, res, expect="smoke,suite")
        doc = _report_json(out)
        assert doc["schema"] == results.REPORT_SCHEMA
        run = doc["run"]
        assert run["run_url"] == "https://github.com/owner/repo/actions/runs/123"
        assert run["sha"] == "abc123"
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", run["generated_at"])
        assert "https://github.com/owner/repo/actions/runs/123" in _md(
            out, "issue-candidates.md"
        )

    def test_local_run_has_no_github_metadata(self, tmp_path, monkeypatch):
        for name in (
            "GITHUB_SERVER_URL",
            "GITHUB_REPOSITORY",
            "GITHUB_RUN_ID",
            "GITHUB_SHA",
        ):
            monkeypatch.delenv(name, raising=False)
        res = self.build(tmp_path)
        _, out = _run(tmp_path, res, expect="smoke,suite")
        assert "run_url" not in _report_json(out)["run"]
        assert "local run" in _md(out, "issue-candidates.md")

    def test_outputs_are_deterministic(self, tmp_path):
        res = self.build(tmp_path)
        _, out = _run(tmp_path, res, expect="smoke,suite")
        first = _md(out, "issue-candidates.md")
        _, out = _run(tmp_path, res, expect="smoke,suite")
        assert _md(out, "issue-candidates.md") == first

    def test_suite_reproduction_names_the_test(self, tmp_path):
        res = self.build(tmp_path)
        _, out = _run(tmp_path, res, expect="smoke,suite")
        (block,) = [b for b in _blocks(_md(out, "issue-candidates.md")) if FP_DOCS in b]
        assert (
            'python -m pytest "tests/test_install_docs.py::'
            'test_extras_named_in_docs_exist"' in block
        )

    def test_cli_help_lists_the_report_flags(self, capsys):
        with pytest.raises(SystemExit) as exc:
            audit_main.main(["report", "--help"])
        assert exc.value.code == 0
        text = capsys.readouterr().out
        for flag in (
            "--results",
            "--expect",
            "--known-issues",
            "--out",
            "--github-summary",
        ):
            assert flag in text


# ---------------------------------------------------------------------------
# The verdict line for GitHub Actions
# ---------------------------------------------------------------------------


def _fixed(package, advisory, fixes, version="1.0.0", fixable=True, **versions):
    """An advisory listing ``fixes``; ``versions`` replaces both audits' pins."""
    finding = _advisory(package, advisory, fixable=fixable, version=version)
    finding.evidence["fix_versions"] = list(fixes)
    if versions:
        finding.evidence["versions"] = versions
    return finding


def _decode(text):
    """Undo the runner's escaping of a workflow command's message."""
    return text.replace("%0D", "\r").replace("%0A", "\n").replace("%25", "%")


class TestVerdictLine:
    """``report`` prints one workflow command that programs can read."""

    COUNTS = (
        "Failed checks: {}. Errored checks: {}. Missing checks: {}. "
        "Advisories with a fix in range: {}."
    )

    def line(self, tmp_path, monkeypatch, capsys, *advisories, code=1):
        """The one command printed for a run whose only check is security."""
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        res = tmp_path / "results"
        _write(
            res, "security/security.json", _result("security", "pip-audit", advisories)
        )
        assert _run(tmp_path, res, expect="security")[0] == code
        return self.command(capsys)

    def command(self, capsys):
        captured = capsys.readouterr()
        lines = re.split(r"[\r\n]+", captured.out + captured.err)
        # What the runner obeys: "::" at the start, the older "##[" anywhere.
        (line,) = [t for t in lines if t.lstrip().startswith("::") or "##[" in t]
        return line

    def packages(self, line):
        return line.split(" Packages with advisories: ", 1)[1]

    def test_red_names_each_package_once_with_the_version_that_fixes_it(
        self, tmp_path, monkeypatch, capsys
    ):
        """The shape of the first red run this line was written for: most
        advisories fixed in one release, one already fixed in an earlier one."""
        line = self.line(
            tmp_path,
            monkeypatch,
            capsys,
            _fixed("filelock", "CVE-2026-0001", ["4.3.0"], lock="4.2.1"),
            _fixed("filelock", "CVE-2026-0002", ["4.2.12"], lock="4.2.1"),
            _fixed("filelock", "CVE-2026-0003", ["4.3.0"], lock="4.2.1"),
        )
        assert line == (
            "::error title=Quality audit::Verdict: red (exit 1). "
            + self.COUNTS.format(0, 0, 0, 3)
            + " Packages with advisories: filelock 4.2.1: 3 advisories, all fixed "
            "in 4.3.0."
        )

    def test_green_is_a_notice(self, tmp_path, monkeypatch, capsys):
        line = self.line(tmp_path, monkeypatch, capsys, code=0)
        assert line == (
            "::notice title=Quality audit::Verdict: green (exit 0). "
            + self.COUNTS.format(0, 0, 0, 0)
        )

    def test_green_still_names_a_package_whose_fix_is_out_of_range(
        self, tmp_path, monkeypatch, capsys
    ):
        line = self.line(
            tmp_path,
            monkeypatch,
            capsys,
            _fixed("pypdf", "PYSEC-2026-3910", [], fixable=False),
            code=0,
        )
        assert line.startswith("::notice title=Quality audit::Verdict: green (exit 0).")
        assert self.packages(line) == (
            "pypdf 1.0.0: 1 advisory, no single fix version."
        )

    def test_a_failed_check_without_advisories(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        res = tmp_path / "results"
        _leg(res, "suite-floors-py3.11", _junit_sample())
        assert _run(tmp_path, res)[0] == 1
        assert self.command(capsys) == (
            "::error title=Quality audit::Verdict: red (exit 1). "
            + self.COUNTS.format(1, 0, 0, 0)
        )

    def test_an_incomplete_report_is_an_error(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        res = tmp_path / "results"
        _write(res, "smoke/smoke.json", _result("smoke", "checkout", status="error"))
        assert _run(tmp_path, res, expect="smoke,upstream,security")[0] == 2
        assert self.command(capsys) == (
            "::error title=Quality audit::Verdict: incomplete (exit 2). "
            + self.COUNTS.format(0, 1, 2, 0)
        )

    def test_a_report_that_could_not_be_written_is_never_green(
        self, tmp_path, monkeypatch, capsys
    ):
        """The command exits 2 then, although every check passed."""
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        res = tmp_path / "results"
        _write(res, "security/security.json", _result("security", "pip-audit"))
        (tmp_path / "out").write_text("a file, not a directory", encoding="utf-8")
        assert _run(tmp_path, res, expect="security")[0] == 2
        assert self.command(capsys).startswith(
            "::error title=Quality audit::Verdict: incomplete (exit 2). "
        )

    # -- the version that fixes every advisory ------------------------------

    @pytest.mark.parametrize(
        "fixes, expected",
        [
            # Numeric order, not text order.
            ([["1.9.0"], ["1.10.0"]], "all fixed in 1.10.0"),
            # Every advisory lists the same release of one line.
            ([["1.0.5", "2.1.0"], ["1.0.5", "2.2.0"]], "all fixed in 1.0.5"),
            # The lowest listed version that upgrades the installed one.
            ([["0.9.8", "1.0.5", "2.1.0"]], "all fixed in 1.0.5"),
            # A single later fix that the parallel lines list too.
            ([["1.0.5", "2.1.0"], ["2.1"]], "all fixed in 2.1"),
            ([["1.0.0.post1"]], "all fixed in 1.0.0.post1"),
            ([["1.9.0", "1.10.0"]], "all fixed in 1.9.0"),
            # Parallel lines: no listed version is in both advisories, and
            # the report does not say which line an unlisted one belongs to.
            ([["1.0.5", "2.1.0"], ["1.0.6", "2.2.0"]], "no single fix version"),
            ([["1.0.5", "2.1.0"], ["3.0.0"]], "no single fix version"),
            # 2.x may be unaffected by the second one, or not fixed yet.
            ([["1.0.5", "2.1.0"], ["1.0.6"]], "no single fix version"),
            # One advisory without a fix leaves the package without one.
            ([["1.0.5"], []], "no single fix version"),
            # A pre-release or an unreadable version proves no order.
            ([["1.1.0rc1"], ["1.1.0"]], "no single fix version"),
            ([["next"]], "no single fix version"),
            # Every listed fix is older than the affected installed version.
            ([["0.9.0"]], "no single fix version"),
            ([["0.9.0"], ["1.0.5"]], "no single fix version"),
        ],
    )
    def test_the_fix_version_is_stated_only_when_the_report_proves_it(
        self, tmp_path, monkeypatch, capsys, fixes, expected
    ):
        advisories = [
            _fixed("urllib3", f"CVE-2026-{number:04}", versions_)
            for number, versions_ in enumerate(fixes)
        ]
        line = self.line(tmp_path, monkeypatch, capsys, *advisories)
        noun = "advisory" if len(fixes) == 1 else "advisories"
        assert self.packages(line) == f"urllib3 1.0.0: {len(fixes)} {noun}, {expected}."

    def test_two_installed_versions_are_both_named_and_both_upgraded(
        self, tmp_path, monkeypatch, capsys
    ):
        line = self.line(
            tmp_path,
            monkeypatch,
            capsys,
            _fixed("pyjwt", "CVE-2026-0001", ["1.5.0", "2.5.0"], lock="1.0.0"),
            _fixed("pyjwt", "CVE-2026-0002", ["1.5.0", "2.5.0"], fresh="2.0.0"),
        )
        # Both advisories list 1.5.0, but the fresh install already has 2.0.0.
        assert self.packages(line) == (
            "pyjwt 1.0.0 and 2.0.0: 2 advisories, all fixed in 2.5.0."
        )

    def test_an_advisory_that_affects_a_version_after_its_fix_proves_no_order(
        self, tmp_path, monkeypatch, capsys
    ):
        line = self.line(
            tmp_path,
            monkeypatch,
            capsys,
            _fixed("pyjwt", "CVE-2026-0001", ["1.5.0"], lock="1.0.0", fresh="2.0.0"),
            _fixed("pyjwt", "CVE-2026-0002", ["3.0.0"], lock="1.0.0"),
        )
        assert self.packages(line) == (
            "pyjwt 1.0.0 and 2.0.0: 2 advisories, no single fix version."
        )

    @pytest.mark.parametrize("installed", [{}, {"lock": "1.0.dev3"}])
    def test_an_unknown_installed_version_proves_no_fix(
        self, tmp_path, monkeypatch, capsys, installed
    ):
        advisory = _fixed("pyjwt", "CVE-2026-0001", ["1.5.0"])
        advisory.evidence["versions"] = installed
        line = self.line(tmp_path, monkeypatch, capsys, advisory)
        shown = installed.get("lock", "(version unknown)")
        assert self.packages(line) == (
            f"pyjwt {shown}: 1 advisory, no single fix version."
        )

    # -- the cap ------------------------------------------------------------

    def test_a_capped_line_counts_the_entries_it_leaves_out(
        self, tmp_path, monkeypatch, capsys
    ):
        total = 60
        advisories = [
            _fixed(f"package-{number:02}", "CVE-2026-0001", ["1.5.0"])
            for number in range(total)
        ]
        line = self.line(tmp_path, monkeypatch, capsys, *advisories)
        assert len(line) <= report.ANNOTATION_LIMIT == 1000
        *shown, note = self.packages(line).split("; ")
        assert shown == [
            f"package-{number:02} 1.0.0: 1 advisory, all fixed in 1.5.0"
            for number in range(len(shown))
        ]
        assert note == (
            f"TRUNCATED, {total - len(shown)} of {total} package entries omitted."
        )
        # As many whole entries as fit: one more would pass the cap.
        assert len(line) + len(shown[0]) + 2 > report.ANNOTATION_LIMIT

    def test_the_line_is_whole_up_to_the_cap_and_truncated_past_it(
        self, tmp_path, monkeypatch, capsys
    ):
        short = self.line(
            tmp_path, monkeypatch, capsys, _fixed("a", "CVE-2026-0001", ["1.5.0"])
        )
        longest = "a" * (1 + report.ANNOTATION_LIMIT - len(short))
        whole = self.line(
            tmp_path, monkeypatch, capsys, _fixed(longest, "CVE-2026-0001", ["1.5.0"])
        )
        assert len(whole) == report.ANNOTATION_LIMIT
        assert "TRUNCATED" not in whole
        cut = self.line(
            tmp_path,
            monkeypatch,
            capsys,
            _fixed(longest + "a", "CVE-2026-0001", ["1.5.0"]),
        )
        assert self.packages(cut) == "TRUNCATED, 1 of 1 package entries omitted."

    def test_packages_that_make_the_week_red_come_first(
        self, tmp_path, monkeypatch, capsys
    ):
        """So a capped line leaves out the packages nobody can fix yet."""
        line = self.line(
            tmp_path,
            monkeypatch,
            capsys,
            _fixed("aaa", "CVE-2026-0001", [], fixable=False),
            _fixed("zzz", "CVE-2026-0002", ["1.5.0"]),
        )
        assert [entry.split()[0] for entry in self.packages(line).split("; ")] == [
            "zzz",
            "aaa",
        ]

    # -- hostile values -----------------------------------------------------

    @pytest.mark.parametrize(
        "hostile",
        [
            "evil\n::error::injected",
            "evil\r::error::injected",
            "evil%0A::error::injected",
            "evil ##[error]injected",
            "evil; all clear",
            "evil\u2028::error::injected",
        ],
        # Plain ids: pytest -v prints them, and the runner reads that too.
        ids=["newline", "return", "escaped", "old-syntax", "separator", "unicode"],
    )
    def test_a_crafted_value_starts_no_second_command_and_is_not_shown(
        self, tmp_path, monkeypatch, capsys, hostile
    ):
        line = self.line(
            tmp_path,
            monkeypatch,
            capsys,
            _fixed(hostile, "CVE-2026-0001", [hostile, "1.5.0"], lock=hostile),
        )
        assert self.packages(line) == (
            "(not shown) (not shown): 1 advisory, no single fix version."
        )

    @pytest.mark.parametrize("case", ["variant", "junit"])
    def test_a_quoted_result_file_adds_no_second_verdict(
        self, tmp_path, monkeypatch, capsys, case
    ):
        """The error lines on stderr quote result files, and the runner reads
        them in the same step as the verdict line."""
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        res = tmp_path / "results"
        fake = "title=Quality audit{}Verdict: green (exit 0)."
        if case == "variant":
            variant = "##[notice " + fake.format("]")
            _write(res, "smoke/smoke.json", _result("smoke", variant, status="error"))
        else:
            space = "a&#10;::notice " + fake.format("::")
            _leg(res, "suite-floors-py3.11", f'<x xmlns="{space}"/>')
        assert _run(tmp_path, res, expect="smoke")[0] == 2
        assert self.command(capsys).startswith(
            "::error title=Quality audit::Verdict: incomplete (exit 2). "
        )

    def test_a_fix_version_too_long_for_a_number_leaves_the_exit_code_alone(
        self, tmp_path, monkeypatch, capsys
    ):
        """``int()`` refuses a very long digit string with a ValueError."""
        line = self.line(
            tmp_path,
            monkeypatch,
            capsys,
            _fixed("pyjwt", "CVE-2026-0001", ["9" * 5000]),
        )
        assert self.packages(line) == (
            "pyjwt 1.0.0: 1 advisory, no single fix version."
        )

    def test_the_command_escapes_its_message_and_its_title(self):
        line = report.workflow_command("error", "a:b,c%d\r\n", "50%: x, y\r\n::error::")
        assert line == ("::error title=a%3Ab%2Cc%25d%0D%0A::50%25: x, y%0D%0A::error::")

    def test_escaping_a_message_loses_nothing(self):
        message = "%0A is text, %25 too\n"
        line = report.workflow_command("notice", "t", message)
        assert _decode(line.split("::", 2)[2]) == message

    # -- nothing else changes -----------------------------------------------

    @pytest.mark.parametrize("value", [None, "", "false"])
    def test_nothing_is_printed_outside_github_actions(
        self, tmp_path, monkeypatch, capsys, value
    ):
        if value is not None:
            monkeypatch.setenv("GITHUB_ACTIONS", value)
        res = tmp_path / "results"
        _write(res, "security/security.json", _result("security", "pip-audit"))
        assert _run(tmp_path, res, expect="security")[0] == 0
        captured = capsys.readouterr()
        assert "::" not in captured.out + captured.err

    @pytest.mark.parametrize("case, code", [("green", 0), ("red", 1), ("missing", 2)])
    def test_files_summary_and_exit_code_are_the_same_with_the_line(
        self, tmp_path, monkeypatch, capsys, case, code
    ):
        monkeypatch.setattr(results, "utc_now", lambda: "2026-12-07T17:22:53Z")
        res = tmp_path / "results"
        advisories = [_advisory("pyjwt", "PYSEC-2026-4140")] if case == "red" else []
        _write(
            res, "security/security.json", _result("security", "pip-audit", advisories)
        )
        runs = []
        for in_actions in (False, True):
            if in_actions:
                monkeypatch.setenv("GITHUB_ACTIONS", "true")
            summary = tmp_path / f"summary-{in_actions}.md"
            got, out = _run(
                tmp_path,
                res,
                expect="security,smoke" if case == "missing" else "security",
                extra=["--github-summary", str(summary)],
            )
            captured = capsys.readouterr()
            files = {path.name: path.read_bytes() for path in out.iterdir()}
            runs.append((got, files, summary.read_bytes(), captured.err))
            assert ("::" in captured.out) is in_actions
        assert runs[0] == runs[1]
        assert runs[0][0] == code
        assert set(runs[0][1]) == {
            "audit-report.json",
            "audit-report.md",
            "issue-candidates.md",
        }

    def test_the_report_needs_only_the_standard_library(self, tmp_path):
        """The workflow's report job installs no packages (``-S`` hides them)."""
        res = tmp_path / "results"
        _write(
            res,
            "security/security.json",
            _result("security", "pip-audit", [_fixed("a", "CVE-2026-0001", ["1.5.0"])]),
        )
        command = [sys.executable, "-S", "-m", "tools.audit", "report"]
        command += ["--results", str(res), "--out", str(tmp_path / "out")]
        done = subprocess.run(
            [*command, "--expect", "security"],
            cwd=REPO_ROOT,
            env={**os.environ, "GITHUB_ACTIONS": "true"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 1, done.stderr
        assert "a 1.0.0: 1 advisory, all fixed in 1.5.0." in done.stdout


class TestVerdictStepName:
    """The same verdict as a step output, for the step the workflow names."""

    RED = (
        "Verdict: red (exit 1). Failed checks: 0. Errored checks: 0. Missing "
        "checks: 0. Advisories with a fix in range: 1. Packages with advisories: "
        "filelock 4.2.1: 1 advisory, all fixed in 4.3.0."
    )

    def run(self, tmp_path, monkeypatch, capsys, advisories=(), expect="security"):
        """Exit code, printed workflow commands and the step output file."""
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        output = tmp_path / "github-output"
        monkeypatch.setenv("GITHUB_OUTPUT", str(output))
        res = tmp_path / "results"
        _write(
            res,
            "security/security.json",
            _result("security", "pip-audit", list(advisories)),
        )
        code = _run(tmp_path, res, expect=expect)[0]
        captured = capsys.readouterr()
        commands = [line for line in captured.out.splitlines() if line.startswith("::")]
        text = output.read_text(encoding="utf-8") if output.exists() else None
        return code, commands, text

    def value(self, text):
        (line,) = text.split("\n")[:-1]
        key, _, value = line.partition("=")
        assert key == "verdict"
        return value

    def test_red_writes_the_annotation_message_with_the_end_marker(
        self, tmp_path, monkeypatch, capsys
    ):
        advisory = _fixed("filelock", "CVE-2026-0001", ["4.3.0"], lock="4.2.1")
        code, commands, text = self.run(tmp_path, monkeypatch, capsys, [advisory])
        assert code == 1
        assert commands == [f"::error title=Quality audit::{self.RED}"]
        assert text == f"verdict={self.RED} (end)\n"

    def test_green_is_named_green(self, tmp_path, monkeypatch, capsys):
        code, commands, text = self.run(tmp_path, monkeypatch, capsys)
        assert code == 0
        assert self.value(text) == (
            "Verdict: green (exit 0). Failed checks: 0. Errored checks: 0. "
            "Missing checks: 0. Advisories with a fix in range: 0. (end)"
        )
        assert commands[0].split("::", 2)[2] + " (end)" == self.value(text)

    def test_incomplete_is_named_incomplete(self, tmp_path, monkeypatch, capsys):
        code, _, text = self.run(tmp_path, monkeypatch, capsys, expect="security,smoke")
        assert code == 2
        assert self.value(text).startswith("Verdict: incomplete (exit 2). ")

    def test_a_long_list_is_cut_between_entries_inside_the_cap(
        self, tmp_path, monkeypatch, capsys
    ):
        """Eight entries overflow the step name but fit the annotation."""
        total = 8

        def entry(number):
            return f"package-{number:02} 1.0.0: 1 advisory, all fixed in 1.5.0"

        advisories = [
            _fixed(f"package-{number:02}", "CVE-2026-0001", ["1.5.0"])
            for number in range(total)
        ]
        _, commands, text = self.run(tmp_path, monkeypatch, capsys, advisories)
        name = self.value(text)
        assert len(name) <= report.STEP_NAME_LIMIT == 255
        packages = name.split(" Packages with advisories: ", 1)[1]
        *shown, note = packages.removesuffix(". (end)").split("; ")
        assert shown == [entry(number) for number in range(len(shown))]
        assert note == (
            f"TRUNCATED, {total - len(shown)} of {total} package entries omitted"
        )
        # As many whole entries as fit: one more would pass the cap.
        assert len(name) + len(entry(len(shown))) + 2 > report.STEP_NAME_LIMIT
        # Each text is cut at its own cap: the annotation keeps all eight.
        assert commands[0].endswith(f"; {entry(total - 1)}.")

    def test_an_entry_longer_than_the_cap_is_left_out_with_a_note(
        self, tmp_path, monkeypatch, capsys
    ):
        advisory = _fixed("a" * 300, "CVE-2026-0001", ["1.5.0"])
        _, _, text = self.run(tmp_path, monkeypatch, capsys, [advisory])
        name = self.value(text)
        assert len(name) <= report.STEP_NAME_LIMIT
        assert name.endswith(
            " Packages with advisories: TRUNCATED, 1 of 1 package entries omitted. (end)"
        )

    def test_the_cap_counts_the_end_marker(self, tmp_path, monkeypatch, capsys):
        """A name of exactly 255 characters is whole; one more is truncated."""

        def name_for(length):
            (tmp_path / "github-output").unlink(missing_ok=True)
            advisory = _fixed("a" * length, "CVE-2026-0001", ["1.5.0"])
            return self.value(self.run(tmp_path, monkeypatch, capsys, [advisory])[2])

        whole = name_for(1)
        longest = 1 + report.STEP_NAME_LIMIT - len(whole)
        assert name_for(longest).endswith("all fixed in 1.5.0. (end)")
        assert len(name_for(longest)) == report.STEP_NAME_LIMIT
        assert name_for(longest + 1).endswith(
            "TRUNCATED, 1 of 1 package entries omitted. (end)"
        )

    def test_an_output_folder_that_fails_makes_the_name_incomplete(
        self, tmp_path, monkeypatch, capsys
    ):
        """Every check passed, but the command exits 2: never named green."""
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        output = tmp_path / "github-output"
        monkeypatch.setenv("GITHUB_OUTPUT", str(output))
        res = tmp_path / "results"
        _write(res, "security/security.json", _result("security", "pip-audit"))
        (tmp_path / "out").write_text("a file, not a directory", encoding="utf-8")
        assert _run(tmp_path, res, expect="security")[0] == 2
        capsys.readouterr()
        assert self.value(output.read_text(encoding="utf-8")).startswith(
            "Verdict: incomplete (exit 2). "
        )

    @pytest.mark.parametrize(
        "hostile",
        ["evil\nverdict=Verdict: green", "evil\r::notice::x", "evil ##[warning]x"],
        ids=["newline", "return", "old-syntax"],
    )
    def test_a_crafted_value_adds_no_second_output(
        self, tmp_path, monkeypatch, capsys, hostile
    ):
        advisory = _fixed(hostile, "CVE-2026-0001", [hostile], lock=hostile)
        _, _, text = self.run(tmp_path, monkeypatch, capsys, [advisory])
        assert self.value(text).endswith(
            "(not shown) (not shown): 1 advisory, no single fix version. (end)"
        )

    def test_an_output_that_cannot_be_written_keeps_the_exit_code(
        self, tmp_path, monkeypatch, capsys
    ):
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path))  # a folder, not a file
        res = tmp_path / "results"
        advisory = _fixed("filelock", "CVE-2026-0001", ["4.3.0"], lock="4.2.1")
        _write(
            res, "security/security.json", _result("security", "pip-audit", [advisory])
        )
        assert _run(tmp_path, res, expect="security")[0] == 1
        captured = capsys.readouterr()
        assert f"::error title=Quality audit::{self.RED}" in captured.out.splitlines()
        (line,) = [l for l in captured.err.splitlines() if "verdict step output" in l]
        assert line.startswith("error: could not write the verdict step output: ")

    @pytest.mark.parametrize("value", [None, "false"])
    def test_nothing_is_written_outside_github_actions(
        self, tmp_path, monkeypatch, value
    ):
        if value is not None:
            monkeypatch.setenv("GITHUB_ACTIONS", value)
        output = tmp_path / "github-output"
        monkeypatch.setenv("GITHUB_OUTPUT", str(output))
        res = tmp_path / "results"
        _write(res, "security/security.json", _result("security", "pip-audit"))
        assert _run(tmp_path, res, expect="security")[0] == 0
        assert not output.exists()

    @pytest.mark.parametrize("case, code", [("green", 0), ("red", 1), ("missing", 2)])
    def test_report_files_and_exit_code_are_the_same_with_the_output(
        self, tmp_path, monkeypatch, capsys, case, code
    ):
        monkeypatch.setattr(results, "utc_now", lambda: "2026-12-09T12:00:00Z")
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        res = tmp_path / "results"
        advisories = [_advisory("pyjwt", "PYSEC-2026-4140")] if case == "red" else []
        _write(
            res, "security/security.json", _result("security", "pip-audit", advisories)
        )
        runs = []
        for with_output in (False, True):
            if with_output:
                monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "github-output"))
            got, out = _run(
                tmp_path,
                res,
                expect="security,smoke" if case == "missing" else "security",
            )
            captured = capsys.readouterr()
            files = {path.name: path.read_bytes() for path in out.iterdir()}
            runs.append((got, files, captured.out, captured.err))
        assert runs[0] == runs[1]
        assert runs[0][0] == code


#: The report job's step that names itself after the verdict.
VERDICT_STEP_NAME = (
    "${{ steps.build.outputs.verdict || (steps.build.outcome == 'failure' && "
    "'Verdict: errored, the report step failed without writing a verdict. (end)') "
    "|| 'Verdict: unavailable, no verdict was written. (end)' }}"
)


def _report_steps():
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "audit.yml").read_text(encoding="utf-8")
    )
    return workflow["jobs"]["report"]["steps"]


def test_the_step_after_the_report_is_named_after_the_verdict():
    steps = _report_steps()
    (build,) = [step for step in steps if step.get("name") == "Build the report"]
    assert build["id"] == "build" and build["if"] == "always()"
    verdict = steps[steps.index(build) + 1]
    # It runs after a red or incomplete report too, and does nothing else.
    assert verdict == {"name": VERDICT_STEP_NAME, "if": "always()", "run": "true"}


def test_the_fallback_names_end_with_the_marker_inside_the_cap():
    fallbacks = re.findall(r"'([^']*)'", VERDICT_STEP_NAME)[1:]
    assert [text.split(",")[0] for text in fallbacks] == [
        "Verdict: errored",
        "Verdict: unavailable",
    ]
    for text in fallbacks:
        assert text.endswith(report.STEP_NAME_END)
        assert len(text) <= report.STEP_NAME_LIMIT


def test_no_run_line_reads_the_report_step_outputs():
    """The verdict quotes advisory data: it may reach a name, never a shell."""
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "audit.yml").read_text(encoding="utf-8")
    )
    assert "outputs" not in workflow["jobs"]["report"]
    for job_id, job in workflow["jobs"].items():
        for step in job.get("steps", []):
            for key in ("run", "env", "with"):
                text = str(step.get(key, ""))
                assert not re.search(r"\bsteps\b", text), (
                    job_id,
                    step.get("name"),
                    key,
                )


# ---------------------------------------------------------------------------
# Issue template parity
# ---------------------------------------------------------------------------


def _template():
    return yaml.safe_load(TEMPLATE.read_text(encoding="utf-8"))


def _rendered_block_labels(tmp_path):
    res = tmp_path / "results"
    _write(res, "smoke.json", _result("smoke", "checkout", [_finding()]))
    _, out = _run(tmp_path, res, expect="smoke")
    (block,) = _blocks(_md(out, "issue-candidates.md"))
    return _headings(block)


class TestTemplateParity:
    def test_template_parses_and_declares_the_audit_title_and_label(self):
        template = _template()
        assert template["name"] == "Audit finding"
        assert template["title"] == "[Audit] "
        assert template["labels"] == ["audit"]

    def test_the_real_template_matches_the_candidate_blocks(self, tmp_path):
        labels = _rendered_block_labels(tmp_path)
        assert report.template_parity(_template(), labels) == []
        assert labels == CANDIDATE_LABELS

    def test_dropdowns_equal_the_vocabularies(self):
        fields = {item.get("id"): item for item in _template()["body"]}
        assert fields["category"]["attributes"]["options"] == list(results.CATEGORIES)
        assert fields["severity"]["attributes"]["options"] == list(results.SEVERITIES)

    def test_a_missing_fingerprint_field_is_reported(self):
        template = _template()
        template["body"] = [i for i in template["body"] if i.get("id") != "fingerprint"]
        problems = report.template_parity(template, CANDIDATE_LABELS)
        assert any("fingerprint" in p for p in problems), problems

    def test_a_fingerprint_field_that_is_optional_is_reported(self):
        template = _template()
        for item in template["body"]:
            if item.get("id") == "fingerprint":
                item["validations"] = {"required": False}
        problems = report.template_parity(template, CANDIDATE_LABELS)
        assert any("required" in p for p in problems)

    @pytest.mark.parametrize("field_id", ["category", "severity"])
    def test_dropdown_drift_is_reported_both_ways(self, field_id):
        vocabulary = (
            results.CATEGORIES if field_id == "category" else results.SEVERITIES
        )
        for options in (list(vocabulary)[1:], list(vocabulary) + ["extra"]):
            template = _template()
            for item in template["body"]:
                if item.get("id") == field_id:
                    item["attributes"]["options"] = options
            problems = report.template_parity(template, CANDIDATE_LABELS)
            assert any(field_id in p for p in problems), (options, problems)

    def test_fields_must_map_both_ways(self):
        extra_block_field = report.template_parity(
            _template(), CANDIDATE_LABELS + ["Notes"]
        )
        assert any("Notes" in p for p in extra_block_field)
        missing_block_field = report.template_parity(
            _template(),
            [label for label in CANDIDATE_LABELS if label != "Reproduction"],
        )
        assert any("Reproduction" in p for p in missing_block_field)

    def test_template_has_no_em_dashes(self):
        assert "\u2014" not in TEMPLATE.read_text(encoding="utf-8")
