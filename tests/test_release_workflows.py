"""What the 0.13 release branch's workflows must keep doing.

Every checkout leaves out the sample recordings; CI runs on the release
branch; and the publish workflow checks the tag, the built artifacts, the
source archives, the installed wheel and the network-caller refusal before
anything is uploaded.
"""

import json
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
RELEASE_BRANCH = "release/0.13.x"

TAG_CHECK = 'python tools/release_checks.py tag "$GITHUB_REF_NAME"'
PROBE = '-I "$GITHUB_WORKSPACE/tools/release_checks.py" probe'
DIST_CHECK = "python -m tools.audit artifact-licensing --dist dist"
ARCHIVE_CHECK = (
    'python -m tools.audit artifact-licensing --archive "$RUNNER_TEMP/source.zip" '
    '--archive "$RUNNER_TEMP/source.tar.gz"'
)
WHEEL_SMOKE = "python -m tools.audit package-smoke --dist dist --artifact wheel"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _roots() -> list[str]:
    manifest = REPO_ROOT / "tools" / "audit" / "third_party_data.json"
    roots = json.loads(manifest.read_text(encoding="utf-8"))["roots"]
    assert roots, "the manifest names no root: the checkout rule would be vacuous"
    return roots


def _checkouts(workflow: dict) -> list[tuple[str, dict]]:
    found = []
    for job_id, job in workflow["jobs"].items():
        for step in job.get("steps") or []:
            if str(step.get("uses", "")).startswith("actions/checkout@"):
                found.append((job_id, step.get("with") or {}))
    return found


def _runs(workflow: dict, job_id: str) -> list[str]:
    return [step.get("run", "") for step in workflow["jobs"][job_id]["steps"]]


def _index(runs: list[str], needle: str) -> int:
    matches = [i for i, run in enumerate(runs) if needle in run]
    assert len(matches) == 1, f"{needle!r} found in {len(matches)} steps"
    return matches[0]


def checkout_problems(workflow: dict, roots: list[str]) -> list[str]:
    """Checkouts that would place a sample recording on the runner."""
    problems = []
    for job_id, options in _checkouts(workflow):
        patterns = str(options.get("sparse-checkout", "")).split()
        if options.get("sparse-checkout-cone-mode") is not False:
            problems.append(f"{job_id}: the checkout is not in non-cone mode")
        if "/*" not in patterns:
            problems.append(f"{job_id}: the checkout does not start from /*")
        for root in roots:
            if f"!/{root}/" not in patterns:
                problems.append(f"{job_id}: the checkout keeps {root}")
    return problems


class TestCheckouts:
    @pytest.mark.parametrize("name", ["tests.yml", "publish.yml", "publish-mcp.yml"])
    def test_every_checkout_leaves_the_recordings_out(self, name):
        workflow = _load(name)
        assert _checkouts(workflow), f"{name}: no checkout found"
        assert checkout_problems(workflow, _roots()) == []

    def test_a_checkout_that_keeps_a_root_is_reported(self):
        workflow = {
            "jobs": {
                "x": {
                    "steps": [
                        {
                            "uses": "actions/checkout@v4",
                            "with": {
                                "sparse-checkout": "/*\n!/data/real_bearings/\n",
                                "sparse-checkout-cone-mode": False,
                            },
                        }
                    ]
                }
            }
        }
        assert checkout_problems(workflow, _roots()) == [
            "x: the checkout keeps data/signals/real_test",
            "x: the checkout keeps data/signals/real_train",
        ]

    def test_a_full_checkout_is_reported(self):
        workflow = {"jobs": {"x": {"steps": [{"uses": "actions/checkout@v4"}]}}}
        problems = checkout_problems(workflow, _roots())
        assert "x: the checkout is not in non-cone mode" in problems
        assert len(problems) == 2 + len(_roots())


class TestTestsWorkflow:
    @pytest.mark.parametrize("event", ["push", "pull_request"])
    def test_ci_runs_on_the_release_branch(self, event):
        triggers = _load("tests.yml")[True]  # YAML 1.1 reads the key "on" as True
        assert RELEASE_BRANCH in triggers[event]["branches"]

    def test_the_package_job_runs_the_release_checks(self):
        runs = _runs(_load("tests.yml"), "package-smoke")
        build = _index(runs, "python -m build")
        assert build < _index(runs, DIST_CHECK)
        assert _index(runs, ARCHIVE_CHECK) >= 0
        assert build < _index(runs, WHEEL_SMOKE) < _index(runs, PROBE)

    def test_the_package_job_writes_placeholders_before_the_build(self):
        runs = _runs(_load("tests.yml"), "package-smoke")
        assert _index(runs, "placeholders written") < _index(runs, "python -m build")


class TestPublishWorkflow:
    def test_the_tag_is_checked_before_the_build(self):
        runs = _runs(_load("publish.yml"), "build")
        assert _index(runs, TAG_CHECK) < _index(runs, "python -m build")

    def test_the_smoke_job_runs_every_check(self):
        runs = _runs(_load("publish.yml"), "smoke")
        assert _index(runs, DIST_CHECK) >= 0
        assert _index(runs, ARCHIVE_CHECK) >= 0
        assert _index(runs, WHEEL_SMOKE) < _index(runs, PROBE)

    def test_nothing_is_uploaded_before_the_checks(self):
        jobs = _load("publish.yml")["jobs"]
        assert set(jobs["publish-testpypi"]["needs"]) == {"build", "smoke"}
        assert jobs["publish-pypi"]["needs"] == "publish-testpypi"

    def test_permissions_are_read_only_except_trusted_publishing(self):
        workflow = _load("publish.yml")
        assert workflow["permissions"] == {"contents": "read"}
        for job_id, job in workflow["jobs"].items():
            expected = {"id-token": "write"} if job_id.startswith("publish-") else None
            assert job.get("permissions") == expected, job_id
