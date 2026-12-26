"""Structure guards for the routine-path workflows, the rulesets and CODEOWNERS.

The workflows run with elevated trust (base-branch code, a privileged token for the auto-merge step), so their
shape is pinned here: triggers, token permissions, what is checked out, pinned actions, and that no run step
expands an expression (pull request text reaches scripts only as data). The rulesets must require exactly the CI
checks the test workflow defines plus the gate, and CODEOWNERS must give the owner every path the gate excludes.
"""

import ast
import importlib.util
import itertools
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
OWNER = "@LGDiMaggio"
CHECKOUT = "actions/checkout"
APP_TOKEN = "actions/create-github-app-token"
ACTIONS_APP_ID = 15368
#: The repository's checkout policy: everything but the recording folders (tests/test_workflow_policy.py).
SPARSE = (
    "/*\n!/data/real_bearings/\n!/data/signals/real_train/\n!/data/signals/real_test/\n"
)
#: Paths an exclusion may name although the tree does not hold them (local agent configuration, never tracked).
UNTRACKED_EXCLUSIONS = {".claude/"}
#: The modules that hold the path containment and file-reading guards: a module that calls them holds part of
#: the guard, so the routine path must not change it either.
GUARDS = {"path_safety", "file_text", "document_reader"}
PACKAGE = "predictive_maintenance_mcp"

_spec = importlib.util.spec_from_file_location(
    "mandate_gate", ROOT / ".github" / "scripts" / "mandate_gate.py"
)
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


def load(name):
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    # YAML 1.1 reads the bare key "on" as True.
    data["on"] = data.pop(True, data.get("on"))
    return data


def steps(workflow):
    (job,) = workflow["jobs"].values()
    return job, job["steps"]


def named(step):
    """The step with its action named without the pinned commit (Dependabot moves the pin)."""
    return {**step, "uses": step["uses"].split("@")[0]} if "uses" in step else step


class TestTheGateWorkflow:
    workflow = load("mandate-gate.yml")

    def test_it_runs_on_pull_request_target_for_main_only(self):
        assert self.workflow["on"] == {
            "pull_request_target": {
                "types": [
                    "opened",
                    "reopened",
                    "synchronize",
                    "edited",
                    "labeled",
                    "unlabeled",
                    "ready_for_review",
                ],
                "branches": ["main"],
            }
        }

    def test_its_token_can_only_read(self):
        assert self.workflow["permissions"] == {
            "contents": "read",
            "pull-requests": "read",
        }

    def test_its_job_is_the_required_check(self):
        job, _ = steps(self.workflow)
        assert job["name"] == "mandate-gate"

    def test_it_checks_out_only_the_base_without_credentials(self):
        _, all_steps = steps(self.workflow)
        checkout = [named(step) for step in all_steps if "uses" in step]
        assert checkout == [
            {
                "name": "Check out the gate script from the base branch",
                "uses": CHECKOUT,
                "with": {
                    "ref": "${{ github.sha }}",
                    "persist-credentials": False,
                    "sparse-checkout": SPARSE,
                    "sparse-checkout-cone-mode": False,
                },
            }
        ]

    def test_it_runs_the_gate_script_with_the_run_token_and_the_owners_variables(self):
        _, all_steps = steps(self.workflow)
        runs = [step for step in all_steps if "run" in step]
        assert runs == [
            {
                "name": "Decide",
                "env": {
                    "GH_TOKEN": "${{ github.token }}",
                    "MANDATE_ACTIVE": "${{ vars.MANDATE_ACTIVE }}",
                    "MANDATE_APP_LOGIN": "${{ vars.MANDATE_APP_LOGIN }}",
                },
                "run": "python3 .github/scripts/mandate_gate.py gate",
            }
        ]


class TestTheAutoMergeWorkflow:
    workflow = load("mandate-automerge.yml")

    def test_it_runs_only_after_the_gate(self):
        assert self.workflow["on"] == {
            "workflow_run": {"workflows": ["mandate-gate"], "types": ["completed"]}
        }

    def test_its_run_token_has_no_permissions(self):
        assert self.workflow["permissions"] == {}

    def test_it_is_inert_unless_the_owner_sets_the_variable(self):
        job, _ = steps(self.workflow)
        condition = " ".join(job["if"].split())
        assert condition == (
            "vars.MANDATE_ACTIVE == 'true' && github.event.workflow_run.conclusion == 'success'"
            " && github.event.workflow_run.event == 'pull_request_target'"
        )

    def test_it_has_exactly_four_steps(self):
        _, all_steps = steps(self.workflow)
        assert [named(step).get("uses") or step["run"] for step in all_steps] == [
            APP_TOKEN,
            CHECKOUT,
            "python3 .github/scripts/mandate_gate.py automerge",
            'gh pr merge "$PR_NUMBER" --auto --merge --match-head-commit "$HEAD_SHA"',
        ]

    def test_it_acts_with_the_app_token_only(self):
        _, all_steps = steps(self.workflow)
        assert named(all_steps[0]) == {
            "name": "Mint the App token",
            "id": "app-token",
            "uses": APP_TOKEN,
            "with": {
                "client-id": "${{ vars.MANDATE_APP_CLIENT_ID }}",
                "private-key": "${{ secrets.MANDATE_APP_PRIVATE_KEY }}",
                "repositories": "${{ github.event.repository.name }}",
                "permission-contents": "write",
                "permission-pull-requests": "write",
            },
        }
        tokens = {
            step["env"]["GH_TOKEN"]
            for step in all_steps
            if "GH_TOKEN" in step.get("env", {})
        }
        assert tokens == {"${{ steps.app-token.outputs.token }}"}

    def test_it_checks_out_only_the_default_branch_without_credentials(self):
        _, all_steps = steps(self.workflow)
        assert named(all_steps[1]) == {
            "name": "Check out the gate script from the default branch",
            "uses": CHECKOUT,
            "with": {
                "ref": "${{ github.event.repository.default_branch }}",
                "persist-credentials": False,
                "sparse-checkout": SPARSE,
                "sparse-checkout-cone-mode": False,
            },
        }

    def test_it_merges_only_the_rechecked_head(self):
        _, all_steps = steps(self.workflow)
        assert all_steps[2]["env"] == {
            "GH_TOKEN": "${{ steps.app-token.outputs.token }}",
            "MANDATE_ACTIVE": "${{ vars.MANDATE_ACTIVE }}",
            "MANDATE_APP_LOGIN": "${{ vars.MANDATE_APP_LOGIN }}",
        }
        assert (
            all_steps[2]["run"] == "python3 .github/scripts/mandate_gate.py automerge"
        )
        merge = all_steps[3]
        assert merge["if"] == "steps.check.outputs.enable == 'true'"
        assert merge["env"]["PR_NUMBER"] == "${{ steps.check.outputs.number }}"
        assert merge["env"]["HEAD_SHA"] == "${{ steps.check.outputs.head }}"
        assert (
            merge["run"]
            == 'gh pr merge "$PR_NUMBER" --auto --merge --match-head-commit "$HEAD_SHA"'
        )


class TestBothWorkflows:
    names = ["mandate-gate.yml", "mandate-automerge.yml"]

    def test_no_run_step_expands_an_expression(self):
        for name in self.names:
            _, all_steps = steps(load(name))
            assert [
                step["name"] for step in all_steps if "${{" in step.get("run", "")
            ] == [], name

    def test_no_pull_request_head_is_referenced(self):
        for name in self.names:
            text = (WORKFLOWS / name).read_text(encoding="utf-8")
            assert (
                re.findall(r"pull_request\.head|head_ref|head_branch|head_sha", text)
                == []
            ), name

    def test_every_action_is_pinned_to_a_commit(self):
        for name in self.names:
            _, all_steps = steps(load(name))
            uses = [step["uses"] for step in all_steps if "uses" in step]
            assert [
                u for u in uses if not re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u)
            ] == [], name


def ci_check_names():
    """The check names the test workflow reports, read from its job names and matrix."""
    tests = load("tests.yml")
    names = []
    for job in tests["jobs"].values():
        name = job["name"]
        matrix = job.get("strategy", {}).get("matrix", {})
        keys = re.findall(r"\$\{\{\s*matrix\.([\w-]+)\s*\}\}", name)
        for values in itertools.product(*(matrix[key] for key in keys)):
            expanded = name
            for key, value in zip(keys, values):
                expanded = re.sub(
                    r"\$\{\{\s*matrix\." + re.escape(key) + r"\s*\}\}",
                    str(value),
                    expanded,
                )
            names.append(expanded)
    return names


class TestTheRulesets:
    main = json.loads(
        (ROOT / ".github" / "rulesets" / "main.json").read_text(encoding="utf-8")
    )
    tags = json.loads(
        (ROOT / ".github" / "rulesets" / "tags.json").read_text(encoding="utf-8")
    )

    def test_main_requires_the_ci_checks_and_the_gate(self):
        (checks,) = [
            rule
            for rule in self.main["rules"]
            if rule["type"] == "required_status_checks"
        ]
        required = checks["parameters"]["required_status_checks"]
        assert sorted(entry["context"] for entry in required) == sorted(
            ci_check_names() + ["mandate-gate"]
        )
        assert {entry["integration_id"] for entry in required} == {ACTIONS_APP_ID}

    def test_main_requires_pull_requests_and_code_owner_review_and_blocks_rewrites(
        self,
    ):
        assert self.main["target"] == "branch"
        assert self.main["enforcement"] == "active"
        assert self.main["conditions"]["ref_name"]["include"] == ["~DEFAULT_BRANCH"]
        types = sorted(rule["type"] for rule in self.main["rules"])
        assert types == [
            "deletion",
            "non_fast_forward",
            "pull_request",
            "required_status_checks",
        ]
        (review,) = [
            rule for rule in self.main["rules"] if rule["type"] == "pull_request"
        ]
        assert review["parameters"]["require_code_owner_review"] is True

    def test_only_the_admin_role_bypasses_main_and_only_through_a_pull_request(self):
        assert self.main["bypass_actors"] == [
            {
                "actor_id": 5,
                "actor_type": "RepositoryRole",
                "bypass_mode": "pull_request",
            }
        ]

    def test_release_tags_belong_to_the_admin_role(self):
        assert self.tags["target"] == "tag"
        assert self.tags["enforcement"] == "active"
        assert self.tags["conditions"]["ref_name"]["include"] == ["refs/tags/v*"]
        assert sorted(rule["type"] for rule in self.tags["rules"]) == [
            "creation",
            "deletion",
            "update",
        ]
        assert self.tags["bypass_actors"] == [
            {"actor_id": 5, "actor_type": "RepositoryRole", "bypass_mode": "always"}
        ]


class TestCodeOwners:
    lines = [
        line.split()
        for line in (ROOT / ".github" / "CODEOWNERS")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]

    def test_every_excluded_path_belongs_to_the_owner_and_nothing_else_is_listed(self):
        assert [pattern for pattern, *_ in self.lines] == [
            "/" + pattern for pattern in gate.EXCLUDED
        ]

    def test_the_owner_is_the_only_code_owner(self):
        assert {tuple(owners) for _, *owners in self.lines} == {(OWNER,)}


class TestTheExclusions:
    def test_every_exclusion_still_names_something_in_the_tree(self):
        """A renamed protected file would otherwise fall out of the exclusions unnoticed."""

        def present(pattern):
            if pattern.endswith("/"):
                return (ROOT / pattern).is_dir()
            if "*" in pattern:
                return any(ROOT.glob(pattern))
            return (ROOT / pattern).exists()

        missing = [
            pattern
            for pattern in gate.EXCLUDED
            if pattern not in UNTRACKED_EXCLUSIONS and not present(pattern)
        ]
        assert missing == []

    def test_every_module_that_calls_a_path_or_file_guard_is_excluded(self):
        callers = sorted(
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / "src").rglob("*.py")
            if any(name.split(".")[0] in GUARDS for name in imported_modules(path))
        )
        assert callers, "the scan found no caller: the import reading is broken"
        assert [
            caller
            for caller in callers
            if not any(gate._matches(caller, pattern) for pattern in gate.EXCLUDED)
            and not gate._refused_kind(caller)
        ] == []


def imported_modules(path):
    """The package modules a source file under src/ imports, as dotted names relative to the package."""
    package = path.relative_to(ROOT / "src").parent.parts
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = list(package[: len(package) - node.level + 1])
            elif (node.module or "").split(".")[0] == PACKAGE:
                base = []
            else:
                continue
            module = (node.module or "").split(".") if node.module else []
            if not node.level:
                module = module[1:]
            names.update(".".join(base + module + [alias.name]) for alias in node.names)
            if base + module:
                names.add(".".join(base + module))
        elif isinstance(node, ast.Import):
            names.update(
                alias.name.split(".", 1)[1]
                for alias in node.names
                if alias.name.startswith(PACKAGE + ".")
            )
    return names
