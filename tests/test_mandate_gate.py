"""The routine-PR gate's decision rules, on synthetic pull request data.

The gate script lives under ``.github/scripts`` (outside the package), so it is loaded by path. Every negative case
changes one fact of an otherwise valid routine pull request and asserts the exact refusal, so a removed check makes
its own case fail.
"""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "mandate_gate.py"
_spec = importlib.util.spec_from_file_location("mandate_gate", SCRIPT)
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)

HEAD = "a" * 40
SEAL = "b" * 64
REPO = "owner/project"
AGENT = "agent-app[bot]"


def body(seal=SEAL, record="REC-1", head=HEAD):
    lines = ["Routine change."]
    if seal is not None:
        lines.append(f"Verification-Seal: {seal}")
    if record is not None:
        lines.append(f"Verification-Record: {record}")
    if head is not None:
        lines.append(f"Verified-Head: {head}")
    return "\n".join(lines)


def make_pr(**changes):
    pr = {
        "labels": [{"name": "mandate:R"}],
        "head": {"ref": "mandate/fix-x", "sha": HEAD, "repo": {"full_name": REPO}},
        "base": {"ref": "main", "repo": {"full_name": REPO}},
        "body": body(),
        "changed_files": 1,
        "user": {"login": AGENT},
    }
    pr.update(changes)
    return pr


def make_file(
    name="src/signal_processing/features.py", additions=3, deletions=1, **extra
):
    entry = {
        "filename": name,
        "status": "modified",
        "additions": additions,
        "deletions": deletions,
        "patch": "@@ -1 +1 @@",
    }
    entry.update(extra)
    return entry


def decide(pr, files, active=True, agent_login=AGENT):
    return gate.decide(pr, files, active=active, agent_login=agent_login)


def refused(*reasons):
    return gate.Decision("refuse", tuple(reasons))


PASS = gate.Decision("pass", ())
NOT_ROUTINE = refused(
    "no 'mandate:R' label: not a routine pull request (the owner merges it through the bypass)"
)


class TestTheRoutinePath:
    def test_a_valid_routine_pull_request_passes(self):
        assert decide(make_pr(), [make_file()]) == PASS

    def test_the_seal_may_carry_a_sha256_prefix(self):
        pr = make_pr(body=body(seal="sha256:" + SEAL))
        assert decide(pr, [make_file()]) == PASS

    def test_a_body_with_windows_line_ends_passes(self):
        pr = make_pr(body=body().replace("\n", "\r\n"))
        assert decide(pr, [make_file()]) == PASS

    def test_the_agent_login_is_compared_without_letter_case(self):
        pr = make_pr(user={"login": "Agent-App[bot]"})
        assert decide(pr, [make_file()]) == PASS

    def test_twelve_files_and_six_hundred_lines_pass(self):
        files = [
            make_file(f"tests/test_x{i}.py", additions=50, deletions=0)
            for i in range(12)
        ]
        assert decide(make_pr(changed_files=12), files) == PASS

    def test_the_changelog_is_allowed(self):
        assert decide(make_pr(), [make_file("CHANGELOG.md")]) == PASS

    def test_a_pure_rename_needs_no_text_diff(self):
        moved = {
            "filename": "src/b.py",
            "previous_filename": "src/a.py",
            "status": "renamed",
            "additions": 0,
            "deletions": 0,
        }
        assert decide(make_pr(), [moved]) == PASS


class TestEverythingElseFailsClosed:
    def test_a_pull_request_without_the_label(self):
        pr = make_pr(labels=[], user={"login": "maintainer"})
        assert decide(pr, [make_file()]) == NOT_ROUTINE

    def test_without_the_label_whatever_the_pull_request_holds(self):
        pr = make_pr(
            labels=[{"name": "bug"}],
            head={"ref": "feat/x", "sha": "c" * 40, "repo": None},
            body=None,
            user={"login": "maintainer"},
        )
        assert decide(pr, [make_file(".github/workflows/tests.yml")]) == NOT_ROUTINE

    def test_an_agent_pull_request_without_the_label(self):
        assert decide(make_pr(labels=[]), [make_file()]) == NOT_ROUTINE

    def test_without_a_named_agent_identity_and_without_the_label(self):
        pr = make_pr(labels=[])
        assert decide(pr, [make_file()], agent_login=None) == NOT_ROUTINE


class TestTheOwnersSwitches:
    def test_the_routine_path_refuses_until_the_owner_activates_it(self):
        assert decide(make_pr(), [make_file()], active=False) == refused(
            "the routine path is not active (MANDATE_ACTIVE is not 'true')"
        )

    def test_a_routine_pull_request_by_another_author_is_refused(self):
        pr = make_pr(user={"login": "maintainer"})
        assert decide(pr, [make_file()]) == refused(
            "author 'maintainer' is not the agent identity 'agent-app[bot]'"
        )

    def test_without_a_named_agent_identity_the_routine_path_is_closed(self):
        assert decide(make_pr(), [make_file()], agent_login=None) == refused(
            "author 'agent-app[bot]' is not the agent identity None"
        )


class TestRefusals:
    def test_a_branch_outside_the_prefix(self):
        pr = make_pr(
            head={"ref": "feat/fix-x", "sha": HEAD, "repo": {"full_name": REPO}}
        )
        assert decide(pr, [make_file()]) == refused(
            "branch 'feat/fix-x' does not start with 'mandate/'"
        )

    def test_a_base_other_than_main(self):
        pr = make_pr(base={"ref": "develop", "repo": {"full_name": REPO}})
        assert decide(pr, [make_file()]) == refused(
            "base branch 'develop' is not 'main'"
        )

    def test_a_fork(self):
        pr = make_pr(
            head={
                "ref": "mandate/fix-x",
                "sha": HEAD,
                "repo": {"full_name": "someone/project"},
            }
        )
        assert decide(pr, [make_file()]) == refused(
            "head repository 'someone/project' is not this repository 'owner/project'"
        )

    def test_a_deleted_head_repository(self):
        pr = make_pr(head={"ref": "mandate/fix-x", "sha": HEAD, "repo": None})
        assert decide(pr, [make_file()]) == refused(
            "head repository None is not this repository 'owner/project'"
        )

    def test_a_path_outside_the_allowlist(self):
        assert decide(make_pr(), [make_file("notebooks/x.ipynb")]) == refused(
            "path 'notebooks/x.ipynb' is outside the allowlist"
        )

    @pytest.mark.parametrize(
        "name",
        [
            ".github/workflows/tests.yml",
            ".claude/settings.local.json",
            "src/path_safety.py",
            "src/report_generator.py",
            "src/mcp_tools/_call_origin.py",
            "src/diagnostics/bearing_claims.py",
            "src/decision_support/statements.py",
            "src/models.py",
            "src/__init__.py",
            "tests/conftest.py",
            "tests/test_security_paths.py",
            "tests/fixtures/tool_output_schemas.json",
            "tests/test_mandate_gate.py",
        ],
    )
    def test_an_excluded_path(self, name):
        assert decide(make_pr(), [make_file(name)]) == refused(
            f"path {name!r} is excluded"
        )

    @pytest.mark.parametrize(
        "name",
        [
            "src/path_safety/__init__.py",
            "src/path_safety.cpython-312-x86_64-linux-gnu.so",
            "src/config.pyd",
            "src/server/__main__.py",
        ],
    )
    def test_a_package_or_compiled_module_in_place_of_an_excluded_one(self, name):
        assert decide(make_pr(), [make_file(name)]) == refused(
            f"path {name!r} is excluded"
        )

    @pytest.mark.parametrize(
        "name",
        [
            "src/prognostics/__init__.py",
            "tests/unit/conftest.py",
            "src/signal_processing/__pycache__/features.cpython-312.pyc",
            "src/signal_processing/features.pyc",
            "tests/site.pth",
            "src/signal_processing/CLAUDE.md",
            "tests/AGENTS.md",
        ],
    )
    def test_a_file_kind_the_routine_path_never_changes(self, name):
        assert decide(make_pr(), [make_file(name)]) == refused(
            f"path {name!r} is a kind of file the routine path never changes"
        )

    @pytest.mark.parametrize(
        "name",
        [
            "src/Path_Safety.py",
            "src/MCP_TOOLS/_call_origin.py",
            "tests/CONFTEST.py",
            ".GitHub/workflows/x.yml",
        ],
    )
    def test_letter_case_does_not_get_past_an_exclusion(self, name):
        assert decide(make_pr(), [make_file(name)]) == refused(
            f"path {name!r} is excluded"
        )

    @pytest.mark.parametrize(
        "name",
        [
            "src/prognostics/__INIT__.py",
            "src/Claude.md",
            "tests/fixtures/Conftest.py",
            "src/signal_processing/fast.PYD",
        ],
    )
    def test_letter_case_does_not_get_past_a_refused_kind(self, name):
        assert decide(make_pr(), [make_file(name)]) == refused(
            f"path {name!r} is a kind of file the routine path never changes"
        )

    @pytest.mark.parametrize(
        "suffix",
        [".so", ".pyd", ".pyc", ".pyo", ".pyw", ".pth", ".dll", ".dylib", ".exe"],
    )
    def test_a_compiled_or_binary_file_kind(self, suffix):
        name = f"src/signal_processing/fast{suffix}"
        assert decide(make_pr(), [make_file(name)]) == refused(
            f"path {name!r} is a kind of file the routine path never changes"
        )

    def test_anything_in_a_bytecode_cache_folder(self):
        name = "src/signal_processing/__pycache__/notes.txt"
        assert decide(make_pr(), [make_file(name)]) == refused(
            f"path {name!r} is a kind of file the routine path never changes"
        )

    @pytest.mark.parametrize(
        "name",
        [
            "src/signal_processing./x.py",
            "src/x.py.",
            "src/x .py",
            "src/path_s~1.py",
            "src/x.py:stream",
            "src/caf\u00e9.py",
            "tests/.claude/settings.json",
            "src/.gitattributes",
        ],
    )
    def test_a_name_another_file_system_could_read_as_another_file(self, name):
        assert decide(make_pr(), [make_file(name)]) == refused(
            f"path {name!r} has a name the routine path does not use (ASCII letters, digits, '_', '.' and '-',"
            " not starting or ending with '.')"
        )

    @pytest.mark.parametrize(
        "name",
        [
            "src/signal_processing/Features.py",
            "tests/README.md",
            "tests/fixtures/Data.json",
        ],
    )
    def test_a_capital_letter_under_src_or_tests(self, name):
        assert decide(make_pr(), [make_file(name)]) == refused(
            f"path {name!r} has a capital letter (under src/ and tests/ the routine path uses lower case only)"
        )

    @pytest.mark.parametrize(
        "name",
        [
            "tests/yaml.py",
            "tests/_workflows.py",
            "tests/import_corpus.py",
            "tests/unit/test_x.py",
            "tests/fixtures/helper.py",
        ],
    )
    def test_a_python_file_under_tests_that_is_not_a_top_level_test_module(self, name):
        assert decide(make_pr(), [make_file(name)]) == refused(
            f"path {name!r} is not a top-level tests/test_*.py module"
        )

    def test_an_entry_without_a_text_diff(self):
        entry = make_file()
        del entry["patch"]
        assert decide(make_pr(), [entry]) == refused(
            "path 'src/signal_processing/features.py' has no text diff (binary, or too large to show)"
        )

    def test_a_rename_out_of_an_excluded_path(self):
        moved = make_file(
            "src/moved.py", status="renamed", previous_filename="src/path_safety.py"
        )
        assert decide(make_pr(), [moved]) == refused(
            "path 'src/path_safety.py' is excluded"
        )

    @pytest.mark.parametrize(
        "name", ["src/../.github/x.yml", "/src/x.py", "src\\x.py", "src//x.py", ""]
    )
    def test_a_path_that_is_not_plain(self, name):
        assert decide(make_pr(), [make_file(name)]) == refused(
            f"path {name!r} is not a plain repository path"
        )

    def test_thirteen_files(self):
        files = [
            make_file(f"tests/test_x{i}.py", additions=1, deletions=0)
            for i in range(13)
        ]
        assert decide(make_pr(changed_files=13), files) == refused(
            "13 files changed, more than 12"
        )

    def test_six_hundred_and_one_lines(self):
        files = [make_file(additions=600, deletions=1)]
        assert decide(make_pr(), files) == refused("601 lines changed, more than 600")

    def test_an_incomplete_file_list(self):
        assert decide(make_pr(changed_files=2), [make_file()]) == refused(
            "the file list has 1 entries but the pull request reports 2"
        )

    @pytest.mark.parametrize("seal", [None, "b" * 63, "B" * 64, "sha1:" + "b" * 64])
    def test_a_missing_or_malformed_seal(self, seal):
        assert decide(make_pr(body=body(seal=seal)), [make_file()]) == refused(
            "body: no single 'Verification-Seal: <64 lowercase hex>' line"
        )

    def test_a_repeated_seal(self):
        pr = make_pr(body=body() + f"\nVerification-Seal: {'c' * 64}")
        assert decide(pr, [make_file()]) == refused(
            "body: no single 'Verification-Seal: <64 lowercase hex>' line"
        )

    def test_a_missing_record(self):
        assert decide(make_pr(body=body(record=None)), [make_file()]) == refused(
            "body: no single 'Verification-Record: <identifier>' line"
        )

    @pytest.mark.parametrize("head", [None, "a" * 39, "A" * 40])
    def test_a_missing_or_malformed_verified_head(self, head):
        assert decide(make_pr(body=body(head=head)), [make_file()]) == refused(
            "body: no single 'Verified-Head: <40 lowercase hex>' line"
        )

    def test_a_verified_head_that_is_not_the_head(self):
        pr = make_pr(body=body(head="c" * 40))
        assert decide(pr, [make_file()]) == refused(
            f"Verified-Head {'c' * 40} is not the pull request head {HEAD}"
        )

    def test_an_empty_body(self):
        assert decide(make_pr(body=None), [make_file()]) == refused(
            "body: no single 'Verification-Seal: <64 lowercase hex>' line",
            "body: no single 'Verification-Record: <identifier>' line",
            "body: no single 'Verified-Head: <40 lowercase hex>' line",
        )

    def test_every_reason_is_reported(self):
        pr = make_pr(
            head={"ref": "feat/x", "sha": HEAD, "repo": {"full_name": REPO}},
            changed_files=2,
        )
        files = [make_file(".github/x.yml"), make_file("notebooks/y.ipynb")]
        assert decide(pr, files) == refused(
            "branch 'feat/x' does not start with 'mandate/'",
            "path '.github/x.yml' is excluded",
            "path 'notebooks/y.ipynb' is outside the allowlist",
        )


class TestTheRunner:
    """The thin I/O layer, with the GitHub API replaced by a recorder."""

    @pytest.fixture
    def api(self, monkeypatch):
        calls: list[str] = []
        # "moved", when set, is what the second read of the pull request returns (a push landed meanwhile).
        state = {"pr": make_pr(number=7), "files": [make_file()], "moved": None}

        def fetch(url, token):
            calls.append(url)
            assert token == "t0ken"
            if url.endswith("/pulls/7"):
                again = calls.count(url) > 1
                return state["moved"] if again and state["moved"] else state["pr"]
            page = int(url.rsplit("page=", 1)[1])
            return state["files"] if page == 1 else []

        monkeypatch.setattr(gate, "fetch_json", fetch)
        return calls, state

    def run(self, tmp_path, monkeypatch, mode, event, **switches):
        event_path = tmp_path / "event.json"
        event_path.write_text(json.dumps(event), encoding="utf-8")
        output = tmp_path / "output.txt"
        summary = tmp_path / "summary.md"
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))
        monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
        monkeypatch.setenv("GITHUB_API_URL", "https://api.example")
        monkeypatch.setenv("GITHUB_OUTPUT", str(output))
        monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
        monkeypatch.setenv("GH_TOKEN", "t0ken")
        monkeypatch.setenv("MANDATE_ACTIVE", "true")
        monkeypatch.setenv("MANDATE_APP_LOGIN", AGENT)
        for name, value in switches.items():
            if value is None:
                monkeypatch.delenv(name)
            else:
                monkeypatch.setenv(name, value)
        code = gate.main(["mandate_gate.py", mode])
        return code, output.read_text(encoding="utf-8") if output.exists() else ""

    GATE_EVENT = {"pull_request": {"number": 7, "head": {"sha": HEAD}}}

    def test_the_gate_passes_a_routine_pull_request_read_through_the_api(
        self, tmp_path, monkeypatch, api
    ):
        calls, _ = api
        code, _ = self.run(tmp_path, monkeypatch, "gate", self.GATE_EVENT)
        assert code == 0
        assert calls == [
            "https://api.example/repos/owner/project/pulls/7",
            "https://api.example/repos/owner/project/pulls/7/files?per_page=100&page=1",
            "https://api.example/repos/owner/project/pulls/7",
        ]

    def test_the_gate_fails_when_the_head_moves_while_it_reads(
        self, tmp_path, monkeypatch, api, capsys
    ):
        _, state = api
        state["moved"] = make_pr(
            number=7,
            head={"ref": "mandate/fix-x", "sha": "c" * 40, "repo": {"full_name": REPO}},
        )
        code, _ = self.run(tmp_path, monkeypatch, "gate", self.GATE_EVENT)
        assert code == 1
        assert capsys.readouterr().out == (
            "refuse: the head changed while the gate read it: the run for the new head decides\n"
        )

    @pytest.mark.parametrize("number", [True, 0, -1, "7", None])
    def test_a_pull_request_number_that_is_not_a_positive_integer(self, number):
        try:
            gate._pr_number(number)
        except ValueError as error:
            refusal = str(error)
        else:
            refusal = None
        assert refusal == f"not a pull request number: {number!r}"

    def test_the_gate_fails_the_job_on_a_refusal(self, tmp_path, monkeypatch, api):
        _, state = api
        state["pr"] = make_pr(number=7, body=body(head="c" * 40))
        code, _ = self.run(tmp_path, monkeypatch, "gate", self.GATE_EVENT)
        assert code == 1

    def test_the_gate_fails_the_job_for_a_pull_request_that_is_not_routine(
        self, tmp_path, monkeypatch, api
    ):
        _, state = api
        state["pr"] = make_pr(number=7, labels=[], user={"login": "maintainer"})
        code, _ = self.run(tmp_path, monkeypatch, "gate", self.GATE_EVENT)
        assert code == 1

    def test_the_gate_fails_when_the_head_moved_after_its_event(
        self, tmp_path, monkeypatch, api
    ):
        event = {"pull_request": {"number": 7, "head": {"sha": "c" * 40}}}
        code, _ = self.run(tmp_path, monkeypatch, "gate", event)
        assert code == 1

    @pytest.mark.parametrize(
        "switches",
        [
            {"MANDATE_ACTIVE": None},
            {"MANDATE_ACTIVE": "True"},
            {"MANDATE_APP_LOGIN": None},
            {"MANDATE_APP_LOGIN": ""},
        ],
    )
    def test_the_gate_reads_the_owners_variables(
        self, tmp_path, monkeypatch, api, switches
    ):
        code, _ = self.run(tmp_path, monkeypatch, "gate", self.GATE_EVENT, **switches)
        assert code == 1

    def test_automerge_enables_only_a_passing_pull_request_at_the_gate_head(
        self, tmp_path, monkeypatch, api
    ):
        event = {"workflow_run": {"head_sha": HEAD, "pull_requests": [{"number": 7}]}}
        code, output = self.run(tmp_path, monkeypatch, "automerge", event)
        assert code == 0
        assert output == f"enable=true\nnumber=7\nhead={HEAD}\n"

    def test_automerge_stays_off_when_the_head_moved_after_the_gate(
        self, tmp_path, monkeypatch, api
    ):
        event = {
            "workflow_run": {"head_sha": "c" * 40, "pull_requests": [{"number": 7}]}
        }
        code, output = self.run(tmp_path, monkeypatch, "automerge", event)
        assert code == 0
        assert output == "enable=false\n"

    def test_automerge_stays_off_when_the_head_moves_while_it_reads(
        self, tmp_path, monkeypatch, api
    ):
        _, state = api
        state["moved"] = make_pr(
            number=7,
            head={"ref": "mandate/fix-x", "sha": "c" * 40, "repo": {"full_name": REPO}},
        )
        event = {"workflow_run": {"head_sha": HEAD, "pull_requests": [{"number": 7}]}}
        code, output = self.run(tmp_path, monkeypatch, "automerge", event)
        assert code == 0
        assert output == "enable=false\n"

    def test_automerge_writes_only_a_sha_as_the_head(self, tmp_path, monkeypatch, api):
        """Even if the decision rules let it through, a head that is not a SHA never reaches the output."""
        _, state = api
        forged = "not-a-sha\nnumber=1"
        state["pr"] = make_pr(
            number=7,
            head={"ref": "mandate/x", "sha": forged, "repo": {"full_name": REPO}},
        )
        monkeypatch.setattr(gate, "decide", lambda *args, **kwargs: PASS)
        event = {"workflow_run": {"head_sha": forged, "pull_requests": [{"number": 7}]}}
        code, output = self.run(tmp_path, monkeypatch, "automerge", event)
        assert code == 0
        assert output == "enable=false\n"

    def test_automerge_stays_off_without_the_label(self, tmp_path, monkeypatch, api):
        _, state = api
        state["pr"] = make_pr(number=7, labels=[])
        event = {"workflow_run": {"head_sha": HEAD, "pull_requests": [{"number": 7}]}}
        code, output = self.run(tmp_path, monkeypatch, "automerge", event)
        assert code == 0
        assert output == "enable=false\n"

    @pytest.mark.parametrize("prs", [[], [{"number": 7}, {"number": 8}]])
    def test_automerge_needs_exactly_one_pull_request(
        self, tmp_path, monkeypatch, api, prs
    ):
        calls, _ = api
        event = {"workflow_run": {"head_sha": HEAD, "pull_requests": prs}}
        code, output = self.run(tmp_path, monkeypatch, "automerge", event)
        assert code == 0
        assert output == "enable=false\n"
        assert calls == []

    def test_the_file_list_is_read_page_by_page(self, tmp_path, monkeypatch, api):
        calls, state = api
        state["files"] = [
            make_file(f"tests/test_x{i}.py", additions=1, deletions=0)
            for i in range(100)
        ]
        state["pr"] = make_pr(number=7, changed_files=100)
        code, _ = self.run(tmp_path, monkeypatch, "gate", self.GATE_EVENT)
        assert code == 1
        assert calls == [
            "https://api.example/repos/owner/project/pulls/7",
            "https://api.example/repos/owner/project/pulls/7/files?per_page=100&page=1",
            "https://api.example/repos/owner/project/pulls/7/files?per_page=100&page=2",
            "https://api.example/repos/owner/project/pulls/7",
        ]
