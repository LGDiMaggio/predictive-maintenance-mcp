"""The version checks and the order of the release workflows.

A wrong upload to PyPI cannot be undone, so two things are asserted here:

* ``tools/release_checks.py`` refuses a wrong tag, versions that disagree and
  unexpected built files;
* every upload in ``publish.yml`` waits for that check, the smoke test and the
  registry check, and ``rehearse-testpypi.yml`` can reach neither PyPI nor the
  MCP Registry.

Both workflows are compared, job by job, with the exact steps written below, so
any change to what they run, wait for or may access needs a change here. Only
display names and action versions (Dependabot moves them) are left out. Each
way around a check has a test that makes that edit to a copy of the real file
and expects exactly that job to be reported.
"""

import json

import pytest
import yaml

from _workflows import WORKFLOWS_DIR, load_workflows
from tools import release_checks

PUBLISH = "publish.yml"
REHEARSAL = "rehearse-testpypi.yml"
TEST_PYPI = "https://test.pypi.org/legacy/"
TAG_CHECK = 'python tools/release_checks.py tag "$GITHUB_REF_NAME" dist'
DEV_CHECK = "python tools/release_checks.py dev dist"

#: The recordings stay out of every checkout (tests/test_workflow_policy.py).
SPARSE = {
    "sparse-checkout": "/*\n!/data/real_bearings/\n!/data/signals/real_train/\n"
    "!/data/signals/real_test/\n",
    "sparse-checkout-cone-mode": False,
}
CHECKOUT = {"uses": "actions/checkout", "with": SPARSE}
PYTHON = {"uses": "actions/setup-python", "with": {"python-version": "3.11"}}
DIST = {"name": "dist", "path": "dist/"}
UBUNTU = {"runs-on": "ubuntu-latest"}


def build(check, **extra):
    """The build job: *check* runs after the build and before the hand-over."""
    commands = ["pip install build", "python -m build", check]
    steps = [CHECKOUT, PYTHON, *({"run": command} for command in commands)]
    return {
        **UBUNTU,
        **extra,
        "steps": [*steps, {"uses": "actions/upload-artifact", "with": DIST}],
    }


ARCHIVE = (
    "GIT_NO_LAZY_FETCH=1 git archive --format={0} --prefix=predictive-maintenance-mcp/ "
    '-o "$RUNNER_TEMP/source.{0}" HEAD --worktree-attributes\n'
)
SMOKE = {
    **UBUNTU,
    "needs": "build",
    "timeout-minutes": 15,
    "steps": [
        CHECKOUT,
        PYTHON,
        {"uses": "actions/download-artifact", "with": DIST},
        {
            "run": "python -m tools.audit artifact-licensing --dist dist "
            "--variant release-py3.11"
        },
        {
            "run": ARCHIVE.format("zip")
            + ARCHIVE.format("tar.gz")
            + 'python -m tools.audit artifact-licensing --archive "$RUNNER_TEMP/source.zip" '
            '--archive "$RUNNER_TEMP/source.tar.gz" --variant release-source-archives\n'
        },
        {
            "run": "python -m tools.audit package-smoke --dist dist --artifact wheel "
            "--variant release-py3.11"
        },
    ],
}
TOOL = "$RUNNER_TEMP/mcp-publisher.tar.gz"
#: No permissions of its own, no environment, no login: it can only validate.
REGISTRY_CHECK = {
    **UBUNTU,
    "timeout-minutes": 10,
    "steps": [
        {
            "uses": "actions/checkout",
            "with": {"persist-credentials": False, **SPARSE},
        },
        {
            "env": {
                "MCP_PUBLISHER_VERSION": "v1.8.23",
                "MCP_PUBLISHER_SHA256": "d338561760933e87af6dfce4673b0b9e"
                "76d2bb7b954f8d090a9285a77a2d449c",
            },
            "run": f'curl -fsSL -o "{TOOL}" "https://github.com/modelcontextprotocol/'
            "registry/releases/download/$MCP_PUBLISHER_VERSION/"
            'mcp-publisher_linux_amd64.tar.gz"\n'
            f'echo "$MCP_PUBLISHER_SHA256  {TOOL}" | sha256sum --check --strict\n'
            f'tar -xzf "{TOOL}" -C "$RUNNER_TEMP" mcp-publisher\n',
        },
        {"run": '"$RUNNER_TEMP/mcp-publisher" validate server.json'},
    ],
}


def upload(needs, index, options):
    """An upload job: it downloads the checked files and uploads them."""
    host = {"testpypi": "test.pypi.org", "pypi": "pypi.org"}[index]
    url = f"https://{host}/p/predictive-maintenance-mcp"
    return {
        **UBUNTU,
        "needs": needs,
        "environment": {"name": index, "url": url},
        "permissions": {"id-token": "write"},
        "steps": [
            {"uses": "actions/download-artifact", "with": DIST},
            {"uses": "pypa/gh-action-pypi-publish", "with": options},
        ],
    }


EXPECTED = {
    PUBLISH: {
        "top level": {
            "name": "Publish to PyPI",
            "on": {"push": {"tags": ["v*"]}},
            "permissions": {"contents": "read"},
        },
        "build": build(TAG_CHECK),
        "smoke": SMOKE,
        "registry-check": REGISTRY_CHECK,
        "publish-testpypi": upload(
            ["build", "smoke", "registry-check"],
            "testpypi",
            {"repository-url": TEST_PYPI, "skip-existing": True},
        ),
        # No address: the action's default is PyPI.
        "publish-pypi": upload("publish-testpypi", "pypi", {"skip-existing": True}),
    },
    REHEARSAL: {
        "top level": {
            "name": "Rehearse a release on TestPyPI",
            "on": {"workflow_dispatch": None},
            "permissions": {"contents": "read"},
        },
        "build": build(DEV_CHECK, **{"if": "github.ref == 'refs/heads/main'"}),
        "smoke": SMOKE,
        "publish-testpypi": upload(
            ["build", "smoke"], "testpypi", {"repository-url": TEST_PYPI}
        ),
    },
}


@pytest.fixture
def project(tmp_path):
    """Write release files that declare the given versions, and built files."""

    def write(version="1.2.3", init=None, server=None, package=None, files=None):
        (tmp_path / "src").mkdir()
        (tmp_path / "pyproject.toml").write_text(
            f'[project]\nname = "a-b"\nversion = "{version}"\n', encoding="utf-8"
        )
        (tmp_path / "src" / "__init__.py").write_text(
            f'__version__ = "{init or version}"\n', encoding="utf-8"
        )
        (tmp_path / "server.json").write_text(
            json.dumps(
                {
                    "version": server or version,
                    "packages": [{"version": package or version}],
                }
            ),
            encoding="utf-8",
        )
        (tmp_path / "dist").mkdir()
        built = [f"a_b-{version}-py3-none-any.whl", f"a_b-{version}.tar.gz"]
        for name in built if files is None else files:
            (tmp_path / "dist" / name).write_bytes(b"")
        return tmp_path

    return write


class TestVersionChecks:
    def test_the_real_release_files_are_read(self):
        assert all(release_checks.declared_versions().values())

    def test_the_tag_of_the_declared_version_passes(self, project):
        assert release_checks.tag_problem("v1.2.3", project()) is None

    @pytest.mark.parametrize("tag", ["1.2.3", "v1.2.30", "v1.2.3-rc1", "V1.2.3"])
    def test_a_mistyped_tag_fails(self, project, tag):
        assert (
            release_checks.tag_problem(tag, project())
            == f"the tag {tag!r} does not name the declared version 'v1.2.3'"
        )

    @pytest.mark.parametrize("place", ["init", "server", "package"])
    def test_one_release_file_that_disagrees_fails(self, project, place):
        problem = release_checks.tag_problem("v1.2.3", project(**{place: "9.9.9"}))
        assert problem is not None and "declare different versions" in problem

    def test_a_development_version_passes_whatever_server_json_names(self, project):
        root = project("1.3.0.dev0", server="1.2.3", package="1.2.3")
        assert release_checks.dev_problem(root) is None

    @pytest.mark.parametrize("version", ["1.2.3", "1.2.3rc1", "1.2.3.dev", "1.dev0.3"])
    def test_a_rehearsal_refuses_a_version_without_dev(self, project, version):
        assert (
            release_checks.dev_problem(project(version))
            == f"{version!r} is not a development version (.devN)"
        )

    def test_a_rehearsal_refuses_package_files_that_disagree(self, project):
        problem = release_checks.dev_problem(project("1.3.0.dev0", init="1.3.0.dev1"))
        assert problem is not None and "declare different versions" in problem

    def test_the_two_built_files_pass_and_hidden_files_do_not_count(self, project):
        root = project()
        (root / "dist" / ".gitignore").write_text("*", encoding="utf-8")
        assert release_checks.files_problem(root / "dist", root) is None

    @pytest.mark.parametrize(
        "files",
        [
            [],
            ["a_b-1.2.3.tar.gz"],
            ["a_b-1.2.4-py3-none-any.whl", "a_b-1.2.3.tar.gz"],
            ["a_b-1.2.3-py3-none-any.whl", "a_b-1.2.3.tar.gz", "a_b-1.2.2.tar.gz"],
        ],
        ids=["none", "no-wheel", "wrong-version", "extra-file"],
    )
    def test_other_built_files_fail(self, project, files):
        root = project(files=files)
        problem = release_checks.files_problem(root / "dist", root)
        assert problem is not None and f"holds {sorted(files)}, expected" in problem

    @pytest.mark.parametrize(
        "version, args, code",
        [
            ("1.2.3", ["tag", "v1.2.3"], 0),
            ("1.2.3", ["tag", "v1.2.4"], 1),
            ("1.3.0.dev0", ["dev"], 0),
            ("1.2.3", ["dev"], 1),
            ("1.2.3", ["other"], 2),
        ],
    )
    def test_the_command_line(self, project, monkeypatch, version, args, code):
        root = project(version)
        for name in ("tag_problem", "dev_problem", "files_problem"):
            check = getattr(release_checks, name)
            monkeypatch.setattr(
                release_checks, name, lambda *a, check=check: check(*a, root)
            )
        assert release_checks.main([*args, str(root / "dist")]) == code
        (root / "dist" / "stray.whl").write_bytes(b"")
        assert release_checks.main([*args, str(root / "dist")]) == (code or 1)


def parts(workflow):
    """The workflow's top level and its jobs, without display names and action
    versions."""

    def step(item):
        kept = {key: value for key, value in item.items() if key != "name"}
        return {**kept, "uses": kept["uses"].split("@")[0]} if "uses" in kept else kept

    # YAML 1.1 reads the bare key "on" as True.
    top = {"on" if key is True else key: value for key, value in workflow.items()}
    found = {}
    for job_id, job in top.pop("jobs").items():
        found[job_id] = {key: value for key, value in job.items() if key != "name"}
        if "steps" in job:
            found[job_id]["steps"] = [step(item) for item in job["steps"]]
    return {"top level": top, **found}


def changed(name, workflow):
    """The parts of *workflow* that are not exactly as expected."""
    found, expected = parts(workflow), EXPECTED[name]
    return sorted(
        part for part in {*found, *expected} if found.get(part) != expected.get(part)
    )


def edited(name, old, new):
    """A parsed copy of a real workflow after one text edit that matches once."""
    text = (WORKFLOWS_DIR / name).read_text(encoding="utf-8")
    assert text.count(old) == 1, (text.count(old), old)
    return yaml.safe_load(text.replace(old, new))


@pytest.mark.parametrize("name", [PUBLISH, REHEARSAL])
def test_the_workflow_runs_exactly_the_expected_jobs(name):
    assert changed(name, load_workflows()[name]) == []


def test_no_workflow_follows_the_rehearsal():
    """The MCP Registry workflow starts after runs of the release workflow only."""
    followed = {
        name: parts(workflow)["top level"]["on"]["workflow_run"]["workflows"]
        for name, workflow in load_workflows().items()
        if "workflow_run" in (parts(workflow)["top level"]["on"] or {})
    }
    assert followed == {"publish-mcp.yml": ["Publish to PyPI"]}


INSTALL = "run: pip install build\n"
MAIN_ONLY = "    if: github.ref == 'refs/heads/main'\n"
TARGET = "          repository-url: https://test.pypi.org/legacy/\n"
CHECKSUM = '          echo "$MCP_PUBLISHER_SHA256'
NEXT_JOB = "  smoke:\n"


@pytest.mark.parametrize(
    "name, old, new, part",
    [
        # The rehearsal and PyPI
        (REHEARSAL, TARGET, "          verbose: true\n", "publish-testpypi"),
        (
            REHEARSAL,
            "//test.pypi.org/legacy",
            "//upload.pypi.org/legacy",
            "publish-testpypi",
        ),
        (REHEARSAL, "      name: testpypi\n", "      name: pypi\n", "publish-testpypi"),
        (
            REHEARSAL,
            TARGET,
            TARGET + "      - run: uv --quiet publish\n",
            "publish-testpypi",
        ),
        (
            REHEARSAL,
            "needs: [build, smoke]\n",
            "needs: [build, smoke]\n    if: always()\n",
            "publish-testpypi",
        ),
        (REHEARSAL, "needs: [build, smoke]\n", "needs: build\n", "publish-testpypi"),
        (
            REHEARSAL,
            NEXT_JOB,
            "  more:\n    uses: ./.github/workflows/publish.yml\n" + NEXT_JOB,
            "more",
        ),
        (REHEARSAL, DEV_CHECK, "python --version", "build"),
        (REHEARSAL, DEV_CHECK, DEV_CHECK + " || true", "build"),
        (REHEARSAL, MAIN_ONLY, "", "build"),
        (
            REHEARSAL,
            "  workflow_dispatch:\n",
            "  workflow_dispatch:\n  push:\n",
            "top level",
        ),
        # The rehearsal and the MCP Registry
        (
            REHEARSAL,
            "name: Rehearse a release on TestPyPI",
            "name: Publish to PyPI",
            "top level",
        ),
        (REHEARSAL, INSTALL, "run: ./mcp-publisher publish\n", "build"),
        # The release
        (PUBLISH, TAG_CHECK, "python --version", "build"),
        (PUBLISH, "smoke, registry-check]", "smoke]", "publish-testpypi"),
        (PUBLISH, "build, smoke, registry", "build, registry", "publish-testpypi"),
        (PUBLISH, TARGET, "", "publish-testpypi"),
        (PUBLISH, "    needs: publish-testpypi\n", "", "publish-pypi"),
        (
            PUBLISH,
            "    needs: publish-testpypi\n",
            "    needs: publish-testpypi\n    if: always()\n",
            "publish-pypi",
        ),
        (
            PUBLISH,
            NEXT_JOB,
            "  more:\n    steps:\n      - run: twine upload dist/*\n" + NEXT_JOB,
            "more",
        ),
        (PUBLISH, "on:\n", "on:\n  workflow_dispatch:\n", "top level"),
        # The registry check
        (
            PUBLISH,
            "    timeout-minutes: 10\n",
            "    timeout-minutes: 10\n    permissions: write-all\n",
            "registry-check",
        ),
        (
            PUBLISH,
            "persist-credentials: false",
            "persist-credentials: true",
            "registry-check",
        ),
        (PUBLISH, CHECKSUM, CHECKSUM.replace("echo", "# echo"), "registry-check"),
        (
            PUBLISH,
            "        env:\n",
            "        shell: bash {0}\n        env:\n",
            "registry-check",
        ),
        (PUBLISH, "VERSION: v1.8.23", "VERSION: latest", "registry-check"),
        (PUBLISH, "validate server.json'", "publish'", "registry-check"),
    ],
)
def test_a_way_around_a_check_is_found(name, old, new, part):
    assert changed(name, edited(name, old, new)) == [part]
