"""The two checks the 0.13 release workflow runs before anything is uploaded."""

import json
import shutil
from pathlib import Path

import pytest

from predictive_maintenance_mcp.mcp_tools import _call_origin, acquisition_tools
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository
from tools import release_checks

REPO_ROOT = Path(__file__).resolve().parent.parent


def _declared() -> str:
    versions = set(release_checks.declared_versions().values())
    assert len(versions) == 1, versions
    return versions.pop()


class TestTagCheck:
    def test_the_tag_of_the_declared_version_passes(self):
        assert release_checks.tag_problem(f"v{_declared()}") is None

    @pytest.mark.parametrize(
        "make_tag",
        [
            lambda v: v,
            lambda v: f"v{v}0",
            lambda v: f"v{v}-rc1",
            lambda v: f"V{v}",
            lambda v: "v0.0.0",
        ],
        ids=["no-v", "extra-digit", "suffix", "capital-v", "other-version"],
    )
    def test_a_mistyped_tag_fails(self, make_tag):
        problem = release_checks.tag_problem(make_tag(_declared()))
        assert problem is not None and "does not name the declared version" in problem

    def test_release_files_that_disagree_fail(self, tmp_path):
        for name in ("pyproject.toml", "server.json"):
            shutil.copy(REPO_ROOT / name, tmp_path / name)
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "__init__.py").write_text(
            '__version__ = "9.9.9"\n', encoding="utf-8"
        )
        problem = release_checks.tag_problem(f"v{_declared()}", tmp_path)
        assert problem is not None and "different versions" in problem

    def test_every_declared_place_is_read(self, tmp_path):
        for name in ("pyproject.toml", "src/__init__.py"):
            (tmp_path / name).parent.mkdir(exist_ok=True)
            shutil.copy(REPO_ROOT / name, tmp_path / name)
        server = json.loads((REPO_ROOT / "server.json").read_text(encoding="utf-8"))
        server["packages"][0]["version"] = "9.9.9"
        (tmp_path / "server.json").write_text(json.dumps(server), encoding="utf-8")
        assert release_checks.tag_problem(f"v{_declared()}", tmp_path) is not None

    def test_the_cli_exit_codes(self, capsys):
        assert release_checks.main(["tag", f"v{_declared()}"]) == 0
        assert release_checks.main(["tag", "v0.0.0"]) == 1
        assert "error:" in capsys.readouterr().err
        assert release_checks.main([]) == 2


class TestRefusalProbe:
    @pytest.fixture
    def store(self):
        repository = get_repository()
        repository.clear_all()
        yield repository
        repository.clear_all()

    def test_a_network_caller_is_refused(self, sandbox_data_dir, store):
        assert release_checks.refusal_problem(sandbox_data_dir) is None
        assert store.list_signals() == []

    def test_the_recorded_transport_is_restored(self, sandbox_data_dir, store):
        release_checks.refusal_problem(sandbox_data_dir)
        assert _call_origin._SERVER == {"transport": None, "host": None}

    def test_the_probe_fails_when_the_load_gate_is_gone(
        self, sandbox_data_dir, store, monkeypatch
    ):
        monkeypatch.setattr(
            acquisition_tools, "_refuse_network_file_access", lambda ctx, path: None
        )
        assert (
            release_checks.refusal_problem(sandbox_data_dir)
            == "a network caller loaded a signal file"
        )

    def test_the_probe_fails_when_the_refusal_names_something_else(
        self, sandbox_data_dir, store, monkeypatch
    ):
        def other(ctx, path):
            raise ValueError("something else")

        monkeypatch.setattr(acquisition_tools, "_refuse_network_file_access", other)
        problem = release_checks.refusal_problem(sandbox_data_dir)
        assert problem is not None and "another message" in problem
