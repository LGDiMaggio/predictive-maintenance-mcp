"""Command line of the Paderborn group: the stages and their messages.

The stages themselves are replaced; they have tests of their own.
"""

import pytest

from benchmarks.paderborn import __main__ as command_line
from benchmarks.paderborn.records import ops_view


@pytest.fixture
def calls(monkeypatch):
    """Replace the stages and record how they were called."""
    seen = []

    def stage(name, result):
        def run(records, **options):
            assert tuple(records) == ops_view()
            seen.append((name, options))
            return result

        return run

    monkeypatch.setattr(command_line, "ensure_cached", stage("download", ["a", "b"]))
    monkeypatch.setattr(command_line, "import_records", stage("import", 88))
    monkeypatch.setattr(command_line, "freeze_checksums", stage("freeze", ["pu_001"]))
    return seen


@pytest.mark.parametrize(
    ("argv", "call", "message"),
    [
        (["download"], ("download", {}), "Cache verified for 2 recording(s)."),
        (["import"], ("import", {"overwrite": False}), "Imported 88 recording(s)"),
        (["import", "--overwrite"], ("import", {"overwrite": True}), "Imported 88"),
        (["freeze"], ("freeze", {"force": False}), "87 identical to their pins, 1 "),
        (["freeze", "--force"], ("freeze", {"force": True}), "1 pinned anew"),
    ],
    ids=lambda value: " ".join(value) if isinstance(value, list) else "",
)
def test_a_stage_reports_what_it_did(calls, capsys, argv, call, message):
    assert command_line.main(argv) == 0
    assert calls == [call]
    assert message in capsys.readouterr().out


def test_a_refusal_is_a_message_and_exit_code_2(monkeypatch, capsys):
    def refuse(records):
        raise ValueError("no pin — restore it from git")

    monkeypatch.setattr(command_line, "ensure_cached", refuse)
    assert command_line.main(["download"]) == 2
    assert capsys.readouterr().err == "error: no pin — restore it from git\n"


def test_a_stage_is_required():
    with pytest.raises(SystemExit):
        command_line.main([])
