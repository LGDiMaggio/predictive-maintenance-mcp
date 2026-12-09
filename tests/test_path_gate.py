"""The lexical path gate in front of a network caller's signal loads.

``gate_import_path`` is pure string work: a path that would make the host
contact the network or a device is refused before any operating-system call,
then the normalized path must lie under one of the allowed roots.
"""

import contextlib
import os
import time
from pathlib import Path

import pytest

from predictive_maintenance_mcp import path_safety

WIN_ROOT = "C:\\pmm\\data"
POSIX_ROOT = "/srv/pmm/data"


@pytest.fixture
def no_filesystem_calls(monkeypatch):
    """A context in which every call that could reach a disk, a share or a
    device records itself and fails; it yields the list of attempts.

    The traps are armed only inside the context: pytest itself reads source
    files when it reports a failure, and a trap still armed then would crash
    the run instead of failing the test.
    """
    attempted: list[str] = []

    def trap(name):
        def call(*args, **kwargs):
            attempted.append(name)
            raise AssertionError(f"{name} reached the operating system")

        return call

    @contextlib.contextmanager
    def armed():
        with monkeypatch.context() as patch:
            for name in ("stat", "lstat", "open", "scandir", "listdir", "readlink"):
                patch.setattr(os, name, trap(f"os.{name}"))
            patch.setattr(os.path, "realpath", trap("os.path.realpath"))
            patch.setattr(Path, "resolve", trap("Path.resolve"))
            patch.setattr(Path, "stat", trap("Path.stat"))
            yield attempted

    return armed


class TestImportPathGate:
    @pytest.mark.parametrize(
        "raw",
        [
            "\\\\server\\share\\x.csv",
            "//server/share/x.csv",
            "\\\\?\\C:\\pmm\\data\\x.csv",
            "\\\\?\\UNC\\server\\share\\x.csv",
            "\\\\.\\C:\\pmm\\data\\x.csv",
            "\\??\\C:\\pmm\\data\\x.csv",
            "C:\\pmm\\data\\x.csv:hidden",
            "C:\\pmm\\data\\x.csv::$DATA",
        ],
    )
    def test_network_device_and_stream_forms_make_no_os_call(
        self, raw, no_filesystem_calls
    ):
        start = time.perf_counter()
        with no_filesystem_calls() as attempted:
            with pytest.raises(path_safety.PathRefused) as caught:
                path_safety.gate_import_path(
                    raw, [WIN_ROOT], base=WIN_ROOT, windows=True
                )
        assert time.perf_counter() - start < 0.05
        assert caught.value.code == "unsafe_path"
        assert attempted == []

    @pytest.mark.parametrize(
        ("raw", "problem"),
        [
            ("C:\\pmm\\data\\x.csv.", "ends with a dot or a space"),
            ("C:\\pmm\\data\\x.csv ", "ends with a dot or a space"),
            ("C:\\pmm\\data\\NUL", "device name"),
            ("C:\\pmm\\data\\com1.csv", "device name"),
            ("C:\\pmm\\data\\CON .csv", "device name"),
            ("C:\\pmm\\data\\COM" + chr(0xB9) + ".csv", "device name"),
            ("C:\\pmm\\data\\conin$.csv", "device name"),
            ("C:x.csv", "drive-relative"),
            ("\\pmm\\data\\x.csv", "root-relative"),
            ("C:\\pmm\\data\\x" + chr(0x202E) + "vsc.csv", "invisible formatting"),
            ("C:\\pmm\\data\\x\n.csv", "control"),
            ("C:\\pmm\\data\\x?.csv", "reserves in names"),
            ('C:\\pmm\\data\\"x".csv', "reserves in names"),
            ("C:\\pmm\\data\\x|y.csv", "reserves in names"),
            ("C:\\pmm\\data\\" + "a" * 256 + ".csv", "over 255 characters"),
        ],
    )
    def test_windows_aliases_and_devices_are_refused(self, raw, problem):
        with pytest.raises(path_safety.PathRefused, match=problem) as caught:
            path_safety.gate_import_path(raw, [WIN_ROOT], base=WIN_ROOT, windows=True)
        assert caught.value.code == "unsafe_path"
        assert chr(0x202E) not in str(caught.value)

    @pytest.mark.parametrize(
        "raw",
        [
            "C:\\pmm\\data_evil\\x.csv",
            "C:\\pmm\\x.csv",
            "C:\\pmm\\data\\..\\x.csv",
            "D:\\pmm\\data\\x.csv",
        ],
    )
    def test_paths_outside_every_root_are_refused(self, raw):
        with pytest.raises(path_safety.PathRefused) as caught:
            path_safety.gate_import_path(raw, [WIN_ROOT], base=WIN_ROOT, windows=True)
        assert caught.value.code == "path_outside_roots"

    def test_windows_containment_ignores_letter_case_and_slash_direction(self):
        gated = path_safety.gate_import_path(
            "c:/PMM/Data/sub/x.CSV", [WIN_ROOT], base=WIN_ROOT, windows=True
        )
        assert gated.root == WIN_ROOT
        assert gated.relative == "sub\\x.CSV"

    def test_relative_paths_join_the_base_and_the_most_specific_root_wins(self):
        nested = WIN_ROOT + "\\plant"
        gated = path_safety.gate_import_path(
            "plant\\pump\\x.csv", [WIN_ROOT, nested], base=WIN_ROOT, windows=True
        )
        assert gated.path == "C:\\pmm\\data\\plant\\pump\\x.csv"
        assert gated.root == nested
        assert gated.relative == "pump\\x.csv"

    @pytest.mark.parametrize(
        ("raw", "code"),
        [
            ("//host/x.csv", "unsafe_path"),
            ("/srv/pmm/data/x.csv.", "unsafe_path"),
            ("/srv/pmm/data/aux.csv", "unsafe_path"),
            ("/srv/pmm/data/../../../etc/passwd.csv", "path_outside_roots"),
            ("/srv/pmm/data_evil/x.csv", "path_outside_roots"),
        ],
    )
    def test_posix_grammar(self, raw, code):
        with pytest.raises(path_safety.PathRefused) as caught:
            path_safety.gate_import_path(
                raw, [POSIX_ROOT], base=POSIX_ROOT, windows=False
            )
        assert caught.value.code == code

    def test_posix_allows_a_colon_and_a_relative_path(self):
        gated = path_safety.gate_import_path(
            "runs/12:30.csv", [POSIX_ROOT], base=POSIX_ROOT, windows=False
        )
        assert gated.path == "/srv/pmm/data/runs/12:30.csv"

    @pytest.mark.parametrize(
        ("raw", "base", "problem"),
        [
            ("1:\\pmm\\data\\x.csv", WIN_ROOT, "only a drive letter"),
            ("x.csv", None, "no base directory"),
            ("x.csv", "relative\\base", "absolute path"),
        ],
    )
    def test_drive_and_base_rules(self, raw, base, problem):
        with pytest.raises(path_safety.PathRefused, match=problem):
            path_safety.gate_import_path(raw, [WIN_ROOT], base=base, windows=True)

    @pytest.mark.parametrize("raw", [None, "", "   ", 5, "x" * 5000])
    def test_non_paths_are_refused(self, raw):
        with pytest.raises(path_safety.PathRefused) as caught:
            path_safety.gate_import_path(raw, [WIN_ROOT], base=WIN_ROOT, windows=True)
        assert caught.value.code == "unsafe_path"
