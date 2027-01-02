"""Importer of the Paderborn group: cached ``.mat`` to opaque signals.

Synthetic recordings only. The blindness test has a red counterpart: the same
check finds the bearing code when an importer passes it on.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from _paderborn_recordings import BEARING_CODE, FS, mat_file, ops_record
from benchmarks.paderborn import importer
from benchmarks.paderborn.importer import import_records
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository

SAMPLES = np.arange(64, dtype=np.float64)


@pytest.fixture(autouse=True)
def repo():
    """The process repository, empty before and after every test."""
    repository = get_repository()
    repository.clear_all()
    yield repository
    repository.clear_all()


@pytest.fixture
def folders(tmp_path: Path) -> dict:
    """The cache and the signal folder; the importer creates the second."""
    (tmp_path / "cache").mkdir()
    return {"cache_dir": tmp_path / "cache", "signals_dir": tmp_path / "signals"}


def cache(folders: dict, content: bytes, number: int = 1) -> None:
    """Put a ``.mat`` file into the cache, as the downloader names it."""
    (folders["cache_dir"] / ops_record(number).cache_filename).write_bytes(content)


def everything_visible(repo, signals_dir: Path) -> str:
    """All text a caller of the server can see about the imported signals."""
    files = sorted(signals_dir.iterdir())
    companions = [path for path in files if path.suffix == ".json"]
    return "\n".join(
        [path.name for path in files]
        + [path.read_text("utf-8") for path in companions]
        + [str(repo.list_signals()), str(repo.get_signal_info("pu_001"))]
    )


class TestImport:
    def test_the_declared_channel_is_stored_unchanged(self, folders, repo):
        """The file has a force channel first, so position is not enough."""
        cache(folders, mat_file(SAMPLES))
        assert import_records([ops_record()], **folders) == 1
        stored = np.asarray(repo.get_signal("pu_001"))
        assert stored.dtype == np.float64
        np.testing.assert_array_equal(stored, SAMPLES)
        np.testing.assert_array_equal(
            np.load(folders["signals_dir"] / "pu_001.npy"), SAMPLES
        )

    def test_the_companion_holds_the_sampling_rate_and_nothing_else(
        self, folders, repo
    ):
        cache(folders, mat_file(SAMPLES))
        import_records([ops_record()], **folders)
        companion = folders["signals_dir"] / "pu_001_metadata.json"
        assert json.loads(companion.read_text("utf-8")) == {"sampling_rate": FS}
        info = repo.get_signal_info("pu_001")
        assert info["sampling_rate"] == FS
        assert info["signal_unit"] is None

    @pytest.mark.parametrize("count", [100, 113])
    def test_time_stamps_neither_cut_samples_nor_set_the_rate(
        self, folders, repo, count
    ):
        """The synthetic stamps cover 1 s, whatever the number of samples."""
        cache(folders, mat_file(np.ones(count)))
        import_records([ops_record()], **folders)
        info = repo.get_signal_info("pu_001")
        assert (info["num_samples"], info["sampling_rate"]) == (count, FS)

    def test_an_imported_signal_is_replaced_only_on_request(self, folders, repo):
        cache(folders, mat_file(SAMPLES))
        import_records([ops_record()], **folders)
        cache(folders, mat_file(SAMPLES + 1.0))
        with pytest.raises(ValueError, match="already imported"):
            import_records([ops_record()], **folders)
        np.testing.assert_array_equal(repo.get_signal("pu_001"), SAMPLES)
        import_records([ops_record()], overwrite=True, **folders)
        np.testing.assert_array_equal(repo.get_signal("pu_001"), SAMPLES + 1.0)


class TestBlindness:
    def test_the_bearing_code_stays_in_the_mat_file(self, folders, repo):
        content = mat_file(SAMPLES, variable="N15_M07_F10_KA04_1")
        assert b"KA04" in content
        cache(folders, content)
        import_records([ops_record()], **folders)
        assert not BEARING_CODE.search(everything_visible(repo, folders["signals_dir"]))

    def test_red_when_the_companion_carries_the_variable_name(
        self, folders, repo, monkeypatch
    ):
        """An importer that passes the name on is found by the check above."""
        write = importer._atomic_write_json

        def leaking_write(path, data):
            write(path, {**data, "source": "N15_M07_F10_KA04_1"})

        monkeypatch.setattr(importer, "_atomic_write_json", leaking_write)
        cache(folders, mat_file(SAMPLES))
        import_records([ops_record()], **folders)
        assert BEARING_CODE.search(everything_visible(repo, folders["signals_dir"]))


class TestRefusals:
    """Nothing is written and nothing is loaded when a file cannot be used."""

    @pytest.mark.parametrize(
        ("content", "message"),
        [
            (None, "run .python -m benchmarks.paderborn download. first"),
            (b"no mat file", "exactly one channel"),
            (mat_file(None), "exactly one channel"),
            (mat_file(SAMPLES, more={"other": np.ones(3)}), "exactly one channel"),
            (mat_file(np.array([])), "non-empty vector"),
            (mat_file(np.array([1.0, np.nan])), "finite numbers"),
            (mat_file(np.ones((4, 4))), "vector"),
        ],
        ids=["missing", "garbage", "no channel", "two variables"]
        + ["empty", "nan", "matrix"],
    )
    def test_unusable_file(self, folders, repo, content, message):
        if content is not None:
            cache(folders, content)
        with pytest.raises(ValueError, match=message) as refusal:
            import_records([ops_record()], **folders)
        assert "pu_001" in str(refusal.value)
        assert not folders["signals_dir"].exists()
        assert repo.signal_count == 0

    def test_two_channels_of_the_declared_name(self, folders):
        """The name of the second channel is overwritten in the file."""
        content = mat_file(SAMPLES).replace(b"vibration_1", b"force".ljust(11, b"\0"))
        cache(folders, content)
        record = ops_record().model_copy(update={"channel": "force"})
        with pytest.raises(ValueError, match="exactly one channel"):
            import_records([record], **folders)
        assert not folders["signals_dir"].exists()

    def test_a_companion_that_is_not_read_is_reported(self, folders, repo, monkeypatch):
        monkeypatch.setattr(importer, "_atomic_write_json", lambda path, data: None)
        cache(folders, mat_file(SAMPLES))
        with pytest.raises(ValueError, match="was not read"):
            import_records([ops_record()], **folders)
