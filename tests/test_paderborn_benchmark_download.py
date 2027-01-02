"""Paderborn downloader: byte ranges, two pins, the external unpacker.

No network and no real data: a published archive is built in memory from
stored RAR 4 blocks, and the fetch seam cuts byte ranges out of it. Every
refusal also checks that the cache holds no unverified file.
"""

import contextlib
import json
import sys

import pytest

from _paderborn_recordings import mat_file, ops_record, rar4_block
from benchmarks.paderborn import download
from benchmarks.paderborn.records import location_view, ops_view

MEMBERS = {
    "pu_001": ("KA04.rar", "KA04/N15_M07_F10_KA04_1.mat"),
    "pu_002": ("K001.rar", "K001/N15_M07_F10_K001_1.mat"),
}
RECORDS = (ops_record(1), ops_record(2))


class Published:
    """Two published archives with one recording between two others each."""

    def __init__(self):
        self.content, self.blocks, self.archives = {}, {}, {}
        self.locations = {}
        for number, (opaque_id, (archive, member)) in enumerate(MEMBERS.items()):
            content = mat_file([float(number), 1.0, 2.0])
            before = download.RAR_START + rar4_block("a.mat", b"other recording")
            block = rar4_block(member, content)
            self.content[opaque_id] = content
            self.blocks[opaque_id] = block
            self.archives[archive] = before + block + rar4_block("z.mat", b"another")
            self.locations[opaque_id] = {
                "archive": archive,
                "member": member,
                "offset": len(before),
                "length": len(block),
            }
        self.requests = []

    def fetch(self, url, offset, length):
        self.requests.append(url)
        return self.archives[url.rsplit("/", 1)[1]][offset : offset + length]


def unpack_stored(path):
    """Read a stored one-file archive: the content follows the file header."""
    data = path.read_bytes()
    assert data.startswith(download.RAR_START)
    header = len(download.RAR_START)
    size = int.from_bytes(data[header + 5 : header + 7], "little")
    return data[header + size :]


@pytest.fixture
def published(tmp_path):
    source = Published()
    source.locations_path = tmp_path / "locations.json"
    source.locations_path.write_text(json.dumps(source.locations), encoding="utf-8")
    source.pins_path = tmp_path / "checksums.json"
    source.cache = tmp_path / "cache"
    source.seams = {
        "cache_dir": source.cache,
        "checksums_path": source.pins_path,
        "locations_path": source.locations_path,
        "fetch": source.fetch,
        "unpacker": unpack_stored,
    }
    return source


@pytest.fixture
def pinned(published):
    """The published archives with their pins, and an empty cache."""
    download.freeze_checksums(RECORDS, **published.seams)
    published.requests.clear()
    return published


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(download.time, "sleep", lambda seconds: None)


def _cached(published):
    return sorted(path.name for path in published.cache.iterdir())


class TestEnsureCached:
    def test_only_the_recording_is_fetched_and_stored_unpacked(self, pinned):
        paths = download.ensure_cached(RECORDS, **pinned.seams)
        assert [path.read_bytes() for path in paths] == list(pinned.content.values())
        assert _cached(pinned) == ["pu_001.mat", "pu_002.mat"]
        assert len(pinned.requests) == 2

    def test_a_verified_file_is_not_fetched_again(self, pinned):
        download.ensure_cached(RECORDS, **pinned.seams)
        pinned.requests.clear()
        download.ensure_cached(RECORDS, **pinned.seams)
        assert pinned.requests == []

    def test_a_changed_cache_file_is_replaced(self, pinned):
        first, _ = download.ensure_cached(RECORDS, **pinned.seams)
        first.write_bytes(b"tampered")
        download.ensure_cached(RECORDS, **pinned.seams)
        assert first.read_bytes() == pinned.content["pu_001"]

    def test_only_the_server_of_the_university_is_asked(self, pinned):
        download.ensure_cached(RECORDS, **pinned.seams)
        assert pinned.requests == [
            f"https://groups.uni-paderborn.de/kat/BearingDataCenter/{archive}"
            for archive, _ in MEMBERS.values()
        ]

    def test_an_altered_download_never_reaches_the_unpacker(self, pinned):
        def altered(url, offset, length):
            return pinned.fetch(url, offset, length)[:-1] + b"X"

        def unpacker(path):
            raise AssertionError("unverified bytes were unpacked")

        seams = {**pinned.seams, "fetch": altered, "unpacker": unpacker}
        with pytest.raises(ValueError, match="packed recording of record 'pu_001'"):
            download.ensure_cached(RECORDS, **seams)
        assert _cached(pinned) == []

    def test_a_wrong_unpacking_result_is_not_stored(self, pinned):
        seams = {**pinned.seams, "unpacker": lambda path: b"not the recording"}
        with pytest.raises(ValueError, match="unpacked recording of record 'pu_001'"):
            download.ensure_cached(RECORDS, **seams)
        assert _cached(pinned) == []

    def test_a_record_without_a_pin_is_refused(self, published):
        with pytest.raises(ValueError, match="no entry in"):
            download.ensure_cached(RECORDS, **published.seams)
        assert published.requests == []


class TestFetching:
    def test_transient_failures_and_short_reads_are_retried(self, pinned):
        answers = [OSError("reset"), b"short"]

        def flaky(url, offset, length):
            if not answers:
                return pinned.fetch(url, offset, length)
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        download.ensure_cached(RECORDS, **{**pinned.seams, "fetch": flaky})
        assert _cached(pinned) == ["pu_001.mat", "pu_002.mat"]

    def test_a_server_that_is_down_is_named_and_nothing_is_stored(self, pinned):
        def down(url, offset, length):
            raise OSError("HTTP Error 503: Service Unavailable")

        with pytest.raises(ValueError, match="uni-paderborn.*3 attempts.*503"):
            download.ensure_cached(RECORDS, **{**pinned.seams, "fetch": down})
        assert _cached(pinned) == []

    @pytest.mark.parametrize("status", [206, 200])
    def test_default_fetch_asks_for_the_byte_range(self, monkeypatch, status):
        """And refuses a server that answers with the whole archive."""
        requests = []

        class Response(contextlib.nullcontext):
            def __enter__(self):
                return self

            def read(self, amount):
                return b"x" * amount

        class Opener:
            def open(self, request, timeout):
                requests.append(request)
                response = Response()
                response.status = status
                return response

        monkeypatch.setattr(download, "build_https_opener", Opener)
        if status == 206:
            assert download._fetch_range("https://a.test/b", 100, 50) == b"x" * 50
        else:
            with pytest.raises(ValueError, match="instead of 206"):
                download._fetch_range("https://a.test/b", 100, 50)
        assert requests[0].get_header("Range") == "bytes=100-149"


class TestUnpack:
    #: A stand-in program: prints what follows the first 20 bytes of the file.
    WORKS = (
        sys.executable,
        "-c",
        "import sys; d = open(sys.argv[1], 'rb').read(); sys.stdout.buffer.write(d[20:])",
    )
    FAILS = (sys.executable, "-c", "raise SystemExit(2)")
    SILENT = (sys.executable, "-c", "pass")

    @pytest.fixture
    def archive(self, tmp_path):
        path = tmp_path / "one.rar"
        path.write_bytes(download.RAR_START + b"content\r\n\x1a\x00")
        return path

    def test_the_first_program_that_works_is_used(self, monkeypatch, archive):
        programs = (("no-such-program",), self.FAILS, self.SILENT, self.WORKS)
        monkeypatch.setattr(download, "UNPACKERS", programs)
        assert download.unpack(archive) == b"content\r\n\x1a\x00"

    def test_without_a_program_the_error_says_what_to_install(
        self, monkeypatch, archive
    ):
        monkeypatch.setattr(download, "UNPACKERS", (("no-such-program", "x"),))
        with pytest.raises(ValueError, match="none found.*no-such-program"):
            download.unpack(archive)

    def test_an_installed_program_reads_a_real_rar4_archive(self, tmp_path):
        """Runs where a suitable program is installed (macOS and Windows have
        one); elsewhere it is skipped, visibly."""
        content = mat_file([0.0, 1.0, 2.0])
        path = tmp_path / "pu_001.rar"
        path.write_bytes(download.RAR_START + rar4_block("KA04/a.mat", content))
        try:
            unpacked = download.unpack(path)
        except ValueError as exc:
            pytest.skip(str(exc))
        assert unpacked == content


class TestFreeze:
    def test_new_records_are_pinned(self, published):
        assert download.freeze_checksums(RECORDS, **published.seams) == [
            "pu_001",
            "pu_002",
        ]
        table = json.loads(published.pins_path.read_text(encoding="utf-8"))
        block = published.blocks["pu_001"]
        assert table["pu_001"]["packed"]["bytes"] == 20 + len(block)
        assert table["pu_001"]["mat"]["bytes"] == len(published.content["pu_001"])

    def test_an_unchanged_source_changes_nothing(self, pinned):
        """The check that the server still has the pinned files."""
        before = pinned.pins_path.read_bytes()
        assert download.freeze_checksums(RECORDS, **pinned.seams) == []
        assert pinned.pins_path.read_bytes() == before
        assert len(pinned.requests) == 2, "both recordings must be fetched again"

    def test_every_difference_is_named_and_nothing_is_written(self, pinned):
        before = pinned.pins_path.read_bytes()

        def altered(url, offset, length):
            return pinned.fetch(url, offset, length)[:-1] + b"X"

        def unpacker(path):
            raise AssertionError("a file that is not the pinned one was unpacked")

        seams = {**pinned.seams, "fetch": altered, "unpacker": unpacker}
        with pytest.raises(ValueError, match="2 record.*pu_001.*pu_002.*--force"):
            download.freeze_checksums(RECORDS, **seams)
        assert pinned.pins_path.read_bytes() == before

    def test_a_different_unpacking_result_is_a_difference(self, pinned):
        seams = {**pinned.seams, "unpacker": lambda path: b"something else"}
        with pytest.raises(ValueError, match="2 record"):
            download.freeze_checksums(RECORDS, **seams)

    def test_force_overwrites_only_the_given_records(self, pinned):
        before = json.loads(pinned.pins_path.read_text(encoding="utf-8"))
        seams = {**pinned.seams, "unpacker": lambda path: b"something else"}
        assert download.freeze_checksums(RECORDS[:1], force=True, **seams) == ["pu_001"]
        after = json.loads(pinned.pins_path.read_text(encoding="utf-8"))
        assert after["pu_001"] != before["pu_001"]
        assert after["pu_002"] == before["pu_002"]


class TestCommittedTables:
    def test_every_record_has_a_location_and_two_pins(self):
        pins = download._load_pins(download.CHECKSUMS_PATH)
        locations = location_view()
        ids = [record.opaque_id for record in ops_view()]
        assert sorted(pins) == sorted(locations) == sorted(ids)
        for opaque_id in ids:
            expected = len(download.RAR_START) + locations[opaque_id].length
            assert pins[opaque_id].packed.bytes == expected
