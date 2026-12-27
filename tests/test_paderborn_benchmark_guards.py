"""Blindness guards of the Paderborn group.

No module of the group names a label accessor, and none but the downloader an
archive position (an archive name is a bearing code). Every guard has a test
in which a leak turns it red.

Two more guards are tested beside the code they watch: the ops table refuses
every field and text that could carry a label
(``test_paderborn_benchmark_records.py``), and the bearing code in the MATLAB
variable name does not get past the importer
(``test_paderborn_benchmark_import.py``).
"""

from pathlib import Path

import pytest

from benchmarks.paderborn import importer

PACKAGE_DIR = Path(importer.__file__).resolve().parent

#: Every way to reach the labels, and every way to reach the archive names.
LABEL_ACCESS = (
    "label_view",
    "labels.json",
    "LABELS_PATH",
    "BearingLabel",
    "LabeledRecord",
)
LOCATION_ACCESS = ("location_view", "locations.json", "LOCATIONS_PATH", "Location")

#: Which of them each module must not name.
BLIND_MODULES = {
    "__init__.py": LABEL_ACCESS + LOCATION_ACCESS,
    "__main__.py": LABEL_ACCESS + LOCATION_ACCESS,
    "importer.py": LABEL_ACCESS + LOCATION_ACCESS,
    "download.py": LABEL_ACCESS,
}


def source(name: str) -> str:
    return (PACKAGE_DIR / name).read_text(encoding="utf-8")


def named_in(text: str, accessors: tuple) -> list:
    """The accessors that *text* names."""
    return [name for name in accessors if name in text]


class TestStaticScan:
    @pytest.mark.parametrize("module", sorted(BLIND_MODULES))
    def test_a_blind_module_names_no_accessor(self, module):
        assert named_in(source(module), BLIND_MODULES[module]) == []

    def test_every_module_is_scanned_or_allowed(self):
        """A module added later, the scorer among them, has to be listed."""
        modules = {path.name for path in PACKAGE_DIR.glob("*.py")}
        assert modules == {*BLIND_MODULES, "records.py"}

    def test_the_accessors_exist_where_they_belong(self):
        """After a renaming the scan would find nothing and stay green."""
        assert named_in(source("records.py"), LABEL_ACCESS) == list(LABEL_ACCESS)
        assert named_in(source("records.py"), LOCATION_ACCESS) == list(LOCATION_ACCESS)
        assert "location_view" in source("download.py")

    @pytest.mark.parametrize(
        ("leak", "found"),
        [
            ("from benchmarks.paderborn.records import label_view", "label_view"),
            ('open(folder / "labels.json")', "labels.json"),
            ("records.LABELS_PATH.read_text()", "LABELS_PATH"),
            ("archive = location_view()[opaque_id].archive", "location_view"),
        ],
    )
    def test_red_when_the_importer_reads_a_label(self, leak, found):
        leaking = source("importer.py") + leak
        assert named_in(leaking, BLIND_MODULES["importer.py"]) == [found]
