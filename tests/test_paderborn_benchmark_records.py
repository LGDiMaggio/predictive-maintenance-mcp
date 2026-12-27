"""Paderborn record tables: the stated selection rule, and who can read what.

The tables are derived again from the rule in
:mod:`benchmarks.paderborn.records`, so a record added, dropped or swapped by
hand fails here. The blindness part shows that a bearing code or a damage in
the ops table is refused, not just absent today.
"""

import json

import pytest

from _paderborn_recordings import BEARING_CODE
from benchmarks.paderborn import download, records

HEALTHY = ("K001", "K002", "K003", "K004", "K005", "K006")
REAL_DAMAGE = (
    *("KA04", "KA15", "KA16", "KA22", "KA30", "KB23", "KB24", "KB27"),
    *("KI04", "KI14", "KI16", "KI17", "KI18", "KI21"),
)
TRENCH = ("KA01", "KI01")
BOTH_RINGS = ("KB23", "KB24", "KB27", "KI04", "KI14")
CONDITION_RPM = {
    "N15_M07_F10": 1500,
    "N09_M07_F10": 900,
    "N15_M01_F10": 1500,
    "N15_M07_F04": 1500,
}

OPS_ENTRY = {
    "opaque_id": "pu_001",
    "channel": "vibration_1",
    "condition": "N15_M07_F10",
    "fs_hz": 64000,
    "nominal_rpm": 1500,
}


def _write(path, content):
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


class TestSelectionRule:
    def test_records_are_exactly_the_stated_selection(self):
        """All real-damage and healthy bearings, KA01 and KI01; four
        operating conditions; measurement 1."""
        expected = {
            f"{code}/{condition}_{code}_1.mat"
            for code in (*HEALTHY, *REAL_DAMAGE, *TRENCH)
            for condition in CONDITION_RPM
        }
        locations = records.location_view()
        assert {location.member for location in locations.values()} == expected
        assert len(locations) == len(expected) == 88

    def test_the_three_tables_describe_the_same_recordings(self):
        locations = records.location_view()
        labeled = records.label_view()
        assert {record.ops.opaque_id for record in labeled} == set(locations)
        for record in labeled:
            location = locations[record.ops.opaque_id]
            assert location.archive == f"{record.bearing}.rar"
            assert location.member == (
                f"{record.bearing}/{record.ops.condition}_{record.bearing}_1.mat"
            )

    def test_ops_values_are_the_documented_ones(self):
        for record in records.ops_view():
            assert record.fs_hz == 64000
            assert record.nominal_rpm == CONDITION_RPM[record.condition]

    def test_opaque_ids_are_numbered_by_checksum(self):
        """The order carries no information about the damage."""
        ids = [record.opaque_id for record in records.ops_view()]
        assert ids == [f"pu_{number:03d}" for number in range(1, 89)]
        pins = download._load_pins(download.CHECKSUMS_PATH)
        checksums = [pins[opaque_id].mat.sha256 for opaque_id in ids]
        assert checksums == sorted(checksums)

    def test_labels_agree_with_the_bearing_code(self):
        """The code names the ring of the main damage, or both."""
        for record in records.label_view():
            code, rings = record.bearing, record.label.damaged_rings
            if code.startswith("K0"):
                assert rings == ()
            elif code.startswith("KB"):
                assert set(rings) == {"outer", "inner"}
            else:
                assert rings[0] == {"KA": "outer", "KI": "inner"}[code[:2]]

    def test_strata(self):
        by_stratum = {stratum: set() for stratum in records.STRATA}
        for record in records.label_view():
            by_stratum[record.stratum].add(record.bearing)
        assert by_stratum == {
            "real_one_ring": set(REAL_DAMAGE) - set(BOTH_RINGS),
            "real_both_rings": set(BOTH_RINGS),
            "artificial": set(TRENCH),
            "healthy": set(HEALTHY),
        }

    def test_the_paper_names_one_ring_less_for_two_bearings(self):
        """Table 5 lists KI04 and KI14 under the inner ring only. With its
        labels both count as damaged on one ring; nothing else changes."""
        labeled = records.label_view()
        differing = {
            record.bearing: record.label.paper_rings
            for record in labeled
            if set(record.label.paper_rings) != set(record.label.damaged_rings)
        }
        assert differing == {"KI04": ("inner",), "KI14": ("inner",)}
        for record in labeled:
            if record.bearing in differing:
                assert record.stratum == "real_both_rings"
                assert record.paper_stratum == "real_one_ring"
            else:
                assert record.paper_stratum == record.stratum

    def test_repeated_damage_on_one_ring_is_one_damaged_ring(self):
        labels = {record.bearing: record.label for record in records.label_view()}
        assert len(labels["KA16"].damages) == 2
        assert labels["KA16"].damaged_rings == ("outer",)


class TestOpsTableIsBlind:
    def test_no_bearing_code_in_the_committed_table(self):
        text = records.RECORDS_OPS_PATH.read_text(encoding="utf-8")
        assert not BEARING_CODE.search(text)
        # Counterpart: the same search does find the codes where they belong.
        assert BEARING_CODE.search(records.LOCATIONS_PATH.read_text(encoding="utf-8"))
        assert BEARING_CODE.search(records.LABELS_PATH.read_text(encoding="utf-8"))

    @pytest.mark.parametrize(
        "leak",
        [
            {"damages": [{"ring": "outer"}]},
            {"bearing": "KA04"},
            {"opaque_id": "KA04_1"},
            {"opaque_id": "pu_001_KA04"},
            {"channel": "vibration_1 KA04"},
            {"condition": "N15_M07_F10_KA04"},
        ],
        ids=lambda leak: next(iter(leak)),
    )
    def test_an_injected_leak_is_refused(self, tmp_path, leak):
        path = _write(tmp_path / "ops.json", [{**OPS_ENTRY, **leak}])
        with pytest.raises(ValueError, match="failed validation"):
            records.ops_view(path)

    def test_the_clean_entry_is_accepted(self, tmp_path):
        path = _write(tmp_path / "ops.json", [OPS_ENTRY])
        (record,) = records.ops_view(path)
        assert record.cache_filename == "pu_001.mat"


class TestTablesFailClosed:
    def test_missing_table(self, tmp_path):
        with pytest.raises(ValueError, match="not found"):
            records.ops_view(tmp_path / "absent.json")

    def test_wrong_top_level_types(self, tmp_path):
        with pytest.raises(ValueError, match="JSON array"):
            records.ops_view(_write(tmp_path / "ops.json", {}))
        with pytest.raises(ValueError, match="JSON object"):
            records.location_view(_write(tmp_path / "locations.json", []))
        with pytest.raises(ValueError, match="'bearings' and 'records'"):
            records.label_view(labels_path=_write(tmp_path / "labels.json", {}))

    def test_duplicate_opaque_id(self, tmp_path):
        path = _write(tmp_path / "ops.json", [OPS_ENTRY, OPS_ENTRY])
        with pytest.raises(ValueError, match="repeats the opaque id.*pu_001"):
            records.ops_view(path)

    def test_labels_that_do_not_fit_the_ops_table(self, tmp_path):
        ops = _write(tmp_path / "ops.json", [OPS_ENTRY])
        healthy = {"K001": {"origin": "healthy", "damages": [], "paper_rings": []}}
        other_record = {"bearings": healthy, "records": {"pu_002": "K001"}}
        with pytest.raises(ValueError, match="pu_001.*pu_002"):
            records.label_view(ops, _write(tmp_path / "a.json", other_record))
        other_bearing = {"bearings": healthy, "records": {"pu_001": "K002"}}
        with pytest.raises(ValueError, match="without a label: .*K002"):
            records.label_view(ops, _write(tmp_path / "b.json", other_bearing))

    @pytest.mark.parametrize(
        "label",
        [
            {"origin": "artificial", "damages": [], "paper_rings": []},
            {
                "origin": "healthy",
                "damages": [
                    {
                        "ring": "outer",
                        "symptom": "pitting",
                        "extent": 1,
                        "characteristic": "single point",
                    }
                ],
                "paper_rings": ["outer"],
            },
        ],
        ids=["damaged-without-damage", "healthy-with-damage"],
    )
    def test_label_that_contradicts_itself(self, label):
        with pytest.raises(ValueError, match="exactly for a healthy bearing"):
            records.BearingLabel.model_validate(label)

    @pytest.mark.parametrize("paper_rings", [[], ["inner"], ["outer", "inner"]])
    def test_paper_rings_that_the_fact_sheet_does_not_list(self, paper_rings):
        damage = {
            "ring": "outer",
            "symptom": "pitting",
            "extent": 1,
            "characteristic": "single point",
        }
        with pytest.raises(ValueError, match="paper_rings must be"):
            records.BearingLabel.model_validate(
                {
                    "origin": "accelerated_life_test",
                    "damages": [damage],
                    "paper_rings": paper_rings,
                }
            )
