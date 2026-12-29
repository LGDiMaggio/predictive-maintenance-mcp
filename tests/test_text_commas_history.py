"""A measurement recorded from misread commas, and its correction.

``load_signal`` used to record a file such as ``0,512`` in the asset history
with its whole parts. The history is append only, so that entry stays. These
tests state what happens to it: the load, now refused, marks it as not
confirmed; an import with decimal commas marks or supersedes it; and it never
counts beside the corrected acquisition in a baseline, a trend or a change
assessment, whether the correction comes through the import or a converted
file.
"""

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest
from conftest import patch_data_dir

from predictive_maintenance_mcp import config
from predictive_maintenance_mcp.asset_ledger.store import LedgerStore, LedgerWriteError
from predictive_maintenance_mcp.mcp_tools import asset_tools, diagnostics_tools
from predictive_maintenance_mcp.mcp_tools.acquisition_tools import load_signal
from predictive_maintenance_mcp.signal_acquisition import (
    repository as repository_module,
)
from predictive_maintenance_mcp.signal_acquisition.measurement import (
    digest_file,
    measurement_id_from_digest,
)
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository
from predictive_maintenance_mcp.signal_import import service as service_module
from predictive_maintenance_mcp.signal_import import (
    SignalImportService,
    validate_import,
)

from test_import_rowloss import acknowledged, acknowledgments_from

ASSET, POINT = "P-101", "motor_de"
RATE, COUNT = 2560, 1024
CODE = "text_reading_not_confirmed"
REASON = (
    "recorded from a text file whose commas cannot be read with certainty; "
    "import the file, or load a converted copy"
)
#: The identity of the acquisition under test, as it should be declared.
RIGHT = {"hour": 9, "direction": "horizontal", "sensor_id": "ACC01"}
#: What the wrong entry declared, beside its misread values.
IDENTITIES = {
    "same identity": {},
    "other time": {"hour": 11},
    "other direction": {"direction": "vertical"},
    "other sensor": {"sensor_id": "ACC02"},
}
#: Days 1 to 8 are recorded; the day under test is the automatic reference,
#: the trend or the latest acquisition of an assessment with four reference
#: acquisitions.
PLACES = {"reference": 2, "trend": 6, "latest": 9}
DAYS = range(1, 9)


def signal(day: int) -> np.ndarray:
    """One acquisition, rounded to the three decimals its file holds."""
    rng = np.random.default_rng(day)
    t = np.arange(COUNT) / RATE
    return np.round(3 * np.sin(2 * np.pi * 30 * t) + rng.normal(0, 1, COUNT), 3)


def points(values: np.ndarray) -> str:
    return "".join(f"{value:.3f}\n" for value in values)


def commas(values: np.ndarray) -> str:
    return points(values).replace(".", ",")


def time_and_value(values: np.ndarray) -> str:
    return "".join(
        f"{row / RATE:.6f};{value:.3f}\n" for row, value in enumerate(values)
    ).replace(".", ",")


def one_decimal(values: np.ndarray) -> str:
    return "".join(f"{value + 20:.1f}\n" for value in values).replace(".", ",")


class World:
    """One data directory with its own asset history and import records."""

    def __init__(self, root: Path, monkeypatch, shared: dict) -> None:
        self.root, self.monkeypatch, self.shared = root, monkeypatch, shared
        self.data = root / "signals"
        self.data.mkdir(parents=True)
        #: The declared speed of the days that do not turn at 1800 rpm.
        self.rpm: dict[int, int] = {}

    def use(self) -> None:
        patch_data_dir(self.monkeypatch, self.data)
        self.monkeypatch.setenv("PMM_LEDGER_DIR", str(self.root / "ledger"))
        self.monkeypatch.setenv("PMM_IMPORT_DIR", str(self.root / "imports"))
        get_repository().clear_all()

    # -- files ---------------------------------------------------------------

    def write(self, name: str, text: str, day: int, **identity) -> str:
        (self.data / name).write_bytes(text.encode())
        self.declare(name, day, **identity)
        return name

    def declare(self, name: str, day: int, **identity) -> None:
        given = {**RIGHT, **identity}
        companion = {
            "sampling_rate": RATE,
            "signal_unit": "g",
            "measurement": {
                "asset_id": ASSET,
                "measurement_point_id": POINT,
                "acquired_at": acquired(day, given["hour"]),
                "rpm": self.rpm.get(day, 1800),
                "direction": given["direction"],
                "sensor_id": given["sensor_id"],
            },
        }
        path = self.data / f"{Path(name).stem}_metadata.json"
        path.write_text(json.dumps(companion))

    def measurement(self, name: str, column: int = 0) -> str:
        return measurement_id_from_digest(digest_file(self.data / name)[0], column)

    # -- the server ----------------------------------------------------------

    async def load(self, name):
        return await load_signal(ctx=AsyncMock(), filepath=name, overwrite=True)

    async def load_before_the_fix(self, name: str):
        """Load as the server did when it took every comma as a separator."""
        with self.monkeypatch.context() as patch:
            patch.setattr(repository_module, "check_text_commas", lambda path: None)
            return await self.load(name)

    async def refused(self, name: str) -> str:
        with pytest.raises(ValueError) as exc:
            await self.load(name)
        return str(exc.value)

    def validate(self, name, day, column, decimal=",", delimiter=";"):
        conf = configuration(day, column, decimal, delimiter)
        conf["interpretation"]["defaults"]["rpm"] = str(self.rpm.get(day, 1800))
        return conf, validate_import(str(self.data / name), conf, channel="python_api")

    def import_(self, name, day, column, decimal=",", delimiter=";"):
        conf, checked = self.validate(name, day, column, decimal, delimiter)
        assert checked.outcome == "ready", [i.message for i in checked.issues]
        return SignalImportService(get_repository()).import_(
            str(self.data / name),
            conf,
            checked.import_digest,
            channel="python_api",
            transport=None,
            overwrite=True,
        )

    async def declare_baseline(self, ids):
        return await asset_tools.declare_healthy_baseline(
            ctx=AsyncMock(),
            asset_id=ASSET,
            measurement_point_id=POINT,
            measurement_ids=list(ids),
            declared_by="test",
        )

    async def assess(self) -> dict:
        verdict = await asset_tools.assess_asset_change(
            ctx=AsyncMock(),
            asset_id=ASSET,
            measurement_point_id=POINT,
            last_k=4,
            reference_measurements=4,
        )
        return verdict.model_dump()

    async def assess_defaults(self) -> dict:
        verdict = await asset_tools.assess_asset_change(
            ctx=AsyncMock(), asset_id=ASSET, measurement_point_id=POINT
        )
        return verdict.model_dump()

    async def entry(self, measurement_id: str) -> dict:
        history = await asset_tools.get_asset_history(
            ctx=AsyncMock(), asset_id=ASSET, max_measurements=50
        )
        [found] = [
            m
            for m in history.asset["measurements"]
            if m["measurement_id"] == measurement_id
        ]
        return found

    def recorded(self, measurement_id: str) -> list[dict]:
        """Every recorded version of a measurement, oldest first."""
        view = LedgerStore(config.get_ledger_dir()).read_view(ASSET)
        return list(view["measurements"][measurement_id]["history"])

    def ledger_bytes(self) -> bytes:
        path = self.root / "ledger" / f"{ASSET}.jsonl"
        return path.read_bytes() if path.exists() else b""


def acquired(day: int, hour: int = 9) -> str:
    start = datetime(2026, 3, 1, tzinfo=timezone.utc)
    return (start + timedelta(days=7 * day, hours=hour)).isoformat()


def configuration(day: int, column: int, decimal: str, delimiter: str) -> dict:
    """An import of one bound column of a file without a header."""
    stated = {"basis": "user_stated"}
    bases = {key: stated for key in ("dialect", "data_lines", "time_base", "companion")}
    for key in ("acquired_at", "rpm"):
        bases[f"defaults.{key}"] = stated
    for part in ("unit", "binding"):
        bases[f"channels[{column}].{part}"] = stated
    return {
        "schema": "pmm-text-import-config/1",
        "interpretation": {
            "schema": "pmm-text-import/1",
            "dialect": {
                "encoding": "utf-8",
                "delimiter": delimiter,
                "decimal": decimal,
            },
            "data_lines": {"first": 1},
            "time_base": {"source": "stated", "sampling_rate_hz": str(RATE)},
            "time_columns": (
                [{"column": 0, "time_unit": "s"}] if decimal == "," and column else []
            ),
            "defaults": {
                "asset_id": ASSET,
                "acquired_at": acquired(day),
                "rpm": "1800",
            },
            "channels": [
                {
                    "column": column,
                    "role": "vibration",
                    "quantity": "acceleration",
                    "unit": "g",
                    "binding": {
                        "measurement_point_id": POINT,
                        "direction": RIGHT["direction"],
                        "sensor_id": RIGHT["sensor_id"],
                    },
                }
            ],
        },
        "attestation": {"bases": bases, "overrides": {}},
    }


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    """What the tests of this file compute once: the recorded days (by the
    day left out) and the assessments without a wrong entry."""
    return {"root": tmp_path_factory.mktemp("recorded"), "expected": {}}


@pytest.fixture
def world(tmp_path, monkeypatch, shared):
    yield World(tmp_path / "one", monkeypatch, shared)
    get_repository().clear_all()


@pytest.fixture
def clean(tmp_path, monkeypatch, shared):
    """A second history, which never holds the wrong entry."""
    yield World(tmp_path / "clean", monkeypatch, shared)
    get_repository().clear_all()


async def record_days(world: World, without: int) -> dict[int, str]:
    """The acquisitions of every day but one, recorded from correct files."""
    names = {day: f"day{day}.csv" for day in DAYS if day != without}
    kept = world.shared["root"] / str(without)
    if kept.exists():
        shutil.copytree(kept, world.root, dirs_exist_ok=True)
    else:
        for day, name in names.items():
            world.write(name, points(signal(day)), day)
            await world.load(name)
        shutil.copytree(world.root, kept)
    return {day: world.measurement(name) for day, name in names.items()}


#: Each correction route: what the original file holds, and the steps that
#: correct it. ``fresh`` leaves out what only a history with the wrong entry
#: goes through, so the same function also records the acquisition for the
#: first time.
async def import_same_column(world, day, fresh):
    world.write("x.csv", commas(signal(day)), day)
    world.import_("x.csv", day, 0)
    return world.measurement("x.csv")


async def refuse_then_import(world, day, fresh):
    if not fresh:
        await world.refused("x.csv")
    return await import_same_column(world, day, fresh)


async def import_other_column(world, day, fresh):
    world.write("x.csv", time_and_value(signal(day)), day)
    world.import_("x.csv", day, 1)
    return world.measurement("x.csv", 1)


async def refuse_then_convert(world, day, fresh):
    if not fresh:
        await world.refused("x.csv")
    world.write("converted.csv", points(signal(day)), day)
    await world.load("converted.csv")
    return world.measurement("converted.csv")


async def convert_then_refuse(world, day, fresh):
    corrected = await refuse_then_convert(world, day, True)
    if not fresh:
        await world.refused("x.csv")
    return corrected


async def refuse_then_import_converted(world, day, fresh):
    if not fresh:
        await world.refused("x.csv")
    world.write("converted.csv", points(signal(day)), day)
    world.import_("converted.csv", day, 0, decimal=".")
    return world.measurement("converted.csv")


ROUTES = {
    "import of the same column": (commas, import_same_column),
    "refused, then imported": (commas, refuse_then_import),
    "import of another column": (time_and_value, import_other_column),
    "refused, then a converted file": (commas, refuse_then_convert),
    "a converted file, then refused": (time_and_value, convert_then_refuse),
    "refused, then an imported copy": (one_decimal, refuse_then_import_converted),
}


async def wrong_entry(world: World, form, day: int, **identity) -> str:
    world.write("x.csv", form(signal(day)), day, **identity)
    await world.load_before_the_fix("x.csv")
    return world.measurement("x.csv")


def without_marked(verdict: dict, marked: "str | None") -> dict:
    """The assessment without its account of the marked entry: the lists that
    name it, its reasons and the count that includes it. Everything else must
    be equal."""
    comparability = dict(verdict["comparability"])
    named = []
    for name in ("excluded", "collapsed_duplicates"):
        named += [e for e in comparability[name] if e["measurement_id"] == marked]
        comparability[name] = [
            e for e in comparability[name] if e["measurement_id"] != marked
        ]
    assert len(named) == (marked is not None), "the marked entry is listed once"
    reasons = [code for entry in named for code in entry.get("reasons", [])]
    if reasons:
        assert CODE in reasons
        comparability["non_comparable"] -= 1
    comparability["qualifications"] = [
        {**q, "count": q["count"] - reasons.count(q["code"])}
        for q in comparability["qualifications"]
        if q["count"] > reasons.count(q["code"])
    ]
    reference = dict(verdict["reference"])
    reference["excluded_inside_span"] = [
        mid for mid in reference["excluded_inside_span"] if mid != marked
    ]
    return {**verdict, "comparability": comparability, "reference": reference}


class TestNeverCountsTwice:
    """After a correction the assessment is the one of a history that never
    held the wrong entry."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("identity", IDENTITIES)
    @pytest.mark.parametrize("place", PLACES)
    @pytest.mark.parametrize("route", ROUTES)
    async def test_same_assessment_as_without_the_wrong_entry(
        self, world, clean, route, place, identity
    ):
        form, correct = ROUTES[route]
        day = PLACES[place]
        world.use()
        await record_days(world, without=day)
        original = await wrong_entry(world, form, day, **IDENTITIES[identity])
        corrected = await correct(world, day, fresh=False)
        got = await world.assess()

        expected = world.shared["expected"]
        if (route, place) not in expected:
            clean.use()
            await record_days(clean, without=day)
            fresh = await correct(clean, day, fresh=True)
            expected[route, place] = fresh, await clean.assess()
        assert expected[route, place][0] == corrected
        verdict = expected[route, place][1]

        assert got["status"] == verdict["status"] == "assessed"
        marked = original if original != corrected else None
        assert without_marked(got, marked) == without_marked(verdict, None)
        used = json.dumps([got["reference"]["measurement_ids"], got["observed"]])
        assert marked is None or marked not in used
        assert corrected in used

    @pytest.mark.asyncio
    async def test_the_wrong_entry_did_change_the_assessment(self, world, clean):
        """The comparison above can fail: before the correction it does."""
        world.use()
        await record_days(world, without=2)
        await wrong_entry(world, commas, 2)
        before = await world.assess()
        clean.use()
        await record_days(clean, without=2)
        await import_same_column(clean, 2, True)
        after = await clean.assess()
        assert without_marked(before, None) != without_marked(after, None)


class TestWithAnUnreadShaftAmplitude:
    """Two kinds of unusable value in one history: a misread file and a 1x
    amplitude that no bin of the spectrum covers. The bins of these records are
    2.5 Hz apart: one lies within 5 % of 10 Hz (600 rpm), none within 5 % of
    9.33 Hz (560 rpm)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("unread", ["the wrong entry", "another acquisition"])
    async def test_each_is_left_out_for_its_own_reason(self, world, clean, unread):
        verdicts, marked = [], None
        for history in (world, clean):
            history.use()
            history.rpm = dict.fromkeys(DAYS, 600)
            if unread == "another acquisition":
                history.rpm[6] = 560
            for day in set(DAYS) - {2}:
                history.write(f"day{day}.csv", points(signal(day)), day)
                await history.load(f"day{day}.csv")
            if history is world:
                if unread == "the wrong entry":
                    history.rpm[2] = 560
                marked = await wrong_entry(history, commas, 2)
                await history.refused("x.csv")
                history.rpm[2] = 600
            corrected = await refuse_then_convert(history, 2, fresh=True)
            verdicts.append(await history.assess())
        got, expected = verdicts
        assert got["status"] == "assessed"
        assert without_marked(got, marked) == without_marked(expected, None)
        assert corrected in got["reference"]["measurement_ids"]
        unavailable = got["observed"]["indicators_unavailable"].get("one_x")
        if unread == "the wrong entry":
            assert unavailable is None
        else:
            assert (unavailable["missing_in"], unavailable["of"]) == (1, 8)
            assert unavailable["reason"].startswith("1x amplitude not read")


@pytest.fixture
def one(world):
    world.use()
    return world


PROBLEM = (
    "File 'x.csv' does not show whether its commas are decimal commas or column "
    "separators \u2014 state the delimiter and the decimal mark in the signal import "
    "(start with inspect_signal_file), or export the signal alone as one column "
    "with decimal points. A file that uses the comma for both or for thousands, or "
    "whose lines have different numbers of columns, needs a new export."
)


def marked(measurement: str) -> str:
    """The refusal of a file whose earlier entry is marked."""
    return (
        f"{PROBLEM} Its earlier entry {measurement} of asset 'P-101' is now marked "
        f"as not confirmed: it stays in the history and no longer counts in "
        f"baselines, trends or change assessments."
    )


class TestRefusedLoad:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("form", [commas, one_decimal, time_and_value])
    async def test_marks_the_entry_and_says_so(self, one, form):
        mid = await wrong_entry(one, form, 1)
        before, [first] = one.ledger_bytes(), one.recorded(mid)
        old = await one.entry(mid)
        assert await one.refused("x.csv") == marked(mid)
        assert one.ledger_bytes().startswith(before)
        [kept, mark] = one.recorded(mid)
        assert kept == first
        assert mark == {
            **first,
            "declaration_version": 2,
            "declaration": {
                **first["declaration"],
                "text_reading": "not_confirmed",
            },
            "changed": ["text_reading"],
        }
        entry = await one.entry(mid)
        assert entry["comparability"] == {"grade": "non_comparable", "codes": [CODE]}
        assert entry["indicators"] == old["indicators"]
        assert entry["snapshot_count"] == old["snapshot_count"] == 1

    @pytest.mark.asyncio
    async def test_a_second_refusal_adds_nothing(self, one):
        mid = await wrong_entry(one, one_decimal, 1)
        await one.refused("x.csv")
        before = one.ledger_bytes()
        assert await one.refused("x.csv") == marked(mid)
        assert one.ledger_bytes() == before

    @pytest.mark.asyncio
    async def test_a_file_without_an_entry_writes_nothing(self, one):
        one.write("x.csv", one_decimal(signal(1)), 1)
        assert await one.refused("x.csv") == PROBLEM
        assert not (one.root / "ledger").exists()

    @pytest.mark.asyncio
    async def test_a_file_refused_for_another_reason_marks_nothing(self, one):
        text = points(signal(1)) + "nan\n"
        one.write("x.csv", text, 1)
        with one.monkeypatch.context() as patch:
            patch.setattr(
                repository_module, "validate_finite_samples", lambda data, **_: data
            )
            await one.load("x.csv")
        before = one.ledger_bytes()
        assert before
        assert "marked" not in await one.refused("x.csv")
        assert one.ledger_bytes() == before

    @pytest.mark.asyncio
    async def test_in_a_batch(self, one):
        mid = await wrong_entry(one, one_decimal, 1)
        one.write("good.csv", points(signal(2)), 2)
        get_repository().clear_all()
        with pytest.raises(ValueError) as exc:
            await one.load(["good.csv", "x.csv"])
        assert str(exc.value) == marked(mid)
        assert get_repository().list_signals() == []

    @pytest.mark.asyncio
    async def test_when_the_index_lags_behind_the_history(self, one):
        mid = await wrong_entry(one, one_decimal, 1)
        (one.root / "ledger" / "_measurements.jsonl").unlink()
        assert await one.refused("x.csv") == marked(mid)
        assert len(one.recorded(mid)) == 2

    @pytest.mark.asyncio
    async def test_an_entry_that_moved_to_another_asset_is_marked_there(self, one):
        mid = await wrong_entry(one, time_and_value, 1)
        companion = one.data / "x_metadata.json"
        first = companion.read_text()
        companion.write_text(first.replace(ASSET, "P-202"))
        await one.load_before_the_fix("x.csv")
        companion.write_text(first)
        before = one.ledger_bytes()
        said = marked(mid).replace(ASSET, "P-202")
        assert await one.refused("x.csv") == said
        assert one.ledger_bytes() == before, "nothing new where it left"
        view = LedgerStore(config.get_ledger_dir()).read_view("P-202")
        current = view["measurements"][mid]["current"]
        assert current["declaration"]["text_reading"] == "not_confirmed"

    @pytest.mark.asyncio
    async def test_when_the_companion_no_longer_declares_the_asset(self, one):
        mid = await wrong_entry(one, one_decimal, 1)
        (one.data / "x_metadata.json").write_text(json.dumps({"sampling_rate": RATE}))
        assert await one.refused("x.csv") == marked(mid)

    @pytest.mark.asyncio
    async def test_says_when_the_mark_cannot_be_written(self, one):
        mid = await wrong_entry(one, one_decimal, 1)

        def full(*_args, **_kwargs):
            raise LedgerWriteError("the disk is full")

        with one.monkeypatch.context() as patch:
            patch.setattr(LedgerStore, "append_versioned", full)
            message = await one.refused("x.csv")
        assert message == PROBLEM + (
            " An earlier entry of this file in the asset history, if there is one, "
            "could not be marked as not confirmed (the disk is full). It still "
            "counts until this file is loaded again."
        )
        assert len(one.recorded(mid)) == 1
        assert await one.refused("x.csv") == marked(mid)

    @pytest.mark.asyncio
    async def test_an_imported_entry_is_not_marked(self, one):
        one.write("x.csv", one_decimal(signal(1)), 1)
        one.import_("x.csv", 1, 0)
        before = one.ledger_bytes()
        assert await one.refused("x.csv") == PROBLEM
        assert one.ledger_bytes() == before

    @pytest.mark.asyncio
    async def test_an_import_brings_a_correctly_read_entry_back(self, one):
        """Two columns of whole numbers were read correctly before; nothing in
        the file shows it, so the entry waits for the import."""
        day = signal(1)
        text = "".join(f"{round(v * 100) + 900},{i % 9}\n" for i, v in enumerate(day))
        one.write("x.csv", text, 1)
        await one.load_before_the_fix("x.csv")
        mid = one.measurement("x.csv")
        assert await one.refused("x.csv") == marked(mid)
        [channel] = one.import_("x.csv", 1, 0, decimal=".", delimiter=",").channels
        assert channel.measurement_id == mid
        assert channel.ledger_status == "superseded"
        assert (await one.entry(mid))["comparability"]["codes"] == []


class TestReprocessing:
    async def stale(self, one, form):
        """A wrong entry and two good ones, all computed for another machine
        group than the point now declares."""
        await record_days(one, without=2)
        return await wrong_entry(one, form, 2)

    async def declare_point(self):
        return await asset_tools.declare_measurement_point(
            ctx=AsyncMock(),
            asset_id=ASSET,
            measurement_point_id=POINT,
            machine_group=2,
            support_type="flexible",
        )

    async def reprocess(self):
        verdict = await asset_tools.assess_asset_change(
            ctx=AsyncMock(),
            asset_id=ASSET,
            measurement_point_id=POINT,
            reprocess=True,
        )
        return verdict.model_dump()["reprocess"]

    @pytest.mark.asyncio
    async def test_an_unmarked_entry_asks_for_the_import(self, one):
        mid = await self.stale(one, commas)
        await self.declare_point()
        report = await self.reprocess()
        [failed] = [r for r in report["results"] if r["measurement_id"] == mid]
        assert failed["outcome"] == "not_reprocessable"
        assert failed["reason_code"] == "undecodable"
        assert PROBLEM in failed["reason"]
        [need] = [
            n for n in report["needs_action"] if n["reason_code"] == "undecodable"
        ]
        assert need["actions"][0]["action"].startswith(
            "use the signal import when the reason names the commas of the file; "
            "otherwise re-export"
        )
        assert len(one.recorded(mid)) == (await one.entry(mid))["snapshot_count"] == 1
        assert report["sequence_state"] == "exhausted"

    @pytest.mark.asyncio
    async def test_a_corrected_entry_is_computed_again_with_its_values(self, one):
        mid = await self.stale(one, commas)
        one.import_("x.csv", 2, 0)
        await self.declare_point()
        report = await self.reprocess()
        assert report["sequence_state"] == "complete"
        entry = await one.entry(mid)
        assert entry["snapshot_count"] == 3
        assert entry["indicators"]["peak"] == pytest.approx(
            np.max(np.abs(signal(2))), rel=1e-12
        )

    @pytest.mark.asyncio
    async def test_a_marked_entry_is_left_alone(self, one):
        mid = await self.stale(one, one_decimal)
        await one.refused("x.csv")
        declared = await self.declare_point()
        assert declared.measurements_with_stale_context == 7
        report = await self.reprocess()
        assert report["sequence_state"] == "complete"
        assert mid not in json.dumps(report)
        assert (await one.entry(mid))["snapshot_count"] == 1


class TestOneAcquisitionRecordedTwice:
    """A marked entry beside another record of the same acquisition."""

    @staticmethod
    async def correct_copy(world):
        world.write("converted.csv", points(signal(9)), 9)
        await world.load("converted.csv")
        return world.measurement("converted.csv")

    @pytest.mark.asyncio
    async def test_the_correct_copy_counts_also_when_recorded_first(self, world, clean):
        world.use()
        await record_days(world, without=9)
        correct = await self.correct_copy(world)
        original = await wrong_entry(world, time_and_value, 9)
        assert (await world.assess())["observed"]["latest_measurement_id"] == original
        await world.refused("x.csv")
        got = await world.assess()
        assert got["observed"]["latest_measurement_id"] == correct
        [named] = got["comparability"]["collapsed_duplicates"]
        assert named["measurement_id"] == original
        assert named["kept_measurement_id"] == correct
        assert named["detail"] == (
            "same acquisition slot (acquired_at, direction, sensor_id): the reading "
            "of this entry is not confirmed, so another measurement represents the "
            "slot"
        )
        clean.use()
        await record_days(clean, without=9)
        await self.correct_copy(clean)
        assert without_marked(got, original) == without_marked(
            await clean.assess(), None
        )

    @pytest.mark.asyncio
    async def test_it_does_not_change_the_order_of_two_sensors(self, world, clean):
        """Two sensors at the same time count in the order of recording. The
        marked entry came before both correct ones."""

        async def second_sensor(there):
            there.write("other.csv", points(signal(10)), 9, sensor_id="ACC02")
            await there.load("other.csv")

        world.use()
        await record_days(world, without=9)
        original = await wrong_entry(world, time_and_value, 9)
        await second_sensor(world)
        await world.refused("x.csv")
        correct = await self.correct_copy(world)
        got = await world.assess()
        clean.use()
        await record_days(clean, without=9)
        await second_sensor(clean)
        await self.correct_copy(clean)
        expected = await clean.assess()
        assert expected["observed"]["latest_measurement_id"] == correct
        assert without_marked(got, original) == without_marked(expected, None)


class TestDeclaredBaseline:
    """The wrong entry is a member of the declared baseline (which refuses a
    member of another direction)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "identity", ["same identity", "other time", "other sensor"]
    )
    @pytest.mark.parametrize("route", ROUTES)
    async def test_reported_and_not_used(self, world, clean, route, identity):
        form, correct = ROUTES[route]
        world.use()
        ids = await record_days(world, without=2)
        original = await wrong_entry(world, form, 2, **IDENTITIES[identity])
        await world.declare_baseline([ids[1], original, ids[3], ids[4]])
        corrected = await correct(world, 2, fresh=False)
        got = await world.assess()
        assert got["reference"]["kind"] == "declared_baseline"
        assert got["reference"]["measurement_ids"] == [ids[1], ids[3], ids[4]]
        [left_out] = got["reference"]["baseline"]["excluded"]
        assert left_out["measurement_id"] == original
        assert left_out["code"] == "baseline_member_superseded"

        # Declared again with the corrected entry, the reference is the one of
        # a history that never held the wrong one.
        members = [ids[1], corrected, ids[3], ids[4]]
        await world.declare_baseline(members)
        got = await world.assess()
        assert got["reference"]["measurement_ids"] == members
        assert got["reference"]["baseline"]["excluded"] == []
        clean.use()
        await record_days(clean, without=2)
        assert await correct(clean, 2, fresh=True) == corrected
        await clean.declare_baseline(members)
        expected = await clean.assess()
        for part in ("lineage", "observed", "derived", "assessed"):
            assert got[part] == expected[part], part

    @pytest.mark.asyncio
    async def test_with_too_few_members_left_there_is_no_assessment(self, one):
        ids = await record_days(one, without=2)
        original = await wrong_entry(one, one_decimal, 2)
        await one.declare_baseline([ids[1], original, ids[3]])
        assert (await one.assess())["status"] == "assessed"
        await one.refused("x.csv")
        assert (await one.assess())["status"] == "insufficient_history"

    @pytest.mark.asyncio
    async def test_a_marked_entry_cannot_be_declared(self, one):
        ids = await record_days(one, without=2)
        original = await wrong_entry(one, one_decimal, 2)
        await one.refused("x.csv")
        with pytest.raises(ValueError) as exc:
            await one.declare_baseline([ids[1], original, ids[3], ids[4]])
        assert original in str(exc.value) and REASON in str(exc.value)


class TestImport:
    def notices(self, checked):
        return [i.message for i in checked.issues if i.code == "prior_import_differs"]

    @pytest.mark.asyncio
    async def test_the_validation_announces_the_mark(self, one):
        mid = await wrong_entry(one, time_and_value, 1)
        _, checked = one.validate("x.csv", 1, 1)
        assert checked.outcome == "ready"
        assert self.notices(checked) == [
            f"Measurement {mid} was recorded from this file by a direct load that "
            f"did not read its decimal commas. This import marks it as not "
            f"confirmed; it stays in the history and no longer counts."
        ]
        assert len(one.recorded(mid)) == 1, "a validation writes nothing"

    @pytest.mark.asyncio
    async def test_the_import_marks_and_says_so_every_time(self, one):
        mid = await wrong_entry(one, time_and_value, 1)
        before = one.ledger_bytes()
        said = (
            f"The earlier entry {mid} of asset 'P-101', which a direct load recorded "
            f"from this file, is marked as not confirmed: it stays in the history "
            f"and no longer counts in baselines, trends or change assessments."
        )
        assert said in one.import_("x.csv", 1, 1).notices
        assert one.ledger_bytes().startswith(before)
        assert one.recorded(mid)[-1]["declaration"]["text_reading"] == "not_confirmed"
        _, checked = one.validate("x.csv", 1, 1)
        assert self.notices(checked) == []
        before = one.ledger_bytes()
        assert said in one.import_("x.csv", 1, 1).notices
        assert one.ledger_bytes() == before

    @pytest.mark.asyncio
    async def test_without_an_earlier_entry_nothing_is_said(self, one):
        one.write("x.csv", time_and_value(signal(1)), 1)
        _, checked = one.validate("x.csv", 1, 1)
        assert self.notices(checked) == []
        assert one.import_("x.csv", 1, 1).notices == []

    @pytest.mark.asyncio
    async def test_an_import_that_records_nothing_marks_nothing(self, one):
        """Without an asset the import does not touch the history."""
        mid = await wrong_entry(one, time_and_value, 1)
        before = one.ledger_bytes()
        conf = configuration(1, 1, ",", ";")
        del conf["interpretation"]["channels"][0]["binding"]
        del conf["interpretation"]["defaults"]
        for name in ("defaults.acquired_at", "defaults.rpm", "channels[1].binding"):
            del conf["attestation"]["bases"][name]
        checked = validate_import(str(one.data / "x.csv"), conf, channel="python_api")
        assert checked.outcome == "ready", [i.message for i in checked.issues]
        assert self.notices(checked) == []
        result = SignalImportService(get_repository()).import_(
            str(one.data / "x.csv"),
            conf,
            checked.import_digest,
            channel="python_api",
            transport=None,
            overwrite=True,
        )
        assert result.notices == []
        assert one.ledger_bytes() == before and len(one.recorded(mid)) == 1

    @pytest.mark.asyncio
    async def test_the_same_column_is_superseded_not_marked(self, one):
        mid = await wrong_entry(one, commas, 1)
        before, [first] = one.ledger_bytes(), one.recorded(mid)
        result = one.import_("x.csv", 1, 0)
        assert result.notices == []
        assert result.channels[0].ledger_status == "superseded"
        assert one.ledger_bytes().startswith(before)
        [kept, new] = one.recorded(mid)
        assert kept == first and "text_reading" not in new["declaration"]
        entry = await one.entry(mid)
        assert entry["comparability"]["codes"] == []
        assert entry["snapshot_count"] == 2
        assert entry["indicators"]["peak"] == pytest.approx(
            np.max(np.abs(signal(1))), rel=1e-12
        )

    @pytest.mark.asyncio
    async def test_an_import_with_decimal_points_marks_nothing(self, one):
        """The direct load read the first of two comma-separated columns: the
        entry is right, and a second column still cannot take its slot."""
        text = "".join(f"{v:.3f},{v / 2:.4f}\n" for v in signal(1))
        one.write("x.csv", text, 1)
        await one.load("x.csv")
        mid = one.measurement("x.csv")
        _, checked = one.validate("x.csv", 1, 1, decimal=".", delimiter=",")
        assert "binding_collision" in [i.code for i in checked.issues]
        one.import_("x.csv", 3, 1, decimal=".", delimiter=",")
        assert len(one.recorded(mid)) == 1
        assert (await one.entry(mid))["comparability"]["codes"] == []

    @pytest.mark.asyncio
    async def test_says_when_the_mark_cannot_be_written(self, one):
        mid = await wrong_entry(one, time_and_value, 1)

        def full(*_args, **_kwargs):
            raise LedgerWriteError("the disk is full")

        with one.monkeypatch.context() as patch:
            patch.setattr(service_module, "mark_unconfirmed_reading", full)
            result = one.import_("x.csv", 1, 1)
        assert result.channels[0].ledger_status == "recorded"
        assert result.notices == [
            "An earlier entry that a direct load recorded from this file, if there "
            "is one, could not be marked as not confirmed (the disk is full). It "
            "may still count beside the imported measurement: repeat the import to "
            "mark it."
        ]
        one.import_("x.csv", 1, 1)
        assert len(one.recorded(mid)) == 2

    @pytest.mark.asyncio
    async def test_when_the_index_lags_behind_the_history(self, one):
        mid = await wrong_entry(one, time_and_value, 1)
        (one.root / "ledger" / "_measurements.jsonl").unlink()
        one.import_("x.csv", 1, 1)
        assert len(one.recorded(mid)) == 2


class TestDiagnosis:
    @pytest.mark.asyncio
    async def test_shows_the_history_the_assessment_shows(self, one):
        await record_days(one, without=6)
        original = await wrong_entry(one, time_and_value, 6, hour=11)
        corrected = await refuse_then_convert(one, 6, fresh=False)
        verdict = await one.assess_defaults()
        diagnosis = await diagnostics_tools.diagnose_vibration(
            ctx=AsyncMock(), signal_id="converted"
        )
        shown = diagnosis.asset_history.model_dump()
        assert shown["status"] == verdict["status"] == "assessed"
        for grade in ("comparable", "qualified", "non_comparable"):
            assert shown["comparability"][grade] == verdict["comparability"][grade]
        assert shown["comparability"]["non_comparable"] == 1
        assert original != corrected
        assert original not in json.dumps(shown["reference"])


class TestLimits:
    """What the mark does not reach. These tests record today's behaviour, so
    that a change is noticed; the changelog tells users to load the original
    file again."""

    @pytest.mark.asyncio
    async def test_a_converted_copy_alone_does_not_mark_the_original(self, one):
        original = await wrong_entry(one, one_decimal, 1)
        await refuse_then_convert(one, 1, fresh=True)
        assert len(one.recorded(original)) == 1
        comparability = await self.comparability(one)
        assert [c["measurement_id"] for c in comparability["collapsed_duplicates"]] == [
            original
        ]

    @pytest.mark.asyncio
    async def test_with_another_time_both_count_until_it_is_loaded_again(self, one):
        await wrong_entry(one, one_decimal, 1, hour=11)
        await refuse_then_convert(one, 1, fresh=True)
        assert (await self.comparability(one))["non_comparable"] == 0
        await one.refused("x.csv")
        assert (await self.comparability(one))["non_comparable"] == 1

    @pytest.mark.asyncio
    async def test_two_correct_copies_count_once_only_in_one_slot(self, one):
        await wrong_entry(one, commas, 1)
        one.import_("x.csv", 1, 0)
        copy = await refuse_then_convert(one, 1, fresh=True)
        comparability = await self.comparability(one)
        [collapsed] = comparability["collapsed_duplicates"]
        assert collapsed["kept_measurement_id"] == copy

    async def comparability(self, one):
        verdict = await one.assess()
        return verdict["comparability"]


def imported(world: World, index=0, decimal=",", delimiter=";", day=1) -> np.ndarray:
    """The values a confirmed import reads from one column of ``x.csv``."""
    result = world.import_("x.csv", day, index, decimal=decimal, delimiter=delimiter)
    return get_repository().get_signal(result.channels[0].signal_id)


def imported_as(world: World, conf: dict) -> np.ndarray:
    """The values an import with this configuration reads from ``x.csv``."""
    path = str(world.data / "x.csv")
    checked = validate_import(path, conf, channel="python_api")
    assert checked.outcome == "ready", [i.message for i in checked.issues]
    result = SignalImportService(get_repository()).import_(
        path, conf, checked.import_digest, channel="python_api", transport=None
    )
    return get_repository().get_signal(result.channels[0].signal_id)


class TestTheImportReadsWhatTheLoadRefuses:
    """Stated both ways, the import reads the values written."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "form",
        [
            lambda value: f"{value:.3f}",
            lambda value: f"{value + 20:.1f}",
            lambda value: f"{value:+.4e}",
            lambda value: repr(value / 3),
            lambda value: f"{value:.2f}".rstrip("0").rstrip("."),
        ],
        ids=["three decimals", "one decimal", "exponents", "all digits", "zeros cut"],
    )
    async def test_one_column_also_repeated_and_restored(self, one, form):
        lines = [form(value) for value in signal(1).tolist()]
        written = np.array([float(line) for line in lines])
        text = "".join(f"{line}\n" for line in lines).replace(".", ",")
        one.write("x.csv", text, 1)
        assert await one.refused("x.csv") == PROBLEM
        assert np.array_equal(imported(one), written)
        repeated = one.import_("x.csv", 1, 0)
        assert repeated.status == "already_imported"
        get_repository().clear_all()
        service = SignalImportService(get_repository())
        restored = service.rematerialize(repeated.import_id)
        again = get_repository().get_signal(restored.channels[0].signal_id)
        assert np.array_equal(again, written), "restored after a restart"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "second",
        ["{:03d}", "{}", "{},7", "{},7,3"],
        ids=["padded", "plain", "three columns", "four columns"],
    )
    async def test_columns_of_whole_numbers(self, one, second):
        """``5,034`` is 5 and 34, or 5.034: only the caller knows."""
        first = np.round(signal(1) * 100).astype(int) + 900
        lines = [f"{v},{second.format(i % 99)}" for i, v in enumerate(first)]
        one.write("x.csv", "\n".join(lines) + "\n", 1)
        assert await one.refused("x.csv") == PROBLEM
        two = {"decimal": ".", "delimiter": ","}
        assert np.array_equal(imported(one, 0, **two), first)
        assert np.array_equal(imported(one, 1, **two, day=2), np.arange(COUNT) % 99)
        if "7" not in second:
            decimals = [float(line.replace(",", ".")) for line in lines]
            assert np.array_equal(imported(one), decimals)

    @pytest.mark.asyncio
    async def test_three_axes_in_counts_with_one_near_1_g(self, one):
        """No line has a sign after both commas."""
        axes = [np.round(signal(day) * 100).astype(int) for day in (1, 2, 3)]
        axes[2] = axes[2] % 40 + 960
        one.write("x.csv", "".join(f"{x},{y},{z}\n" for x, y, z in zip(*axes)), 1)
        assert await one.refused("x.csv") == PROBLEM
        for column, axis in enumerate(axes):
            read = imported(one, column, decimal=".", delimiter=",", day=column + 1)
            assert np.array_equal(read, axis)

    @pytest.mark.asyncio
    async def test_three_decimals_beside_a_whole_number(self, one):
        """``4.663,1490`` is 4.663 and 1490, or 4663.149."""
        first = np.round(signal(1) / 4 + 5, 3)
        second = 1490 + np.arange(COUNT) % 7
        assert first.min() > 1 and first.max() < 10
        text = "".join(f"{a:.3f},{b}\n" for a, b in zip(first, second))
        one.write("x.csv", text, 1)
        assert await one.refused("x.csv") == PROBLEM
        two = {"decimal": ".", "delimiter": ","}
        assert np.array_equal(imported(one, 0, **two), first)
        assert np.array_equal(imported(one, 1, **two, day=2), second)

    @pytest.mark.asyncio
    async def test_a_whole_number_beside_hundreds(self, one):
        """``45,250.123`` is 45 and 250.123, or 45250.123."""
        second = np.round(signal(1) + 250, 3)
        text = "".join(f"{45 + row % 7},{v:.3f}\n" for row, v in enumerate(second))
        one.write("x.csv", text, 1)
        assert await one.refused("x.csv") == PROBLEM
        two = {"decimal": ".", "delimiter": ","}
        assert np.array_equal(imported(one, 0, **two), 45 + np.arange(COUNT) % 7)
        assert np.array_equal(imported(one, 1, **two, day=2), second)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("form", ["2024-01-{:02d}", "10:{:02d}:00"])
    @pytest.mark.parametrize("decimals", [0, 3])
    async def test_a_number_beside_a_date_or_a_time(self, one, decimals, form):
        """The import also asks what to do with the date or time column."""
        first = np.round(signal(1) / 4 + 5, decimals)
        assert first.min() > 1 and first.max() < 10
        lines = [
            f"{value:.{decimals}f},{form.format(row * 28 // COUNT + 1)}"
            for row, value in enumerate(first)
        ]
        one.write("x.csv", "\n".join(lines) + "\n", 1)
        assert await one.refused("x.csv") == PROBLEM
        conf, checked = one.validate("x.csv", 1, 0, decimal=".", delimiter=",")
        assert checked.outcome == "needs_confirmation"
        conf["attestation"]["overrides"]["time_columns[1]"] = "a clock, not used"
        assert np.array_equal(imported_as(one, conf), first)

    @pytest.mark.asyncio
    async def test_a_cut_off_last_line(self, one):
        """The import reads the lines above it when the caller leaves it out."""
        first = signal(1)[:-1]
        text = "".join(f"{value:.3f},{row % 7}\n" for row, value in enumerate(first))
        one.write("x.csv", text + "0.51", 1)
        assert await one.refused("x.csv") == PROBLEM
        conf, checked = one.validate("x.csv", 1, 0, decimal=".", delimiter=",")
        assert checked.outcome == "invalid"
        conf["interpretation"]["data_lines"]["last"] = len(first)
        path = str(one.data / "x.csv")
        asked = validate_import(path, conf, channel="python_api")
        assert asked.outcome == "needs_confirmation"
        conf = acknowledged(conf, acknowledgments_from(asked, "the export stopped"))
        assert np.array_equal(imported_as(one, conf), first)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "delimiter, name, end", [(";", ";", ""), ("\t", "tab", ""), (";", ";", ";")]
    )
    async def test_several_columns_with_decimal_commas(self, one, delimiter, name, end):
        values = signal(1)
        text = "".join(
            f"{row / RATE:.6f}{delimiter}{value:.3f}{end}\n".replace(".", ",")
            for row, value in enumerate(values)
        )
        one.write("x.csv", text, 1)
        assert await one.refused("x.csv") == PROBLEM
        assert np.array_equal(imported(one, 1, delimiter=name), values)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "form, decimal, delimiter",
        [
            ("{0:,.2f}", ".", ";"),
            ("{4}", ",", ";"),
            ("{3}g", ",", ";"),
            ('"{1}",{1}', ".", ","),
            ("{0:.3f},{1}{2}", ".", ","),
        ],
        ids=["English thousands", "thousands points", "unit", "quotes", "uneven lines"],
    )
    async def test_what_needs_a_new_export(self, one, form, decimal, delimiter):
        """The import refuses these forms also when they are declared correctly."""
        lines = []
        for row, value in enumerate(signal(1) * 1000 + 5000):
            swapped = f"{value:,.2f}".translate(str.maketrans(",.", ".,"))
            comma = f"{value:.2f}".replace(".", ",")
            end = "," if row % 2 else ""
            lines.append(form.format(value, row, end, comma, swapped) + "\n")
        one.write("x.csv", "".join(lines), 1)
        assert await one.refused("x.csv") == PROBLEM
        _, checked = one.validate("x.csv", 1, 0, decimal, delimiter)
        assert checked.outcome == "invalid"

    @pytest.mark.asyncio
    async def test_no_import_reads_a_comma_used_both_ways(self, one):
        """``0,5,-0,6`` needs a new export, as the refusal says: the import's
        delimiter and decimal mark must differ."""
        text = "".join(f"{v:.3f},{-abs(v):.3f}\n" for v in signal(1)).replace(".", ",")
        one.write("x.csv", text, 1)
        assert await one.refused("x.csv") == PROBLEM
        with pytest.raises(ValueError, match="must differ"):
            one.validate("x.csv", 1, 0, decimal=",", delimiter=",")
