"""How ``load_signal`` treats a comma in a ``.csv``/``.txt`` file.

A comma can separate columns or decimals. ``load_signal`` never reads a
decimal comma. A file with a comma directly before a digit loads only when one
of its lines shows that every comma separates columns; otherwise it is refused,
and the signal import reads it with the decimal mark the caller states. A file
that loads gives its first column, as always: the values it always had.
"""

import itertools
import random
import time
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd
import pytest

from predictive_maintenance_mcp.mcp_tools.acquisition_tools import load_signal
from predictive_maintenance_mcp.signal_acquisition.loaders import (
    CommaReadingRefused,
    check_text_commas,
)
from predictive_maintenance_mcp.signal_acquisition.repository import get_repository

REFUSAL = (
    "File 'pump.csv' does not show whether its commas are decimal commas or column "
    "separators \u2014 state the delimiter and the decimal mark in the signal import "
    "(start with inspect_signal_file), or export the signal alone as one column "
    "with decimal points. A file that uses the comma for both or for thousands, or "
    "whose lines have different numbers of columns, needs a new export."
)


@pytest.fixture(params=["data-dir", "outside"])
def place(request, sandbox_data_dir, tmp_path):
    """Write a file on one of the two loading routes; returns the path to load."""
    folder = sandbox_data_dir if request.param == "data-dir" else tmp_path / "usb"
    folder.mkdir(exist_ok=True)

    def _place(text: "str | bytes", name: str = "pump.csv") -> str:
        data = text.encode("utf-8") if isinstance(text, str) else text
        (folder / name).write_bytes(data)
        return name if request.param == "data-dir" else str(folder / name)

    yield _place
    get_repository().clear_all()


async def load(path: "str | list[str]", **kwargs):
    return await load_signal(ctx=AsyncMock(), filepath=path, **kwargs)


#: Files without a comma directly before a digit, and files with a line that
#: shows that every comma separates columns: the first column loads.
LOADED = {
    "no comma": ("0.512\n-0.031\n", [0.512, -0.031]),
    "no comma, whole numbers": ("5\n-7\n", [5, -7]),
    "no comma, exponents": ("1.25E-03\n2E2\n", [0.00125, 200.0]),
    "decimal points": ("0.001,0.512\n0.002,-0.031\n", [0.001, 0.002]),
    "decimal points without a zero": ("-3,-.5\n4,.25\n5,7\n", [-3, 4, 5]),
    "decimal points and exponents": ("1.250E-03,5\n2.500E-03,6\n", [0.00125, 0.0025]),
    "three decimals and a counter": ("0.512,120\n1.250,121\n", [0.512, 1.25]),
    "a point that ends the number": ("5.,1\n6.,2\n", [5, 6]),
    "value and flag": ("0.512,1\n-1.250,0\n", [0.512, -1.25]),
    "value and a date": ("0.512,2024-01-01\n0.731,2024-01-02\n", [0.512, 0.731]),
    "whole value, decimal point after it": ("-0,0.5\n-0,7\n", [0, 0]),
    "signed second column": ("12,-5\n13,7\n", [12, 13]),
    "plus sign in the second": ("12,+5\n13,7\n", [12, 13]),
    "blank before the sign": ("12, -5\n13,7\n", [12, 13]),
    "the sign on a later line": ("-0,5\n12,3\n7,-4\n", [0, 12, 7]),
    "three axes in counts": ("-3,8,979\n12,-5,-983\n", [-3, 12]),
    "value and a note": ("0.512,ok\n1.000,ok\n", [0.512, 1.0]),
    "note with a semicolon": ("0.512,a; b\n1.0,c\n", [0.512, 1.0]),
    "space after the comma": ("12, 34\n13, 35\n", [12, 13]),
    "three decimals, all above 1": ("4.441,2.744\n4.512,2.810\n", [4.441, 4.512]),
    "whole number, three decimals": ("1434,8.841\n1435,8.790\n", [1434, 1435]),
    "three decimals, one sign": ("3.210,-4,5.034\n3.215,-3,5.102\n", [3.21, 3.215]),
    "quoted fields": ('"12","34"\n"13","35"\n', [12, 13]),
    "quoted first field": ('"12",-34\n"13",35\n', [12, 13]),
    "trailing comma": ("5,\n6,\n", [5, 6]),
    "trailing comma, uneven lines": ("0.512,\n-0.031\n", [0.512, -0.031]),
    "trailing comma after three decimals": ("1.234,\n2.345,\n", [1.234, 2.345]),
    "empty lines around, byte order mark": ("\ufeff\n12,-5\n13,7\n\n", [12, 13]),
}

#: Forms the rule does not recognise: they load with wrong values, as in every
#: earlier version. Listed here so that a change is noticed.
NOT_RECOGNISED = {
    "decimal commas beside clear columns": ("0,031\n12,-5\n", [0, 12]),
    "decimal commas beside a decimal point": ("0,031\n0.5,1\n", [0, 0.5]),
    "decimal comma and a time with a point": ("0,512,10.15\n0,731,10.16\n", [0, 0]),
    "unit after a bare comma": ("1,g\n2,g\n", [1, 2]),
    "whole number with a thousands point": ("1.485\n1.486\n", [1.485, 1.486]),
}

#: Files whose commas can be decimal commas, or that no line shows otherwise.
REFUSED = {
    "one column": "0,512\n-0,031\n1,250\n",
    "one line": "-0,031",
    "one decimal": "23,5\n24,1\n",
    "exponents": "1,250E-03\n-2,5E+2\n",
    "exponents without decimals": "1,E-03\n2,e2\n",
    "no digit before the comma": "-,25\n,5\n+,75\n",
    "nothing before the first comma": ",5\n,7\n",
    "whole numbers between": "1\n0,5\n2\n",
    "a decimal point between": "23,5\n25.0\n",
    "a comma without decimals between": "12,5\n5,\n1.234,\n",
    "a dash for no decimals": "0,5\n5,-\n",
    "decimal commas and groups of three digits": "0,001,234.5\n0,002,235.1\n",
    "two whole columns": "2048,2051\n2047,2050\n",
    "second column padded, one line": "5,034",
    "second column padded with zeros": "5,034\n6,035\n",
    "second column padded to two digits": "355,00\n356,01\n",
    "second column all zeros": "-1239,000\n1240,000\n",
    "second column in hex": "12,0A\n13,1F\n",
    "first column padded with zeros": "00512,3\n00513,4\n",
    "whole numbers and a flag": "-0,1\n12,0\n-5,1\n",
    "three whole columns": "2048,2051,2047\n2047,2050,2049\n",
    "three axes, one always positive": "12,-5,983\n-3,8,979\n",
    "four whole columns": "1,2,3,4\n5,16,7,8\n",
    "four whole columns, one sign": "1,2,3,4\n5,6,7,-8\n",
    "rows that end with a semicolon": "1,2,3;\n4,5,6;\n",
    "whole number and a date": "5,2024-01-01\n6,2024-01-02\n",
    "whole number and a time": "5,10:15\n6,10:15:30\n",
    "a clear line, uneven lines": "0.5,1,\n0.7,2\n",
    "three decimals or a thousands point": "12.345,1\n13.456,0\n",
    "three decimals beside a whole number": "4.663,1490\n4.512,1488\n",
    "three decimals beside a date": "4.663,2026-12-27\n4.512,2026-12-28\n",
    "whole number beside hundreds": "45,250.123\n46,251.5\n",
    "three decimals after two commas": "1.234,5,6.789\n1.235,6,6.791\n",
    "comma both ways": "0,0001,0,512\n0,0002,-0,031\n",
    "comma both ways, blanks": "0,1, 0,5\n0,2, 0,7\n",
    "comma both ways, time from zero": "0,0,512\n0,00004,-0,031\n",
    "comma both ways, counter": "0,001,5\n0,002,6\n",
    "comma both ways, signs": "0,5,-0,3\n1,5,-0,4\n",
    "time;value": "0,001;0,512\n0,002;-0,031\n",
    "time TAB value": "0,001\t0,512\n0,002\t-0,031\n",
    "time and value with spaces": "0,001  0,512\n0,002 -0,031\n",
    "value;whole": "0,5;3\n0,7;4\n",
    "value;value with a point": "0,5;0.25\n1,5;0.75\n",
    "separator after a bare comma": "0,5;1,234\n5,;1,235\n",
    "bars between columns": "0,001|0,512\n0,002|0,731\n",
    "colon between columns": "23,6:45\n23,7:46\n",
    "quoted whole numbers": '"12",5\n"13",6\n',
    "whole numbers with underscores": "1_0,5\n1_1,6\n",
    "true and false": "True,5\nFalse,6\n",
    "digits of another script": "\uff11\uff12,5\n\uff11\uff13,6\n",
    "header without a comma": "Wert\n0,512\n",
    "header, then columns": "Zeit;Wert\n0,001;0,512\n",
    "thousands points": "1.234,56\n2.345,67\n",
    "English thousands": "1,234.56\n2,345.67\n",
    "English thousands, three decimals": "1,234.567\n12,345.678\n",
    "English millions": "1,234,567.8\n2,345,678.9\n",
    "unit": "0,512g\n-0,031 m/s\u00b2\n",
    "unit, also after a bare comma": "0,512g\n1,g\n",
    "sign or mark after the number": "0,512-\n0,731*\n",
    "separator at the end": "0,512,\n-0,031;\n1,250, \n",
    "crlf": "0,512\r\n-0,031\r\n",
    "cr": "0,512\r-0,031\r",
    "csv module on Windows": "0,512\r\r\n-0,031\r\r\n",
    "byte order mark": "\ufeff0,512\n-0,031\n",
    "blanks around": "\n  0,512 \n -0,031\t\n\n  \n",
}


class TestTheRule:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [*LOADED.values(), *NOT_RECOGNISED.values()],
        ids=[*LOADED, *NOT_RECOGNISED],
    )
    @pytest.mark.asyncio
    async def test_loads_the_first_column(self, place, text, expected):
        info = await load(place(text))
        assert get_repository().get_signal(info.signal_id).tolist() == expected

    @pytest.mark.parametrize("text", REFUSED.values(), ids=list(REFUSED))
    @pytest.mark.asyncio
    async def test_refused_alone_and_in_a_batch(self, place, text):
        good = place("0.512\n-0.031\n", "good.csv")
        path = place(text)
        for given in (path, [good, path]):
            with pytest.raises(ValueError) as exc:
                await load(given)
            assert str(exc.value) == REFUSAL
        assert get_repository().list_signals() == []

    @pytest.mark.asyncio
    async def test_a_txt_file_in_another_encoding(self, place):
        text = "0,512 m/s\u00b2\n".encode("cp1252")
        with pytest.raises(ValueError) as exc:
            await load(place(text, "pump.txt"))
        assert str(exc.value) == REFUSAL.replace("pump.csv", "pump.txt")

    @pytest.mark.parametrize(
        "text",
        ["Zeit,Wert\n1,2\n", "Wert,g\n0,512\n-0,031\n"]
        + ['"0,512"\n"-0,031"\n', "1;0,512\n2;-0,031\n"],
        ids=["header", "header, decimals", "quoted decimals", "whole;decimal"],
    )
    @pytest.mark.asyncio
    async def test_text_in_the_first_field_is_refused_as_before(self, place, text):
        with pytest.raises(ValueError, match="inspect_signal_file") as exc:
            await load(place(text))
        assert "decimal commas" not in str(exc.value)

    @pytest.mark.asyncio
    async def test_an_empty_line_is_still_a_missing_sample(self, place):
        with pytest.raises(ValueError, match="empty line at line 2"):
            await load(place("0,512\n\n-0,031\n"))

    def test_a_long_line_is_read_once(self, tmp_path):
        path = tmp_path / "long.csv"
        for line in (
            "1" * 60_000 + "x,1",
            "1," * 60_000 + "x",
            "0," + "1" * 60_000,
            "1.5," * 60_000 + "1,234",
            "1" + "," + " " * 60_000 + "5,1",
        ):
            path.write_text(line)
            started = time.perf_counter()
            refused(path)
            assert time.perf_counter() - started < 2


def refused(path) -> bool:
    try:
        check_text_commas(path)
    except CommaReadingRefused:
        return True
    return False


def first_column(path) -> "list[float] | None":
    """The reading of every earlier version, written out here: the first column
    of ``pandas.read_csv``. None for text and for lines it cannot split, which
    the store refuses."""
    try:
        column = pd.read_csv(path, header=None).iloc[:, 0].to_numpy()
    except pd.errors.ParserError:
        return None
    return column.tolist() if column.dtype.kind in "fiu" else None


def printed(value: float, form: str) -> str:
    """*value* as a program prints it: a fixed format, or ``cut N`` for N
    decimals with the zeros at the end cut."""
    if form == "thousands":
        return f"{value:,.3f}"
    if form.startswith("cut "):
        shown = f"{value:.{form[4:]}f}".rstrip("0").rstrip(".")
        return "0" if shown == "-0" else shown
    return form % value


def with_comma(text: str) -> str:
    return text.translate(str.maketrans(",.", ".,"))


class TestGeneratedFiles:
    """Files as programs write them, with known values, from both sides of the
    ambiguity. No file may load with a value that was not written."""

    SERIES = {
        "vibration": lambda rng, i: rng.gauss(0, 1),
        "small": lambda rng, i: rng.gauss(0, 0.02),
        "never negative": lambda rng, i: abs(rng.gauss(0, 3)),
        "speed": lambda rng, i: rng.gauss(1480, 4),
        "temperature": lambda rng, i: rng.gauss(23, 1),
        "time": lambda rng, i: i / 25600,
        "seconds": lambda rng, i: i / 2,
    }
    FORMS = ["%.1f", "%.2f", "%.4f", "%.1E", "%.6e", "%.3g", "cut 2", "cut 3", "cut 6"]

    @pytest.mark.parametrize("form", [*FORMS, "thousands"])
    def test_no_file_with_decimal_commas_loads_a_wrong_value(self, tmp_path, form):
        rng = random.Random(form)
        path = tmp_path / "x.csv"
        others = {
            "value": lambda i: with_comma(printed(rng.gauss(0, 1), form)),
            "counter": lambda i: str(i),
            "note": lambda i: rng.choice(["g", "ok", "10:15"]),
        }
        separators = (";", "\t", " ", " ; ", ",", ", ", "|", ":")
        tables = [(None, None), *itertools.product(separators, others)]
        for series, (separator, other), lines in itertools.product(
            self.SERIES.values(), tables, (1, 3, 40)
        ):
            values = [printed(series(rng, i), form) for i in range(lines)]
            rows = [
                with_comma(value) + (separator + others[other](i) if separator else "")
                for i, value in enumerate(values)
            ]
            path.write_text("\n".join(rows))
            written = [float(value.replace(",", "")) for value in values]
            if not refused(path):
                assert first_column(path) in (None, written), rows[:3]

    #: What follows a column of whole numbers, and whether a line of it shows
    #: that the commas separate columns.
    COLUMNS = {
        "signed": (True, lambda rng, i: f"{rng.gauss(0, 3):.0f}"),
        "two axes": (
            True,
            lambda rng, i: f"{rng.gauss(0, 9):.0f},{rng.gauss(0, 9):.0f}",
        ),
        "decimal points": (True, lambda rng, i: f"{rng.gauss(0, 1):.3f}"),
        "note": (True, lambda rng, i: "ok"),
        "flag": (False, lambda rng, i: f"{rng.choice([0, 1])}"),
        "counter": (False, lambda rng, i: f"{i}"),
        "padded counter": (False, lambda rng, i: f"{i:03d}"),
        "two unsigned": (False, lambda rng, i: f"{i},{rng.randint(0, 9)}"),
        "axis near 1 g": (False, lambda rng, i: f"{rng.gauss(0, 9):.0f},{983 + i % 5}"),
        "time of day": (False, lambda rng, i: f"10:15:{i % 60:02d}"),
    }

    @pytest.mark.parametrize("name", COLUMNS)
    def test_a_table_of_whole_numbers(self, tmp_path, name):
        rng = random.Random(name)
        shown, column = self.COLUMNS[name]
        path = tmp_path / "x.csv"
        for scale in (0.4, 3, 900):
            values = [round(rng.gauss(0, scale)) for _ in range(60)]
            rows = [f"{value},{column(rng, i)}" for i, value in enumerate(values)]
            path.write_text("\n".join(rows))
            assert refused(path) != shown, rows[:3]
            assert first_column(path) == values

    PIECES = (
        ["0,5", "-0,5", "12,5", "12", "0.5", "1.5", "-3", "nan", "x", "5,", "1.234"]
        + ["0,012", "5,034", "12,-5", "0.5,1", "1,2,3", "1,2,3,4", "0,1;0,2", "0,5g"]
        + ["1.234,5", "1,5E-03", "1, 2", '"1","2"', "5,10:15", "0,1,0,5", "-,5"]
    )

    def test_a_loaded_file_has_the_values_it_always_had(self, tmp_path):
        rng = random.Random(20261228)
        folder, loaded = tmp_path / "usb", 0
        folder.mkdir()
        repository = get_repository()
        for case in range(200):
            path = folder / f"case{case}.csv"
            lines = rng.choices(rng.sample(self.PIECES, 2), k=rng.randint(1, 5))
            path.write_text("\n".join(lines) + "\n")
            try:
                entry = repository.load_signal(str(path))
            except ValueError:
                continue
            before = np.array(first_column(path))
            assert np.array_equal(repository.get_signal(entry["signal_id"]), before)
            loaded += 1
        repository.clear_all()
        assert loaded > 50
