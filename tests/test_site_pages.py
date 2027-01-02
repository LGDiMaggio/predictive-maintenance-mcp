"""The website shows what the server returned, and its pages agree with each other.

``examples/demo_case/site_data.py`` saves server results into the pages under ``docs``. The first group of tests builds
the example again, saves it into a copy of the pages and compares. The others read the pages: every displayed call is
one that was made, every link leads somewhere, the developer page shows the code of the developer guide, and the pages
say that the signals are simulated.
"""

import asyncio
import json
import math
import re
import shutil
import subprocess
import sys
from html import unescape
from pathlib import Path

import pytest
from mcp import Client
from test_readme_entry_points import PAGES as REPOSITORY
from test_readme_entry_points import link_problem

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
NAMES = [
    "index.html",
    "features.html",
    "developers.html",
    "get-started.html",
    "demo/index.html",
]
LAB = "demo/lab-bearing.json"
TEXT = {name: (DOCS / name).read_text(encoding="utf-8") for name in NAMES}
VALUE = re.compile(r'(<(\w+)\b[^>]*\bdata-v="([\w-]+)"[^>]*>)([^<]*)(</\2>)')
WAVE = re.compile(r'(\bdata-wave="\d" d=")([^"]*)')
ON_THE_DAY = {"date", "version"}  # these two describe the run, not its result
# these follow every new word in a tool description
SIZES = {"listAll", "listStarter", "tokensAll", "tokensStarter"}


def _saved(folder: Path, name: str) -> dict:
    text = (folder / "demo" / name).read_text(encoding="utf-8")
    return json.loads(text[text.index("{") : text.rindex("}") + 1])


def _values(folder: Path, name: str) -> list[tuple[str, str]]:
    page = (folder / name).read_text(encoding="utf-8")
    return [(key, text) for _, _, key, text, _ in VALUE.findall(page)]


def _result_text(folder: Path, name: str) -> str:
    """A page without what may differ between two runs: the day, the list sizes and the drawn waves."""
    page = (folder / name).read_text(encoding="utf-8")

    def blank(m: re.Match) -> str:
        return m[1] + ("" if m[3] in ON_THE_DAY | SIZES else m[4]) + m[5]

    return WAVE.sub(r"\1", VALUE.sub(blank, page))


def _same(old, new, where="") -> list[str]:
    """Where two saved results differ. Numbers may differ in the last digits between computers."""
    if isinstance(old, dict) and isinstance(new, dict):
        if old.keys() != new.keys():
            return [f"{where}: other keys"]
        return [d for k in old for d in _same(old[k], new[k], f"{where}.{k}")]
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return [f"{where}: other length"]
        pairs = enumerate(zip(old, new))
        return [d for i, (a, b) in pairs for d in _same(a, b, f"{where}[{i}]")]
    if isinstance(old, float) and isinstance(new, (int, float)):
        close = new == pytest.approx(old, rel=1e-3, abs=2e-5)
        return [] if close else [f"{where}: {old} is now {new}"]
    return [] if old == new else [f"{where}: {old!r} is now {new!r}"]


@pytest.fixture(scope="module")
def rebuilt(demo_case_run, server_env, tmp_path_factory) -> Path:
    """The pages with the results of a new run."""
    site = tmp_path_factory.mktemp("site")
    (site / "demo").mkdir()
    for name in NAMES:
        shutil.copyfile(DOCS / name, site / name)
    # the laboratory recordings are not in the repository, so their saved result is an input here
    shutil.copyfile(DOCS / LAB, site / LAB)
    script = ROOT / "examples" / "demo_case" / "site_data.py"
    subprocess.run(
        [sys.executable, str(script), str(demo_case_run), str(site)],
        check=True, timeout=900, cwd=ROOT, env=server_env,
    )  # fmt: skip
    return site


def test_the_saved_data_is_what_the_server_returns_now(rebuilt):
    old, new = _saved(DOCS, "site-data.js"), _saved(rebuilt, "site-data.js")
    for data in (old, new):
        assert data["synthetic"] is True
        for key in ON_THE_DAY:
            del data["provenance"][key]
    # "about 140,000 characters" stays true while a description gains a sentence
    assert new.pop("tool_list") == pytest.approx(old.pop("tool_list"), rel=0.1)
    assert _same(old, new) == []


@pytest.mark.parametrize("name", [n for n in NAMES if "data-v=" in TEXT[n]])
def test_the_results_in_the_pages_are_what_the_server_returns_now(rebuilt, name):
    """Every marked number, quoted sentence, zone color, call and answer."""
    assert _result_text(DOCS, name) == _result_text(rebuilt, name)
    assert all(text.strip() for _, text in _values(DOCS, name))


@pytest.mark.parametrize("name", ["index.html", "demo/index.html"])
def test_the_drawn_waves_are_the_analyzed_signals(rebuilt, name):
    old, new = (
        [
            [int(n) for n in re.findall(r"\d+", path)]
            for _, path in WAVE.findall((folder / name).read_text("utf-8"))
        ]
        for folder in (DOCS, rebuilt)
    )
    assert len(old) == 4 and [len(w) for w in old] == [len(w) for w in new]
    pairs = [(a, b) for w, v in zip(old, new) for a, b in zip(w, v)]
    assert all(abs(a - b) <= 1 for a, b in pairs)


def test_a_changed_result_is_reported():
    old = _saved(DOCS, "site-data.js")
    new = json.loads(json.dumps(old))
    new["severity"]["zone"] = "B"
    new["reference"]["iso_velocity"]["mean"] += 1
    new["measurements"][0]["lines_g"][1] = 0.0
    assert len(_same(old, new)) == 3


def test_a_changed_page_is_reported(tmp_path):
    page = TEXT["index.html"]
    (tmp_path / "index.html").write_text(page, encoding="utf-8")
    assert _result_text(tmp_path, "index.html") == _result_text(DOCS, "index.html")
    changed = re.sub(r'(data-v="now">)[^<]+', r"\g<1>0.00", page, count=1)
    assert changed != page
    (tmp_path / "index.html").write_text(changed, encoding="utf-8")
    assert _result_text(tmp_path, "index.html") != _result_text(DOCS, "index.html")


def test_the_headline_is_true_for_the_saved_numbers():
    values = dict(_values(DOCS, "index.html"))
    assert "Vibration more than doubled." in TEXT["index.html"]
    assert float(values["now"]) > 2 * float(values["ref"])


def test_the_laboratory_result_names_its_data_its_license_and_its_version():
    """Results only: the recordings stay with their authors, and every page that shows a level credits them."""
    lab = json.loads((DOCS / LAB).read_text(encoding="utf-8"))
    assert (
        lab["server_version"] == _saved(DOCS, "site-data.js")["provenance"]["version"]
    )
    assert len(lab["recordings"]) == 3
    assert all(re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) for r in lab["recordings"])
    assert (DOCS / LAB).stat().st_size < 10_000
    for name in NAMES:
        if 'data-v="lab-' in TEXT[name]:
            for credit in (
                "Sehri",
                "Dumond",
                "10.17632/y2px5tg92h.5",
                "licenses/by/4.0",
            ):
                assert credit in TEXT[name], (name, credit)
            assert "inconclusive" in TEXT[name], name


def test_the_list_of_features_says_the_state_each_feature_gives():
    """Only what is experimental or planned carries a label, and the list and the feature agree on it."""
    page = TEXT["features.html"]
    listed = re.findall(
        r'<a href="#([\w-]+)"><span>[^<]+</span>(?:<small[^>]*>([^<]+)</small>)?</a>',
        page,
    )
    articles = re.findall(
        r'<article class="feat" id="([\w-]+)"(.*?)</article>', page, re.S
    )
    assert [name for name, _ in listed] == [name for name, _ in articles]
    assert len(articles) == 16
    labels = dict(listed)
    for name, article in articles:
        states = re.search(r'<p class="states">(.*?)</p>', article)
        stated = re.findall(r"<span[^>]*>([^<]+)<", states[1]) if states else []
        if stated in ([], ["Planned"]):
            assert labels[name] == "", name
        elif stated == ["Experimental"]:
            assert labels[name] == "Experimental", name
        else:  # one part of it, such as "Word experimental"
            assert all(s.endswith(" experimental") for s in stated), name
            assert labels[name] == "Partly experimental", name
    experimental = {n for n, label in labels.items() if label == "Experimental"}
    assert experimental == {"bearing-shaft-gear", "asset-history", "forecasting"}


def test_every_displayed_call_was_made():
    data = _saved(DOCS, "site-data.js")
    saved = data["calls"] + data["answers"]
    made = {
        (c["tool"], f"{key}={json.dumps(value)}")
        for c in saved
        for key, value in c["arguments"].items()
    }
    shown = [
        (tool, arguments)
        for page in TEXT.values()
        for tool, arguments in re.findall(r"<b>([a-z_]+)</b>\(([^<]*)\)", page)
    ]
    assert len(shown) >= 10
    for tool, arguments in shown:
        for argument in arguments.split(", "):
            assert argument == "..." or (tool, argument) in made, (tool, argument)


@pytest.mark.parametrize("name", NAMES)
def test_every_link_leads_somewhere(name):
    page = DOCS / name
    for link in re.findall(r'(?:href|src)="([^"]+)"', TEXT[name]):
        if link.startswith(REPOSITORY):
            assert link_problem(link) is None, link
        elif not link.startswith(("https://", "data:")):
            path, _, anchor = link.partition("#")
            target = (page.parent / path).resolve() if path else page
            assert target.is_file(), link
            if anchor:
                assert f'id="{anchor}"' in target.read_text(encoding="utf-8"), link


def _frame(name: str, tag: str) -> str:
    """The header or the footer navigation, with links as the front page writes them."""
    part = re.search(rf"<{tag}\b.*?</{tag}>", TEXT[name], re.S).group()
    links = []
    for link, title in re.findall(r'<a href="([^"]+)"[^>]*>([^<]+)</a>', part):
        if not link.startswith("https://"):
            target = (DOCS / name).parent / link
            link = target.resolve().relative_to(DOCS).as_posix()
        links.append(f"{title}: {link}")
    return "\n".join(links)


def test_all_pages_have_the_same_menu():
    assert {_frame(name, "header") for name in NAMES} == {
        _frame("index.html", "header")
    }
    assert len({_frame(name, "footer") for name in NAMES}) == 1


@pytest.mark.parametrize("name", NAMES)
def test_a_page_loads_nothing_from_another_site(name):
    loaded = re.findall(
        r'<(?:script|img|source|iframe)\b[^>]*\bsrc="([^"]+)"', TEXT[name]
    )
    sheets = re.findall(
        r'<link\b[^>]*\brel="(?:stylesheet|preload|icon)"[^>]*>', TEXT[name]
    )
    assert loaded and sheets
    assert [u for u in [*loaded, *sheets] if "//" in u] == []
    styles = re.findall(r'rel="stylesheet" href="([^"]+)"', TEXT[name])
    assert len(styles) == 2
    for sheet in styles:
        path = (DOCS / name).parent / sheet
        for used in re.findall(
            r"""url\(["']?([^"')]+)""", path.read_text(encoding="utf-8")
        ):
            assert "//" not in used, used
            assert (path.parent / used).is_file(), used


def test_the_fonts_keep_their_license():
    """The OFL asks for its text next to the font files."""
    fonts = DOCS / "fonts"
    used = re.findall(
        r'url\("fonts/([^"]+)"\)', (DOCS / "fonts.css").read_text("utf-8")
    )
    assert sorted(used) == sorted(p.name for p in fonts.glob("*.woff2"))
    license_text = (fonts / "IBM-Plex-OFL.txt").read_text(encoding="utf-8")
    assert "IBM Corp." in license_text and "SIL OPEN FONT LICENSE" in license_text


def _guide(language: str) -> list[str]:
    guide = (DOCS / "USE_IN_YOUR_AGENT.md").read_text(encoding="utf-8")
    return re.findall(rf"^```{language}\n(.*?)\n```$", guide, re.M | re.S)


def _code(block: str) -> str:
    """The text a reader copies from one code box of the developer page."""
    page = TEXT["developers.html"]
    shown = re.search(rf'id="{block}"[^>]*>(.*?)</pre>', page, re.S).group(1)
    return unescape(re.sub(r"<[^>]+>", "", shown))


@pytest.mark.parametrize(
    "block, language, position",
    [("c-first", "python", 0), ("c-follow", "json", 1), ("c-tools", "python", 1)],
)
def test_the_developer_page_shows_the_code_of_the_guide(block, language, position):
    assert _code(block) == _guide(language)[position]


def test_the_example_with_a_recording_runs_as_printed(tmp_path):
    from predictive_maintenance_mcp.server import mcp

    recording = tmp_path / "pump.csv"
    recording.write_text(
        "\n".join(str(math.sin(i * 0.0155)) for i in range(20000)), encoding="utf-8"
    )
    steps = _code("c-load").replace("C:/recordings/pump.csv", recording.as_posix())
    assert recording.as_posix() in steps
    printed: dict = {}
    body = "\n".join("    " + line for line in steps.splitlines())
    exec(f"async def steps(client):\n{body}\n    return answer", printed)

    async def rated():
        async with Client(mcp) as client:
            answer = await printed["steps"](client)
            await client.call_tool("clear_signals", {"signal_id": "pump"})
            return answer

    answer = asyncio.run(rated())
    assert not answer.is_error and "zone" in json.dumps(answer.structured_content)


def test_the_model_loop_runs_as_printed():
    """A result, a refusal and an unknown name all go back to the model as text."""
    from predictive_maintenance_mcp.server import mcp

    printed: dict = {}
    exec(_code("c-tools") + "\n\n\n" + _code("c-loop"), printed)

    async def replies():
        async with Client(mcp) as client:
            offered = await printed["tools_for_model"](client)
            assert {tool["name"] for tool in offered} == printed["STARTER"]
            run = printed["run_tool"]
            return [
                await run(client, "assess_severity", {"rms_velocity_mm_s": 3.38}),
                await run(client, "assess_severity", {"signal_id": "missing"}),
                await run(client, "clear_signals", {}),
            ]

    result, refusal, unknown = asyncio.run(replies())
    assert json.loads(result)["zone"] == "C"
    assert "missing" in refusal and not refusal.startswith("{")
    assert unknown == "There is no tool named clear_signals."


def test_the_site_and_the_engineer_guide_use_the_same_readings():
    """Otherwise the two pages show two estimates for one series."""
    guide = (DOCS / "QUICKSTART_ENGINEER.md").read_text(encoding="utf-8")
    asked = re.search(r"weekly velocity readings in mm/s: ([\d., ]+)\. When", guide)
    estimate = _saved(DOCS, "site-data.js")["time_estimate"]
    assert [float(v) for v in asked.group(1).split(", ")] == estimate["readings"]
    shown = {
        text for name in NAMES for key, text in _values(DOCS, name) if key == "weeks"
    }
    assert shown and all(
        f"The server estimates {text} weeks" in guide for text in shown
    )


def test_the_features_page_names_every_tool_and_prompt():
    catalog = (DOCS / "TOOL_CATALOG.md").read_text(encoding="utf-8")
    names = re.findall(r"^\| `([a-z_]+)` \|", catalog, re.M)
    assert len(names) > 40
    listed = re.findall(r"<li>([a-z_]+)</li>", TEXT["features.html"])
    assert set(names) == set(listed)


def test_the_questions_for_search_engines_are_the_visible_ones():
    page = TEXT["get-started.html"]
    block = re.search(r'<script type="application/ld\+json">(.*?)</script>', page, re.S)
    stated = [
        (q["name"], q["acceptedAnswer"]["text"])
        for q in json.loads(block.group(1))["mainEntity"]
    ]
    faq = page.split('<div class="faq">')[1]
    visible = re.findall(r"<summary>(.*?)</summary><p>(.*?)</p>", faq)
    assert stated == [(unescape(q), unescape(a)) for q, a in visible]


def test_pages_with_saved_results_say_that_the_signals_are_simulated():
    """In one paragraph with a link to the commands that build the example again."""
    for name in NAMES[:3] + ["demo/index.html"]:
        said = [
            p
            for p in re.findall(r"<p\b[^>]*>(.*?)</p>", TEXT[name], re.S)
            if "simulated" in p and re.search(r'href="[^"]*#run"', p)
        ]
        assert said, name
    # the fan and the rising level on the front page are other series than the pump
    assert "two more simulated examples" in TEXT["index.html"]
    reports = sorted((DOCS / "demo" / "reports").glob("*.html"))
    assert len(reports) == 3
    for report in reports:  # each one can be opened without the page that explains it
        start = report.read_text(encoding="utf-8").split("<body>")[1][:600]
        assert "for the simulated <a" in start, report.name


def test_the_questions_say_what_has_not_been_shown():
    """The one place for it, so the answer keeps its facts and the features lead to it."""
    answer = re.search(
        r"<summary>How has it been tested\?</summary><p>(.*?)</p>",
        TEXT["get-started.html"],
    ).group(1)
    for fact in (
        "did not pass the acceptance tests",
        "Nothing has been validated on machines in operation yet",
        "how well the anomaly model finds faults",
        "how often real readings stay inside a forecast band",
    ):
        assert fact in answer, fact
    page = TEXT["features.html"]
    bearing = re.search(r'id="bearing-shaft-gear".*?</article>', page, re.S).group()
    link = 'href="get-started.html#questions"'
    assert link in bearing and link in page.split("<article", 1)[0]


def test_the_pages_name_one_version():
    stated = re.search(r'"softwareVersion": "([^"]+)"', TEXT["index.html"]).group(1)
    pinned = re.findall(r"predictive-maintenance-mcp==([\w.]+)", "".join(TEXT.values()))
    assert set(pinned) == {stated}


def test_no_page_holds_a_path_of_the_computer_that_built_it():
    files = [p for p in DOCS.rglob("*") if p.suffix in {".html", ".js"}]
    assert len(files) >= 10  # five pages, two scripts, three reports
    for path in files:
        found = re.search(r"[A-Z]:\\+\w|/(?:home|Users)/", path.read_text("utf-8"))
        assert found is None, path
