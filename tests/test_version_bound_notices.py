"""Version-bound notices on the install surfaces stay true for the published versions.

Two guards, each a pure checker over text with tests on the real files and on
synthetic copies, so every rule is shown to report what it guards:

* **The ledger marker.** The README's asset health ledger section states its
  release state: while the ledger tools are unreleased it carries the
  ``UNRELEASED_MARKER`` phrase, once they are released it must not, and a set
  split between the two fails with the tools named.
* **The version notices.** The INSTALL.md section ``## Which Version to Install``
  and the plugin README section ``## Prerequisites`` name the published version
  they tell the reader to install (``INSTALL_VERSION``) and the published
  versions that keep the single-record fault type behaviour
  (``NOTICE_VERSIONS``), and no other. Each section's notice names every one of
  the latter. A sentence that gives the main branch's development version may be
  left out; if it is there, it matches ``pyproject.toml``. The governed sections
  say how to install the server, so they are rewritten once a release is
  published and its installation checked: the release build itself passes, and
  the next development version on the main branch fails until the texts and
  ``INSTALL_VERSION`` follow the release.

The README and Pages copies of the notice are outside this guard. The README is
the package's page on PyPI and cannot be corrected there, so both change with
the release itself.

The guard cannot see a publication on PyPI: the main branch keeps its own
version number while a patch of an earlier line is published from another
branch. Adding a version to ``NOTICE_VERSIONS`` is therefore done together with
the texts that name it, and the governed texts cannot name a version before the
constant does.
"""

import json
import re
import tomllib
from pathlib import Path

import pytest

from _semantic_guards import plugin_markdown
from test_version_alignment import RELEASED_TOOLS, UNRELEASED_MARKER, UNRELEASED_TOOLS

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Published versions that keep the single-record fault type behaviour, oldest
#: first. Add a version only in the change that also adds it to the notices.
NOTICE_VERSIONS = ("0.13.0", "0.13.1")

#: The published version the governed sections tell the reader to install. Change
#: it only together with those texts, once the version is on PyPI and checked.
INSTALL_VERSION = "0.14.0"

#: The tools the README's "## Asset Health Ledger" section describes.
LEDGER_TOOLS = frozenset(
    {
        "declare_measurement_point",
        "declare_healthy_baseline",
        "get_asset_history",
        "assess_asset_change",
    }
)
LEDGER_HEADING = "## Asset Health Ledger"

#: The governed sections: file, then the heading that opens the section.
NOTICE_SECTIONS = {
    "INSTALL.md": "## Which Version to Install",
    "plugin/README.md": "## Prerequisites",
}

#: A release number standing alone. The lookarounds keep an address such as
#: 127.0.0.1 from being read as the version 127.0.0, while a version that ends
#: a sentence ("0.13.0.") or opens a bold notice ("0.13.0.**") is still read.
VERSION_RE = re.compile(r"(?<!\d)(?<!\d\.)\d+\.\d+\.\d+(?!\.?\d)")

#: The sentence that names the main branch's development version. It is the one
#: governed sentence whose version follows pyproject.toml.
MAIN_VERSION_SENTENCE_RE = re.compile(
    r"An installation from the `main` branch reports the development version "
    r"(?P<version>\d+\.\d+\.\d+\.dev\d+)\."
)

#: The first line of a notice paragraph, quoted or not.
NOTICE_START_RE = re.compile(r"^(?:> )?\*\*Notice for users of ", re.MULTILINE)


def _read(relative: str) -> str:
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def section(text: str, heading: str) -> str | None:
    """The text from the line ``heading`` up to the next ``## `` heading, or None."""
    lines = text.replace("\r\n", "\n").split("\n")
    if heading not in lines:
        return None
    start = lines.index(heading)
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    return "\n".join(lines[start:end])


def ledger_marker_violations(
    ledger_section: str | None,
    released: frozenset[str],
    unreleased: frozenset[str],
) -> list[str]:
    """What is wrong with the ledger section's release-state marker."""
    if ledger_section is None:
        return [f"README.md has no {LEDGER_HEADING!r} section"]
    if LEDGER_TOOLS <= unreleased:
        if UNRELEASED_MARKER not in ledger_section:
            return [
                "the ledger tools are unreleased, but the section does not state "
                f"{UNRELEASED_MARKER!r}"
            ]
        return []
    if LEDGER_TOOLS <= released:
        if UNRELEASED_MARKER in ledger_section:
            return [
                f"the ledger tools are released, but the section still states {UNRELEASED_MARKER!r}"
            ]
        return []
    return [
        "the ledger tools are split between released and unreleased: "
        f"released {sorted(LEDGER_TOOLS & released)}, "
        f"unreleased {sorted(LEDGER_TOOLS & unreleased)}, "
        f"in neither {sorted(LEDGER_TOOLS - released - unreleased)}"
    ]


def names_the_main_version(sentences: list[str], main_version: str) -> bool:
    """Whether the main branch's sentence, if any, fits the version this tree builds.

    Between releases it names exactly that version. A release build may still name
    a development version of the same release.
    """
    if ".dev" not in main_version:
        sentences = [s.split(".dev")[0] for s in sentences]
    return sentences in ([], [main_version])


def notice_violations(
    name: str,
    notice_section: str | None,
    notice_versions: tuple[str, ...],
    install_version: str,
    main_version: str,
) -> list[str]:
    """What is wrong with the version-bound texts of one governed section."""
    heading = NOTICE_SECTIONS.get(name, "the governed section")
    if notice_section is None:
        return [f"{name}: section {heading!r} not found"]
    problems = []
    sentences = MAIN_VERSION_SENTENCE_RE.findall(notice_section)
    if not names_the_main_version(sentences, main_version):
        problems.append(
            f"{name}: the main branch's version sentence names {sentences}, but "
            f"pyproject.toml says {main_version}"
        )
    rest = MAIN_VERSION_SENTENCE_RE.sub("", notice_section)
    named_versions = set(VERSION_RE.findall(rest))
    for version in sorted(named_versions, key=_version_key):
        if version not in (*notice_versions, install_version):
            problems.append(
                f"{name}: names version {version}, which is neither in "
                f"NOTICE_VERSIONS {notice_versions} nor the version to install, "
                f"{install_version}"
            )
    if install_version not in named_versions:
        problems.append(
            f"{name}: does not name the version to install, {install_version}"
        )
    paragraphs = [
        notice_section[m.start() :].split("\n\n", 1)[0]
        for m in NOTICE_START_RE.finditer(notice_section)
    ]
    if not paragraphs:
        problems.append(f"{name}: no notice paragraph in {heading!r}")
    for paragraph in paragraphs:
        named = set(VERSION_RE.findall(paragraph))
        missing = [version for version in notice_versions if version not in named]
        if missing:
            problems.append(f"{name}: the notice does not name {missing}")
    return problems


def main_version_violations(
    released: str, install_version: str, built: str
) -> list[str]:
    """Development after a release past the version to install means stale texts."""
    if built != released and _version_key(released) > _version_key(install_version):
        return [
            f"server.json says {released}, newer than the version the install texts "
            f"name, {install_version}: rewrite the version-bound notices"
        ]
    return []


#: Wording that calls a tool unpublished, in any of the forms the plugin used.
UNRELEASED_WORDING_RE = re.compile(
    r"unreleased|not yet in a published release|no published version", re.IGNORECASE
)


def unreleased_wording(texts: dict[str, str]) -> list[str]:
    """Every place that calls something unpublished, as ``file:line: words``."""
    return [
        f"{name}:{number}: {match.group(0)}"
        for name, text in texts.items()
        for number, line in enumerate(text.splitlines(), 1)
        for match in UNRELEASED_WORDING_RE.finditer(line)
    ]


def _violations(name: str, governed: str | None, main_version: str) -> list[str]:
    return notice_violations(
        name, governed, NOTICE_VERSIONS, INSTALL_VERSION, main_version
    )


def _server_version() -> str:
    return json.loads(_read("server.json"))["version"]


def _build_version() -> str:
    return tomllib.loads(_read("pyproject.toml"))["project"]["version"]


# ---------------------------------------------------------------------------
# The real files
# ---------------------------------------------------------------------------


def test_ledger_section_states_its_release_state():
    ledger = section(_read("README.md"), LEDGER_HEADING)
    assert ledger_marker_violations(ledger, RELEASED_TOOLS, UNRELEASED_TOOLS) == []


@pytest.mark.parametrize("name", sorted(NOTICE_SECTIONS))
def test_version_notices_follow_the_notice_versions(name):
    governed = section(_read(name), NOTICE_SECTIONS[name])
    assert _violations(name, governed, _build_version()) == []


def test_main_branch_version_is_not_past_the_version_to_install():
    released, built = _server_version(), _build_version()
    assert main_version_violations(released, INSTALL_VERSION, built) == []


def test_the_version_to_install_is_past_every_notice_version():
    newest = max(NOTICE_VERSIONS, key=_version_key)
    assert _version_key(INSTALL_VERSION) > _version_key(newest)


def test_the_plugin_calls_no_published_tool_unreleased():
    """Once every tool is published, no plugin text says that one is not."""
    if UNRELEASED_TOOLS:
        pytest.skip("the main branch has unreleased tools")
    assert unreleased_wording(plugin_markdown()) == []


# ---------------------------------------------------------------------------
# The checkers on synthetic copies
# ---------------------------------------------------------------------------

#: A version just past the one to install: the next one a release would name.
_NEXT = ".".join(
    str(part + (i == 2)) for i, part in enumerate(_version_key(INSTALL_VERSION))
)
_NAMED = " and ".join(NOTICE_VERSIONS)
_DEV = f"{_NEXT}.dev0"

_LEDGER_SECTION = (
    f"{LEDGER_HEADING}\n\n"
    f"> **{UNRELEASED_MARKER}.** The asset health ledger is not in any version "
    "published on PyPI.\n\n"
    "A single diagnosis answers one question."
)

_NOTICE_SECTION = (
    "## Which Version to Install\n\n"
    f"Install version {INSTALL_VERSION} from PyPI.\n\n"
    "An installation from the `main` branch reports the development version "
    f"{_DEV}. On any version, treat a fault type as a lead.\n\n"
    f"> **Notice for users of {_NAMED}.** In {_NAMED}, a check can report a type.\n\n"
    f"- Run version {NOTICE_VERSIONS[0]} over stdio, or bind it to 127.0.0.1."
)


#: The two sets as they are while the ledger tools are unreleased.
_BEFORE = (RELEASED_TOOLS - LEDGER_TOOLS, UNRELEASED_TOOLS | LEDGER_TOOLS)


class TestLedgerMarkerChecker:
    def test_clean_section_is_green(self):
        assert ledger_marker_violations(_LEDGER_SECTION, *_BEFORE) == []

    def test_a_missing_section_is_reported(self):
        problems = ledger_marker_violations(None, *_BEFORE)
        assert problems and "no '## Asset Health Ledger' section" in problems[0]

    def test_a_deleted_marker_is_reported(self):
        without = _LEDGER_SECTION.replace(UNRELEASED_MARKER, "Ledger")
        problems = ledger_marker_violations(without, *_BEFORE)
        assert problems and "does not state" in problems[0]

    def test_a_stale_marker_is_reported(self):
        released, unreleased = _BEFORE
        problems = ledger_marker_violations(
            _LEDGER_SECTION, released | LEDGER_TOOLS, unreleased - LEDGER_TOOLS
        )
        assert problems and "still states" in problems[0]

    def test_a_split_set_is_reported_with_the_tools_named(self):
        moved = frozenset({"get_asset_history"})
        released, unreleased = _BEFORE
        problems = ledger_marker_violations(
            _LEDGER_SECTION, released | moved, unreleased - moved
        )
        assert (
            problems and "split" in problems[0] and "get_asset_history" in problems[0]
        )


class TestNoticeChecker:
    def test_clean_section_is_green(self):
        assert _violations("INSTALL.md", _NOTICE_SECTION, _DEV) == []

    def test_a_missing_section_is_reported(self):
        problems = _violations("INSTALL.md", None, _DEV)
        assert problems and "not found" in problems[0]

    def test_a_version_outside_the_notice_versions_is_reported(self):
        named_early = _NOTICE_SECTION + f"\n- Version {_NEXT} is published."
        problems = _violations("INSTALL.md", named_early, _DEV)
        assert any(
            f"names version {_NEXT}" in problem for problem in problems
        ), problems

    def test_a_version_that_ends_a_sentence_is_read(self):
        named_early = _NOTICE_SECTION + f"\n- Published as {_NEXT}."
        problems = _violations("INSTALL.md", named_early, _DEV)
        assert any(
            f"names version {_NEXT}" in problem for problem in problems
        ), problems

    def test_a_version_that_opens_a_notice_is_read(self):
        named_early = _NOTICE_SECTION.replace(
            f"> **Notice for users of {_NAMED}.**",
            f"> **Notice for users of {_NEXT}.**",
        )
        assert named_early != _NOTICE_SECTION
        problems = _violations("INSTALL.md", named_early, _DEV)
        assert any(
            f"names version {_NEXT}" in problem for problem in problems
        ), problems

    def test_a_development_version_outside_its_sentence_is_reported(self):
        # Only the main branch's own sentence may name the development version.
        named = _NOTICE_SECTION + f"\n- Version {_DEV} is published."
        problems = _violations("INSTALL.md", named, _DEV)
        assert any(
            f"names version {_NEXT}" in problem for problem in problems
        ), problems

    @pytest.mark.parametrize("built", [_DEV, _NEXT])
    def test_the_main_version_sentence_may_be_left_out(self, built):
        without = _NOTICE_SECTION.replace(
            f"reports the development version {_DEV}.", "is newer."
        )
        assert without != _NOTICE_SECTION
        assert _violations("INSTALL.md", without, built) == []

    def test_a_section_without_the_version_to_install_is_reported(self):
        without = _NOTICE_SECTION.replace(f"version {INSTALL_VERSION}", "it")
        assert without != _NOTICE_SECTION
        problems = _violations("INSTALL.md", without, _DEV)
        assert problems == [
            f"INSTALL.md: does not name the version to install, {INSTALL_VERSION}"
        ]

    def test_a_notice_that_drops_a_notice_version_is_reported(self):
        # The notice keeps its opening but leaves out the newest notice version.
        kept = " and ".join(NOTICE_VERSIONS[:-1]) or "earlier versions"
        dropped = _NOTICE_SECTION.replace(
            f"**Notice for users of {_NAMED}.** In {_NAMED},",
            f"**Notice for users of {kept}.** In {kept},",
        )
        assert dropped != _NOTICE_SECTION
        problems = _violations("INSTALL.md", dropped, _DEV)
        assert any(
            "the notice does not name" in problem for problem in problems
        ), problems

    def test_a_section_without_a_notice_is_reported(self):
        without = _NOTICE_SECTION.replace("> **Notice for users of", "> **For users of")
        problems = _violations("INSTALL.md", without, _DEV)
        assert any("no notice paragraph" in problem for problem in problems), problems

    def test_a_release_build_may_keep_its_last_development_version(self):
        assert _violations("INSTALL.md", _NOTICE_SECTION, _NEXT) == []

    @pytest.mark.parametrize("built", [f"{_NEXT}.dev1", "99.0.0", "99.0.0.dev0"])
    def test_a_main_version_sentence_off_the_build_version_is_reported(self, built):
        problems = _violations("INSTALL.md", _NOTICE_SECTION, built)
        assert any(
            "version sentence names" in problem for problem in problems
        ), problems

    def test_an_address_is_not_read_as_a_version(self):
        assert "127.0.0.1" in _NOTICE_SECTION
        assert VERSION_RE.findall("bind it to 127.0.0.1") == []
        assert _violations("INSTALL.md", _NOTICE_SECTION, _DEV) == []

    def test_the_next_section_is_not_governed(self):
        # A version in the section after the governed one is not a notice text.
        page = _NOTICE_SECTION + f"\n\n## From Source\n\nAny Python {_NEXT} works."
        governed = section(page, "## Which Version to Install")
        assert governed.rstrip("\n") == _NOTICE_SECTION
        assert _violations("INSTALL.md", governed, _DEV) == []


class TestUnreleasedWording:
    @pytest.mark.parametrize(
        "line",
        [
            "- a_tool (unreleased, experimental)",
            "tools listed under Unreleased in the CHANGELOG",
            "`a_tool` is not yet in a published release",
            "No published version has every tool",
        ],
    )
    def test_each_form_is_reported_with_its_place(self, line):
        problems = unreleased_wording({"s.md": f"# A\n{line}\n"})
        assert problems and problems[0].startswith("s.md:2: ")

    def test_a_first_version_is_not_reported(self):
        line = "- a_tool (from server version 0.14.0)"
        assert unreleased_wording({"s.md": line}) == []


class TestMainVersionChecker:
    def test_development_after_a_release_past_the_texts_is_reported(self):
        problems = main_version_violations(_NEXT, INSTALL_VERSION, "99.0.0.dev0")
        assert problems and "newer than the version the install texts" in problems[0]

    def test_the_release_build_itself_passes(self):
        assert main_version_violations(_NEXT, INSTALL_VERSION, _NEXT) == []

    def test_development_after_the_version_to_install_passes(self):
        assert main_version_violations(INSTALL_VERSION, INSTALL_VERSION, _DEV) == []
