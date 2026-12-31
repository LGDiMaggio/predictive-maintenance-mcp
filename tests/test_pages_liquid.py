"""The Pages site must not contain text that Jekyll reads as Liquid.

GitHub Pages builds ``docs/`` with Jekyll, which runs every page it renders
through Liquid first, code spans and code blocks included. A literal ``{{`` or
``{%`` there opens a Liquid tag: a malformed one fails the whole Pages build,
and a well-formed one is silently replaced by whatever it evaluates to.

Pages renders every Markdown file under ``docs/`` (front matter is optional
there) and every other file that starts with front matter, except the files
``docs/_config.yml`` excludes and those with a path part that starts with
``_`` or ``.``. In those files, write such text as HTML entities
(``&#123;&#123;``) or inside a ``raw`` block.
"""

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS = REPO_ROOT / "docs"
MARKDOWN = {".md", ".markdown", ".mkdown", ".mkd", ".mkdn"}

#: A raw block as Liquid 4.0.4, the version Pages runs, closes it: lower case,
#: and no "-" before ``endraw``. Anything else still breaks the build.
_RAW_BLOCK = re.compile(r"(?<!\{)\{%-?\s*raw\s*-?%\}.*?\{%\s*endraw\s*-?%\}", re.DOTALL)
_OPENER = re.compile(r"\{\{|\{%")


def rendered_pages(docs: Path) -> list[Path]:
    """The files under ``docs`` that Jekyll renders, so runs through Liquid."""
    config = yaml.safe_load((docs / "_config.yml").read_text(encoding="utf-8")) or {}
    excluded = {str(entry).strip("/") for entry in config.get("exclude") or []}
    pages = []
    for path in sorted(docs.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(docs)
        if any(part.startswith(("_", ".")) for part in relative.parts):
            continue
        if relative.as_posix() in excluded or relative.parts[0] in excluded:
            continue
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        if path.suffix.lower() in MARKDOWN or text.startswith("---"):
            pages.append(path)
    return pages


def liquid_openers(text: str) -> list[int]:
    """Line numbers of ``{{`` or ``{%`` outside ``raw`` blocks."""

    def blank(match: re.Match[str]) -> str:
        # Keep the line count, so later hits report their own line.
        return "\n" * match.group(0).count("\n")

    stripped = _RAW_BLOCK.sub(blank, text)
    return [
        number
        for number, line in enumerate(stripped.splitlines(), 1)
        if _OPENER.search(line)
    ]


def test_no_page_the_site_renders_opens_a_liquid_tag():
    pages = rendered_pages(DOCS)
    assert DOCS / "QUALITY_AUDITS.md" in pages
    found = [
        f"{page.relative_to(REPO_ROOT).as_posix()}:{line}"
        for page in pages
        for line in liquid_openers(page.read_text(encoding="utf-8"))
    ]
    assert found == [], (
        "Jekyll reads these as Liquid, even in code spans; write the braces "
        "as &#123; or wrap the text in a raw block: " + ", ".join(found)
    )


def test_openers_in_code_spans_and_blocks_are_found():
    text = "a\nits name starts with `${{`.\n```\n{% if x %}\n```\n"
    assert liquid_openers(text) == [2, 4]


def test_entities_and_raw_blocks_are_not_openers():
    text = (
        "starting with <code>$&#123;&#123;</code>.\n"
        "{% raw %}\n${{ steps.build.outputs.verdict }}\n{% endraw %}\n"
        "a {{ after\n"
    )
    assert liquid_openers(text) == [5]


@pytest.mark.parametrize(
    "text",
    [
        "{%- raw -%}${{ x }}{%- endraw -%}",
        "{% RAW %}${{ x }}{% ENDRAW %}",
        "{{% raw %}x{% endraw %}",
    ],
    ids=["dash-before-endraw", "upper-case", "brace-before-raw"],
)
def test_raw_blocks_that_liquid_does_not_accept_hide_nothing(text):
    assert liquid_openers(text) == [1]


def test_excluded_and_underscore_files_are_not_rendered(tmp_path):
    (tmp_path / "_config.yml").write_text(
        "exclude:\n  - SKIPPED.md\n  - notes\n", encoding="utf-8"
    )
    for name in ("PAGE.md", "SKIPPED.md", "notes/X.md", "_layouts/L.md", "plain.css"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{{", encoding="utf-8")
    (tmp_path / "front.html").write_text("---\n---\n{{", encoding="utf-8")
    assert {p.name for p in rendered_pages(tmp_path)} == {"PAGE.md", "front.html"}
