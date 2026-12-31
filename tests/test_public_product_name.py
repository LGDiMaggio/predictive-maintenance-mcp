"""Public pages name the product in full, never by its internal abbreviation.

The public product name is "Predictive Maintenance MCP". Public texts do not use
the abbreviation. Technical identifiers that contain it (PMM_* environment
variables, window.PMM_DEMO) are not prose and stay as they are: the word-boundary
pattern below does not match them.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

ABBREVIATION = re.compile(r"\bPMM\b|\bPM-MCP\b")

# These files are not checked: solution notes, the AI safety demonstration and
# the forecasting guide.
EXCLUDED_PREFIXES = (
    "docs/plans/",
    "docs/solutions/",
    "docs/ai-safety/",
)
EXCLUDED_FILES = {"docs/guides/forecast-model-backend.md"}


def _public_pages() -> list[str]:
    pages: set[Path] = set(REPO_ROOT.glob("*.md"))
    for folder in ("docs", "plugin"):
        for suffix in ("*.md", "*.html"):
            pages.update((REPO_ROOT / folder).rglob(suffix))
    rel = sorted(p.relative_to(REPO_ROOT).as_posix() for p in pages)
    return [
        r
        for r in rel
        if not r.startswith(EXCLUDED_PREFIXES) and r not in EXCLUDED_FILES
    ]


PUBLIC_PAGES = _public_pages()


def test_the_site_and_readme_are_covered():
    for page in (
        "README.md",
        "docs/index.html",
        "docs/features.html",
        "docs/developers.html",
        "docs/get-started.html",
        "docs/demo/index.html",
    ):
        assert page in PUBLIC_PAGES, page


@pytest.mark.parametrize("page", PUBLIC_PAGES)
def test_public_page_uses_the_full_product_name(page):
    text = (REPO_ROOT / page).read_text(encoding="utf-8")
    hits = sorted({m.group(0) for m in ABBREVIATION.finditer(text)})
    assert hits == [], f"{page}: write 'Predictive Maintenance MCP', not {hits}"
