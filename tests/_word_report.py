"""What the Word report writes, readable with and without python-docx.

python-docx is optional and CI's test jobs do not install it, so a test that
needs it never runs there. ``write_stand_in`` runs the real writer on a
document object that only records text; ``write_real`` uses the library.
Both return the headings, paragraphs and table cells, and the writer's reply.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from predictive_maintenance_mcp import report_generator


class _Paragraph:
    def __init__(self, text: str) -> None:
        self.text = text

    def add_run(self, text: str) -> SimpleNamespace:
        self.text += text
        return SimpleNamespace(bold=None)


class _Row:
    def __init__(self, columns: int) -> None:
        self.cells = [SimpleNamespace(text="") for _ in range(columns)]


class _Table:
    alignment = None

    def __init__(self, rows: int, columns: int) -> None:
        self.columns = columns
        self.rows = [_Row(columns) for _ in range(rows)]

    def add_row(self) -> _Row:
        self.rows.append(_Row(self.columns))
        return self.rows[-1]


class StandInDocument:
    """The part of ``docx.Document`` the writer uses, recording its text."""

    last: "StandInDocument"

    def __init__(self) -> None:
        self.styles = {"Normal": SimpleNamespace(font=SimpleNamespace())}
        self.paragraphs: list[_Paragraph] = []
        self.tables: list[_Table] = []
        StandInDocument.last = self

    def add_paragraph(self, text: str = "") -> _Paragraph:
        self.paragraphs.append(_Paragraph(text))
        return self.paragraphs[-1]

    def add_heading(self, text: str, level: int = 1) -> _Paragraph:
        return self.add_paragraph(text)

    def add_table(self, rows: int, cols: int, style: str) -> _Table:
        self.tables.append(_Table(rows, cols))
        return self.tables[-1]

    def save(self, path: str) -> None:
        Path(path).write_bytes(b"stand-in")


def _texts(document: Any) -> list[str]:
    cells = [c.text for t in document.tables for row in t.rows for c in row.cells]
    return [p.text for p in document.paragraphs] + cells


def write_stand_in(
    sections: dict[str, Any], monkeypatch: pytest.MonkeyPatch, folder: Path
) -> tuple[list[str], dict[str, Any]]:
    for name, value in {
        "HAS_DOCX": True,
        "DocxDocument": StandInDocument,
        "Pt": float,
        "WD_TABLE_ALIGNMENT": SimpleNamespace(CENTER=None),
        "REPORTS_DIR": folder,
    }.items():
        monkeypatch.setattr(report_generator, name, value, raising=False)
    reply = report_generator.save_diagnostic_report_docx("signal", sections)
    return _texts(StandInDocument.last), reply


def write_real(
    sections: dict[str, Any], monkeypatch: pytest.MonkeyPatch, folder: Path
) -> tuple[list[str], dict[str, Any]]:
    docx = pytest.importorskip("docx", reason="python-docx not installed")
    monkeypatch.setattr(report_generator, "REPORTS_DIR", folder)
    reply = report_generator.save_diagnostic_report_docx("signal", sections)
    return _texts(docx.Document(reply["file_path"])), reply
