"""The tutorial notebooks run from the first cell to the last.

``test_doc_drift.py`` finds an import or a tool name that is gone. It cannot
see a changed signature or a changed result, which break a notebook as surely.
The cells use only the package, NumPy and the standard library, so they run
here without Jupyter.
"""

import json
import tempfile
from pathlib import Path

import pytest

NOTEBOOKS = sorted(
    (Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"),
    key=lambda path: path.name,
)


def test_the_notebooks_are_found():
    assert len(NOTEBOOKS) >= 3


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_every_cell_runs(path, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    namespace: dict = {"__name__": "__main__"}
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    code = [
        (i, "".join(c["source"]))
        for i, c in enumerate(cells, 1)
        if c["cell_type"] == "code"
    ]
    assert code
    for number, source in code:
        exec(compile(source, f"{path.name}, cell {number}", "exec"), namespace)
    assert capsys.readouterr().out.strip()
