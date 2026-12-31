"""
Test suite for Predictive Maintenance MCP Server.

Tests cover:
- Signal analysis tools (FFT, Envelope, ISO 20816-3)
- Machine learning tools (Feature extraction, Training, Prediction)
- Visualization tools
- Guided workflows
- Safety features (parameter validation)
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import importlib.util
import json
import logging
import os
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"

# --------------------------------------------------------------------------
# Import provenance: test the tree these tests live in, not some other one.
#
# `pip install -e .` writes a MetaPathFinder whose MAPPING hardcodes ONE
# absolute path -- the checkout that ran the install. Every git worktree
# sharing that venv therefore imports `predictive_maintenance_mcp` from the
# primary checkout, and the suite silently exercises source the author never
# edited. This has cost four separate sessions real time; the tell was
# nonsense like a tool count or a __version__ that matched no file on disk.
#
# It cannot be fixed by putting src/ on sys.path. The package is imported by
# its installed name, and there is no directory literally named
# `predictive_maintenance_mcp` in this tree -- pyproject maps the name onto
# src/ via [tool.setuptools.package-dir]. (A `sys.path.insert(0, src)` line
# lived here for exactly that reason and did nothing: nothing bare-imports
# `server`, and every intra-src import is relative.)
#
# So bind the name to THIS tree explicitly. setuptools appends its finder to
# sys.meta_path, i.e. behind PathFinder; inserting at position 0 puts this
# one ahead of both. Sub-packages resolve through the parent's __path__ and
# need no special handling.
#
# In CI and in the primary checkout the editable install already points here,
# so this resolves to the same files and changes nothing. It only diverges
# where today's behaviour is wrong.
# --------------------------------------------------------------------------

_PKG = "predictive_maintenance_mcp"
_ALLOW_INSTALLED = os.environ.get("PMM_TEST_ALLOW_INSTALLED") == "1"


class _LocalTreeFinder:
    """Resolve the package from this checkout, ahead of any editable install."""

    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if fullname != _PKG:
            return None
        return importlib.util.spec_from_file_location(
            fullname,
            SRC_DIR / "__init__.py",
            submodule_search_locations=[str(SRC_DIR)],
        )


if not _ALLOW_INSTALLED and _LocalTreeFinder not in sys.meta_path:
    sys.meta_path.insert(0, _LocalTreeFinder)


def _assert_import_provenance() -> None:
    """Fail loudly at collection if the package resolves outside this tree.

    The pin above should make this unreachable. It stays because the failure
    it guards is silent: without it, a wrong-tree import produces a green
    suite that proves nothing.
    """
    if _ALLOW_INSTALLED:
        return

    import predictive_maintenance_mcp as pkg

    resolved = Path(pkg.__file__).resolve()
    # Exact identity, not containment under REPO_ROOT. Worktrees live at
    # <primary>/.claude/worktrees/<name> and .venv lives under the root, so
    # `is_relative_to(REPO_ROOT)` silently accepts a SIBLING worktree's
    # source and a non-editable copy inside our own site-packages -- both of
    # which mean edits to src/ do nothing while this guard reports success.
    if resolved == (SRC_DIR / "__init__.py").resolve():
        return

    raise RuntimeError(
        "predictive_maintenance_mcp resolved OUTSIDE this checkout -- these "
        "tests would exercise source you are not editing.\n"
        f"  this checkout : {REPO_ROOT}\n"
        f"  imported from : {resolved}\n"
        "\n"
        "Usual cause: a shared venv whose `pip install -e .` was run from a "
        "different checkout (its finder hardcodes that absolute path), plus "
        "something importing the package before this conftest loaded.\n"
        "\n"
        "Fix: give this worktree its own environment --\n"
        "  python scripts/setup-worktree.py\n"
        "\n"
        "PMM_TEST_ALLOW_INSTALLED=1 disables this pin for diagnosis. It is "
        "not a supported way to run the suite: the provenance tests assert "
        "the pinned invariant directly and will skip, so a green run under "
        "that flag proves less than a normal one."
    )


_assert_import_provenance()


#: Bootstrap that reproduces the pin inside a child interpreter.
#:
#: The pin lives in this conftest, which a subprocess never loads -- so a test
#: that shells out to ``sys.executable`` gets the editable install's hardcoded
#: MAPPING and silently probes the PRIMARY checkout. That is the same defect
#: this file exists to close, one process boundary away, and it hits exactly
#: the tests that shell out *because* in-process capture could not answer
#: their question (see tests/test_no_client_logging.py).
SUBPROCESS_PIN = f"""\
import importlib.util as _ilu, sys as _sys
_SRC = {str(SRC_DIR)!r}
class _Pin:
    @classmethod
    def find_spec(cls, name, path=None, target=None):
        if name != {_PKG!r}:
            return None
        return _ilu.spec_from_file_location(
            name, _SRC + '/__init__.py', submodule_search_locations=[_SRC])
_sys.meta_path.insert(0, _Pin)
"""

# Test data directory
TEST_DATA_DIR = REPO_ROOT / "data" / "signals" / "real_train"

#: Modules that imported ``DATA_DIR`` BY VALUE (``from ..config import
#: DATA_DIR``). Redirecting the data directory means patching each of them:
#: patching ``config`` alone leaves the other three pointing at the checkout.
DATA_DIR_IMPORT_SITES = (
    "predictive_maintenance_mcp.config.DATA_DIR",
    "predictive_maintenance_mcp.signal_acquisition.loaders.DATA_DIR",
    "predictive_maintenance_mcp.signal_acquisition.repository.DATA_DIR",
    "predictive_maintenance_mcp.mcp_tools.acquisition_tools.DATA_DIR",
)


def patch_data_dir(monkeypatch, signals_dir: Path) -> None:
    """Point every ``DATA_DIR`` import site at ``signals_dir``."""
    for target in DATA_DIR_IMPORT_SITES:
        monkeypatch.setattr(target, signals_dir)


# Fixtures


@pytest.fixture(autouse=True)
def _no_recorded_transport():
    """A test that runs ``server.main`` records a transport for the whole
    process; the next test must not inherit the call-origin decision."""
    from predictive_maintenance_mcp.mcp_tools._call_origin import _SERVER

    yield
    _SERVER.update(transport=None, host=None)


@pytest.fixture
def sandbox_data_dir(tmp_path, monkeypatch) -> Path:
    """An empty ``data/signals`` sandbox seen by every ``DATA_DIR`` import site.

    The shared form of the four-module monkeypatch that test_error_contract,
    test_raw_ingestion_e2e and test_acquisition_tools each spelled out by
    hand; fixtures that pre-populate a directory can call ``patch_data_dir``
    directly.
    """
    signals_dir = tmp_path / "data" / "signals"
    signals_dir.mkdir(parents=True)
    patch_data_dir(monkeypatch, signals_dir)
    return signals_dir


@pytest.fixture(autouse=True)
def ledger_dir(tmp_path, monkeypatch) -> Path:
    """Every test gets its own asset-ledger directory under ``tmp_path``.

    Autouse and fail-closed: ``config.get_ledger_dir()`` reads
    ``PMM_LEDGER_DIR`` at each call, so no test can write into the
    checkout's ``data/ledger/`` (which OneDrive would sync) by forgetting to
    set it. The directory is NOT created here; the ledger store creates it
    on first append. A test that needs another location overrides the
    variable itself.
    """
    target = tmp_path / "ledger"
    monkeypatch.setenv("PMM_LEDGER_DIR", str(target))
    return target


#: Variables that widen what the signal import may read; cleared for every
#: test so an operator's own settings never leak into one.
IMPORT_ACCESS_VARIABLES = (
    "PMM_IMPORT_ROOTS",
    "PMM_IMPORT_ALLOW_REMOTE",
    "PMM_IMPORT_REMOTE_ROOTS",
    "PMM_ALLOW_NETWORK_DATA_DIR_ACCESS",
)


@pytest.fixture(autouse=True)
def import_dir(tmp_path, monkeypatch) -> Path:
    """Every test gets its own import record directory under ``tmp_path``.

    The ``ledger_dir`` pattern: ``config.get_import_dir()`` reads
    ``PMM_IMPORT_DIR`` at each call, so no test writes into the checkout's
    ``data/imports/``. The import-root variables are cleared as well; a
    test that needs one sets it itself.
    """
    target = tmp_path / "imports"
    monkeypatch.setenv("PMM_IMPORT_DIR", str(target))
    for name in IMPORT_ACCESS_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return target


@pytest.fixture(
    params=[pytest.param(None, id="recording", marks=pytest.mark.research_data)]
)
def sample_healthy_signal():
    """Load baseline healthy signal."""
    from _research_data import require_recordings

    signal_path = TEST_DATA_DIR / "baseline_1.csv"
    require_recordings(signal_path)

    df = pd.read_csv(signal_path, header=None)
    return df.iloc[:, 0].values


@pytest.fixture(
    params=[pytest.param(None, id="recording", marks=pytest.mark.research_data)]
)
def sample_faulty_signal():
    """Load outer race fault signal."""
    from _research_data import require_recordings

    signal_path = TEST_DATA_DIR / "OuterRaceFault_1.csv"
    require_recordings(signal_path)

    df = pd.read_csv(signal_path, header=None)
    return df.iloc[:, 0].values


@pytest.fixture(
    params=[pytest.param(None, id="recording", marks=pytest.mark.research_data)]
)
def sample_metadata():
    """Load metadata for baseline signal."""
    from _research_data import require_recordings

    metadata_path = TEST_DATA_DIR / "baseline_1_metadata.json"
    require_recordings(metadata_path)

    with open(metadata_path, "r") as f:
        return json.load(f)


@pytest.fixture
def synthetic_sine_signal():
    """Generate synthetic sine wave for controlled testing."""
    fs = 10000  # 10 kHz
    duration = 2.0  # 2 seconds
    freq = 50.0  # 50 Hz

    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    signal = np.sin(2 * np.pi * freq * t)

    return signal, fs, freq


@pytest.fixture
def temp_csv_file(tmp_path, synthetic_sine_signal):
    """Create temporary CSV file with synthetic signal."""
    signal, fs, freq = synthetic_sine_signal

    csv_path = tmp_path / "test_signal.csv"
    pd.DataFrame(signal).to_csv(csv_path, index=False, header=False)

    return csv_path, fs, freq


def write_raw_file(path: Path, values, dtype: str = "<f4") -> np.ndarray:
    """Write ``values`` to ``path`` as a headerless raw binary dump.

    Shared helper for the raw-ingestion tests (loader, repository, and tool
    layers all need the same little blob). Returns the written array so
    callers can assert round-trips against it.
    """
    arr = np.asarray(values, dtype=np.dtype(dtype))
    arr.tofile(path)
    return arr


@pytest.fixture
def package_caplog(caplog):
    """``caplog``, wired to the package logger instead of root.

    ``server.configure_logging`` sets ``propagate = False`` on the package
    logger, deliberately: root's configuration belongs to whoever reached it
    first, and a host that points root at stdout would otherwise move every
    tool's narration onto the stdio transport's JSON-RPC channel.

    The cost is that caplog's handler — which pytest installs on root — never
    sees these records, so it has to be attached directly. A test that skips
    this fixture and asserts on plain ``caplog.records`` is not lenient, it is
    vacuous: it will see nothing from this package at all.
    """
    from predictive_maintenance_mcp import server

    pkg = logging.getLogger(server.PACKAGE_LOGGER)
    pkg.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger=server.PACKAGE_LOGGER)
    try:
        yield caplog
    finally:
        pkg.removeHandler(caplog.handler)


@pytest.fixture(scope="session")
def server_env(tmp_path_factory) -> dict[str, str]:
    """Environment for a program that starts the server: this checkout's code, and none of the user's own folders."""
    pin = tmp_path_factory.mktemp("pin")
    (pin / "sitecustomize.py").write_text(SUBPROCESS_PIN, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PMM_", "PDM_"))}
    paths = [str(pin), env.get("PYTHONPATH", "")]
    return {**env, "PYTHONPATH": os.pathsep.join(filter(None, paths))}


@pytest.fixture(scope="session")
def demo_case_run(tmp_path_factory, server_env) -> Path:
    """One build of the pump example (examples/demo_case). Copy the server project before changing it."""
    out = tmp_path_factory.mktemp("demo_case") / "run"
    script = REPO_ROOT / "examples" / "demo_case" / "build_demo.py"
    # Generous: the server's first start imports the scientific stack.
    subprocess.run(
        [sys.executable, str(script), "--out", str(out)],
        check=True,
        timeout=900,
        cwd=REPO_ROOT,
        env=server_env,
    )
    return out
