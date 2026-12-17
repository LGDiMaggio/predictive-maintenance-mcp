"""The prepared catalog stays in step with the server's real lists.

Over stdio the server answers the tool, prompt and resource lists from
``src/_prepared_catalog.py`` while its scientific libraries load, but only when
the catalog's key matches the installed package, MCP SDK and pydantic versions
(``server.catalog_key``), and it compares the catalog with its real lists before
any call runs. These tests catch a stale catalog before that, on every runner:
the key must name this package version and the versions in ``uv.lock``, and the
names, titles, descriptions, input schemas and annotations of the tools, and the
prompts and resources, must be those of a fresh generation. Where the catalog's
versions are the installed ones, every field must match. Regenerate it with
``python -m tools.prepared_catalog``.
"""

import asyncio
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from conftest import SUBPROCESS_PIN

REPO = Path(__file__).resolve().parents[1]
TARGET = REPO / "src" / "_prepared_catalog.py"


@pytest.fixture(scope="module")
def live():
    from predictive_maintenance_mcp import mcp, server  # noqa: F401

    return asyncio.run(server.live_catalog())


@pytest.fixture(scope="module")
def shipped():
    from predictive_maintenance_mcp import _prepared_catalog

    return json.loads(_prepared_catalog.CATALOG)


#: How to bring the catalog back in step; every failure below names it.
REMEDY = "run python -m tools.prepared_catalog and commit src/_prepared_catalog.py"

#: Compared on every runner. Generated with mcp 2.0.0 and 2.3.0 and pydantic
#: 2.12.0 and 2.14.4, the four lists were identical, so nothing is normalized.
#: Output schemas and order are compared where the catalog's versions are the
#: installed ones, and by the server itself before it runs any call.
TOOL_FIELDS = ("name", "title", "description", "inputSchema", "annotations")


def _parity(catalog: dict) -> dict:
    return {
        "tool": {
            t["name"]: {field: t.get(field) for field in TOOL_FIELDS}
            for t in catalog["tools"]
        },
        "prompt": {p["name"]: p for p in catalog["prompts"]},
        "resource": {r["uri"]: r for r in catalog["resources"]},
        "resource template": {
            r["uriTemplate"]: r for r in catalog["resource_templates"]
        },
    }


def _differences(shipped: dict, fresh: dict) -> list[str]:
    found = []
    stale, real = _parity(shipped), _parity(fresh)
    for kind in real:
        for name in sorted({*stale[kind], *real[kind]}):
            old, new = stale[kind].get(name), real[kind].get(name)
            if old is None:
                found.append(f"{kind} {name} is missing")
            elif new is None:
                found.append(f"{kind} {name} no longer exists")
            elif old != new:
                fields = sorted(k for k in {*old, *new} if old.get(k) != new.get(k))
                found.append(f"{kind} {name}: {', '.join(fields)} changed")
    return found


def _locked_versions() -> dict[str, str]:
    lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))
    names = ("mcp", "mcp-types", "pydantic", "pydantic-core")
    return {p["name"]: p["version"] for p in lock["package"] if p["name"] in names}


def test_the_committed_catalog_matches_a_fresh_generation(live, shipped):
    import predictive_maintenance_mcp as package
    from predictive_maintenance_mcp import server

    key = shipped["key"]
    assert key["predictive-maintenance-mcp"] == package.__version__, (
        f"the catalog was generated for version {key['predictive-maintenance-mcp']} "
        f"of the package, which is now {package.__version__}: {REMEDY}"
    )
    locked = _locked_versions()
    stale = {k: v for k, v in locked.items() if key.get(k) != v}
    assert not stale, (
        f"the catalog was generated for other versions than uv.lock's {stale}: "
        f"{REMEDY}"
    )
    # As the server serves it: each description as this Python stores docstrings.
    here = server.as_this_python(shipped)
    differences = _differences(here, live)
    assert not differences, (
        f"the catalog no longer matches the server: {'; '.join(differences)}. "
        f"{REMEDY}"
    )
    if server._prepared.refusal() is None:
        exact = here == live
        assert exact, f"the catalog differs from the server's lists: {REMEDY}"
    assert len(live["tools"]) == 44


def test_the_catalog_file_is_what_the_generator_writes_here(live):
    from predictive_maintenance_mcp import server
    from tools import prepared_catalog

    if server._prepared.refusal() is not None:
        pytest.skip(
            "other versions than the catalog's: the server does not use it here"
        )
    if server.as_compiled_docstring(prepared_catalog.INDENTED) != (
        prepared_catalog.INDENTED
    ):
        pytest.skip("this Python rewrites docstrings: the generator refuses to run")
    assert TARGET.read_text(encoding="utf-8").replace("\r\n", "\n") == (
        prepared_catalog.build()
    )


def test_a_catalog_for_other_versions_is_refused_by_name(shipped, tmp_path):
    from predictive_maintenance_mcp import server

    other = json.loads(json.dumps(shipped))
    other["key"] = {**server.catalog_key(), "pydantic": "0.0.0", "mcp": "0.0.0"}
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(other), encoding="utf-8")
    catalog = server._PreparedCatalog()
    catalog.source = path

    assert catalog.refusal() == (
        "the prepared catalog was generated for other versions of mcp, pydantic"
    )


def test_what_the_server_lists_from_the_catalog_is_each_entry_unchanged(shipped):
    from mcp.types import Prompt, Tool

    from predictive_maintenance_mcp import server

    catalog = server._PreparedCatalog()
    catalog._data = shipped
    here = server.as_this_python(shipped)
    for kind, model in (("tools", Tool), ("prompts", Prompt)):
        again = server._dump(catalog.listed(kind, model))
        assert again == here[kind]


def _python_3_13_rule(text: str) -> str:
    """What Python 3.13 and later do to a docstring, for runs on 3.11 and 3.12:
    the first line loses its leading space, the later lines their common
    indentation."""
    first, *rest = text.expandtabs().split("\n")
    margins = [len(line) - len(line.lstrip()) for line in rest if line.strip()]
    margin = min(margins, default=0)
    later = [line[margin:] if line.strip() else "" for line in rest]
    return "\n".join([first.lstrip(), *later])


def test_on_a_python_that_strips_docstrings_the_catalog_still_matches(
    live, shipped, monkeypatch
):
    """The catalog is generated on 3.11 or 3.12. Where the running Python
    strips docstring indentation, the server must serve and verify the
    descriptions as that Python stores them, or its first call fails."""
    from mcp.types import Prompt, Tool

    from predictive_maintenance_mcp import server

    # The committed catalog holds the descriptions as written, indented, on
    # every Python; the live lists of a stripping Python are those, stripped.
    written = {kind: shipped[kind] for kind in live}
    shaped = {
        kind: [
            (
                {**item, "description": _python_3_13_rule(item["description"])}
                if isinstance(item.get("description"), str)
                else item
            )
            for item in items
        ]
        for kind, items in written.items()
    }
    assert shaped["tools"] != written["tools"]  # the descriptions are indented

    async def shaped_live():
        return shaped

    monkeypatch.setattr(server, "as_compiled_docstring", _python_3_13_rule)
    monkeypatch.setattr(server, "live_catalog", shaped_live)
    catalog = server._PreparedCatalog()
    catalog._data = shipped

    assert server._dump(catalog.listed("tools", Tool)) == shaped["tools"]
    assert server._dump(catalog.listed("prompts", Prompt)) == shaped["prompts"]
    catalog.verify()


def described():
    """
    First line.

        Kept relative indentation.
    Last line.
    """


DESCRIBED = (
    "\n    First line.\n\n        Kept relative indentation.\n    Last line.\n    "
)


def test_descriptions_pass_through_this_pythons_own_compiler():
    """On 3.11 and 3.12 nothing changes; from 3.13 the compiler's own rule."""
    from predictive_maintenance_mcp import server

    assert server.as_compiled_docstring(DESCRIBED) == described.__doc__
    assert server.as_compiled_docstring("one line") == "one line"


def test_the_generator_refuses_a_python_that_strips_docstrings(monkeypatch):
    from predictive_maintenance_mcp import server
    from tools import prepared_catalog

    monkeypatch.setattr(server, "as_compiled_docstring", _python_3_13_rule)

    with pytest.raises(SystemExit) as refused:
        prepared_catalog.build()
    assert str(refused.value) == (
        "this Python strips the indentation of docstrings (Python 3.13 and later), "
        "and the catalog keeps descriptions as written: generate it with Python "
        "3.11 or 3.12"
    )


def test_the_lists_do_not_depend_on_the_configuration(live, tmp_path):
    """Two project folders and limits: the same lists, so no setting enters the key."""
    code = (
        "import asyncio, json\n"
        "from predictive_maintenance_mcp import mcp, server\n"
        "print(json.dumps(asyncio.run(server.live_catalog())))\n"
    )
    seen = []
    for name, extra in (("a", {}), ("b", {"PMM_MAX_SIGNAL_SIZE": "12345"})):
        env = {
            k: v for k, v in os.environ.items() if not k.startswith(("PMM_", "PDM_"))
        }
        env.update(PDM_PROJECT_DIR=str(tmp_path / name), **extra)
        done = subprocess.run(
            [sys.executable, "-c", SUBPROCESS_PIN + code],
            capture_output=True,
            text=True,
            env=env,
            timeout=240,
        )
        assert done.returncode == 0, done.stderr[-2000:]
        seen.append(json.loads(done.stdout.splitlines()[-1]))

    assert seen[0] == seen[1] == live


def _catalog_file(tmp_path, data: dict, name: str):
    from predictive_maintenance_mcp import server

    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    catalog = server._PreparedCatalog()
    catalog.source = path
    return catalog


def test_a_catalog_that_cannot_be_read_is_refused_by_name(tmp_path):
    from predictive_maintenance_mcp import server

    absent = server._PreparedCatalog()
    absent.source = tmp_path / "absent.json"
    garbled = _catalog_file(tmp_path, {}, "garbled.json")
    garbled.source.write_text("{not json", encoding="utf-8")

    assert absent.refusal().startswith(
        "the prepared catalog cannot be read (FileNotFoundError: "
    )
    assert garbled.refusal().startswith(
        "the prepared catalog cannot be read (JSONDecodeError: "
    )


def test_a_catalog_generated_for_this_installation_applies(tmp_path):
    from predictive_maintenance_mcp import server

    catalog = _catalog_file(tmp_path, {"key": server.catalog_key()}, "here.json")

    assert catalog.refusal() is None


def test_a_missing_catalog_package_counts_as_another_version(monkeypatch, tmp_path):
    from predictive_maintenance_mcp import server

    catalog = _catalog_file(tmp_path, {"key": server.catalog_key()}, "here.json")
    installed = server.metadata.version

    def version(name):
        if name == "pydantic-core":
            raise server.metadata.PackageNotFoundError(name)
        return installed(name)

    monkeypatch.setattr(server.metadata, "version", version)

    assert server.catalog_key()["pydantic-core"] == ""
    assert catalog.refusal() == (
        "the prepared catalog was generated for other versions of pydantic-core"
    )


def test_entries_without_a_description_pass_through_unchanged():
    from predictive_maintenance_mcp import server

    catalog = {
        "tools": [{"name": "t"}],
        "prompts": [{"name": "p", "description": None}],
        "resources": [{"name": "r", "uri": "file:///r"}],
        "resource_templates": [],
    }

    assert server.as_this_python(catalog) == catalog


def test_verify_names_the_lists_that_differ(live, tmp_path):
    from predictive_maintenance_mcp import server

    same = {"key": server.catalog_key(), **json.loads(json.dumps(live))}
    changed = json.loads(json.dumps(same))
    changed["tools"][0]["description"] += " Changed."
    changed["prompts"][0]["description"] = "Changed."

    _catalog_file(tmp_path, same, "same.json").verify()
    with pytest.raises(RuntimeError) as differs:
        _catalog_file(tmp_path, changed, "changed.json").verify()

    assert str(differs.value).startswith(
        "the prepared catalog does not match the server's tools, prompts. "
        "Reinstall the package"
    )
