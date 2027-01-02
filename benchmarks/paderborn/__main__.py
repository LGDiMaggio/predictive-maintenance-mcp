"""Subcommand dispatch for ``python -m benchmarks.paderborn``.

Subcommands, in the order of the stages::

    freeze     fetch every recording again and compare it with checksums.json
    download   fill the cache, every file checked against its pins
    import     cached .mat -> opaque signals in the repository
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Optional

from benchmarks.paderborn.download import ensure_cached, freeze_checksums
from benchmarks.paderborn.importer import import_records
from benchmarks.paderborn.records import ops_view

__all__ = ["build_parser", "main"]


def _cmd_freeze(args: argparse.Namespace) -> None:
    """Compare every published recording with its pins, or pin it."""
    records = ops_view()
    changed = freeze_checksums(records, force=args.force)
    print(
        f"Fetched {len(records)} recording(s): "
        f"{len(records) - len(changed)} identical to their pins, "
        f"{len(changed)} pinned anew."
    )


def _cmd_download(args: argparse.Namespace) -> None:
    """Fill the cache, every file checked against its pins."""
    paths = ensure_cached(ops_view())
    print(f"Cache verified for {len(paths)} recording(s).")


def _cmd_import(args: argparse.Namespace) -> None:
    """Import every cached recording into the repository of this process."""
    count = import_records(ops_view(), overwrite=args.overwrite)
    print(f"Imported {count} recording(s) into the signal repository.")


def build_parser() -> argparse.ArgumentParser:
    """Build the ``python -m benchmarks.paderborn`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.paderborn",
        description="Paderborn (KAt) bearing benchmark group (maintainer tooling).",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    freeze = commands.add_parser(
        "freeze", help="compare the published recordings with checksums.json"
    )
    freeze.add_argument(
        "--force", action="store_true", help="overwrite checksums that differ"
    )
    freeze.set_defaults(func=_cmd_freeze)

    download = commands.add_parser(
        "download", help="fill the cache, checked against the pins"
    )
    download.set_defaults(func=_cmd_download)

    importer = commands.add_parser(
        "import", help="cached .mat -> opaque signals in the repository"
    )
    importer.add_argument(
        "--overwrite", action="store_true", help="replace signals imported before"
    )
    importer.set_defaults(func=_cmd_import)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run one subcommand.

    Args:
        argv: Arguments override (tests only).

    Returns:
        0 on success, 2 when a stage refused (its message goes to stderr).
    """
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
