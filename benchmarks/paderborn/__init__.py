"""Paderborn (KAt) bearing benchmark group (maintainer tooling).

A dataset group of its own next to :mod:`benchmarks.cwru`: bearings of type
6203 with real damage from accelerated life tests, artificially damaged ones
and healthy ones. It holds the record tables, the labels, the downloader and
the importer. Record tables and strata are separate from those of the CWRU
group, and no number is computed over both. The scoring rules are written down
in ``docs/benchmark-methodology.md``.
Dispatched via ``python -m benchmarks.paderborn``.
"""
