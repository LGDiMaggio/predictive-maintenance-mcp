# First verified value

> **SYNTHETIC DATA. NOT A FIELD VALIDATION.** This example runs the server on a signal from its own seeded
> test-signal generator. A known answer on synthetic data shows that the local chain runs and reproduces a fixed
> result. It does not show that a diagnosis is correct on a real machine.

One command takes a checkout to a checked result, with no MCP client code to write. The launcher starts the
predictive-maintenance-mcp server over stdio, as any MCP client does, and runs these steps through the server's
own tools:

1. generate a seeded 25 Hz test tone (`generate_test_signal`);
2. load a copy of it with the unit declared as g (`load_signal`);
3. read its spectrum (`analyze_fft`);
4. assess its severity (`assess_severity`);
5. diagnose it at the 1500 rpm the generator documents for the tone, with no bearing named (`diagnose_vibration`);
6. ask for a diagnosis with no shaft speed, which the server refuses, naming its remedies;
7. load a second copy of the same bytes with no unit declared and ask for its severity, which the server refuses,
   naming its remedy.

## Run it

From the repository root, with [uv](https://docs.astral.sh/uv/) installed:

```
uv sync --locked
uv run python examples/first_verified_value/first_value.py
```

The launcher prints each tool call, the paths of the files it wrote and the result of every check, and exits 0
only if every check passes. By default it writes to a new folder in your system's temporary directory; pass
`--out FOLDER` to choose a new or empty folder instead.

A launcher run has a 600-second (10-minute) time limit. If this limit is reached, the run stops without claiming a verified result.

## What it writes

- `evidence.json`: the one canonical record of the run, valid against [evidence.schema.json](evidence.schema.json).
  It holds the server's handshake, every tool call with its arguments and status, the values the checks read, the
  server's two refusal messages verbatim, the hashes of the signal files, and the provenance: package version, git
  commit, Python version, platform, seed and generator parameters, the declared unit and its source, assumptions
  and limitations.
- `summary.md`: a readable summary rendered from `evidence.json` alone.
- `server-project/`: the server's project folder for this run. Its data folder holds only the generated signal
  and the two copies.
- `server-stderr.log`: the server's log.

## Check a record

```
uv run python examples/first_verified_value/first_value.py --verify FOLDER/evidence.json
```

`--verify` re-checks a record against the known answer pinned in the launcher and exits 1 if any check fails:

- velocity RMS 44.10 ± 0.005 mm/s and zone D under the declared unit;
- spectrum peak at 25 Hz, within 1.0 Hz;
- the diagnosis agrees with the severity tool and runs no bearing check;
- both refusals are present and each names its remedy;
- the synthetic-data label, the limitation, the stated assumptions and limitations, the seed and the generator
  parameters are unchanged, and both loaded copies are byte-identical to the generated signal;
- the record is valid against the schema and, when `summary.md` sits beside it, the summary is the rendering of
  the record.

These pins are those of the seeded chain test, `tests/test_first_value_chain.py`.

To compare two runs:

```
uv run python examples/first_verified_value/first_value.py --compare A/evidence.json B/evidence.json
```

Two runs give the same record once the fields that differ by design are removed: the start time, the elapsed
times, and the generated signal's timestamped id and file name. The record lists them under `volatile_fields`.

## What it does not show

- It is not a field validation and not evidence of diagnostic performance: every value comes from a synthetic
  signal.
- It runs no bearing check. The generator's patterns are not tied to any bearing geometry, so a bearing result on
  them could be an artifact of the generator.
- It states no fault type. The generator calls the tone pattern `imbalance`; that is the name of a test pattern,
  not a finding.
- Zone D is the expected answer for the generated amplitude, not a statement about any machine.

## Isolation

The server runs with `PDM_PROJECT_DIR` set to the run's own `server-project/` folder, and without any `PMM_` or
`PDM_` setting from your environment. It sees no other signal, trained model or recording, and your local
configuration cannot change the answer.
