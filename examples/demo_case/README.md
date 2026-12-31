# Example: has this pump motor changed?

> **Synthetic data, not a real machine.** The four measurements come from a fixed seed. The example shows what the server does with a history. It does not show that a result is right on a real machine.

A pump motor was measured in March, April and May, and again in November. The first three measurements are declared as its healthy reference. How severe is the vibration now, what changed, and what should you check next?

## The result

| Question | What the server answers |
|----------|-------------------------|
| How severe is the vibration? | 3.38 mm/s RMS, zone C on a scale from A to D: unsatisfactory for long-term operation |
| Has it changed? | It is 114 % above the reference of three earlier measurements. One new measurement does not confirm a change |
| Which frequency stands out? | 24.7 Hz, the shaft speed. This does not identify a fault |
| Is it like the healthy recordings? | No. All 199 segments fall outside the range a model learned from the reference |
| What should I check next? | "Repeat the measurement in the same operating conditions." |

The zone is for the machine class the example declares: group 2 on a rigid support. Its boundaries come from ISO 10816-3:2009.

The anomaly model learned from the same three measurements that form the reference. Its answer means "unlike those recordings", not "faulty". The example declares no bearing, so it says nothing about one.

## Rebuild it

From the repository root, with [uv](https://docs.astral.sh/uv/) installed:

```bash
uv sync --locked
uv run python examples/demo_case/build_demo.py --out pump-example
```

`pump-example` must be a new folder. Afterwards it holds:

- **Three HTML reports**, on the spectrum, the severity and the complete diagnosis. Open them in a browser. Some charts need an internet connection.
- **`demo-result.json`**, with every call to the server and its complete answer.
- **`server-project/`**, with the four signals, their companion files, the trained model and the history.

## Try it with your own machine

The [Engineer's Guide](../../docs/QUICKSTART_ENGINEER.md) covers your own recordings.
