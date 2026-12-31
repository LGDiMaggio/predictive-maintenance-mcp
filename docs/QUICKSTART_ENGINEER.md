# Engineer's Guide: After the First Diagnosis

> **Not there yet?** The [README Quick Start](../README.md#quick-start) takes you from a fresh copy of the repository to a first diagnosis in Claude Desktop. This guide covers what comes after: your own measurements, the next measurement, machine manuals, complete workflows, unusual recordings, time to a limit, and troubleshooting. You type every request into the chat.

---

## Where to Start

Three steps take you from an example to your own machine:

1. **See a finished result.** The [pump example](../examples/demo_case/README.md) shows a motor measured four times.
2. **Analyze one recording of your own.** Start with [what to export](#what-to-export-from-your-data-collector).
3. **Measure again and compare.** The server shows [what changed](#measure-again-and-see-what-changed) between the measurements.

After that: machine manuals, unusual recordings, and time to a limit.

---

## Use Your Own Data

The server reads a signal file and the companion metadata file next to it. Three things decide whether a diagnosis works on your data: the file layout, the companion keys, and the shaft speed.

### What to export from your data collector

You can send this list to the person who takes the measurements.

| Export or write down | Why it matters |
|----------------------|----------------|
| The time waveform, as a text file | Spectra, envelope and history are calculated from it. With only an overall velocity value in mm/s RMS (not peak), you can still ask for the severity zone |
| The unit: g, m/s², mm/s or m/s | Without it, the severity is refused |
| The sampling rate in Hz | Without it, the recording cannot be analyzed |
| The shaft speed during the recording | Without it, the diagnosis is refused, and the severity uses the default evaluation band, 10 to 1000 Hz. A machine below 600 rpm can then read far too low. Use the measured speed, not the nameplate |
| The machine's power, and whether it stands on a rigid or a flexible support | They decide the machine class, which sets the limits of the severity zones |
| The machine, the measuring point, the date and the time | Without them, the recording cannot join the machine's history |
| The direction of the sensor | Recordings in different directions cannot be compared |
| The bearing designation, if you know it | It gives the frequencies to look for |

A file with a header, several channels or decimal commas goes through the [signal import](IMPORT_GUIDE.md), which asks you to confirm what the file does not state.

### The signal file

- One channel per file for `load_signal`: a CSV with a single column of acceleration or velocity samples and **no header row**. The values need decimal points: a file with decimal commas (`0,512`) is refused and goes through the signal import, where you state the decimal mark. A header row is refused when the file is loaded, naming the first value that is not a number, and the refusal names `inspect_signal_file`; a time column in first position is analysed as if it were the signal. An export with a header, a units row, a preamble, a time column or several channels goes through the signal import instead, which reads the file as it is and asks you for every value it cannot verify: see the [Signal Import Guide](IMPORT_GUIDE.md).
- Formats: CSV, TXT, MAT, WAV, NPY, Parquet, and raw binary (`.bin`, `.raw`, `.dat`) with the decode parameters declared in the companion, see the [Adapter Guide](ADAPTER_GUIDE.md#supported-formats).
- Where: a folder of yours under `data/signals/` (for example `data/signals/pump_p101/`), or an absolute path given in the prompt. Keep your files out of `real_train/` and `real_test/`: those folders hold the labelled samples that the anomaly workflows treat as references.

### The companion file

Name it `<signal name>_metadata.json`, next to the signal (`drive_end.csv` and `drive_end_metadata.json`). Two keys are read as parameters:

```json
{
  "sampling_rate": 25600,
  "signal_unit": "g"
}
```

- `sampling_rate` in Hz. Without it the signal cannot be analysed.
- `signal_unit`: `g` or `m/s2` for acceleration, `mm/s` or `m/s` for velocity. Without a declared unit the ISO 20816-3 severity assessment is refused with a structured reason; the unit is never guessed from the amplitude.
- Any other top-level key is kept for your reference (`BPFO`, `BPFI`, `BSF`, `FTF`, a description) but is not read as a parameter: a key named `sampling_rate_hz` or `unit` is ignored without a warning. The envelope report does read `BPFO`, `BPFI`, `BSF` and `FTF` from the companion to mark the spectrum.
- Both values can also be given in the prompt ("load drive_end.csv at 25600 Hz, unit g"); an explicit value wins over the companion.
- To record which asset and measurement point a file belongs to, and to build a history over time, add the `measurement` object described in the [Adapter Guide](ADAPTER_GUIDE.md#declaring-a-measurement).

### The shaft speed and the bearing

- Every diagnosis needs the shaft speed. State it in the prompt ("the shaft runs at 1480 rpm") or declare it in the `measurement` object; without a source the diagnosis is refused rather than defaulted.
- Use the speed measured during the recording, not the nameplate value. If the speed is off by a percent or two, other lines, such as shaft or supply harmonics, can look like bearing lines. A correct speed removes this error only: a healthy bearing can still show bearing lines.
- Fault-frequency matching needs the bearing: a designation present in the catalog (for example `6205`), the four characteristic frequencies in Hz, or the geometry (number of rolling elements, ball and pitch diameters). Give it in the prompt, or ask the server to read it from the machine manual (next section).
- **A bearing line is not damage.** The bearing evidence is experimental. A healthy bearing can show the same lines, so a supported fault type means that the line is present, not that the bearing is damaged. To see whether a line has changed, build a history of the measurement point with the [Asset Health Ledger](../README.md#asset-health-ledger). Start with at least three measurements taken when the bearing was known to be in good condition, and use the same speed, sampling rate and record length each time. This comparison has been tested on synthetic signals only.

### Example

With `data/signals/pump_p101/drive_end.csv` and its companion in place:

```
Load pump_p101/drive_end.csv. The shaft runs at 1480 rpm and the bearing is a 6205:
check the fault frequencies, assess the ISO severity and generate the envelope report.
```

---

## Measure Again and See What Changed

To show whether a machine has changed, the server compares recordings of the same measuring point taken on different days.

**1. Describe the measuring point once.**

```
Declare the measurement point motor_de_h of asset P-101: nominal speed 1480 rpm, machine group 2 on a rigid support, measurements in g, horizontal direction.
```

Group 1 is for machines above 300 kW, group 2 for 15 to 300 kW. Below 15 kW, the severity zones do not apply.

A full diagnosis reads the speed and the class from here. A request for the severity alone reads only the speed: state the class in it, or the server uses group 2 and a rigid support.

**2. Name the machine in each companion file.**

```json
{
  "sampling_rate": 25600,
  "signal_unit": "g",
  "measurement": {
    "asset_id": "P-101",
    "measurement_point_id": "motor_de_h",
    "acquired_at": "2026-06-01T09:00:00+02:00",
    "rpm": 1478,
    "direction": "horizontal"
  }
}
```

Load each recording as usual. The server adds it to the machine's history on your computer.

**3. Choose the healthy reference.** Name at least three recordings taken when you knew the machine was in good condition, and say who declares it:

```
Use the recordings of March, April and May as the healthy reference for P-101 motor_de_h. Declared by Anna Rossi.
```

The name is stored with the reference. Until you declare one, the server compares with the first recordings of the point and does not call them healthy.

**4. Ask what changed.**

```
What changed on P-101 motor_de_h since the reference?
```

You get each indicator against its reference, the rule that was applied and, when something changed, one next check. If two recordings cannot be compared, the answer says why.

Keep the speed, the sampling rate and the recording length the same each time. The history is experimental. It has been tested on synthetic, steady-speed sequences only.

---

## Machine Manuals

Copy PDF or TXT manuals to `resources/machine_manuals/`. A sample is included, `test_pump_manual.pdf`. Then ask:

```
What bearings are specified in test_pump_manual.pdf?
```

The server extracts bearing designations and operating speeds from the manual and can compute the characteristic frequencies from the catalog geometry. Targeted questions ("what is the maximum allowed vibration for this pump?") search the manual text and return the passages they rest on.

---

## Complete Workflows

### Bearing diagnosis from the manual to the report

```
1. Read the specifications from test_pump_manual.pdf
2. Look up the bearing geometry for the bearing it specifies
3. Calculate the characteristic frequencies at the operating speed in the manual
4. Run the envelope analysis on real_train/OuterRaceFault_1.csv looking for those frequencies
5. Generate a report with the findings
```

The assistant calls the tools one after the other. Every number in the answer comes from the server.

### Severity for a batch of signals

```
Generate ISO 20816-3 severity reports for all the signals in real_train
```

### Compare two spectra

```
Compare the FFT spectrum of real_train/baseline_1.csv with real_train/OuterRaceFault_1.csv.
What differences do you see?
```

---

## Anomaly Detection

Train on healthy references, then score signals recorded at the same sampling rate:

```
Train an anomaly detection model using real_train/baseline_1.csv and real_train/baseline_2.csv
as healthy references. Then evaluate real_train/OuterRaceFault_1.csv and
real_train/OuterRaceFault_2.csv against it.
```

The model learns the normal pattern from the baselines; each scored signal returns the share of segments outside that pattern. Score a signal only with a model trained at its sampling rate: the baselines and these two fault signals are at 97,656 Hz, and the other fault signals in `real_train/` are at 48,828 Hz. With your own data, train on acquisitions you know to be healthy and keep them in a folder of their own.

---

## Time to a Limit

With several measurements over weeks or months, you can ask when an indicator could reach a limit you set:

```
These are weekly velocity readings in mm/s: 1.52, 1.72, 1.83, 1.94, 2.05, 2.22, 2.36, 2.43, 2.50, 2.66, 2.81, 2.93. When would they reach 4.5?
```

The server first tests whether the rise is statistically clear. If it is, you get an estimate with the trend behind it. These readings are synthetic and follow a known line that reaches 4.5 after 13.2 weeks. The server estimates 12.8 weeks. It also warns that the reliability is low, because the estimate looks further ahead than the readings reach back.

Reaching a limit is not a predicted failure. A single recording is refused, because it cannot show a trend between visits.

---

## Troubleshooting

| Symptom | What to do |
|---------|------------|
| The severity assessment is refused | Declare `signal_unit` in the companion file or in the prompt; the unit is never guessed |
| The diagnosis asks for the shaft speed | State the rpm in the prompt, or declare it in the `measurement` object of the companion |
| "Signal file not found" | Ask for the list of available signals; a relative name resolves under `data/signals/`, otherwise give the absolute path |
| The companion values are ignored | Check the file name (`<signal name>_metadata.json`) and the keys (`sampling_rate`, `signal_unit`) |
| The report does not open | Open the HTML file in the `reports/` folder with a browser |
| No signals are listed, or the server is missing | See [INSTALL.md, Troubleshooting](../INSTALL.md#troubleshooting) |

---

## What's Next

- **More workflows**: [EXAMPLES.md](../EXAMPLES.md), step-by-step tutorials with the included data
- **The included dataset**: [data/README.md](../data/README.md)
- **Give feedback**: [tell us what worked and what did not](https://github.com/LGDiMaggio/predictive-maintenance-mcp/discussions)
- **Help validate**: [test the diagnostics with your data](https://github.com/LGDiMaggio/predictive-maintenance-mcp/issues)
