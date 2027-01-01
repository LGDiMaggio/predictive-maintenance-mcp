---
name: gear-diagnosis
description: >
  Experimental gear spectrum inspection via the predictive-maintenance-mcp
  server, with no fault verdict. Use this skill when the user says "gear
  fault", "gear diagnosis", "gear mesh", "gearbox analysis", "gear vibration",
  "tooth damage", "gear defect", "diagnose gear", "gear mesh frequency",
  "sideband analysis", or wants to inspect vibration signals for gear patterns.
---

# Gear Spectrum Inspection

Experimental. This workflow helps inspect a spectrum around the gear mesh
frequency. The server has no gear fault test, so it cannot confirm or rule out
a gear fault.

It looks at gear mesh frequency (GMF) harmonics, sidebands and modulation.
Report what the spectrum shows, without a fault verdict.

## Check the tools first

Do this once per session for each workflow listed here, before its first step.
Compare the tools it needs with the tool names you already have, including
names listed for loading on request. Make no call for the check and do not
repeat it before later calls. All the tools must come from the same server; the
part of a name before the last double underscore can differ between
installations.

Needed:

- Gear spectrum inspection: `list_signals`, `load_signal`, `get_signal_info`,
  `analyze_fft`, `analyze_statistics`

Every other tool this skill calls is extra.

If something is missing or a tool answers unexpectedly, use these sentences
and fill in the names:

- **No tool of the server is there:** "I can't find the predictive-maintenance
  server, so I can't run this. Check that it is installed, registered and
  connected:
  https://github.com/LGDiMaggio/predictive-maintenance-mcp/blob/main/INSTALL.md"
  Then stop.
- **A needed tool is missing:** "I can't run [workflow], because [tool] is not
  available here. The connected server may not include this tool, or a
  permission setting may block it." Do not start the workflow.
- **An extra tool is missing:** "I skipped [step], because [tool] is not
  available here." Run the rest.
- **A tool answers in a form this workflow does not expect** (a field it reads
  is missing, or a parameter it passes is unknown to the server): "[tool]
  answered in a form this workflow does not expect, so I did not use that
  result. The connected server may be a different version." Where this file
  says what to do with an older server's result, do that instead.
- **The tools are listed twice, under two server names:** "The
  predictive-maintenance server is registered twice, by the plugin and by
  hand, so I see each of its tools twice. Remove the one you registered by
  hand with `claude mcp remove predictive-maintenance`, then restart Claude
  Code." Until then, use only the tools of the server the plugin started.

Never work out, estimate or imitate what a missing tool would have returned,
and never use a tool of another server in its place, even one with the same
name.

## Background

- **Gear Mesh Frequency (GMF)** = number_of_teeth x shaft_RPM / 60
- Gears without damage can also show GMF harmonics and sidebands
- Damage can raise the harmonics, the sidebands spaced at the shaft frequency
  and the broadband noise. So can load, speed or eccentricity, and one
  recording cannot tell them apart

## Workflow

### Step 1 — Signal Selection and Parameters

Load the signal with `load_signal(filepath="gearbox_run1.csv", signal_unit="g")`
or pick a loaded one from `list_signals(scope="memory")`. Verify sampling rate
and metadata with `get_signal_info(signal_id="<id>")`. For raw binary files
(`.bin`/`.raw`/`.dat`), also declare `sample_format` and `sampling_rate` (or
provide a companion `<stem>_metadata.json`) — see the signal-management skill.

Gather from the user (do NOT guess):
- **Shaft RPM** (or shaft frequency in Hz)
- **Number of teeth** on the gear of interest
- **Gear ratio** (if analyzing a gear pair)

Calculate:
- GMF = teeth x RPM / 60
- Shaft frequency = RPM / 60

### Step 2 — Statistical Screening

Call `analyze_statistics(signal_id="<id>")`.

Report RMS, crest factor and kurtosis as numbers. High kurtosis or crest factor
means impulsive content, from any source: the statistics never point to a gear
fault on their own.

### Step 3 — FFT Analysis

Call `analyze_fft(signal_id="<id>")`.

Inspect the spectrum for:

| Pattern | What it can mean |
|---|---|
| GMF with low harmonics, no sidebands | Common in normal running; does not rule out a gear fault |
| GMF harmonics (2x, 3x, 4x GMF) stronger than in a comparable earlier recording | Wear, or a change in load or speed |
| Sidebands around GMF at shaft frequency spacing | Consistent with tooth damage, and also with eccentricity or uneven load |
| More broadband noise than in a comparable earlier recording | Wear, lubrication, load, or a source outside the gearbox |
| Peaks that are not GMF harmonics | Not identified by this workflow |

To judge "stronger than in an earlier recording", compare the `amplitude` of
the peaks: `magnitude_db` is relative to the strongest peak of its own
spectrum. When the field is not available in this server version, or is null
because the peak is not read as a line of its own, say that the peak cannot be
compared.

(Values in angle brackets are placeholders, not your machine's values: take the
speed (`rpm` in revolutions per minute) and the tooth count from the user or
from what `get_signal_info` reports, and compute GMF from them.)

### Step 4 — Envelope Analysis (for Modulation)

Call `analyze_envelope(signal_id="<id>", filter_low=500, filter_high=5000)`.

Center the demodulation band around GMF or its harmonics (keep it below
Nyquist) to extract amplitude modulation. It reads the same recording as the
FFT, so it is not a second, independent sign.

### Step 5 — Advanced Spectral Analysis

Call `compute_spectrogram_stft(signal_id="<id>")` to check for time-varying
patterns. Tooth damage can show energy bursts at the shaft rotation rate, and
so can other events that happen once per turn.

Call `compute_power_spectral_density(signal_id="<id>")` for a smoothed
spectral view that highlights persistent gear-mesh patterns.

### Step 6 — ISO Severity Context

Call `assess_severity(signal_id="<id>", machine_group=<group>, support_type="<support type>", rpm=<rpm>)`.

Pass the group and support type as the user states them; `assess_severity`
takes neither from a declared measurement point. When they were not stated,
leave them out and say that the zone uses the default group 2 / rigid.

Pass `rpm`, the shaft speed in revolutions per minute, as the user states it
or as `get_signal_info` reports it. When neither gives one, leave it out: from
server version 0.14.0, the server then uses a speed declared for the
measurement point, if there is one. If you left it out and the result gives no
`operating_speed_rpm`, no shaft speed was used: below 600 rpm the value can be
far too low and the zone far too good. Ask the user for the speed and call
again. If it is not known, say this limit together with the zone.

Report the zone (A/B/C/D) with its `zone_description`, as returned. The
verdict requires a DECLARED signal
unit — if refused, confirm the unit with the user and re-load with
`load_signal(filepath="<file>", signal_unit="mm/s", overwrite=True)`.

### Step 7: Describe the Pattern

Choose the one description that fits, and cite the evidence. None of them
confirms or rules out a gear fault:
- **Pattern consistent with a gear tooth fault, not confirmed**: GMF harmonics
  present AND at least one clear sideband pair spaced at the shaft frequency
  AND a supporting statistic (Kurtosis > 3 or CF > 4)
- **Partial pattern, evidence missing**: sidebands seen, but their spacing is
  ambiguous or another item above is missing; list what is missing
- **GMF line without sidebands**: GMF or a harmonic is present WITHOUT
  sidebands. Normal meshing, load and wear can all look like this
- **No mesh pattern found**: no clear line at GMF or its harmonics. Check the
  speed, the tooth count and the frequency range

Each conclusion MUST cite: tools used, specific peaks (frequency, and
the amplitude each peak's `note` states, with its unit and any limit the note
gives), sideband spacing vs the expected shaft frequency, and supporting
statistics. An older server leaves `note` empty: give `magnitude_db` instead.

### Step 8 — Report Generation

Call `generate_fft_report(signal_id="<id>", max_freq=5000, num_peaks=15, rpm=<rpm>)`
and optionally `generate_diagnostic_report_docx(signal_id="<id>", sections={"summary": "..."})`.

## Important Notes

- GMF calculation requires an accurate tooth count and RPM — ask, never assume
- Multi-stage gearboxes: analyze each stage separately
- Gear and bearing faults can coexist; if bearing frequencies also appear,
  recommend the bearing-diagnosis skill as well
- Never write that a gear fault is present, confirmed, absent or ruled out
- Do not order maintenance work or set a deadline yourself
- All processing is local — no data leaves the machine
