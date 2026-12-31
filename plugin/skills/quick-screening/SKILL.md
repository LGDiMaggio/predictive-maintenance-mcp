---
name: quick-screening
description: >
  Fast vibration health screening for industrial machinery using the
  predictive-maintenance-mcp server. Use this skill when the user says "quick
  check", "health screening", "vibration check", "is this machine healthy",
  "overall health", "quick diagnostic", "machine status", "condition monitoring",
  "health assessment", or wants a rapid overview of machine condition without
  full fault identification.
---

# Quick Vibration Screening

Fast vibration screening for rotating machinery. Produces a screening
card in under 30 seconds with clear next-step recommendations. Screening
informs the engineer's decision — it is never a diagnosis by itself.

## Check the tools first

Do this once per session for each workflow listed here, before its first step.
Compare the tools it needs with the tool names you already have, including
names listed for loading on request. Make no call for the check and do not
repeat it before later calls. All the tools must come from the same server; the
part of a name before the last double underscore can differ between
installations.

Needed:

- Screening of a signal: `list_signals`, `load_signal`, `analyze_statistics`,
  `assess_severity`
- Screening of a velocity reading the user gives: `assess_severity`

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

## Workflow

### Step 1 — Signal Selection

Call `list_signals(scope="memory")` to show loaded signal_ids, or
`list_signals(scope="disk")` for loadable files. If the user has not
specified one, ask. Load with
`load_signal(filepath="<file>", signal_unit="g")` if
needed — declaring `signal_unit` up front makes the ISO step work without a
re-load. For raw binary files (`.bin`/`.raw`/`.dat`), also declare
`sample_format` and `sampling_rate` (or provide a companion
`<stem>_metadata.json`) — see the signal-management skill.

### Step 2 — Statistical Features

Call `analyze_statistics(signal_id="<id>")`.

Report as bullet points:
- **RMS**: energy level
- **Crest Factor**: impulsiveness indicator
- **Kurtosis**: excess kurtosis (Fisher convention)
- **Peak-to-Peak**: overall vibration range

Report them as the numbers returned. They are screening context only: they
identify no fault and are not a health verdict.

### Step 3 — FFT Snapshot

Call `analyze_fft(signal_id="<id>")`.

Report:
- The strongest listed spectral peaks, up to 3 (highest `magnitude_db`):
  frequency, and the amplitude each peak's `note` states, with its unit and
  any limit the note gives. An older server leaves `note` empty: give
  `magnitude_db` instead
- Any obvious harmonic patterns

A strongest line at 1x or 2x, or a harmonic series, names no fault on its own.
If the user asks about unbalance, misalignment or looseness, the
shaft-order-evidence skill gives an experimental evidence assessment that
attributes no fault. It is optional and not part of the screening card.

### Step 4 — ISO Severity Assessment

Call `assess_severity(signal_id="<id>", machine_group=<group>, support_type="<support type>", rpm=<rpm>)`.
Values in angle brackets are placeholders, not your machine's values: the notes
below say where each comes from and when to leave it out.

Report:
- RMS velocity in mm/s, and the shaft speed used (`operating_speed_rpm`)
- The zone (A, B, C or D) with its `zone_description`, as returned

If the assessment is refused, relay its reason and remedy as returned, and
give no zone, zone action or verdict in its place.

Notes:
- Pass machine_group (1 = large >300 kW, 2 = medium 15-300 kW) and
  support_type (rigid or flexible) as the user states them; `assess_severity`
  takes neither from a declared measurement point. When they were not stated,
  leave them out and say that the zone uses the default group 2 / rigid.
- Pass `rpm`, the shaft speed in revolutions per minute, as the user states it
  or as `get_signal_info` reports it. When neither gives one, leave it out:
  from server version 0.14.0, the server then uses a speed declared for the
  measurement point, if there is one. If you left it out and the result gives
  no `operating_speed_rpm`, no shaft speed was used: below 600 rpm the value
  can be far too low and the zone far too good. Ask the user for the speed and
  call again. If it is not known, say this limit together with the zone.
- The verdict requires a DECLARED signal unit. If it is refused, re-load with
  `load_signal(filepath="<file>", signal_unit="g", overwrite=True)` after
  confirming the unit with the user — units are never guessed.
- If only a portable-instrument reading is available (no signal file), use
  `assess_severity(rms_velocity_mm_s=3.2, machine_group=2, support_type="rigid")`.
  This needs no speed: leave the speed line out of the card.

### Step 5 — Summary Card

Format the output as a concise screening card, with every value as the tools
return it:

```
VIBRATION HEALTH SCREENING
===========================
Signal: {signal_id}

Key Indicators:
  RMS: {value}  |  CF: {value}  |  Kurt: {value}
  ISO Zone: {zone} ({zone_description}), or the refusal's reason and remedy
  Shaft speed used: {operating_speed_rpm} rpm, or none, with the limit of Step 4

Zone action:
  {the output of generate_maintenance_recommendations}

Next steps:
  {the next steps below that apply}
```

For the zone action, call `generate_maintenance_recommendations(severity_zone="C")`
with the zone letter the assessment returned, and relay its output as
returned. Pass no `fault_types`: a screening establishes no fault. A refused
assessment gives no zone: skip the call.

Next steps:
- A bearing question, or a bearing designation the user gives: the
  bearing-diagnosis skill
- A question about unbalance, misalignment or looseness: the optional
  shaft-order-evidence skill (Step 3)

## Important Notes

- This is a SCREENING tool, NOT a diagnostic tool
- Never make definitive fault claims from screening alone
- Suggest targeted analysis only as the next steps of Step 5 give it
- Use cautious language ("indicators suggest"): a screening result is not a
  confirmed fault, and a line at
  1x or 2x attributes no unbalance, misalignment or looseness; they may be
  named as possible explanations next to the others (Step 3)
- The screening supports the engineer's judgment; it does not replace it
- All processing happens locally — raw data never leaves the machine
