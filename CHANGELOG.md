# Changelog

All notable changes to the Predictive Maintenance MCP Server project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **CWRU benchmark: the 48 kHz drive-end group.** The benchmark now also covers the 52
  drive-end fault recordings that CWRU published at 48 kHz. They are scored and reported
  as a separate group (`groups.48k_de`), and the 12 kHz headline does not change. The
  labelled fault is supported on 46 of these records, and another fault type is supported
  as well on 49. The reference grades of this group are not available yet (#47), so its
  records are reported as ungraded.
- **A guide for using the server from your own agent or application.**
  `docs/USE_IN_YOUR_AGENT.md` covers a first call, reading a result or what is
  missing, a starter set of six tools, and keeping the answers sound.
  `examples/own_agent/follow_a_point.py` rates each new recording of a measuring
  point, compares it with the earlier ones and prints one JSON object.
- **A pump example.** `examples/demo_case` builds four synthetic measurements of
  one pump motor and runs them through severity, history, spectrum, anomaly
  screening and reports.
- **A new website with five pages:** home, features, a demo, a page for developers and
  first steps. The demo is a saved run on synthetic data with its three reports. It also
  shows a bearing check on three laboratory recordings, which `examples/lab_bearing`
  repeats once you have downloaded them.
- **A small adapter example for DAQ units with a settings file.**
  `examples/adapters/daq_ini` reads the acquisition settings of a headerless float32
  capture from an INI file and writes its companion JSON, with the standard library
  only. `examples/adapters/README.md` lists the adapter examples (#57).
- **A tutorial notebook for raw binary files.** `notebooks/04_raw_binary_signals.ipynb`
  declares and loads a headerless float32 file, shows what a wrong declaration does, uses
  the companion file instead, and reads one channel of a three-channel int16 file (#54).
- **More in the engineer's guide:** what to export from a data collector, how to
  measure again and see what changed, and how to ask when an indicator could
  reach a limit.

### Changed
- **The website has a new look and new texts.** All five pages use the IBM Plex typeface,
  and the site serves the font files itself. One answer under *Get started*, "How has it been
  tested?", says what has and has not been tested.
- **The installation texts name version 0.14.0 from PyPI.** `INSTALL.md` and the plugin
  README say that this version has every tool the plugin's workflows need. Their notice on
  bearing fault types from a single record covers 0.13.0 and 0.13.1. The plugin README's
  table of server versions lists 0.14.0, and the plugin gives the first server version of
  its newer tools instead of calling them unreleased. Text only: no tool and no result
  changes (plugin 1.5.20).
- The CWRU benchmark results are measured again under the current claim rules. On four
  records the check had named a single fault type: on three fault records, never the
  labelled one, and on one healthy baseline. Now it names none. This comes from the rules:
  the evidence measured on each record is the same.
- **The plugin describes its bearing workflow as a bearing check.** The plugin's
  descriptions, its README and `/pm-diagnose` now say "bearing frequency checks" and
  "bearing check" instead of "bearing fault diagnosis", and the README marks the workflow
  as experimental. Text only: the workflow does not change (plugin 1.5.21).
- **New texts** for the package summary and keywords, the Smithery and Zenodo descriptions, the
  sample data page and Example 2, now called "Bearing Frequency Check". The footer of the HTML
  reports names the server only. No tool and no result changes.
- **The plugin states its limits as direct instructions.** Its workflows tell Claude not to
  claim more than the tool results support, and not to order maintenance work or set a deadline
  itself. The bearing skill introduces itself as a bearing check, and `CITATION.cff` has the same
  description as `.zenodo.json`. The workflow steps and the server stay the same (plugin 1.5.22).

### Fixed
- **The three tutorial notebooks run again.** They still used functions, parameters and results
  that later versions changed or removed. A test now runs every cell.
- **The Smithery option for the server's folder works.** The option is now called `projectDir`
  and names the folder that holds `data/signals` and `reports`. The old option, `dataDir`, had
  no effect.
- The spectrum report of the pump example names the lines at one and two times the shaft speed.
- Links on the guide pages of the website that led to files outside the site now lead to those
  files on GitHub, and the guide pages have the site's icon.
- **The report no longer points away from a bearing that was not checked.** When
  `generate_diagnostic_report` gets no bearing and the vibration is in zone C or D, or a
  named anomaly model flags the signal, the verdict now says that the bearing was not
  checked and cannot be excluded as the source. Before, it suggested a source outside the
  bearing. The zone, the evidence strength and the recommendations do not change.
- The Python client in `docs/OLLAMA_GUIDE.md` runs again. It read a tool field
  that mcp 2 renamed, and it needed a package the server does not install.
- **The plugin passes the shaft speed to the severity assessment.** Its screening, bearing,
  gear, report and full-diagnostic workflows now give `assess_severity` and
  `generate_iso_report` the speed you state or the recording gives. Without a speed, a
  machine below 600 rpm can read far too low and its zone far too good: the workflows now
  say so and ask for the speed. If the plugin rated a machine below 600 rpm for you, rate
  it again (plugin 1.5.21).

## [0.14.0] - 2026-12-29

The bearing check now tests each line against the noise around it, reports it as
an observation and names no single fault type from one record. New are a history
of each asset's measurements with a declared reference, a guided import of
delimited-text exports, an experimental assessment of shaft-order lines and a
projection of one indicator series.

Several changes are breaking. Under the project's rule for versions before 1.0,
they bump the minor version. Each entry says what changes.

This release also contains every change of 0.13.1. An entry that 0.13.1 already
shipped says so.

### Added
- **The asset history stores the amplitude of each envelope line.** New snapshots hold
  `envelope_line_amplitude` and `envelope_line_reading` beside `envelope_amplitude`, which
  keeps its value. For a stationary line the new amplitude does not grow with the record
  length. `assess_asset_change` uses it only when every evaluated acquisition holds it, and
  the earlier reading otherwise, never both; `observed.envelope_quantity` names the reading
  used. An existing history is assessed as before until then.
- **Asset history in the diagnosis.** For a signal that declares a measurement point,
  `diagnose_vibration` returns the change assessment of `assess_asset_change` in a new block,
  `asset_history`, and `generate_diagnostic_report` shows it. A missing history is stated as
  missing and says nothing about the machine. A bearing line is called `absent` only if all of
  the last acquisitions tested it and none supports it. The block only reads the history, and
  no other part of the diagnosis depends on it. `assess_asset_change` also returns
  `tested_in_last_k` and `reference_tested` for each bearing label.
- **Line amplitudes as numbers.** Each peak of `analyze_fft` and `analyze_envelope` gains
  `amplitude`, `interpolated_frequency_hz` and `amplitude_reading`, and each result names the
  unit in `amplitude_unit`. Each row of `check_bearing_faults`, and of the bearing block of
  `diagnose_vibration`, gains `envelope_line_amplitude`, `envelope_line_reading` and
  `envelope_modulation_depth`, the ratio of that amplitude to the mean of the envelope. A
  value that could not be read is null, never 0. A small modulation depth is not evidence of
  a healthy bearing, and a large one is not evidence of damage. No existing value, state or
  recommendation changes.
- `check_bearing_faults` returns two new report-only blocks. No other field of
  the result depends on either, and neither is computed for the snapshots of
  the asset history or for the reports.
  `speed_check`, also in the bearing block of `diagnose_vibration`: what the
  recording's own spectrum shows near the declared shaft frequency
  (`consistent`, `deviates`, `not_observed`, `ambiguous` or `unconfirmed`),
  with the declared speed, its stated source and one sentence in words. The
  speed it may give is an estimate supported by spectral evidence, not a
  measured speed. The source is `nominal` for the nominal speed of a
  measurement point, the source an import states for exactly the speed used,
  and `not_stated` otherwise, which includes a speed passed as an argument or
  declared in a companion file. Every result is still computed for the
  declared speed.
  `baseline_comparison`, only with the new optional `baseline_signal_id`, one
  stored baseline record of the same machine: for each tested frequency, the
  amplitude of the envelope line in the checked record and in the baseline, in
  the unit of the signal, and their ratio in dB, each record read at its own
  shaft speed. Records of different length are both read over the duration of
  the shorter one, each over its first seconds, and the block says so. The two
  records are compared only when the comparability rules of the asset history
  (unit, direction, sensor, speed, operating condition, sampling rate) grade
  them comparable and that duration is long enough for the check; otherwise
  the block names the reasons and holds no amplitude and no ratio. A baseline
  that stores no speed is not compared. Two records that state different
  machines (`asset_id`) or measurement points (`measurement_point_id`) are
  not compared; when one record or both state none, the block lists the
  identifier under `not_compared` and nothing checked that both records come
  from the same machine. The block reports numbers only and applies no
  threshold. One baseline recording does not show how much a machine varies
  when nothing has changed.
- `diagnose_vibration` accepts a bearing's geometry: the optional `num_balls`,
  `ball_diameter_mm`, `pitch_diameter_mm` and `contact_angle_deg` run the same
  geometry check as `check_bearing_faults`, and an explicit geometry takes
  precedence over the bearing a measurement point declares. Both tools refuse
  a designation passed together with a complete geometry; when the catalog
  holds the designation, the refusal names its geometry next to the one given
  and says whether they agree. Every bearing summary echoes, in the new
  `bearing_geometry`, the geometry its expected frequencies were computed from
  and its provenance (`catalog` or `explicit_geometry`; none for explicit
  frequencies); the server checks neither against the machine. Tool
  descriptions and plugin skills (plugin 1.5.3) no longer offer an example
  designation, and the remedy for a designation missing from the catalog no
  longer suggests that the bearing may be listed under another one. No
  outcome, state, claim or evidence grade changes.
- `examples/first_verified_value/`: a launcher that starts the server over stdio, runs it on a seeded synthetic
  signal, writes one evidence record (`evidence.json`, valid against the shipped schema) and a summary rendered
  from it, and re-checks a record against a pinned known answer with `--verify`. Synthetic data only: it is not
  a field validation and states no fault type. A run interrupted with Ctrl+C still writes the record and the
  summary of the calls already made; that record does not verify.
- **`estimate_rul` reports how far an estimate extrapolates and, for stored
  recordings, which value came from which recording.** With status
  `estimated`, the new `extrapolation_ratio` is the RUL divided by the
  observation horizon. No cap is applied and the message is unchanged. On
  the `signal_ids` route, the new `measurements` list gives each
  recording's signal id, the value computed from it and its declared unit.
- `forecast_asset_indicator` accepts an optional `chronos2` backend that
  projects the indicator with the Chronos-2 forecasting model, run locally,
  when an operator installs the `forecast-chronos2` extra and the model files.
  It is never the default. Each result carries the reference backend's values
  at the forecast's anchor steps, and a call whose reference cannot be
  computed is refused. History is limited to the most recent 2,048 bins (at
  least 64 observed) and horizons to 144 steps; the model was evaluated only
  on indicators sampled every 10 seconds and every 10 minutes. The projection
  is not a fault detection, a failure probability or a remaining-useful-life
  estimate.
  - The extra is not part of `full` or the Docker image. Model files are
    fetched by the operator at a pinned revision and verified by SHA-256
    before loading; the server never downloads them.
  - The extra pins chronos-forecasting 2.3.2 and bounds torch and
    transformers; in the project's lock file these bounds also apply to the
    versions shared with the full extra.
- Signal import: the configuration's attestation accepts an optional
  `exclusions` list for acknowledged rows left out of the data range. Every
  import records whether it leaves such rows out: in the stored signal's
  `import_provenance`, in `get_signal_imports` (`acquisition_completeness`,
  and the acknowledgments of each confirmation) and, for a channel bound to a
  measurement, in the asset ledger, which `get_asset_history` shows for each
  measurement. An import that leaves rows out is recorded as a partial
  acquisition.
- **Signal import: four tools and a guided prompt for delimited-text
  exports.** `inspect_signal_file` reads a `.csv` or `.txt` export without
  writing anything and reports its regions (preamble, header, units row,
  data, trailer) with line numbers, the delimiter and decimal mark, each
  column by its physical index and the values the file states, with a draft
  configuration. `validate_signal_import` checks a configuration against the
  whole file, writing nothing: every value the import writes requires an
  appropriate recorded basis, except the dialect and the data lines when
  decoding the configured data region proves their structure (a proof that
  covers that region only, not the completeness of the acquisition); a value
  accepted from the file must equal what the cited line says; and the outcome
  is `ready` (with an `import_digest`), `needs_confirmation` or `invalid`,
  with one statement per value and a read-only pre-check of the asset
  ledger. `import_signal_file` imports a
  `ready` configuration: it validates the file again and refuses with
  "validate again" if anything changed, writes an append-only import record
  under `PMM_IMPORT_DIR`, stores every channel (all or none) under a signal
  id derived from the file path, folder components included, with
  `_c<column-index>` appended (an explicit `signal_id_prefix` changes that
  base), and records each bound channel in the asset ledger with its own
  interpretation; with `import_id` alone it restores a recorded import after
  a restart, from the unchanged original file, without new confirmations.
  `get_signal_imports` lists the imports or reads one record. The
  `guided_signal_import` prompt walks the steps. Bases sent through these
  tools are recorded as caller-asserted: they record what the caller
  claimed, never who the caller is. No sample array reaches the client: at
  most three raw values per column, and text from the file only in
  `file_text` fields. Files are read only from the data directory and
  `PMM_IMPORT_ROOTS`; the original file is never modified. Over SSE or
  streamable HTTP the four tools refuse every call unless the server was
  started from its command line on a loopback
  address and the call reaches it directly; setting `PMM_IMPORT_ALLOW_REMOTE`
  with a network transport bound to any other address stops the server at
  startup. When a configuration restores an interpretation that an earlier,
  later superseded declaration of the same measurement used, validation
  reports it as a notice and the import proceeds; the assessment scores the
  snapshot that interpretation already produced. See `docs/IMPORT_GUIDE.md`.
- **`StoredSignalInfo.import_provenance` (additive).** `get_signal_info` and
  `list_signals` show, for an imported signal, its `import_id`, column,
  label as file text, time-base source, scaling, samples digest and the
  basis of each value; it is null for every other load. For an imported
  signal, `filepath` reads `import <id> column <index>` (the first 12
  characters of the import id) instead of the file path.
- **Asset ledger: measurements recorded by an import.** Each keeps its
  interpretation (`import_format`), its decoder contract and import id, and a
  `raw_format` marker that a server without signal import refuses to decode.
  `assess_asset_change(reprocess=True)` decodes it with the recorded
  interpretation, refuses when the samples differ from the recorded digest,
  and reads the file only under the data directory or `PMM_IMPORT_ROOTS`. A
  plain `load_signal` declaration for a measurement an import recorded is
  refused, on the same asset or another. Ledger results show such a
  measurement's location as `import <id> column <index>`.
- **Plugin 1.4.1: the signal import in the plugin.** The `signal-management`
  skill walks the import of a text export with the user: inspection,
  confirmations, validation, the statements, the import, and the restore after
  a restart. The `diagnostic-pipeline` agent inspects and validates such an
  export with only the values the user gave, returns the confirmations still
  needed or the statements, and never imports. Both say that the import tools
  are not yet in a published release and what to tell the user when the
  connected server does not list them.
- **Signal import documentation.** `docs/IMPORT_GUIDE.md` describes the
  time-base rules, the vocabulary of an import configuration, the values a
  file can supply and how to delete an import record; the README, the
  engineer quickstart, the adapter guide and the architecture guide point text
  exports with a header, a units row, a preamble or several channels to the
  import.
- **Plugin: an optional `shaft-order-evidence` skill.** It tells a client
  model when to call `assess_shaft_fault_evidence` and how to read it: quote
  its `summary` and statements verbatim, read `pattern_observed` as an
  observed pattern and never as a fault, read every observed pattern as the
  `inconclusive` status the server returns, read the ISO 20816-3 zone as
  context only, and never count agreement with `diagnose_vibration` on the
  same signal as corroboration. The quick-screening skill, the
  diagnostic-pipeline agent and the `quick_diagnostic_report` prompt point to
  it as an optional step; no bearing, gear or screening workflow requires it.
  Their general cautious-language rules let the model name unbalance,
  misalignment or looseness as possible explanations next to the others,
  never attribute them from a 1x or 2x line or from the shaft-order
  assessment, and never count a re-reading of the same line, or a manual
  describing a compatible pattern, as independent evidence. The documented
  calls pass no speed, direction or machine class: the server takes them
  from the declared context, and the model asks the user for a speed nobody
  declares. With a connected server that does not provide the tool, the
  skill and the agent say so, report that no assessment was run and simulate
  nothing. Plugin version 1.3.0.
- **`assess_shaft_fault_evidence`: an experimental evidence assessment for
  unbalance, misalignment and looseness.** For one to six channels of one
  machine at one operating condition it tests the lines at integer and half
  shaft orders (0.5X to 10X by default) against their local noise floor,
  locates the 1x line within the declared speed uncertainty, estimates each
  significant line's amplitude independently of where it falls between
  frequency bins, and reports velocity amplitudes, the share of the band
  velocity power carried by the 1X line (10 Hz to 1 kHz, from 2 Hz for slow
  machines) and the multiples of the supply frequency that fall inside the
  order windows. For each fault family it states whether the pattern this
  assessment uses is observed (`pattern_observed`), the observations that
  match or conflict with it, the missing measurements and the other
  explanations the records cannot exclude. It attributes no fault: an observed
  pattern is `inconclusive`, an absent one `not_observed` (which does not
  exclude the fault), and resonance is always `not_assessable_from_record`;
  the step from a pattern to a fault has not been evaluated on labelled data
  from applicable machinery. ISO 20816-3 severity, evaluated only on a
  declared unit, machine group and support type, is reported as context and
  never as evidence of a specific fault. The pattern definitions use fixed cut
  points that were not tuned to data and are the same for every machine (the
  1X line carrying more than half of the band velocity power; a 2X, 3X or 4X
  line at least as large as 1X; an axial line above every radial channel; a
  line at 0.5X, 1.5X or 2.5X). They are this assessment's own operational
  definitions, not validated thresholds, and the wall-chart ratios (for
  example 2X at 50 % of 1X) are not used. On public test-rig data the patterns
  appeared in a large share of records labelled as the normal condition. The
  line test has a nominal 1 % family-wise false-alarm budget, not an
  empirically demonstrated guarantee: on seeded noise the realized rate was
  0.33 % to 0.37 % without a located 1x line and 1.33 % (95 % interval 0.95 to
  1.81 %) next to located 1X and 2X lines. `detail` selects a `summary` view
  (default: hypotheses, severity context, limitations and significant lines)
  or a `full` view (every order line, every cross-channel comparison, the full
  policy and source texts). `diagnose_vibration`, the bearing check and every
  other tool are unchanged.
- **`forecast_asset_indicator`: a projection of one indicator series you
  supply.** It takes ISO 8601 instants, each with `Z` or a UTC offset, and
  their values, with a declared unit, resolution and horizon. It bins them
  onto a regular UTC grid without interpolating anything and returns P10,
  P50 and P90 per step from a naive or seasonal-naive reference method. When
  the history cannot support the band, it returns a typed
  `insufficient_history` result with the reason and a remedy. The result
  says it is a projection of the indicator, not a fault detection, a failure
  probability or a remaining-useful-life estimate. P10 and P90 are nominal
  under the method's no-trend assumption, and their coverage on a given
  series is not validated. The limits are provisional: at most 2048 points,
  256 steps, 30 days of horizon, and never more horizon than observed
  history. No new dependency.
- **Significance-tested bearing evidence next to the existing bearing check
  fields.** `check_bearing_faults` and `diagnose_vibration` now return, for
  each checked frequency, whether the record could test its line and, if it
  could not, why; the line's level over the local noise floor and the
  threshold it had to exceed; the further lines its kinematics predict; and
  whether the line lies at a shaft order or is shared with another checked
  frequency. For the whole check they return an outcome (`no_indication`,
  `inconclusive`, `indicated`, `several_types`) with its reason, a next step
  (for several types, a comparison with a comparable earlier measurement or an
  independently established reference that treats the candidates alike, or,
  without either, an initial reference for future comparisons), the supported
  candidates and the statistical policy behind them: a nominal
  1 % family-wise false-alarm budget per check, allocated by Bonferroni under
  stated assumptions, and what it does not cover. An outcome is evidence from one envelope spectrum, not a
  confirmed fault. The rolling element is tested at twice the ball spin
  frequency. When the cage is the only supported type and the rolling-element
  line is significant, the cage hypothesis is reported as `unconfirmed` and
  the check as `inconclusive`, because a rolling-element defect can also
  produce modulation at the cage rate. This conservative rule costs
  sensitivity: in the tested synthetic configurations, 31 of 265 otherwise
  correct cage indications became inconclusive. Those configurations carry
  only the first two shaft harmonics; a significant higher shaft harmonic in
  the rolling-element window (on a 6203, the fourth) can cause additional
  abstention that this measurement does not capture. The existing per-check
  fields now derive from these results, and the summary fields and
  statements follow the claim (both described under Changed); a check now
  computes the envelope spectrum once instead of once per fault frequency.
- **Measurement provenance recorded with the CWRU benchmark outcomes.** The
  runner now collects a measurement-environment block — date, git describe of
  the measured tree, platform, Python/NumPy/SciPy versions, and the measured
  pipeline version — once before the run and stores it as a `_provenance`
  sibling inside the outcomes artifact; the scorer echoes it into
  `results.json` as `measurement_provenance`, so every published number stays
  bound to the exact environment that measured it. A dormant CI guard
  (documented in `docs/benchmark-methodology.md`) arms itself once the
  committed outcomes are regenerated.
- **Asset health ledger: a per-asset measurement history on disk.** The
  companion `<stem>_metadata.json` may carry a `measurement` object that
  declares the identity of the file: `asset_id`, `measurement_point_id`
  and `acquired_at` (required), `rpm`, `load`, `operating_state`,
  `sensor_id`, `direction` and `declared_by` (optional). The object is
  validated on load with the discipline of the raw-binary declaration:
  closed vocabularies, a ledger id grammar, one refusal naming every
  problem and the remedy; a companion without the object behaves exactly
  as before. A file loaded with a valid object is recorded in a local
  append-only ledger (`data/ledger/<asset_id>.jsonl`, JSON Lines, one
  file per asset, plus a `_measurements.jsonl` index and a lock sidecar
  per file) together with a derived health snapshot: time-domain
  indicators, 1x amplitude, the bearing evidence and envelope amplitude at
  each tested bearing line (twice the ball spin frequency for the rolling
  element) and ISO 20816-3 severity, each tagged with its
  processing lineage, and a `{reason, remedy}` entry for every block the
  declared context cannot support. When the spectrum has no frequency bin
  within 5 % of the shaft frequency, the 1x amplitude is unavailable, never 0;
  one such recording leaves the 1x out of an assessment, which names it as
  unavailable. The ledger keeps indicators,
  declarations and a file reference (location, SHA-256, size), never
  waveforms; events are never rewritten or deleted; the history survives
  restarts. A complete snapshot on a 10 s capture at 26.6 kHz took about
  200 ms, measured warm on one workstation. Every ledger tool reads the
  whole file of the asset at each call: the documented threshold beyond
  which an index becomes future work is 5,000 events or 20 MB per
  ledger, observable through `event_count` and `ledger_bytes` in
  `get_asset_history`. Contract: `docs/ADAPTER_GUIDE.md`, "Declaring a
  Measurement".
- **Qualified comparability.** Every measurement is graded against the
  current declaration of its point and, at assessment time, against the
  reference it is trended with. A contradiction excludes it from the
  trend with the reason (another unit family or no declared unit, a
  direction different from the point's or the reference's, a speed more
  than 10 percent from the anchor, amplitudes that are not physical); an
  absence, or a difference no model corrects, keeps it in the trend with
  the qualification attached (no direction, no rpm, a naive timestamp,
  another sensor, another load or operating state, another acquisition
  setup, a measurement older than the point's current declaration).
  Grades are computed at query time and reported, never stored as facts.
- **Declared reference and classified change.** `assess_asset_change`
  compares one point against its reference: the active declared baseline
  (attributed to its declarer, quoted verbatim with the date and the
  note) or, when none is declared, the first comparable acquisitions as a
  relative comparison that is never called healthy (`health_declared`
  false). Per amplitude indicator the band is the reference mean plus or
  minus the larger of 3 sigma and 25 percent of the mean (ISO 20816-3,
  6.3); the post-reference acquisitions are classified `no_change`,
  `isolated_episode`, `unconfirmed_single_acquisition` or
  `persistent_change` (three consecutive outside the band on the same
  side, or at least four of the last five on the same side; a
  significant drift ending outside is reported but does not make a
  change persistent on its own),
  with the criterion stated in the response; the overall verdict is the
  most severe across rms, peak, 1x, ISO velocity and the classified
  bearing evidence, and the envelope amplitude at each tested bearing
  line is classified and reported as context but never drives it; bearing evidence over the
  last K acquisitions is reported as the snapshots record it and, on the
  current processing lineage, classified against the reference: a bearing
  label counts in an acquisition when its evidence state is supported and
  the envelope amplitude at its tested line is above the reference band,
  and the response also gives how many reference acquisitions show the
  line; acquisitions whose sampling rate or capture duration differs
  from the reference median by more than 1 percent, or is not recorded,
  are listed with their reasons; such an acquisition, like a missing value, makes an
  envelope indicator unavailable while it stays in the evaluated
  history, and the bearing evidence does not compare it: it is unknown,
  never counted as absent, and interrupts consecutive presence of
  bearing evidence;
  bearing evidence of an earlier lineage is reported as recorded,
  marked legacy with its algorithm version, and is neither classified nor
  counted in the overall verdict; evidence that cannot be classified is
  reported as unavailable, never as absent; snapshots are compared only within one
  processing lineage, which must hold a snapshot of every evaluated
  acquisition; a result on a lineage other than the current one opens by
  saying so and names re-processing when it can compute the current
  snapshots; on the lineage used, each evaluated acquisition is scored
  from the snapshot computed under the current declarations of the
  measurement and of its point when one exists, so restoring an earlier
  declaration reuses
  the snapshots already computed under it; a result partly scored from
  snapshots of a previous declaration opens by saying how many, is marked
  provisional, and names re-processing, as an attempt, when an evaluated
  acquisition lacks the snapshot of its current declarations on the
  current lineage and re-processing can act on it, else counts it by the
  action it needs;
  non-comparable acquisitions are listed, never dropped silently; at most
  one suggested verification and no list of recommendations.
- **Four ledger tools** (34 to 38 tools, 41 endpoints):
  `declare_measurement_point` (versioned context of a point: bearing or
  fault orders, nominal speed, ISO 20816-3 group and support, expected
  unit, sensor and direction; a re-declaration reports the changed keys
  and how many snapshots need re-processing), `declare_healthy_baseline`
  (which recorded measurements are the healthy reference, at least
  three, attributed to `declared_by`; an empty list withdraws it),
  `get_asset_history` (the index of the assets, or one asset's history
  newest first with an indicator preview, declarations, baselines and
  the integrity block) and `assess_asset_change` (above;
  `reprocess=True` runs one call of a re-processing sequence from the
  original files, hash-verified: at most 10 attempts, 500 file checks and
  50 failures per call, each failure listed with its `reason_code`,
  location and `action_id` by the call that finds it, the text of each
  action given once under `needs_action`, the point's measurements
  reported in groups with `sequence_state`; the optional
  `reprocess_cursor` carries the continuation token a `next_call` names.
  A call without `reprocess_cursor` starts a new re-processing sequence,
  and a named call is an attempt, not a promise; while the block gives a
  `next_call`, make exactly that call, and when it gives none,
  `sequence_state` is `complete` or `exhausted`, with the blocked
  measurements under `needs_action`. A new sequence attempts again the
  failures only an attempt finds).
- **Generic integration path and a reference adapter.** A file plus its
  companion is the integration model for any acquisition system: an
  adapter converts the device output into a file the server reads and a
  companion that declares the decode parameters and the `measurement`
  object, before the server is involved and without importing from it.
  `examples/adapters/stwinbox/` is the reference implementation for the
  STEVAL-STWINBX1 board: FP-SNS-DATALOG2 acquisition folders and USB
  window CSVs become one float32 `.bin` per axis, in g, each with its
  companion; the decoder was verified against the ST SDK on stored
  acquisitions.
- `examples/adapters/mqtt_capture/`: a reference adapter that collects vibration
  recordings sent over MQTT and writes them as files `load_signal` can read. It runs
  next to the server, which does not connect to the broker.
- `EXAMPLES.md` has a new Example 9: one diagnostic session on a generated signal, from
  loading to the report.
- **`companion_warning` on `StoredSignalInfo`.** When a companion
  `_metadata.json` exists but is not valid JSON, or not a JSON object,
  the file loads exactly as if it had no companion and the returned
  value names the file and the case (previously the problem reached only
  a log the client never sees). A readable companion with an invalid
  `measurement` object is still a refusal.
- **`PMM_LEDGER_DIR`** relocates the ledger (default `data/ledger` under
  the project root), read from the environment at each call like
  `PMM_MAX_SIGNAL_SIZE`. The server creates the directory at startup and
  warns when it is not writable or lies under a cloud-synced folder
  (OneDrive, Dropbox, iCloud Drive); a local, unsynced path is
  recommended, and `PDM_PROJECT_DIR` keeps the relative file locations
  recorded in the ledger valid across restarts. `docker-compose.yml`
  sets `PMM_LEDGER_DIR=/app/ledger` on a named volume, since `./data` is
  mounted read-only.
- **Weekly quality and compatibility audit.** A scheduled workflow
  (`.github/workflows/audit.yml`, also runnable by hand) reruns the test
  suite at the declared dependency floors and at the newest in-range
  releases, installs the built wheel and sdist into fresh environments on
  Linux, Windows and macOS, compares a compatibility inventory
  (`tools/audit/compat_inventory.toml`) with upstream release data for the
  MCP SDK, the MCP protocol, the packaging tools and the scientific stack,
  and audits the locked and the freshly resolved dependencies for known
  vulnerabilities. Every run uploads a structured report and a list of
  de-duplicated issue candidates for a maintainer to triage; nothing is
  filed automatically, the workflow holds a read-only token, and no step
  calls an AI service. An issue tracks a finding only once a maintainer
  labels it `audit-accepted`, and a tracked vulnerability stays listed as
  unresolved, and keeps the weekly verdict red, until it is gone. A new MCP
  SDK major is reported, never adopted. Each
  check also runs locally through `python -m tools.audit`, and
  `docs/QUALITY_AUDITS.md` describes what runs where, which failure
  scenarios are covered and which are not, and how to triage and extend
  the audits.
- **Guard tests for the surfaces users touch.** A stdio smoke test starts
  the server as a subprocess and checks both protocol handshake eras, the
  tool list, the schemas, a diagnostic chain in a sandboxed project root,
  and a refusal. Tool contracts are checked as a client lists them: every
  input and output schema must be valid JSON Schema 2020-12, and output
  schemas are frozen. Diagnostic invariants (signal units, sampling
  frequency, FFT and envelope, bearing fault frequencies, severity,
  provenance, invalid inputs) are checked against closed-form references,
  with known violations recorded as strict expected failures. Install and
  setup commands and the public documentation are checked against the code:
  distribution name, extras, server flags and transports, modules, scripts,
  environment variables, retired endpoint names and imports.
- **"Audit finding" issue form and Dependabot configuration.** The form
  matches the fields of the audit's issue candidates. Dependabot proposes
  grouped weekly updates of the GitHub Actions in use; Python version
  updates stay off, and MCP SDK major updates are ignored.
- **`check_bearing_faults`: an optional, experimental corroboration rule.**
  The new `corroboration_rule` parameter defaults to `any_line`, the
  existing rule: its results, identifiers and recorded asset-ledger
  snapshots are unchanged. `controlled_union_v1` selects an experimental
  rule that was evaluated on synthetic signals only. It can support a
  characteristic line through a combined test of its further lines when no
  further line is counted on its own; that support has `evidence_strength`
  `low`. Its results name the rule in `evidence_policy.corroboration_rule`,
  carry a per-check `aggregate_corroboration` record and are not comparable
  with `any_line` results; `excluded_by` gains the value `aggregate_rule` and
  `claim.policy_version` the value 2, both only under that rule. In Python,
  `SnapshotPolicy(corroboration_rule=...)` keeps the experimental rule's
  snapshots in a separate ledger lineage, read and written by
  `assess_change` and `reprocess_stale_snapshots` with the same policy; no
  tool writes it. A server without this change does not know the rule, so
  keep such snapshots out of any ledger it reads. The responses of
  `check_bearing_faults` and `diagnose_vibration` gain
  `evidence_policy.corroboration_rule` and a per-check
  `aggregate_corroboration`, both null under the default rule.
- A signal import can state where its shaft speed comes from: the optional
  `attestation.speed_reference` names a `source` (`measured`, `nominal` or
  `estimated`) for `defaults.rpm` and, optionally, an `accuracy_pct`, the
  stated uncertainty of the speed as plus or minus a percentage of its value.
  `get_signal_info`, `list_signals` and `get_signal_imports` show the
  statement with the speed it describes. The server records it as given and
  does not verify it, and no analysis result depends on it.
- INSTALL.md explains how to register the server in Claude Code for the plugin, which does not install or register it.

### Changed
- **`analyze_fft` lists spectral lines instead of the 20 largest bins.**
  `top_peaks` held the 20 largest bins of the spectrum, so one line filled
  several entries with its adjacent bins. It now holds up to 20 local maxima:
  a bin above both its neighbours, both inside the analyzed range. The first
  and the last bin are never listed, so the skirt of a constant offset next to
  0 Hz and the skirt of a line above `max_frequency` are not peaks, and a local
  maximum that the window sidelobes of a stronger line account for is not
  listed. The list can hold fewer than 20 entries, or none. `magnitude_db` is
  relative to the strongest listed peak; it was relative to the largest bin.
  The two differ when the largest bin is not a listed peak: a bin at an end of
  the range, or a local maximum attributed to the sidelobes of a stronger line.
  `peak_frequency`, `peak_magnitude`, `rms_spectral` and the `magnitude` of
  every bin that is still listed are unchanged. The `note` of each peak of
  `analyze_fft` and `analyze_envelope`, empty before, and the `diagnosis` text
  of `analyze_envelope` now carry the amplitude statements described under
  Fixed. The descriptions of `top_peaks`, `magnitude_db` and `note` in the
  output schema say what the fields now hold. Before 1.0 this is a behavior
  change: this release bumps MINOR, per the project's pre-1.0 rule.
- **Shorter server instructions and tool descriptions.** The texts now fit within 4,096
  characters to reduce the risk of truncation in MCP clients, while preserving their rules
  and limitations.
- The server reports its version when a client connects.
- **The server supports mcp 2.4.0.** With that SDK release, the text copy of a
  tool result is compact JSON instead of indented JSON, and tool schemas no
  longer carry the titles generated from field names; fields, types and
  descriptions stay the same. The output-size limit of
  `forecast_asset_indicator` now measures the text the installed SDK writes,
  so with mcp 2.4.0 a longer horizon can fit within the same limit. With mcp
  2.4.0, the text `"null"` sent for an optional text argument is no longer read
  as no value: leave the argument out, or send a JSON `null`. `load_signal`,
  `declare_measurement_point` and `declare_healthy_baseline` still read it as
  no value, because they store what they receive. The supported range is
  unchanged: `mcp>=2.0.0,<3.0.0`.
- **Two limits now come with the results they apply to.** A severity assessed from a
  signal says that components near either edge of the evaluation band read too low,
  so the zone can be better than it should be. `assess_severity`,
  `diagnose_vibration`, `generate_diagnostic_report`, `generate_iso_report` and
  `assess_shaft_fault_evidence` state it. A direct RMS velocity reading passes no band
  filter and does not state it. A change assessment of the asset history says that it
  was tested only on synthetic, steady-speed sequences and has not been validated on
  real machines. `assess_asset_change`, `diagnose_vibration` and
  `generate_diagnostic_report` state it. No value, zone or classification changes.
- **Anomaly predictions check the signal's sampling rate and unit against the
  model.** `predict_anomalies` and `generate_pca_visualization_report` now
  refuse a signal whose stored sampling rate or declared unit is missing or
  differs from the model's, with a reason and a remedy, before the model is
  loaded. A model trained at one rate needs exactly that rate; a model trained
  at several rates predicts only at one of the rates it was trained on.
  `train_anomaly_model` records the unit, rate and segmentation of its
  training signals and refuses signals with different or undeclared units. A
  model saved by an earlier version records no unit and is refused, with a
  remedy to retrain it. In `diagnose_vibration` and
  `generate_diagnostic_report`, a record shorter than one model segment now
  gets an anomaly section marked as not computed, with its reason, instead of
  a verdict from one window; a section that is not computed adds no evidence.
  Before 1.0 this is a behavior change of published fields: this release
  bumps MINOR, per the project's pre-1.0 rule. To keep using anomaly models,
  declare each signal's unit and sampling rate when you load it
  (`load_signal(signal_unit=..., sampling_rate=...)` or the companion
  metadata), retrain existing models with `train_anomaly_model` on signals
  that declare one unit, and train on every sampling rate you will predict at.
- **Saved anomaly models carry a manifest that is checked before loading.**
  `train_anomaly_model` writes, beside the model files, the library and
  feature versions, the unit, rate and segmentation, content hashes of the
  training signals and hashes of the saved files. `predict_anomalies`,
  `generate_pca_visualization_report`, `diagnose_vibration` and
  `generate_diagnostic_report` check it before loading a model: a model file
  that does not match its hash, or a model built with a different feature
  version, is refused. A model file that cannot be read is reported as
  unreadable, not as missing. In `diagnose_vibration` and
  `generate_diagnostic_report` a refused or unreadable model does not stop the
  diagnosis: the anomaly section is marked as not computed, with its reason,
  and adds no evidence. A different library version is reported in the new
  optional `library_version_differences` field of the `predict_anomalies`
  result and does not stop the prediction. `train_anomaly_model` now refuses
  to replace an existing model of the same name unless the new optional
  `overwrite=True` is passed. The manifest detects accidental damage or a
  swapped file; it does not protect against someone who can write to the
  models folder. Before 1.0 this is a behavior change of published fields: this
  release bumps MINOR, per the project's pre-1.0 rule. To migrate,
  retrain models saved by an earlier version, and pass `overwrite=True`, or
  choose a new `model_name`, when you mean to replace a model.
- **Breaking: the container image starts over stdio.** The image built from
  the `Dockerfile` sets `MCP_TRANSPORT=stdio`, the transport `server.json`
  declares: a container started without settings opens no network port. Its
  `MCP_HOST` and `MCP_PORT` settings take effect only once a network
  transport is chosen. To run it over SSE as before, set
  `MCP_TRANSPORT=sse` and `MCP_HOST=0.0.0.0` and publish the port on
  `127.0.0.1`, for example with `-p 127.0.0.1:8000:8000`; publishing it on
  every interface makes an unauthenticated server reachable from other
  machines. `docker-compose.yml` sets both and now publishes port 8000 on
  `127.0.0.1` only: to reach the server from another machine, put the
  reverse proxy of the deployment guide in front of it. The health check
  probes the port only when `MCP_TRANSPORT` selects SSE or streamable HTTP.
  The server still authenticates no client. This is a behavior change of a
  documented default: this release bumps MINOR, per the project's
  pre-1.0 rule.
- **A line that supports no fault type is now described by the search window
  it lies in and its offset.** `check_bearing_faults`, the bearing block of
  `diagnose_vibration` and the line-test statement of the diagnostic report
  called such a line, for example, "the outer-race line (BPFO) at 47.50 Hz";
  they now say "a line at 47.50 Hz in the search window of the outer-race line
  (BPFO)", how far it lies from the frequency it was tested at, and its level
  above the local noise floor. Each per-check result gains
  `supports_fault_type`, true only when `state` is `supported`; `detected`
  keeps its name and value, and its description now says it is not fault
  evidence. The `evidence_strength` description and the `several_types`
  `outcome_reason` now say that a grade does not rank one fault type against
  another. Outcomes, states, claims, evidence grades and the asset ledger do
  not change.
- **Bearing results from one record no longer single out a fault type.** When
  the evidence of one record supports one fault type, `check_bearing_faults`
  and the bearing block of `diagnose_vibration` say that the envelope evidence
  is consistent with that fault type and also with other periodic sources at
  the same frequency, which one spectrum cannot tell apart, and name no single
  fault type. `claim.level` is `qualified` with the new condition
  `single_record`, `most_likely_fault` and `most_likely_fault_canonical` are
  null for every check, and `claim.policy_version` is 3 (4 under
  `controlled_union_v1`); servers before this change still return
  `single_spectrum_evidence`. The outcome stays `indicated`, the fault type
  stays in `candidates` and in the per-check fields as line evidence, and the
  evidence strength, the ISO 20816-3 results and the recommended steps do not
  change. The indicated `outcome_reason`, the envelope report's line labels
  and the per-line badge describe the counted lines without naming a fault
  type. This also withholds single type names that would have been correct,
  not only unsupported ones. Before 1.0 this is a behavior change of published
  fields. The plugin's bearing-diagnosis skill and diagnostic-pipeline agent
  follow. Plugin version 1.5.2.
- **`estimate_rul` refuses a series whose first measurement is already at
  or above `failure_threshold`.** The tool assumes an indicator that rises
  toward its threshold, so no time to the threshold can be estimated for
  such a series. A falling indicator above a low threshold used to be
  reported as `threshold_already_exceeded` with "Inspect the machine
  now"; the refusal names the rising assumption, the first and latest
  measurements against the threshold and the readings the series leaves
  open. It comes before every status, so every series whose first
  measurement is at or above the threshold is refused, whatever its later
  measurements; a series whose first measurement is below the threshold
  keeps its outcome.
  Present in 0.13.0 and earlier. Before 1.0 this is a behavior change of
  published fields: this release bumps MINOR, per the project's pre-1.0
  rule.
- **`estimate_rul` checks the stored recordings of a `signal_ids` series
  against each other.** It refuses recordings that declare different
  units, assets, measurement points or measurement directions, and recordings whose declared
  acquisition times (`acquired_at`) do not follow the order of
  `timestamps`, naming the first two recordings that disagree. Only
  declared values are compared: a recording that declares no unit, asset,
  point or acquisition time is not checked for it. Such a series used to
  be fitted as one, giving an estimate or a no-trend result. Before 1.0
  this is a behavior change of published fields: this release bumps
  MINOR, per the project's pre-1.0 rule.
- **`estimate_rul` field and description corrections.** On the
  `feature_values` route `feature_name` is now null instead of `rms`, since
  the server computes no feature from caller values; on the `signal_ids`
  route it still names the feature computed from each recording. The
  `fit_r_squared` description now says what each status reports: on
  `no_degradation_trend` the R-squared of the slope test's straight line for
  every method, kalman included, and for the exponential method an
  R-squared computed on the logarithm of the values; the numbers are
  unchanged. The `failure_threshold` description no longer calls an ISO
  zone C/D boundary the standard choice: such a boundary is a threshold only
  for values comparable with the ISO assessment, which the whole-recording
  feature of the `signal_ids` route is not. Before 1.0 a nullable
  `feature_name` is a change to a published field: this release bumps
  MINOR, per the project's pre-1.0 rule.
- **Plugin 1.4.3: the prognostics skill follows the new `estimate_rul`
  checks.** It says which `signal_ids` series and which first measurements
  the tool refuses, tells the model to relay the refusal and ask the user
  rather than convert, drop, reorder or negate values, reports
  `extrapolation_ratio` with an estimate and `measurements` for stored
  recordings, and says that the exponential method's `fit_r_squared` is
  computed on the logarithm of the values. Plugin version 1.4.3.
- **The architecture guide lists every prognostics module.** Its Block 5
  section adds the Kalman RUL, indicator-series, reference-projection,
  Chronos-2 and projection-result modules, and no longer describes RUL
  output as forecasts.
- **CPU-only Docker image.** `docker build --build-arg TORCH_VARIANT=cpu`
  installs the versions pinned in `uv.lock`, each verified against a recorded
  hash, with PyTorch replaced by its CPU-only build of the same version and no
  NVIDIA, CUDA or Triton component (`docker/requirements-cpu.txt`, written by
  `python -m tools.cpu_requirements generate`). The image workflow builds this
  variant and fails if the image holds any NVIDIA, CUDA or Triton component.
  `docker compose` and a plain `docker build` keep the default variant. Both
  build stages use `python:3.11-slim` pinned by digest.
- **Package licence metadata in the PEP 639 form.** `pyproject.toml` declares
  `license = "MIT"` and `license-files = ["LICENSE"]`, so the built metadata
  carries `License-Expression: MIT` in place of the `License` field and the
  licence classifier. Building from source needs setuptools 77.0.3 or later.
- **Docker image contents.** An image built from the repository contains the
  server, the project's `LICENSE` and the bearing catalog. It no longer copies
  the signals, trained models, reports or machine manuals of the working copy
  it is built from. `docker-compose.yml` mounts those folders at run time as
  before; with `docker run`, mount them yourself (see `docs/DEPLOYMENT.md`).
- The server instructions now open with their scope: they apply to calls to this
  server's tools and to statements attributed to their results, and do not set
  the format, length or sections of other workflows in the session. Rule 6 is
  worded for that scope, the request for replies of at most 300 words is
  removed, and the evidence rules, the declared-unit rule, the `load_signal`
  ledger rule and the rule on text read from files and the ledger now sit within
  the first 4,096 characters. The `load_signal` description states near its
  start that a load also attempts to record a declared measurement in the asset
  ledger and that `measurement.ledger_status` reports the outcome. The developer
  quickstart no longer says that tools have no side effects besides reports and
  models.
- Signal import: restoring a recorded import by `import_id` is refused when
  the import was recorded before this check existed; importing the file again
  records the check and makes it restorable.
- **Breaking: signal files are closed to network clients by default.** Over
  SSE or streamable HTTP, unless a call comes directly from this machine through
  a loopback bind, `load_signal`, `list_signals(scope="disk")`,
  `assess_asset_change(reprocess=True)` and the companion lookup of
  `generate_envelope_report` no longer read files, including files under the
  data directory. Deployments that reach the server over a network, the Docker
  Compose recipe among them, must set `PMM_ALLOW_NETWORK_DATA_DIR_ACCESS=1` to keep
  loading signals. The setting is not authentication: use it only where the
  operator controls who can reach the server. With it, network clients reach
  only the data directory: absolute paths outside it, paths that leave it and
  links out of it are refused, and re-processing reads no recorded location
  outside it. It does not enable the signal import tools. Stdio and direct
  loopback connections keep every path they had. Already in 0.13.1, except the
  parts on re-processing and the signal import.
- **Companion metadata stays out of refusals and logs.** An unusable bearing
  frequency in a companion file is refused by its field name, without repeating
  the value, and a value that is not a number is described by its type. An
  unreadable companion is logged by signal id and kind of failure, without its
  path or content. A companion that is not a JSON object supplies nothing, and
  a file beside an imported signal is not read as a companion.
- **Re-processing checks a recorded location before touching the file
  system.** `assess_asset_change(reprocess=True)` checks every recorded
  absolute location as text first and refuses a network (UNC), device or
  alternate-stream path without opening it, for imported and other
  measurements alike.
- **`diagnose_vibration` no longer reads a dominant 1x or 2x line as
  unbalance or misalignment.** When the strongest line of the spectrum lies
  near 1x or 2x of the shaft speed, found with the same spectrum and the
  same windows as before, `overall_diagnosis` now states its order as a
  measurement, names the readings this check cannot distinguish, normal
  condition first, and names information that would narrow them down. It
  no longer writes
  "possible unbalance" or "possible misalignment", no longer adds a point to
  `evidence_strength`, and no longer recommends "Check rotor balance." or
  "Check alignment and coupling condition.". A result whose strongest line
  sits at 1x or 2x can therefore carry an `evidence_strength` one grade
  lower than before (for example `weak` instead of `moderate`); read
  `fft_summary.peak_frequency_hz` and `rpm` rather than the old
  sentence. The numerical blocks and the result schema are unchanged. The
  integrated report's spectral-energy statement no longer names unbalance,
  misalignment or resonances as sources; it says that the percentage
  describes the measured signal and does not identify a fault, and that the
  distribution across bands can change with the measured physical quantity
  (for example acceleration versus velocity). A new server instruction tells
  the model not to attribute a fault to that line or count it as a finding.
  It and the descriptions of `diagnose_vibration` and
  `assess_shaft_fault_evidence` state that another result reading the same
  line of the same signal repeats the observation and does not corroborate
  it. The description of `generate_maintenance_recommendations` tells callers
  not to take `fault_types` from that line or from a status of
  `assess_shaft_fault_evidence`. The tool cannot establish where a fault type
  came from, so this is an instruction to the caller, not a check; its
  signature and vocabulary are unchanged.
  Before 1.0 this is a behavior change of published fields: this release
  bumps MINOR, per the project's pre-1.0 rule.
- **`estimate_rul` messages state only what the slope test supports.** A
  non-significant or uncomputable trend no longer says that the machine
  "appears stable", and the schema no longer calls it a "healthy outcome";
  the message names the test, its p-value, and that a non-significant test
  can miss a real trend. Messages and descriptions treat `failure_threshold`
  as a limit the caller sets, not as an observed component failure, and an
  estimate as the time for the indicator to reach it. A Kalman estimate,
  model-implied crossing or non-rising rate says that it can change with the
  time unit, and an estimate adds that its interval depends on the time unit
  and the value scale and that the interval's coverage is not validated. The
  estimator itself is unchanged.
- **`analyze_signal_trend` refuses an `overlap_ratio` outside 0 to 0.9 and an
  `onset_threshold_sigma` that is not a finite number greater than 0.** An
  overlap near 1 advanced each segment by one sample and could take minutes
  on seconds of data; a zero or negative sigma flagged an onset on any
  record. Its description now says that `stable` means only that no
  significant slope was found or that the test could not be computed.
  Before 1.0 this is a behavior change of published fields: this release
  bumps MINOR, per the project's pre-1.0 rule.
- **The sample bearing data is no longer part of the source distribution.**
  The sdist now contains no files from `data/`; the sample signals stay in
  the repository. `LICENSE` now holds only the MIT License, and the license
  and attribution of the sample data are in `data/LICENSE`. Already in 0.13.1.
- **Source archives no longer contain the sample bearing data.** The ZIP
  and tarball archives generated from this revision onward, which future
  GitHub Releases and their Zenodo deposits also use, leave out
  `data/real_bearings/`, `data/signals/real_train/` and
  `data/signals/real_test/`. A clone of the repository still contains them,
  and the archives of earlier releases are unchanged. `validate_server.py`
  and `setup_claude.ps1` report missing samples as a warning and name the
  clone as the way to get them. The change to the archives is already in 0.13.1.
- The report examples in the README show a synthetic signal. Already in 0.13.1.
- The README and the project page no longer show the Claude Desktop demo
  recording. For the README, already in 0.13.1.
- **Bearing statements, actions and reports follow a claim block.**
  `check_bearing_faults` and the `bearing_faults` block of
  `diagnose_vibration` carry a new `claim` block (additive): `level`
  (`withheld`, `qualified` or `single_spectrum_evidence`), `conditions`,
  `limitations`, `acquisition_eligibility`, `basis` and `policy_version`.
  `most_likely_fault`, `most_likely_fault_canonical` and
  `overall_assessment` keep their keys and now follow the claim: a type is
  named only as single-spectrum evidence, and the canonical form comes from
  the candidate. An indicated type is qualified when the record cannot test
  the cage line and a harmonic of the cage frequency falls in its search
  window, or when an outer-race indication sits beside a significant
  inner-race line and BPFI minus twice the shaft rate, where a sideband of
  that line would lie, falls in the outer-race window; a generated signal
  whose own companion declares a
  noise level of 0 is withheld. Every single-spectrum and qualified
  statement closes with the line test's assumption of a random-noise
  background, which one acquisition does not verify, and says that the
  result is not a confirmed fault. The bearing text and actions of
  `diagnose_vibration` follow the claim: the bearing actions are
  confirmation, comparison, reference, repeat or acquisition steps.
  `generate_diagnostic_report` (verdict, bearing section and its badges,
  evidence, disagreements, actions), its annotated
  envelope figure (one search window around each tested line, 2 x BSF for
  the rolling element, with the claim's candidates emphasised alike) and
  `generate_envelope_report` follow the claim and the central bearing line
  test. The envelope report runs that test on the envelope spectrum it
  plots and marks only its candidate lines; the shaft speed comes from its
  new optional `rpm` parameter (additive), else from the signal's declared
  measurement or its measurement point. Without one the sideband and
  shaft-order tests do not run, the report says so, and an indicated
  bearing type is qualified (`shaft_tests_not_run`) instead of being named
  as single-spectrum evidence; a several-types or held-back-cage claim made
  without one keeps its reason, adds the same condition and says that the
  shaft-order test did not run. Other speed fields of a companion, such as a
  top-level `shaft_speed`, are not read, so a report on such a signal
  without `rpm` is qualified the same way.
  `generate_maintenance_recommendations` keeps its signature; its description
  now says the fault
  types are supplied by the caller and not verified, and each fault entry
  says so instead of "Detected fault". The `diagnose_bearing` prompt asks
  for the server's claim and a confirmation step. Before 1.0 this is a
  behavior change of published fields: this release bumps MINOR, per
  the project's pre-1.0 rule.
- **The per-check bearing fields derive from the significance-tested
  evidence.** `detected`, `detected_frequency_hz`, `magnitude`,
  `deviation_pct`, `harmonics_detected` and `evidence_strength`, on each
  check of `check_bearing_faults` and of the `bearing_faults` block of
  `diagnose_vibration`, keep their keys and types. `detected` is now true
  when the line tested is significant (a local maximum inside its search
  window, above its threshold), whatever its later state.
  `detected_frequency_hz`, `magnitude` and `deviation_pct` describe that
  line and are null when nothing is detected; the deviation is measured from
  the line tested, which for the rolling element is twice the ball spin
  frequency. `harmonics_detected` lists only the counted harmonics of the
  detected line; sidebands and the 1 x BSF line stay in `corroboration`.
  `evidence_strength` keeps its four values and grades the state: `none`
  (absent or not testable), `low` (unconfirmed or shared), `moderate` or
  `high` (supported, with one or with two or more counted corroborating
  lines). It counts lines of one envelope spectrum and is not a probability.
  The tolerance match over the 50 largest envelope peaks is removed. Before
  1.0 this is a behavior change of published fields: this release bumps
  MINOR, per the project's pre-1.0 rule.
- **Model-facing guidance follows the bearing claim and the ledger evidence
  basis.** The server instructions, the `diagnose_bearing` prompt, the
  `check_bearing_faults` description and the plugin's bearing-diagnosis
  skill, `/pm-diagnose` command and diagnostic-pipeline agent name a
  bearing fault type only as the check's claim does and name the check's
  outcome as returned; none of them asks the model to match envelope peaks
  itself. The `diagnose_bearing` prompt and the three plugin bearing
  workflows no longer call `analyze_envelope`: `check_bearing_faults` is
  their bearing evidence, and `analyze_envelope` remains available for
  exploratory spectrum analysis. The guidance, the `diagnose_vibration`
  description included, describes the per-check and the per-diagnosis
  `evidence_strength` as the grades they are. The `assess_asset_change`
  description reads ledger bearing evidence by its basis
  (`reference_relative`, `legacy`, `unavailable`), and the
  `generate_maintenance_recommendations` description says that
  `fault_types` must not be taken from bearing evidence this server
  reports. The `check_bearing_faults` description states that a `BSF`
  value is the ball spin frequency and that the rolling-element line is
  tested at twice it. The `diagnose_bearing` prompt asks for the
  operating speed before the bearing check. With a server whose
  `check_bearing_faults` returns no `claim`, the plugin workflows relay no
  bearing fault type or bearing assessment and say why. Plugin version
  1.2.0.
- **The CWRU benchmark reports what the bearing check tells a user, with
  denominators.** The scorer counts a hit for a fault type when the check
  supports it (a significant line of its own with a further line its
  kinematics predict), on the fault records and the normal baselines
  alike; the separate 2x ball-spin leg is removed. Per stratum,
  `results.json` holds the check's outcome read against the label, the
  precision of an indicated outcome, how often the labelled fault is the
  first candidate listed, the fault type the check names, sensitivity,
  support for other fault types and a confusion table, and on the normal
  baselines counts, with no rate other than the precision of an indicated
  outcome. The scorer's own ranking stays only as a secondary offline
  scoring analysis, not a ranking the server produces, on the fault records
  only; its per-record `classification_correct` and `end_to_end_correct`
  are null on the baselines. The benchmark's diagnostic performance
  figures, including the secondary ranking, are not directly comparable
  with those published in earlier releases because the hit criterion and
  scoring semantics changed. In `results.json`, the
  `false_positives` blocks, the per-record `false_positive` flag and the
  `criteria.harmonic_leg` and `criteria.hit_evidence_levels` keys are
  removed; the `normals` counts, the per-record `outcome_class` and
  `bearing_alert` and `criteria.hit_state` replace them. Every outcome
  records the evidence and claim policy versions it was measured under,
  and the scorer refuses an outcomes file from another version. The CWRU
  artifacts are re-measured, and the README and the benchmark methodology
  publish the new numbers.
- **`diagnose_vibration`: `rpm`, `machine_group` and `support_type` are
  now optional** (additive; calls that pass them behave as before).
  Precedence: the explicit argument, then the `rpm` declared in the
  companion's `measurement` object, then the current declaration of the
  measurement point in the asset ledger (`nominal_rpm`, `bearing_id`,
  `machine_group`, `support_type`), then the historical defaults
  (`machine_group=2`, `support_type="rigid"`); `rpm` has no default, and
  a call with no source anywhere is refused with the three remedies. The
  new `parameter_sources` block of `DiagnosisResult` names the origin of
  each value. A point declared with `fault_orders` but no `bearing_id`
  gets no bearing block from this tool; the result says so.
- **One amplitude-spectrum helper.** The single-sided amplitude spectrum
  (Hamming window, FFT, 2|X|/N) that `analyze_fft`, the diagnosis
  pipeline's `fft_summary` and `generate_fft_report` each inlined now
  lives in `signal_processing.spectral.amplitude_spectrum`, shared with
  the ledger's 1x amplitude. Behaviour-preserving: the operation order is
  unchanged and the golden fixture pins the numbers.
- **New cover images.** The README opens with a banner that follows the
  GitHub light/dark theme (`assets/banner-light.png`, `assets/banner-dark.png`),
  and the docs site's social preview (`og:image`, `twitter:image`) now uses
  `assets/cover-social.png` at 1280×640.
- **README reordered around a single Quick Start.** Below "Choose Your
  Path" the README now reads "What Can It Do?", Quick Start, Benchmark,
  then the rest. The Quick Start is one clone-based route to a first
  diagnosis in Claude Desktop: prerequisites, the Windows installer
  command, a macOS block, a restart check on the signal list, a first
  prompt on an included signal with the result described in words, a note
  on file names, and three lines for your own data. The sample-data
  section merges into it; the asset health ledger section is one paragraph
  with its links. `docs/QUICKSTART_ENGINEER.md` is now a guide for after
  the first diagnosis (own data, machine manuals, workflows, anomaly
  detection, usage troubleshooting), and `docs/QUICKSTART_DEVELOPER.md`
  matches v0.13.0: `analyze_fft` signature, tools and prompts only,
  `plugin/skills/`, inspector commands.
- **CI tests the package users install.** Every pull request now builds the
  wheel, installs it into a fresh virtual environment and runs the stdio
  smoke test against the installed console script. A release runs the same
  test on the built wheel before it is uploaded to TestPyPI and PyPI. The
  test and publish workflows declare read-only token permissions (the
  publish jobs keep only their trusted-publishing grant), and the Black
  check also covers `tools/`.
- **`train_anomaly_model` reports the balanced accuracy, the specificity and
  the estimator it saved.** `validation_accuracy` is now the balanced
  accuracy its description names, the mean of the healthy rate and the fault
  detection rate. It used to be the accuracy pooled over all validation
  windows, so the value changes wherever the healthy and fault windows differ
  in number. `validation_metrics` keeps the pooled value as
  `overall_accuracy` and adds `balanced_accuracy` and the number of signals
  behind each rate (`healthy_signals`, `fault_signals`). With
  `healthy_validation_ids` and no `fault_signal_ids`, the healthy rate is now
  returned in `validation_metrics` and `validation_details` instead of being
  discarded. The model metadata records a model tuned with fault signals as
  `training_mode` `"semi_supervised"` instead of `"supervised"`, records the
  number of training windows (`training_windows`) and how many of them the
  saved estimator was fit on (`estimator_fit_windows`), and, for a
  LocalOutlierFactor with fewer training windows than the neighbour count it
  requested, records the count it uses, with the requested one as
  `n_neighbors_requested`. The tool description now says that the fault
  detection rate is measured on the windows used for tuning, so it is not a
  held-out figure, and which windows give the healthy rate. Before 1.0 this
  is a behavior change of published fields: this release bumps MINOR,
  per the project's pre-1.0 rule.
- **`generate_pca_visualization_report` scores a signal only with the
  model's own segmentation and accepts a fixed set of true labels.**
  `segment_duration` and `overlap_ratio` must equal the values the model
  recorded at training; other values are refused with the model's values.
  The report used to score windows of the length passed, 0.1 s by default,
  whatever the model was trained on. A label in `true_labels` must be
  healthy, normal or baseline, or faulty, fault, anomaly or anomalous, in any
  case; any other label is refused, where it used to count as an expected
  anomaly. No report file is written when a call is refused. Before 1.0 this
  is a behavior change of published fields: this release bumps MINOR,
  per the project's pre-1.0 rule.
- **Plugin 1.4.2: the anomaly-detection skill matches the tools.** It says
  that the reported fault detection rate comes from the signals used for
  tuning, when the training windows give the specificity check, that the
  PCA report plots only the test segments and needs the model's own
  segmentation, and which true labels the report accepts.
- **Plugin 1.5.0: the plugin workflows relay what the server writes.** The
  bearing-diagnosis and quick-screening skills no longer apply screening
  bands, health classes, actions or follow-up intervals of their own: they
  report the statistics as the numbers the server returns and a refused
  assessment with its reason and remedy, and the screening card shows
  the ISO 20816-3 zone with its description and the zone action the server
  returns. A full or PDF
  report, and the diagnostic-pipeline agent's final document, come from
  `generate_diagnostic_report`, whose sentences are relayed verbatim; when
  that report and `diagnose_vibration` disagree, the agent says so instead of
  choosing between them. The agent runs on the session's model and no longer
  lists steps that none of its tools performs. `/pm-diagnose`, `/pm-screen`
  and `/pm-report` hand over to one skill each and pre-approve no tool. The
  prognostics skill no longer suggests a lower onset threshold or an urgency
  relative to a maintenance window. Plugin version 1.5.0.
- **The signal-explorer agent is deprecated.** It now only points to the
  report-generation skill, which runs the signal comparison without the
  assessment, character and outlier labels the agent added. It will be
  removed in a later plugin release.
- The README and the project page describe client support as documented
  setup for Claude Desktop and the Claude Code plugin, with other MCP clients
  not verified. The project page states that the server does not establish
  gear faults, unbalance or misalignment. The Ollama guide connects Open WebUI
  over streamable HTTP and recommends no specific model.
- The deployment guide's Copilot Studio steps use the streamable HTTP
  transport.
- The README, the project page, `SECURITY.md` and the Ollama guide describe
  a local model through Ollama as local execution, without an offline claim.
- `SECURITY.md` states which versions get security fixes, how to report a
  vulnerability privately, which files a client can open and when the server
  uses the network.
- The README states a known limit of the severity reading: a vibration near
  10 Hz or 1000 Hz reads too low, so a machine turning at 600 to 900 rpm can
  be placed in a better zone than it should be. No result changes.
- The deployment guide asks for `mcp` 2.2.0 or newer on a server that others
  reach over a network. It also says that, on Windows, `list_signals` with
  `scope="disk"` can show the names of files behind a directory junction.
- Bearing recommendations after single-spectrum envelope evidence, including
  results that list several possible fault types, no longer suggest inspecting
  a bearing element, and they do not present a repeated measurement as
  confirmation. They ask for a comparison with a comparable earlier measurement
  or an independently established reference of the same point, or for other
  independent evidence. Without such a measurement or reference, they ask to
  record the current measurement, with its indicators, operating conditions and
  uncertainty, as an initial reference for future comparisons, and say that it
  may already contain the observed line and cannot corroborate itself. The
  bearing check's next step follows the same wording. So does the plugin's
  bearing-diagnosis skill. Plugin version 1.5.1.
- **The gear workflow is an experimental spectrum inspection with no fault
  verdict.** The `diagnose_gear` prompt, the plugin's gear-diagnosis skill and
  the diagnostic-pipeline agent describe the pattern around the gear mesh
  frequency and never state that a gear fault is confirmed or ruled out: the
  server has no gear fault test. They no longer call `check_bearing_faults` at
  the gear mesh frequency. No tool changes (plugin 1.5.6).
- The plugin checks, before a workflow starts, that the server tools it needs
  are available, and says which one is missing. It skips a step whose tool is
  missing and never replaces a missing tool with its own estimate (plugin
  1.5.9).
- The diagnostic-pipeline agent also lists its tools under the names Claude
  Code gives them when a plugin starts the server itself, so the agent keeps
  its tools in that setup. The plugin does not start the server yet (plugin
  1.5.10).
- **`generate_maintenance_recommendations` no longer returns a bearing
  replacement.** For `outer_race`, `inner_race`, `ball` and `cage` it now says
  that it gives no maintenance action and that bearing work needs the
  inspection or other evidence that establishes the fault. The accepted values
  and the machine-level actions do not change. Before 1.0 this is a
  behavior change: this release bumps MINOR, per the project's pre-1.0
  rule.
- Over stdio, the server lists its tools at once and loads its scientific libraries before the first tool call, so a slow first start is less likely to make the client give up. The list comes from a file generated from the same tools: the server uses it only when it was generated for the installed versions, and checks it against the real tools before any call runs. Otherwise it loads everything first, as before.
- **The diagnosis uses an anomaly model only when you name one.**
  `diagnose_vibration` and `generate_diagnostic_report` used to load a model
  named `bearing_health_model` from the models folder whenever one existed, so
  the same signal could get a different evidence strength and different
  recommendations on different installations. They now take a new optional
  `anomaly_model_name` and use a model only when it is named and passes the
  rate, unit and manifest checks. A named model that cannot be used does not
  stop the diagnosis: the anomaly section is marked as not computed, with a
  reason and a remedy that is also listed in the recommendations, and it adds
  no evidence. With no model named, `anomaly_detection` is null and the report
  says that no model was named. In neither case does the missing verdict say
  anything about the machine's condition. No model file is loaded unless one
  is named. On installations that hold a `bearing_health_model`, a diagnosis
  that names no model can show a lower evidence strength than before. The
  wording of the anomaly section changes with it. Before 1.0 this is a
  behavior change of published fields: this release bumps MINOR, per the
  project's pre-1.0 rule. To keep using a model in the diagnosis, pass its
  name, for example `anomaly_model_name="bearing_health_model"`. One limit
  remains: training does not yet check that its fault and validation signals
  share a sampling rate with the healthy signals.
- The tool descriptions and the engineer's guide now say that a shaft speed
  off by a percent or two can make other lines look like bearing lines, and to
  use the measured speed. Text only: no result changes.
- **An anomaly-model verdict no longer raises the evidence strength.** A
  "Faulty" or "Suspicious" verdict is still reported, with its statement and,
  in ISO zones A and B, its disagreement entry, but adds nothing to
  `evidence_strength`. Many of the model's features rise with vibration
  amplitude, so its verdict was not independent of the ISO zone, and its
  labels have no calibrated false-alarm rate. Grades can only fall: for
  example, zone A with a "Faulty" verdict goes from "weak" to "none",
  and zone D with a "Faulty" verdict from "strong" to "moderate". Before 1.0
  this is a behavior change of published fields: this release bumps MINOR,
  per the project's pre-1.0 rule. To keep acting on an anomaly verdict, read
  it from the anomaly section: it is still reported, but `evidence_strength`,
  and any rule you base on it, no longer counts it.
- The plugin's skills and diagnostic-pipeline agent recognize a server
  registered twice, by the plugin and by hand, which can happen once a plugin
  version starts the server itself, and say how to remove the copy registered
  by hand. The plugin README has a table of the workflows each server version
  can run, and its prerequisites say that no published version runs all of them
  yet (plugin 1.5.14).
- **Bearing results now say that a line is not a fault.** A bearing in good
  condition can show lines at its characteristic frequencies. The bearing
  statement, the reports, the tool descriptions, the plugin, the engineer's
  guide and the README now say so. No outcome, claim level or grade changes.
  The claim gains `condition_evidence`, which is always `not_assessed` today.
- **The diagnostic report no longer compares bearing lines with a baseline
  recording.** That comparison depended on the record length, the sampling rate
  and one shaft speed used for both recordings, so it could show a large rise
  on an unchanged machine. The report still compares RMS velocity and the share
  of anomalous segments. To follow a bearing line over time, use the Asset
  Health Ledger. Before 1.0 this is a behavior change: this release bumps
  MINOR, per the project's pre-1.0 rule.
- **A bearing line from one record no longer raises the evidence strength.** It
  is still reported, with its statement and next step. `evidence_strength` now
  follows the ISO 20816-3 zone: grades can only fall, "strong" is no longer
  reached, and "none" does not mean good condition. Before 1.0 this is a
  behavior change: this release bumps MINOR, per the project's pre-1.0 rule.
- **One set of recommendations on every surface.** `diagnose_vibration`,
  `generate_diagnostic_report` and `generate_maintenance_recommendations` now
  give the same zone entries, from one table, in the same order. No zone entry
  sets a calendar deadline or tells you to stop the machine: in zone C the
  server asks for an inspection to be planned, and in zone D it asks the person
  responsible for the machine to decide on a stop. Zone B, acceptable for
  unrestricted long-term operation under ISO 20816-3, no longer asks for an
  inspection. The report also states the 1x or 2x shaft-order observation and
  returns the ISO threshold note among its statements. The descriptions of
  zones C and D, in `assess_severity` and the reports, no longer end with "Plan
  maintenance soon." or "Immediate action required!": the zone entries say what
  to do. `diagnose_vibration` lists the zone entry first in every zone, both
  tools list the step after an anomaly label or a missing model, and an entry
  for a bearing fault type, which gives no maintenance action, has low urgency.
  `predict_anomalies` now says what its label cannot show. Before 1.0
  this is a behavior change: this release bumps MINOR, per the project's
  pre-1.0 rule.
- `analyze_signal_trend` refuses a call that needs more than 20000 segments,
  and names a `segment_duration` that fits.
- **The prompts and the plugin relay peaks and bearing checks as the tools
  state them.** They asked for the `magnitude` of a spectral peak, which is not
  the amplitude of the line. They now ask for the strongest listed peaks by
  `magnitude_db`, and for the amplitude each peak's `note` states, with its
  unit and any limit the note gives. The bearing-diagnosis skill and the
  diagnostic-pipeline agent say how to relay `speed_check` and
  `baseline_comparison`: a speed estimated from the recording is not a
  measured speed, and a ratio to one earlier recording is not evidence of the
  bearing's condition. The anomaly-detection and gear-diagnosis skills no
  longer give an action or an urgency that differs from the server's
  recommendations, and the `diagnose_gear` prompt no longer asks for a
  monitoring interval, which no server text gives. Text only: no tool and no
  result changes (plugin 1.5.17).
- **The prompts and the plugin say how to read the new amplitude and history fields.**
  They tell the assistant to compare recordings by the amplitude of a line, not by the
  value of one spectrum bin, and not to read a small modulation depth or a missing history
  as a sign of good condition. The two envelope readings of a history are not mixed in one
  series. Text only: no tool and no result changes (plugin 1.5.18).
- The `docs` extra, and so `full` and the Docker image, no longer installs
  Sphinx and docutils. They build the API documentation and the server never
  uses them. For development they are now in the `docs-build` dependency
  group, which needs Python 3.13 or later:
  `uv sync --python 3.13 --group docs-build`.
  Everything that reads and searches manuals or writes reports is still
  installed by the same extras.
- The project's lock file and the Docker image move transformers from 5.14.1 to
  5.27.1, which includes the fix for CVE-2026-145808, a flaw in the
  `transformers serve` command. The server does not use that command. The
  `forecast-chronos2` extra now accepts transformers 5.14 to 5.27; the
  projections of the test requests are the same numbers as before.
- Document search with the `vector-search` extra now sets `USE_HUB_KERNELS=NO`,
  unless the operator has set that variable. From version 5.25, transformers can
  download compiled code for a model from the Hugging Face Hub and run it. This
  is a precaution: our checks saw no such download by document search. To allow
  it, set `USE_HUB_KERNELS=YES`. The search model itself is still downloaded on
  first use.
- **The server no longer starts when `PDM_PROJECT_DIR` names a folder that does
  not exist.** It used to fall back, without a message, to the folder it was
  started in, or to the clone for an editable install, and to read and write
  signals, reports and the asset history there. It now stops and says why. An
  unset or empty setting works as before. Before 1.0 this is a change of startup
  behaviour: this release bumps MINOR, per the project's pre-1.0 rule.

### Fixed
- **Severity of slow machines.** `assess_severity` and `generate_iso_report` ignored
  the shaft speed a recording declares. Below 600 rpm they then left out the vibration
  below 10 Hz: a synthetic recording of 10 mm/s at 300 rpm read 0.05 mm/s, zone A
  instead of zone D. Without an `rpm` argument they now use the speed declared with the
  recording, then the nominal speed of its measurement point, as `diagnose_vibration`
  does; an `rpm` you pass still wins. The new field `operating_speed_source` says whether
  the speed was `measured`, `nominal`, `estimated` or `not_stated`, and the ISO report
  shows the band and the speed. A declared speed that cannot be used is now refused, as
  in the diagnosis. Without any speed the result names the default band from 10 Hz and
  says that a slow machine can read far too low; it no longer says "speed >= 600 RPM".
  If you rated a machine below 600 rpm without passing its speed, rate it again and
  pass `rpm`.
- **Decimal commas.** `load_signal` read a CSV or TXT file with decimal commas as
  whole numbers, without a warning: `0,512` became `0`. It now refuses such a file
  and asks for the signal import, where you state the delimiter and the decimal
  mark. It does not guess: a file with a comma directly before a digit loads only
  when all its lines have the same number of commas and one line shows that they
  separate columns. A line shows it when the number after each comma has a sign or a
  point (`12,-5`; `4.441,2.744`), or when it has a number such as `0.512`, whose point
  is a decimal point for certain (`0.512,1`), but never when a comma on it can
  separate thousands (`45,250.123`). So `load_signal` also refuses tables
  whose first column it read correctly until now: whole numbers without such a line
  (`5,034`; `12,-5,983`), numbers that can also be read with a thousands separator
  (`4.663,1490`; `45,250.123`), such numbers and whole numbers beside a date or a time
  (`5,10:15`), whole numbers in quotes (`"12",34`), and lines with different numbers
  of columns. The signal import reads the first three; the last two need a new
  export. No file loads with values
  other than before. A few files are still not recognised and load with wrong
  values, for example `1.485` for 1485; the adapter guide names the known forms.

  All earlier versions have this defect. If you loaded a file with decimal
  commas, import it and repeat the analysis, train again any anomaly model that used
  it and generate its reports again. If you recorded such a file in an asset history
  from the main branch, import the same file with its channel bound to the
  measurement. Or load it again: the load is refused and marks its entry as not
  confirmed. Then load a converted copy with the same time, direction and sensor.
  The earlier entry always stays in the history and no longer counts. If it belongs
  to a declared baseline, declare the baseline again. An entry whose file you do not
  load or import again keeps its old values.
- The installed package includes the bearing catalog, so
  `search_bearing_catalog` finds its three bearings (6203, 6205 and UER204)
  without a clone of the repository.
- **`analyze_fft` and `analyze_envelope` state the amplitude of each listed
  line in the unit of the signal.** The numbers of a peak did not say how
  large the line is: `magnitude` of `analyze_fft` is on a scale where a sine of
  amplitude A on a frequency bin reads about 0.54 A, and `magnitude` of
  `analyze_envelope` has no unit and grows with the number of samples. Both
  keep their values. Each peak's `note`, and the `diagnosis` text of
  `analyze_envelope`, now state the amplitude of the line and its frequency,
  interpolated from the peak bin and its larger neighbour: a stationary sine
  of amplitude A reads A whether or not it falls on a bin, and the same for
  any record length. A line whose frequency wanders over the record (bearing
  slip, speed drift) is spread over several bins and reads lower as the record
  grows, and two lines closer than about two bins are read as one. Where the
  estimate is known not to hold (a peak within two bins of the end of the
  analyzed range, bins that do not have the shape of one line), the note gives
  the largest bin, for a single line a lower bound that can be up to 18 % low
  in `analyze_fft` and 15 % low in `analyze_envelope`, and says why. For an
  envelope line the note also gives its ratio to the envelope mean, which
  equals the modulation depth only for a sinusoidal modulation of depth up to
  1 with both sidebands inside the filter band, and the `diagnosis` gives the
  envelope mean and the share of the signal's r.m.s. that lies in the filter
  band. Example: an envelope line of amplitude 0.8 g at 107.54 Hz, in a 1 s
  record sampled at 10 kHz, was reported as `magnitude` 1734.21 at 108 Hz with
  no unit. `magnitude` is still 1734.21, and the note now reads "line amplitude
  0.7972 g at 107.539 Hz, interpolated between bins; ratio of the line to the
  envelope mean 0.791". The largest bin alone, corrected for the window, reads
  0.694 g.
- **The Word report prints the velocity and every section it is given.**
  `generate_diagnostic_report_docx` printed a velocity of 0.000 mm/s when it received
  the result of `assess_severity`, and left out sections whose names it did not know,
  although its reply listed them. It now prints that velocity, or says that none was
  given, and prints other sections under their own names. The reply lists only the
  sections that are in the document.
- **`analyze_envelope` no longer fails on a record of zeros.** A record of
  zeros raised a division error, and a constant record listed peaks of
  numerical residue with levels above 0 dB. Both now return a result with no
  peak, whose `diagnosis` says that the filter band holds no signal. Levels in
  dB are floored relative to the strongest bin of the spectrum, so a record in
  a small unit gets the same levels as the same record in a large one.
- **File names that name a network share or a Windows device namespace are refused.** `read_manual_excerpt`,
  `extract_manual_specs`, `list_html_reports(file_name=...)` and every other path built from a client's file name now
  refuse a name that starts with two backslashes or two slashes (`\\host\share\...`, `\\?\...`, `\\.\...`) or with
  `\??\`. A name on the base directory's own share, relative names and local absolute paths under the base are
  unchanged. Already in 0.13.1 for the three tools named here.
- **Signals sampled at 1002 Hz or less no longer fail with a misleading band-edge message.** At these rates the
  default envelope band, from 500 Hz to just below the Nyquist frequency, is empty, and three tools refused with a
  message asking the caller to re-specify band edges it had not passed. `generate_diagnostic_report` now produces
  the report, with or without a bearing: the report carries no envelope spectrum figure and says why, and a
  requested bearing check shows the same reason and remedy as `diagnose_vibration`. Where `check_bearing_faults`,
  or `generate_envelope_report` without `filter_high`, refused, the message now names the sampling rate and the
  remedy. The asset ledger stores the new message for new snapshots of such measurements; snapshot identifiers do
  not change, and earlier snapshots keep their text. `diagnose_vibration`, bands passed explicitly and results at
  higher sampling rates are unchanged.
- `assess_severity` and the assessed `iso_severity` block of `diagnose_vibration` returned `axis: "vertical"`
  whatever the measurement declared. `axis` now carries the direction declared by the stored signal's companion
  `measurement` object, or `"not_declared"` when none is declared and on the `rms_velocity_mm_s` route; the new
  `axis_source` field says which (`"measurement"` or `"none"`). The type of `axis` is unchanged, but its value
  changes wherever no direction, or a direction other than vertical, is declared. Zones and the other existing
  fields are unchanged.
- **The server starts when WeasyPrint is installed but cannot load its native
  libraries.** Importing the server no longer fails when the `pdf` extra is
  installed and WeasyPrint cannot load Pango and the libraries it depends on.
  `generate_diagnostic_report` then refuses any request whose `formats`
  include `pdf`, writes no file, and says that the native libraries are
  missing; when the WeasyPrint package itself is missing, the refusal keeps
  its install hint for the `pdf` extra. Import-time exceptions outside the
  specifically handled cffi OSError case continue to propagate. The HTML
  rendering is unchanged. The notice WeasyPrint prints when its native
  libraries are missing goes to stderr, so it does not reach the MCP protocol
  on stdout.
- `compute_power_spectral_density` and `compute_spectrogram_stft` report the
  segment parameters actually used. When `nperseg` exceeds the signal length,
  each tool reduces it to the number of samples. When `noverlap` is not
  smaller than the effective segment length, each tool reduces it to half that
  length. The returned `nperseg` and `noverlap` now report these effective
  settings rather than the requested values. The existing spectral
  calculations and numerical summaries are unchanged.
- **`analyze_fft` and `analyze_envelope` refuse input they cannot analyze,
  with a remedy.** `analyze_fft` refuses a `max_frequency` below the first
  frequency bin of the analyzed segment, which includes zero, negative values
  and NaN. `analyze_envelope` refuses an analyzed segment of fewer than 28
  samples, the minimum its band-pass filter needs. Both calls used to fail
  with a numpy or scipy message that named no remedy.
- **`diagnose_vibration`: the `evidence_strength` description states what
  severity alone can grade.** It said that the grade never rests on severity
  alone. It now says that severity alone grades it `weak` (zone C) or
  `moderate` (zone D), never `strong`. The grading is unchanged.
- **`overlap_ratio` must be at least 0 and below 1** in
  `extract_features_from_signal`, `train_anomaly_model`,
  `generate_pca_visualization_report` and
  `generate_feature_comparison_report`; other values are refused with a
  remedy. In `extract_features_from_signal` and the two report tools, a value
  of 1 failed with a Python error and values above 1 produced no segments;
  `train_anomaly_model` already advanced one sample at a time for those
  values. Negative values skipped samples between segments in all four tools.
  In `extract_features_from_signal` and the two report tools, a value close to
  1 that left less than one sample between segment starts now advances one
  sample at a time instead of failing. The tool descriptions said 0-1.
  `analyze_signal_trend` keeps its own limit of 0 to 0.9.
- `predict_anomalies` handles very high-overlap windows without a zero or
  negative hop. For non-empty segments, the minimum hop is one sample, and
  reported worst-segment start times follow the same hop. Results for windows
  whose hop was already valid, and handling of zero- or negative-length
  segments, are unchanged.
- **`generate_test_signal` places sample `k` at `k / sampling_rate` seconds.**
  The samples were spread evenly over the requested duration including its end
  point, one interval wider than the declared rate implies, so a tone read at
  the declared rate sat slightly above its nominal frequency: about 1 % for a
  0.01 s signal, negligible at the default 10 s. For a given `random_seed` the
  generated values change slightly.
- **`assess_severity` refuses a direct `rms_velocity_mm_s` that is not a
  finite number.** A NaN reading or a reading of positive infinity, which an
  MCP client can send as the string "NaN" or "Infinity", was graded Zone D,
  and its value came back as `null` in a field declared as a number. Negative
  infinity was already refused as a negative reading and is now refused as a
  non-finite one. Other negative readings are refused as before. The zone
  boundaries and the machine group and support defaults are unchanged.
- Signal import: validation no longer reaches `ready` when rows the data
  range leaves out could be part of the acquisition. A malformed row, a blank
  line or a repeated header near the start of an export could move the
  proposed data start and leave earlier rows out without a warning, and a
  configured last data line could leave later rows out the same way.
  Validation now examines every line above the data start and after a
  configured last data line, names any such rows, and imports without them
  only when the user confirms the data range and acknowledges the exclusion
  for that file, that configuration and those rows. A damaged row can also no
  longer change which delimiter and decimal mark a file is read with. A
  configuration that left such rows out and passed validation before now
  needs the confirmation and the acknowledgment, so importing it again returns
  "validate again".
- **`calculate_bearing_characteristic_frequencies` and
  `compute_spectrogram_stft` work over MCP again.** Both tools failed on
  every valid call made through an MCP client, while direct Python calls
  worked. The bearing calculator also returned a nested `input_parameters`
  object, which its published output schema (numbers only) does not allow,
  so the server rejected the whole result and the client received only
  `Error executing tool calculate_bearing_characteristic_frequencies`. It now
  returns `BPFO`, `BPFI`, `BSF`, `FTF` and `shaft_freq_hz`, with the same
  values as before. `compute_spectrogram_stft` declared each
  `energy_per_band` entry as numbers only, but every entry carries a text
  band label, so every call failed validation. Each entry is now an object
  with a string `band` and a number `energy`, which is what the tool always
  computed; the output schema of that field changes accordingly. Present in
  0.13.0 and earlier. `diagnose_vibration` and the Python function
  `calculate_bearing_frequencies` are unchanged.
- **Reverse-proxy examples for a server bound to `127.0.0.1`.** The Caddy and
  nginx examples in `docs/DEPLOYMENT.md` send a loopback `Host` with its port
  and a forwarding header. The earlier nginx API-key example sent no
  forwarding header, so its callers count as direct local calls: a
  configuration copied from it needs `X-Forwarded-For`. Already in 0.13.1.
- **The plugin agents can call the server's tools.** The diagnostic-pipeline
  and signal-explorer agents listed only Read, Glob, Grep and Bash in their
  `tools` field, which Claude Code applies as an allowlist, so as plugin
  subagents they could call no tool of the server. Each now also lists, by
  name, the server tools its own workflow uses, for a server registered as
  `predictive-maintenance` (19 for diagnostic-pipeline, 10 for
  signal-explorer); other server tools stay unavailable to them. Under another
  registration name the agents still cannot reach the tools, and they say so
  instead of working around it. Plugin version 1.3.0.
- **Plugin workflows take machine values from the signal or the user.** The
  skills, commands and the diagnostic-pipeline agent no longer pass example
  values (a shaft speed, a bearing designation, reference frequencies, a
  machine group, a support type or a failure threshold) in their tool calls:
  they use placeholders and say to fill them from `get_signal_info` or from
  the user. The one-call `diagnose_vibration` examples leave the values of a
  declared measurement point to the server, relay `parameter_sources` and name
  the refusal when no speed is available from any source. The
  `assess_severity` and `generate_iso_report` examples say when the zone uses
  the default group 2 / rigid. `generate_envelope_report` receives `rpm` only when the connected
  server's tool lists it. A null `bearing_faults` block is reported as a
  bearing check that did not run. Example file paths no longer name missing
  sample files. Plugin version 1.4.0.
- **Plugin prognostics, report and documentation guidance follow the current
  server.** The prognostics skill handles every `estimate_rul` status,
  including `model_threshold_crossed` and `model_not_rising`, names the
  feature `range` instead of `peak_to_peak`, states the limits of the Kalman
  interval, and treats an ISO 20816-3 zone boundary as a threshold only for
  values comparable with the server's ISO assessment (band-limited velocity
  RMS over 10-1000 Hz, or 2-1000 Hz below 600 rpm), not for the RMS of a
  whole stored recording. The documentation-search and report-generation
  skills and `/pm-report` carry the guidance for servers whose
  `check_bearing_faults` returns no `claim`. The skills mark unreleased
  fields and tools, every skill declares its `name`, and the plugin README
  lists every registered tool and prompt. Plugin version 1.4.0.
- **`estimate_rul` no longer reports a model-implied threshold crossing as
  no degradation trend.** When the slope test found a significant rise and
  the fitted curve, or the Kalman filter's level, was already at or above
  `failure_threshold` at the last measurement while that measurement was
  still below it, the result was `no_degradation_trend` with "does not reach
  the failure threshold ... Keep collecting measurements". It is now
  `model_threshold_crossed`, with the model's value at that time in the new
  `modelled_current_value` field and a message saying that this is a model
  estimate, neither an observed exceedance nor a confirmed failure. A
  significant rise whose exponential curve or Kalman rate does not rise is
  now `model_not_rising` instead of `no_degradation_trend`. Both statuses
  are new values of `status`. Present in 0.13.0 and earlier; every other
  result for input that is still accepted keeps its numbers. Before 1.0
  this is a behavior change of published fields: this release bumps
  MINOR, per the project's pre-1.0 rule.
- **`estimate_rul` refuses values, timestamps and thresholds that are not
  finite.** A NaN or infinite input used to produce "appears stable", an
  inspection alarm, or `status: estimated` with no number. It is now
  refused with the offending index and a remedy, also when a stored
  recording's feature is not finite.
- **The exponential method no longer drops measurements without saying
  so.** It used to fit the positive values only. A zero or negative
  measurement is now refused with its index whenever the curve would be
  fitted, by `estimate_rul` and by the Python function
  `estimate_rul_exponential`, which returned `None` or fitted the rest. A
  latest measurement at or above the threshold is still reported as
  `threshold_already_exceeded` first.
- **A bearing that could not be checked is reported as not computed instead
  of being dropped (#84).** `diagnose_vibration` with a `bearing_id` that is
  not in the bearing catalog skipped the bearing check without saying so: the
  result read "Fault evidence strength: none." with "Continue routine
  monitoring per maintenance schedule." as the only recommendation, and
  `generate_diagnostic_report` said that no bearing designation was supplied.
  `diagnose_vibration` dropped a catalog bearing at a sampling rate of
  1002 Hz or less, where the envelope band of the check is empty, the same
  way. `DiagnosisResult` now carries a `bearing_check` block (additive):
  `status` is `assessed` (the check ran), `not_requested` (no `bearing_id`
  and no `fault_orders` on the measurement point) or `not_computed` (a check
  was requested, by a `bearing_id` or by the point's `fault_orders`, but
  could not run), and a check that was not computed has a `reason_code`
  (`not_in_catalog`, `envelope_band_unusable`, `fault_orders_not_supported`),
  a `reason` and a `remedy`. For a designation that is not in the catalog,
  the remedy names `search_bearing_catalog` and the geometry and frequency
  routes of `check_bearing_faults`. The diagnosis text says the check was not
  computed and that the result says nothing about the bearing, and the remedy
  is among the recommendations. A point that
  declares `fault_orders` only, which was already reported, is now worded
  the same way. `generate_diagnostic_report` returns the same `bearing_check`
  block, and for a designation that is not in the catalog its bearing
  section, verdict, recommendations and envelope figure caption give the
  reason. At 1002 Hz or less the two tools differ: `diagnose_vibration`
  returns the typed `not_computed` outcome (`envelope_band_unusable`), while
  `generate_diagnostic_report`, as before, refuses the signal, because its
  envelope figure needs that band. Without a bearing, the report's remedy
  now names its `bearing_id` argument instead of the companion metadata,
  which has no bearing field. A signal of 27 samples or fewer with a catalog
  bearing, also dropped silently before, is now refused with a message that
  gives the 28-sample minimum of the envelope filter and says that a
  meaningful check needs a much longer record. `bearing_faults` stays `None`
  when the check did not run, `evidence_strength` keeps its values (its
  description no longer equates "none" with a healthy machine).
- **A shaft speed that is not a positive finite number is refused instead
  of analyzed (#83).** A zero, negative or NaN `rpm` gave fault frequencies
  of 0 Hz, below zero or NaN, so the bearing check reported "Bearing appears
  healthy" for a bearing it never examined; an infinite `rpm` matched every
  envelope peak and reported a fault. Every tool that takes `rpm` now
  refuses such a value with a message that asks for the measured speed:
  `check_bearing_faults` (catalog, frequencies and geometry routes),
  `calculate_bearing_characteristic_frequencies`, `diagnose_vibration`,
  `generate_diagnostic_report`, `assess_severity`, `generate_iso_report` and
  `generate_fft_report`. An omitted optional `rpm` behaves as before. Also
  refused:
  - an expected fault frequency that is not a positive finite number, in the
    `frequencies` of `check_bearing_faults` and the `bearing_freqs` of
    `generate_envelope_report`, with every bad label listed;
  - a diagnosis at a fraction of 1 rpm, where a computed fault frequency
    rounds to 0 Hz; it used to return a diagnosis without its bearing
    section.

  Calls that worked before and are now refused: a placeholder `rpm=0` on the
  explicit-frequencies route, in `assess_severity` (where it selected the
  2 Hz band), in `generate_fft_report` (where it dropped the harmonic
  labels) and in `calculate_bearing_characteristic_frequencies` (an all-zero
  table). The same checks apply when `check_all_bearing_faults`,
  `check_frequency_set`, `check_bearing_fault_peak`,
  `calculate_bearing_frequencies`, `assess_severity_raw` and the
  `diagnose_vibration` pipeline are called from Python, where a speed or a
  frequency given as a bool or a string is refused too. Speeds declared in
  the companion file or on a measurement point were already validated and
  are unchanged. A health snapshot whose catalog bearing gives a fault
  frequency that rounds to 0 Hz (a 6205 below about 0.75 rpm) lists its
  bearing block under `missing`, with a remedy that names the declared
  speed, instead of a bearing check against a 0 Hz FTF. Tool signatures and
  output schemas are unchanged.
- **Non-finite, missing and non-numeric samples are refused instead of
  analyzed (#82).** One NaN sample in a CSV loaded silently and then gave
  ISO 20816-3 Zone D with `rms_velocity_mm_s=nan` and, in the same
  diagnosis, "Bearing appears healthy". Loading now refuses, before the
  signal store changes (single loads, batches and overwrites alike):
  - samples that are NaN or infinite, with their count, the total and the
    first sample index;
  - columns that are not numeric (a header row, a marker token such as
    `ERR`), naming the first offending value;
  - an empty or whitespace-only line between two data lines of a `.csv` or
    `.txt` file, naming the line (blank lines before the first and after
    the last data line still load);
  - a sampling rate that is not a finite number above zero, whether passed
    as `sampling_rate` or read from the companion `_metadata.json` (a
    `null` or absent rate still means "undeclared").

  The refusal says to re-export, re-acquire or cut the capture at the
  source; filling or interpolating samples is not offered as a fix. Files
  of these kinds that loaded before are now refused. `generate_test_signal`
  refuses an invalid rate, duration or noise level before writing any
  file. `assess_severity_raw`, `check_bearing_fault_peak` and the
  `diagnose_vibration` pipeline refuse the same input when called directly
  from Python, and `compute_health_snapshot` also refuses an infinite or
  boolean `fs`. Asset ledger re-processing applies the same checks: a
  measurement recorded earlier from a CSV with an internal blank line is
  not revisited automatically, and a later re-processing run reports it
  as not reprocessable. Tool signatures and output schemas are unchanged.
- **Tool refusals reach the model again under mcp 2.1+.** Since mcp 2.1.0 the
  SDK forwards only `ToolError`/`ResourceError` text; the plain `ValueError`/
  `FileNotFoundError` the tools raise for an unknown `signal_id`, a missing
  file or a missing manual arrived as the bare `Error executing tool <name>`,
  with the explanation and the remedy visible only in the server log (#73).
  Every tool is now registered behind a refusal boundary
  (`mcp_tools._utils.refusal_boundary`) that re-raises those refusals as
  `ToolError` subclasses which keep their Python type, so the message crosses
  the wire (`Error executing tool load_signal: Signal file not found: ...`)
  and the server logs the refusal at INFO without a traceback. Direct Python
  callers still catch `ValueError`/`FileNotFoundError`. The boundary also
  logs one line per converted refusal with the original type and the frame
  that raised it: at DEBUG for the project's own refusals, at WARNING when a
  library raised the `ValueError`, so a `json.JSONDecodeError` or a numpy
  shape error escaping a tool body keeps a locatable trail now that the SDK
  no longer logs its traceback. Any other exception type is a genuine crash
  and keeps the SDK's masking and ERROR traceback. mcp 2.0.x, which appended
  the text for every exception, behaves as before.
- **`setup_claude.ps1` runs under Windows PowerShell 5.1 on any clone.**
  The script is ASCII-only, writes `PDM_PROJECT_DIR` into the Claude
  Desktop entry on every clone, saves `claude_desktop_config.json` as
  UTF-8 without BOM, and judges native commands by exit code. `INSTALL.md`
  shows the command in the form that the default execution policy accepts
  and documents the variable as required for a non-editable install.
  `validate_server.py` expects the v0.13.0 surface of 38 tools, 0 resources
  and 3 prompts.
- **`all` no longer reports a permanently `-dirty` score-time `git_describe`.**
  `python -m benchmarks.cwru all` writes the tracked `outcomes.json` before it
  scores, so a `git describe` collected after that write always saw the
  pipeline's own output and reported `-dirty`, masking the one case the field
  exists to report. `_cmd_all` now snapshots the whole score-time metadata
  before anything is written and passes it into scoring as an override; the
  manual commit-then-rescore workaround from 3fe533a/5b8cd3e is no longer
  needed.
- **The anomaly tools refuse parameters they cannot use, with a remedy.**
  `train_anomaly_model` refuses a `segment_duration` that is not a finite
  number of seconds above 0 and a `pca_variance` that is not above 0 and
  below 1, which failed with a numpy or scikit-learn message.
  `train_anomaly_model`, `predict_anomalies` and
  `generate_pca_visualization_report` refuse a segment that holds no samples
  at the signal's sampling rate, which failed with a Python, numpy or
  scikit-learn message. `generate_pca_visualization_report` refuses a model
  that kept one PCA component, which failed with an index error. Before 1.0
  these refusals are a behavior change: this release bumps MINOR, per the
  project's pre-1.0 rule.
- **`diagnose_vibration` scores an anomaly model whose `overlap_ratio` leaves
  less than one sample between segment starts.** It advances one sample at a
  time, as training and `predict_anomalies` do. It used to drop its anomaly
  block and report that no trained model was found; the model's verdict now
  appears.
  Training, `predict_anomalies`, the diagnosis and the PCA report now cut
  windows by one shared rule: for a signal at least one segment long and
  stored at the rate the model was trained at, they count the same windows.
  Results for other models are unchanged.
- **Images built from the repository hold one version of each package.** The
  runtime stage now replaces the base image's site-packages instead of copying
  over it, so a second `pip`, `setuptools`, `wheel` or `packaging` of another
  version no longer remains in the image.
- **Imports no longer stop at 250 records.** A source index lets validation
  skip records of other files. A damaged record proven to belong to another
  file no longer blocks an import.
- **Manuals are read with a pypdf that limits a crafted PDF's memory use
  (CVE-2026-150312, GHSA-vxwm-8m4v-3m2w).** Such a file, placed in the manuals
  or the bearing catalogs folder, could make the server use a large amount of
  memory. The package now needs pypdf 7.3.1 or later, so upgrading it upgrades
  pypdf too. An environment that pins an older pypdf has to raise that pin.
  The project's lock file and the Docker image move from pypdf 6.21.4 to
  7.4.2. Since pypdf 7.2, the text of a table row stays on one line instead of
  one line per cell.
- **Example 4 in `EXAMPLES.md` no longer orders a bearing replacement within a
  week from one recording.** It now explains how to read each result and quotes
  the next step and the recommendations that the server returns: none of them
  asks for a replacement or sets a deadline. Example 7 no longer calls a fault
  confirmed.
- **Figures in three examples of `EXAMPLES.md` are corrected.** Example 3 now
  has the server's ISO zone limits for group 2 machines on rigid supports (1.4,
  2.8 and 4.5 mm/s), which put its 1.8 mm/s in Zone B. Example 7 has the ball
  spin frequency and the catalog pitch diameter that the server returns, and
  the maintenance intervals of the test manual. Example 1 no longer says that
  one spectrum confirms a healthy bearing.

## [0.13.1] - 2026-12-09

Security-only patch release for the 0.13 line. One default changes, and the
release files are fixed so that the source distribution and the source
archives carry no sample recording. No feature is added.

This release changes a default in a way that breaks network deployments that
read signal files. Under the project's rule for versions before 1.0, such a
change bumps the minor version; this release takes a patch number instead, as
an explicit deviation from that rule, so that installations that accept any
later 0.13 release receive it.

To upgrade an existing installation, upgrade its dependencies too:
`pip install --upgrade --upgrade-strategy eager predictive-maintenance-mcp`,
or install into a new environment.

### Security
- **Breaking: signal files are closed to network clients by default.** Over
  SSE or streamable HTTP, unless a call comes directly from this machine through
  a loopback bind, `load_signal`, `list_signals(scope="disk")` and the companion
  lookup of `generate_envelope_report` no longer read files, including files
  under the data directory. Deployments that reach the server over a network,
  the Docker default among them, must set `PMM_ALLOW_NETWORK_DATA_DIR_ACCESS=1`
  to keep loading signals. The setting is not authentication: use it only where
  the operator controls who can reach the server. With it, network clients reach
  only the data directory: absolute paths outside it, paths that leave it and
  links out of it are refused. Stdio and direct loopback connections keep every
  path they had.
- **Network share and device names are refused before any path is
  resolved.** A file name given to `read_manual_excerpt`,
  `extract_manual_specs` or `list_html_reports` that names a network share or
  a device namespace is refused as text, unless it lies on the share of the
  folder the file is read from.

### Fixed
- **Reverse-proxy examples for a server bound to `127.0.0.1`.** The Caddy and
  nginx examples in `docs/DEPLOYMENT.md` send a loopback `Host` with its port
  and a forwarding header. The earlier nginx API-key example sent no
  forwarding header, so its callers count as direct local calls: a
  configuration copied from it needs `X-Forwarded-For`.

### Changed
- **The sample bearing data is no longer part of the source distribution or
  the source archives.** The sdist contains no files from `data/`, and the ZIP
  and tarball archives generated from this release leave out
  `data/real_bearings/`, `data/signals/real_train/` and
  `data/signals/real_test/`. A clone of the repository still contains them,
  and the archives of earlier releases are unchanged. `LICENSE` now holds only
  the MIT License, and the license and attribution of the sample data are in
  `data/LICENSE`.
- The report examples in the README show a synthetic signal, and the README no
  longer shows the Claude Desktop demo recording.

## [0.13.0] - 2026-08-14

Three additions. `load_signal` now opens headerless raw binary waveforms
(`.bin`, `.raw`, `.dat`) when — and only when — the caller declares how to
decode them: vendor-neutral by design, no format parsers ship in the core and
nothing is inferred from file content or names; translating a vendor's
metadata into the declaration is the user's (or an external adapter's) job.
A blind, reproducible CWRU diagnostic benchmark measures the pipeline on
public data and commits the results as a re-runnable, drift-guarded artifact.
And the public documentation is restructured around audience entry paths,
with every count, version, and coverage figure on every public surface
guarded by CI against the code itself.

### Added
- **Blind, reproducible CWRU diagnostic benchmark** (`benchmarks/cwru/`,
  `python -m benchmarks.cwru all`). Measures the deterministic diagnostic
  pipeline on the CWRU Bearing Data Center 12 kHz drive-end subset (60 fault
  records + 4 normal baselines): download-on-demand with vendored SHA-256
  pins (fail-closed; no data redistributed), opaque signal ids with a
  data-level ops/label split so the scorer is the only label reader,
  a symmetric hit criterion (including the CWRU 2×BSF ball-fault convention),
  and results stratified by the Smith & Randall (2015) per-record
  diagnosability grades. Measured results are committed as a re-runnable
  artifact (`benchmarks/cwru/results/results.json`); README and methodology
  numbers are slot-bound to that artifact and drift-guarded by CI-run tests,
  alongside executable blindness, checksum and determinism guards. Full
  methodology: `docs/benchmark-methodology.md`.
- **Raw binary ingestion via declaration parameters on `load_signal`.**
  Additive keyword parameters describe the layout: `sample_format`
  (`float32`/`float64`/`int16`/`int32`), `byte_order` (documented default
  `little`), `n_channels`/`channel_index` (interleaved extraction; a
  multi-channel derived id gains a `_ch<k>` suffix so channels never
  collide), `header_offset`, and an optional `scale_factor`. Required for a
  raw file: `sample_format` AND `sampling_rate` — explicit or from the
  companion `<stem>_metadata.json` (explicit wins) — because a headerless
  file has zero self-description; a load missing either is refused with ONE
  message naming everything missing and both remedies. The declaration is
  validated, never trusted blindly: payload-divisibility failures show the
  arithmetic (the best detector of a wrong dtype/channel count), and a float
  payload decoding to NaN/Inf is refused as a likely endianness/dtype
  mismatch. Declaring raw parameters on a self-describing format (CSV, WAV,
  ...) is refused as a contradiction — no-inference cuts both ways. Integer
  formats decode to raw ADC counts; `scale_factor` is the user's declared
  calibration multiplier into the physical unit — without it, declaring a
  unit on raw counts would have produced dangerously wrong ISO verdicts.
- **`raw_format` provenance on stored signals.** The six EFFECTIVE decode
  parameters (after the explicit > companion > default merge) are recorded
  on `StoredSignalInfo`, so `get_signal_info` can answer "how was this file
  decoded" after the fact instead of leaving the decode contract implicit.
- **`PMM_MAX_SIGNAL_SIZE` pre-read size cap** (bytes, default 500 MB) for
  raw loads, checked with `stat()` before a single byte is read — an
  explicit refusal with the env-var remedy instead of an OOM. Read from the
  environment at each call (the `PMM_SIGNAL_CACHE_GB` pattern), so it is
  overridable at runtime and testable. The 100 MB figure CLAUDE.md promised
  was never implemented and is too low for legitimate captures (1 h at
  25.6 kHz float32 ≈ 368 MB). Extending the cap to the other formats is
  follow-up work.
- **`docs/TOOL_CATALOG.md` — the complete endpoint reference.** The full
  tool/prompt catalog migrated out of the README onto a dedicated page,
  guarded by CI against the registered surface: the set of listed names
  must equal the registered endpoints exactly, so the catalog can neither
  list a phantom endpoint nor silently omit a real one.
- **`docs/ADAPTER_GUIDE.md` — external adapter guide.** Documents how an
  external adapter translates vendor metadata into the `load_signal`
  declaration and companion-file parameters. The guide's parameter table —
  names, allowed values, defaults, required flags — is guarded by CI
  against the code's own exports, in both directions.

### Changed
- **README restructured around audience entry paths.** Readers are routed
  by goal (use, evaluate, extend, contribute), with the measured-benchmark
  section above the fold; the full tool catalog moved to its own page
  (`docs/TOOL_CATALOG.md`), leaving the README a short guarded summary.

### Fixed
- **`.dat` was listed but unloadable.** The extension sat in
  `SUPPORTED_EXTENSIONS` — so `list_signals(scope="disk")` showed such
  files — but no loader branch existed, so every load failed. `.dat` is now
  raw-eligible on the same terms as `.bin`/`.raw`: it loads with a declared
  decode contract and is refused with the full remedy message without one.
- **Stale public claims corrected and guarded.** Endpoint counts, the
  plugin skill count, the landing page's software version, and the test
  coverage figure (now stated as the CI-enforced minimum rather than a
  measured snapshot) had drifted on public surfaces; the CI guards now
  scan every copy on every public surface, so the next drift goes red
  instead of shipping.

### Security
- Path-containment tests extended to raw reads: relative traversal,
  Windows backslash traversal, and sibling-directory escapes with `.bin`
  paths are asserted rejected on the same closed-oracle terms as the
  existing formats (refusals reveal neither external file content nor
  directory listings).

## [0.12.0] - 2026-08-08

Moves progress narration off the MCP logging capability, which SEP-2577
deprecated on 2026-07-28 with no in-protocol replacement.

Breaking, released as a MINOR bump under the pre-1.0 rule (SemVer §4; see
CLAUDE.md Key Invariants #3). No deprecation cycle is possible — upstream
removed the capability with no replacement.

### Changed
- **The client no longer receives progress notifications.** All 119
  `ctx.info` / `ctx.warning` call sites now write to the module logger.
  This is a user-visible change for MCP clients that displayed those
  messages, and it is forced: SEP-2577 names stderr and OpenTelemetry as the
  alternatives, and `ctx.report_progress` (which survives) carries a numeric
  fraction, not narration.
- **Logging is now configured on the package logger, at import, with
  `propagate = False`** (`server.configure_logging`). The `logging.basicConfig`
  call this previously relied on was inert: `MCPServer(...)` claims the root
  logger while `server.py` is still being imported, and `basicConfig` does
  nothing when root already has handlers. Three consequences, all now fixed:
  the intended format was silently discarded (records rendered with no logger
  name, so nothing said which of the six tool modules emitted them); the
  destination belonged to whichever component configured root first, so a host
  calling `basicConfig(stream=sys.stdout)` before importing this package put
  every tool's narration onto the stdio transport's JSON-RPC channel; and
  because `__init__` exports `mcp` as a runnable object, an embedder calling
  `mcp.run()` never reached `main()` and so dropped all INFO narration
  entirely rather than relocating it.
- **`MCP_LOG_LEVEL`** now sets the package log level (default `INFO`). An
  unrecognised value falls back to `INFO` and says so, rather than failing an
  import.
- Log records are held to one physical line and bounded in length. A newline
  in a caller-supplied `signal_id` / `file_name` / `bearing_id` was cosmetic
  when the client re-rendered it; in a line-oriented operator log it forges an
  entry. An unbounded value was a large JSON payload the client had to drain;
  it is now an unbounded synchronous write to a pipe the client is not obliged
  to drain, which can block a coroutine that has no await points.
- stderr is reconfigured to UTF-8 with `backslashreplace`. A piped stderr on
  Windows decodes as the ANSI code page, where a non-ASCII identifier would
  raise inside `emit()` — dropping the line and printing "--- Logging error
  ---" in its place.
- WeasyPrint's INFO progress chatter is quieted to WARNING. It propagates to
  root, which this package does not control.
- Under mcp 2.x those methods still worked, but `MCPDeprecationWarning`
  subclasses `UserWarning` rather than `DeprecationWarning` precisely so it
  shows without any filter configured — so every one of those call sites
  had begun printing a warning on first execution.
- The 75 `if ctx:` guards that existed only to protect those calls are gone;
  the module logger needs no guard. Net -57 lines.
- `ctx` is still injected into every tool. `tests/fixtures/tool_inventory.json`
  pins `context_kwarg` per tool, so removing the parameter would have been a
  protocol-visible change. What changed is how progress is emitted, not
  whether tools accept a context.

### Added
- `tests/test_no_client_logging.py` — tripwires for both properties this
  release depends on. `ctx` is still injected, so `await ctx.info(...)` still
  type-checks and still appears to work; every other test mocks `ctx`, so
  nothing in the suite would notice a reintroduction. The guard walks the AST
  and keys on the `Context` annotation rather than the literal name `ctx`,
  which catches a renamed parameter, a local alias, and
  `ctx.session.log(...)` — the connection-level shape, deprecated by the same
  SEP. Two subprocess tests assert where the bytes actually land: that a
  record reaches fd 2 and never fd 1, and that a host owning the root logger
  cannot redirect them onto stdout. Nothing previously asserted this, which is
  why the inert `basicConfig` went unnoticed.
- `package_caplog` fixture (`tests/conftest.py`). With `propagate = False`,
  caplog's root handler no longer sees this package's records, so a test
  asserting on plain `caplog.records` is not lenient — it is vacuous.

### Fixed
- The `ctx:` line in 29 tool docstrings, which had drifted into four different
  wordings — including seven pointing at a "module note" nobody had written,
  and four still promising client-facing progress the code no longer sends.
  Docstrings are the tool descriptions MCP clients read, so these were
  user-facing. Each module now carries the note the references promised.
- Three `caplog` assertions in `tests/test_report_tools.py` asserted only that
  *some* record existed, which any logger in the process satisfies. In
  `test_envelope_report_with_ctx_bearing_matches` three unconditional records
  precede the branch under test, so it passed with that branch deleted.
- `_extract_features_from_ids` and `_extract_and_transform_validation_features`
  no longer take a dead `ctx` (removed from 8 call sites). They are private
  helpers, not registered tools, so the `tool_inventory.json` constraint that
  justifies keeping `ctx` on public tools never applied to them.

### Development

No runtime behaviour changes in this section. It is recorded because the
shipped source is affected: the whole tree was reformatted, and the checks
that decide whether a release is publishable are no longer decorative.

- **Every CI check now blocks.** The mypy and Black jobs both ran with
  `continue-on-error: true`, so they reported green whatever they found. mypy
  is blocking against a frozen baseline of 33 pre-existing errors
  (`tools/check_mypy_baseline.py`); Black is blocking outright, which required
  reformatting 70 files. `tests/test_ci_gates.py` asserts no job can go
  non-blocking again, with one documented exception (the Codecov upload, whose
  failure is not a claim about this tree).
- **The type checker sees model construction again.** Adding the `pydantic.mypy`
  plugin with its default `init_forbid_extra = false` had replaced the typed
  `__init__` with `**kwargs: Any`; combined with pydantic's default
  `extra='ignore'`, a misspelled field on any of the 18 result models was
  caught by nothing and silently fell back to its default. Now set to `true`.
- **Tests exercise the checkout they live in.** A shared virtualenv's editable
  install pins the package to one absolute path, so every git worktree ran the
  suite against the primary checkout's source. `tests/conftest.py` binds
  resolution to its own tree and fails loudly if that ever breaks;
  `scripts/setup-worktree.py` builds a per-worktree environment and refuses to
  run in the primary checkout, where it would prune the shared venv's optional
  extras and silently disable the PDF tests everywhere.
- mypy pinned to `>=2.3,<2.4`, since the baseline freezes an exact per-error
  tally and the job now blocks.
- Source formatting normalised repo-wide by Black. Verified semantics-preserving
  by AST comparison of every changed file.

## [0.11.0] - 2026-08-08

Adds the integrated diagnostic report. Additive: no existing tool
signature changes, and the endpoint surface grows from 36 to 37
(33 -> 34 tools).

### Added
- `generate_diagnostic_report` — one integrated diagnostic document covering
  signal overview, ISO severity, anomaly state, characteristic-frequency
  matching, spectral energy, an annotated envelope spectrum, and recommended
  actions. Additive: the surface grows from 36 to 37 endpoints (33 → 34
  tools), no existing tool signature changes.
- Server-authored advisory layer (`decision_support.advisory`). Every
  evaluative sentence a report shows is written by the server that computed
  the numbers and returned to the caller in a `statements` list. The previous
  arrangement let the caller author report content — see
  `generate_diagnostic_report_docx`'s `sections` argument — which is how a
  rendering ends up carrying faithful numbers under a standard name, machine
  class, or confidence grade this codebase does not produce.
- Indicator-disagreement reconciliation: when the ISO zone reads acceptable
  while the fault pattern does not, the report says so explicitly and names
  which indicator governs the recommended action.
- Baseline comparison: supplying a healthy reference signal turns absolute
  readings into deltas, including envelope amplitude at the characteristic
  frequency the verdict rests on — the figure that separates "the machine got
  noisier" from "this defect grew".
- Annotated envelope spectrum (`figures`), drawn as inline SVG with the
  characteristic-frequency bands at the tolerance the diagnosis actually
  used, so the match is visible rather than asserted. No CDN script and no
  hover-only labels: the report opens with no network access and the
  annotation survives a static export.
- Optional `[pdf]` extra. The PDF is a rendering of the same HTML document
  rather than a second layout, so both renderings carry identical statements
  by construction; a test asserts it.
- Report authorship policy in the server instructions: standard names,
  machine classes, zones, and confidence levels are not the caller's to coin,
  and `evidence_strength` is a count of corroborating findings that must
  never be rendered as a probability.

### Fixed
- The shared HTML report base template interpolated the report title — which
  carries a user-supplied signal identifier — without escaping, and embedded
  its metadata JSON in a way a `</script>` sequence in any value could close
  early. Both affected every report family.
- The envelope spectrum drawn in the integrated report is now computed by the
  same path the bearing matching consumes (`envelope_spectrum_arrays`), so a
  figure cannot show a peak the verdict never saw.

### Changed
- `tests/test_surface_parity.py` previously required every registered tool to
  be a migration destination of the v0.8.x surface, which forbade adding any
  new capability. It now requires every tool to be migrated **or** declared
  in `POST_U9_ADDITIONS`, preserving the "no orphan tools" property while
  allowing intentional additions.

## [0.10.0] - 2026-08-08

Minor release rather than a patch: the dependency floor change below is
breaking for installs, and this project's pre-1.0 semver treats that as a
MINOR bump.

### Changed
- **BREAKING (install):** migrated the server to the mcp 2.x API and raised
  the floor to `mcp[cli]>=2.0.0`. mcp 2.0.0 removed `mcp.server.fastmcp`,
  so `FastMCP` is now `MCPServer` from `mcp.server.mcpserver`. The two APIs
  cannot be supported from one source tree, so mcp 1.x is no longer
  installable with this package.
- Transport wiring no longer goes through `mcp.settings`: mcp 2.x dropped
  `Settings.host` / `Settings.port`, so `--host` / `--port` are passed to
  `mcp.run()` as per-transport kwargs. `stdio` is invoked without them
  (`run_stdio_async` accepts neither).
- **Public export shape.** `predictive_maintenance_mcp.mcp` is a declared
  export (`__all__` in `src/__init__.py`) and its runtime type changes from
  `mcp.server.fastmcp.FastMCP` to `mcp.server.mcpserver.MCPServer`. It no
  longer carries `.settings.host` / `.settings.port` — those moved to
  per-transport `run()` keyword arguments upstream. Anyone importing that
  singleton and reading the bind address off it must read it from the CLI /
  env instead.
- Environment-supplied configuration is now validated. `MCP_TRANSPORT` was
  only checked by argparse when passed as a flag, never as a default, so an
  unrecognised value from a compose file reached `run()` and crash-looped.
  A set-but-empty `MCP_HOST` resolved to the empty string, which binds to
  every interface — the opposite of what blanking it suggests. Both now
  resolve to the documented defaults or exit with a clear message.
- The pre-bind log line reads "Binding to" rather than "Listening on": it is
  emitted before `run()` is called, so on a port conflict the old wording
  asserted success directly above the traceback.
- `Context.debug/info/warning/error` are deprecated upstream under SEP-2577
  (still async, still functional, but they now emit a warning that is shown
  by default). This release does not migrate the ~116 call sites; that is
  tracked separately.

The registered surface is unchanged — 33 tools, 0 resources, 3 prompts,
with identical names and input schemas. `tests/fixtures/tool_inventory.json`
was **not** regenerated: it passes as-is against mcp 2.0.0, which is the
evidence that the migration is protocol-invisible.

## [0.9.1] - 2026-07-13

Patch release: two robustness fixes of the same class caught while
diagnosing crash reports from a pre-0.9.0 server.

### Fixed
- `generate_envelope_report` now resolves its default upper band edge
  fs-aware (`min(5000, Nyquist-1)`) instead of a fixed 5000 Hz. On any
  signal sampled below 10 kHz the fixed default exceeded Nyquist and the
  report failed with an invalid-band error; a default envelope report now
  succeeds on sub-10 kHz signals. An explicitly requested band above
  Nyquist is still rejected — never clamped silently.
- The ISO unit conversion (`_convert_to_velocity_mm_s` /
  `assess_severity_raw`) now refuses an undeclared (`None`) unit with an
  actionable message instead of crashing with `'NoneType' object has no
  attribute 'lower'`. The live `diagnose_vibration` / `assess_severity`
  paths already guarded this; the fix hardens the pure conversion for any
  direct caller — refusing, never guessing a unit (consistent with the
  declared-unit discipline).

## [0.9.0] - 2026-07-13

Consolidation release: one credible diagnostic engine behind one unified API.
The endpoint surface shrinks from 54 endpoints (46 tools + 4 resources + 4
prompts) to **36 endpoints (33 tools + 0 resources + 3 prompts)**, every
analysis flows through a single `signal_id` handle, and every number in every
output is either measured, computed, or absent — never invented. **This is a
breaking release** (pre-1.0 semver): see the migration table below.

### Added
- Prognostics MCP endpoints: `analyze_signal_trend` (within-recording
  screening with degradation-onset detection and a truncated feature series)
  and `estimate_rul` (Remaining Useful Life from a *multi-measurement* series —
  explicit `feature_values`+`timestamps` or multiple `signal_ids`). ISO 13374
  Block 5.
- Decision support endpoint `generate_maintenance_recommendations` with a
  closed, canonical `fault_types` vocabulary (`outer_race`, `inner_race`,
  `ball`, `cage`, ...) that raises on unknown values instead of silently
  dropping them. ISO 13374 Block 6.
- `load_signal` accepts a list of file paths for batch loading (fail-fast
  atomic: on the first invalid entry nothing is loaded), plus
  `signal_unit: "g" | "m/s2" | "mm/s" | "m/s"` and `overwrite` parameters.
- `generate_test_signal` writes companion metadata (`sampling_rate`,
  `signal_unit`), auto-registers the signal in the repository and returns a
  `StoredSignalInfo` — immediately analyzable and ISO-assessable.
- Bearing catalog entries carry a mandatory `source` citation (CWRU / XJTU-SY
  provenance), echoed in bearing-check outputs; a geometry-validation test
  suite guards every entry (bore < pitch < OD, ball fit, BPFO/fr + BPFI/fr ≈ Z).
- CI drift guards: every documented tool call in the plugin and MCP prompts is
  validated against the introspected server inventory
  (`tests/test_documented_calls.py`); version strings and endpoint counts are
  pinned across `pyproject.toml`, `src/__init__.py`, `server.json`,
  `CITATION.cff` and the READMEs (`tests/test_version_alignment.py`); a
  surface-parity test maps all 54 v0.8.x endpoints to their destinations.

### Changed
- **One severity engine.** `assess_severity` replaces `evaluate_iso_20816`,
  `assess_vibration_severity`, `check_vibration_alert` and
  `check_custom_vibration_alert`. Input is `signal_id` XOR `rms_velocity_mm_s`
  (portable-instrument route), with native ISO vocabulary
  (`machine_group: 1|2`, `support_type: "rigid"|"flexible"`), optional custom
  `thresholds` and optional `machine_power_kw` (declared power < 15 kW →
  explicit scope refusal). Zone boundaries come from a single table (values
  from ISO 10816-3:2009, 4-zone scheme; outputs note that ISO 20816-3:2022
  merges zones A/B). The invented `machine_class I-IV` mapping is gone.
- **ISO verdicts require a declared unit.** Severity is computed only when the
  signal unit is declared via `load_signal(signal_unit=...)` or companion
  `_metadata.json` — never guessed from amplitude. `diagnose_vibration`
  degrades honestly: the ISO block becomes a structured refusal
  (`status: "refused"` + `reason` + `remedy`) while spectral, bearing and
  anomaly blocks still run. Same discipline for `sampling_rate`: explicit >
  metadata > structured error (no more silent 1 kHz / 10 kHz defaults).
- **One envelope tool.** `analyze_envelope` absorbs
  `compute_envelope_spectrum_tool`: default band 500–5000 Hz, invalid band vs
  Nyquist raises (never a silent clamp), detrend + window before the envelope
  FFT (no more DC skirt over the FTF zone), band echoed in the output.
- **One bearing-fault tool.** `check_bearing_faults` absorbs
  `check_bearing_fault_peak_tool`, `check_bearing_faults_direct` and
  `lookup_bearing_and_compute_tool`: input `bearing_id` XOR
  `frequencies: {label: Hz}` XOR explicit geometry — the frequencies route
  covers gearbox GMF checks and out-of-catalog bearings. Outputs expose the
  canonical fault vocabulary (`fault_type_canonical`).
- **`signal_id` is the universal handle.** Every analysis, diagnostics,
  prognostics and report tool takes `signal_id`; filename parameters are gone.
  Default ids derive from the path relative to the data directory
  (`real_train/baseline_1.csv` → `real_train_baseline_1`), so same-named files
  in different folders no longer collide; reloading an existing id errors
  unless `overwrite=True`.
- Honest field names in prognostics and diagnosis: `fit_r_squared` (was
  `confidence` on RUL fits), `evidence_strength` (categorical, derived from
  corroborating evidence — a quiet machine can no longer score "high"
  confidence from severity alone), `precision_heuristic` (Kalman, explicitly
  labeled heuristic). No tool accepts a `confidence` input anymore.
- Analysis segments are deterministic by default; random sampling is opt-in
  via an explicit `random_seed` parameter.
- `predict_anomalies` returns bounded summaries (counts, score percentiles,
  worst segments) instead of per-segment arrays; its not-found error lists the
  models actually on disk.
- Report filenames are timestamped (consecutive runs no longer overwrite);
  `list_html_reports(file_name=...)` returns per-report metadata (absorbs
  `get_report_info`).
- Parameter naming unified: `rpm` (note: `generate_fft_report`'s old
  `rotation_freq` was in **Hz**; the new `rpm` parameter is in RPM),
  `file_name`, `bearing_id`, `sampling_rate`, `signal_id` — one name per
  concept across the whole surface.
- Error contract unified: misuse and failures raise (surfaced as MCP errors)
  with "problem — actionable remedy" messages; legitimate negative outcomes
  (bearing not in catalog, no degradation trend) are typed results. No more
  error-shaped dicts returned as success.
- All tools are module-level importable functions
  (`from predictive_maintenance_mcp.mcp_tools.analysis_tools import analyze_fft`).
- Kinematic bearing formulas now cite Randall & Antoni (2011) instead of the
  incorrect "ISO 15243" attribution.

### Removed
- **The legacy monolith `machinery_diagnostics_server.py` and the root import
  shims** (`bearing_analyzer`, `iso10816`, `spectral`, `diagnosis_pipeline`,
  `bearing_catalog`). The package ships only the modular server; the entry
  point (`predictive-maintenance-mcp` / `python -m predictive_maintenance_mcp`)
  is unchanged, so existing Claude Desktop configs keep working.
  *Why now instead of the promised v1.0.0*: after the 0.8.1 security patch the
  monolith remained a second, divergent copy of every analysis path — the same
  class of risk that let the path-traversal fix miss half the code in the
  first place. Keeping an unmaintained twin alive for one more minor version
  was a standing security and drift liability; pre-1.0, the deprecation
  promise is superseded by the safety argument.
- The 4 MCP resources (`signal://list`, `signal://read`, `manual://list`,
  `manual://read`) — duplicates of `list_signals`, `get_signal_info`,
  `list_machine_manuals`, `read_manual_excerpt`.
- The Weibull RUL estimator (physically unjustified on vibration features) and
  single-recording RUL extrapolation: `estimate_rul` now refuses anything less
  than 3 timestamped measurements and points to `analyze_signal_trend` for
  within-recording screening.
- The amplitude-based unit-guessing heuristic (RMS > 0.5 → "g"), the
  "HYPOTHESIS/PROCEEDING" flow and the "PLEASE CONFIRM" log walls.
- The hardcoded 81.13 Hz BPFO "example @ 1500 RPM" block that injected
  fictitious reference frequencies into envelope outputs.
- 19 bearing-catalog entries with fabricated internal geometry (the old 6205
  pitch diameter was contaminated from a different bearing); only
  source-verifiable entries remain (6205, 6203 from CWRU; UER204 from XJTU-SY).
- The ASCII-art ISO diagnostic prompt.

### Fixed
- Same reading → same zone: `check_alert_thresholds` and the severity engine
  shared drifted threshold tables (3.0 mm/s, group 2, rigid gave zone C on one
  path and B on the other). One table now feeds every path.
- ISO evaluation refuses when Nyquist < 1 kHz and reports the *real*
  integration band (e.g. "10-950 Hz" at fs = 2 kHz).
- Kalman RUL variance includes the previously missing covariance cross-term.
- Trend direction is gated on the computed p-value (not R² > 0.3); onset
  detection can no longer fire inside its own baseline window.
- Absolute paths outside the data directory load *that* file (previously a
  same-named file inside the data directory could silently win).
- Repository arrays are read-only views — tools can no longer corrupt the
  signal cache in place.
- Envelope band-pass validation (including `generate_envelope_report`, which
  previously crashed with a raw scipy error when the band hit Nyquist).

### Migration table (v0.8.x → v0.9.0)

| v0.8.x endpoint | v0.9.0 destination |
|---|---|
| `evaluate_iso_20816`, `assess_vibration_severity`, `check_vibration_alert`, `check_custom_vibration_alert` | `assess_severity` |
| `compute_envelope_spectrum_tool` | `analyze_envelope` |
| `check_bearing_fault_peak_tool`, `check_bearing_faults_direct`, `lookup_bearing_and_compute_tool` | `check_bearing_faults` |
| `detect_signal_degradation_onset` | `analyze_signal_trend` (onset fields in output) |
| `diagnose_vibration_tool` | `diagnose_vibration` (renamed) |
| `list_stored_signals` | `list_signals(scope="memory")` |
| `clear_signal`, `clear_all_signals` | `clear_signals(signal_id=None)` |
| `get_report_info` | `list_html_reports(file_name=...)` |
| `plot_spectrum` | `generate_fft_report` |
| `plot_envelope` | `generate_envelope_report` |
| `plot_iso_20816_chart` | `generate_iso_report` |
| `signal://list`, `signal://read` (resources) | `list_signals(scope="disk")`, `get_signal_info` |
| `manual://list`, `manual://read` (resources) | `list_machine_manuals`, `read_manual_excerpt` |
| `generate_iso_diagnostic_report` (prompt) | dropped |
| params `filename` / `signal_file` / `signal_path` | `signal_id` (via `load_signal`) |
| params `shaft_speed_rpm` / `operating_speed_rpm` / `rotation_freq` (Hz) | `rpm` |
| param `manual_filename` | `file_name` |
| param `bearing_designation` | `bearing_id` |
| output `confidence` | `fit_r_squared` / `evidence_strength` / `precision_heuristic` |

Scripts that assumed `signal_id == file stem` must switch to the relative-path
derivation (`folder/file.csv` → `folder_file`) or pass an explicit
`signal_id=` to `load_signal`.

## [0.8.1] - 2026-07-10

Security-only patch release. No new features or API changes.

### Security
- **Path traversal fixed across every model and report file path** (all sites, in
  both the modular server and the legacy monolith). `train_anomaly_model` built its
  pickle output path from an unvalidated `model_name` — an arbitrary-file-write
  primitive reachable from any MCP client — and the model-load and
  `read_report_metadata` read paths were likewise unvalidated. Every user-supplied
  filesystem path now flows through a single canonical `path_safety` helper that
  uses `Path.is_relative_to` for containment (closing the sibling-directory bypass
  a `str.startswith` check would miss) and validates model names before any I/O.
  Unsafe names are rejected with a clear error and no file is written or read.
- **Signal read path contained.** `load_signal_data` (the shared read sink behind
  `analyze_fft`, `predict_anomalies`, and every signal tool) now resolves the
  user-supplied filename inside the data directory, closing an arbitrary
  file-content read reachable from any MCP client. Broader signal-path hardening
  (companion-metadata resolution and per-tool existence checks) is tracked as a
  follow-up.

## [0.8.0] - 2026-03-29

### Added
- **Claude Code plugin** — distributable plugin with 7 domain skills (bearing diagnosis, gear analysis, quick screening, report generation, anomaly detection, signal management, documentation search), 2 autonomous agents (`diagnostic-pipeline`, `signal-explorer`), and 3 slash commands (`/pm-diagnose`, `/pm-screen`, `/pm-report`). Installable from the Claude Code marketplace.
- **Prognostics sub-package** — `src/prognostics/` with `RULEstimator` (Remaining Useful Life) and `TrendAnalyzer` with confidence intervals — ISO 13374 Block 5 implementation.
- **Decision support sub-package** — `src/decision_support/` with `AlertManager`, `MaintenanceRecommendations`, and evidence-based `DiagnosisPipeline` — ISO 13374 Block 6 advisory layer.
- **Phase 1 modular refactoring** — monolithic server split into `mcp_tools/` (acquisition, analysis, diagnostics, report, prompts), `signal_acquisition/`, `signal_processing/`, `diagnostics/`, `prognostics/`, `decision_support/` sub-packages following ISO 13374 six-block architecture.
- **Jupyter notebooks** — 3 interactive notebooks: getting started, bearing diagnostics, condition monitoring.
- **Guided workflow prompts** — 4 MCP prompt endpoints: `diagnose_bearing_prompt`, `diagnose_gear_prompt`, `quick_diagnostic_report_prompt`, `analyze_anomalies_prompt`.

### Changed
- Total MCP endpoints expanded to **48** (from 24).
- README strategically redesigned: pitch-first, 60% shorter, engineer/developer split quickstarts.
- GitHub Pages updated: Tools at a Glance section, ISO 13374 six-block architecture diagram, standards compliance strip, Prognostics & Decision Intelligence feature cards.
- Test coverage at **86%** across 20+ test files.

## [0.7.1] - 2025-07-15

### Added
- **SSE & Streamable-HTTP transport** — `main()` now accepts `--transport sse|streamable-http` (or env var `MCP_TRANSPORT`) via argparse CLI, enabling remote HTTPS deployment for Microsoft Copilot Studio and other networked MCP clients. `--host` / `--port` (or `MCP_HOST` / `MCP_PORT`) configure the listen address.
- **Docker Compose + Caddy** — New `docker-compose.yml` with `mcp-server` service (SSE by default) and commented-out Caddy reverse proxy for automatic Let's Encrypt HTTPS certificates. New `Caddyfile` template.
- **HTTPS Deployment guide** — New `docs/DEPLOYMENT.md` covering local SSE testing, Docker Compose + Caddy auto-TLS, nginx reverse proxy, Azure/cloud deployment, Copilot Studio connection, and CLI reference.

### Changed
- **Dockerfile** rebuilt for SSE default — installs `uvicorn`, sets `MCP_TRANSPORT=sse`, `MCP_HOST=0.0.0.0`, `EXPOSE 8000`
- README updated: enterprise-ready features, Copilot Studio mention, deployment docs table, roadmap progress
- Version bumped to 0.7.1

## [0.7.0] - 2025-07-14

### Added
- **FAISS vector search** — `search_documentation` now uses FAISS + sentence-transformers for semantic retrieval when installed (`pip install predictive-maintenance-mcp[vector-search]`). Falls back to TF-IDF keyword search when not installed. Dual-backend `DocumentIndex` in `src/rag.py`.
- **OCR for scanned PDFs** — `document_reader.extract_text_from_pdf()` automatically falls back to Tesseract OCR for pages with empty/minimal text. Requires optional `pytesseract` + `pdf2image` + Poppler.
- **DOCX diagnostic reports** — New `generate_diagnostic_report_docx` MCP tool and `save_diagnostic_report_docx()` in report generator. Creates structured Word documents with statistics tables, FFT/envelope peaks, bearing frequencies, ISO evaluation, and diagnostic summary. Requires optional `python-docx`.
- **New optional dependency groups** in `pyproject.toml`: `vector-search`, `ocr`, `docx`. The `full` extra now includes all of them.
- **Overlapping chunking** — New `chunk_text()` helper in RAG module for character-level overlapping chunks alongside paragraph-aware chunking.

### Changed
- **`search_documentation`** now reports active backend (`faiss` or `tfidf`) in response
- **27 MCP tools** (was 26) — added `generate_diagnostic_report_docx`
- Version bumped to 0.7.0

## [0.6.0] - 2025-07-08

### Added
- **RAG-based document search** — New `search_documentation` MCP tool using TF-IDF indexing over machine manuals and bearing catalogs (`src/rag.py`)
- **`SpectralPeak` model** — Structured representation for individual FFT peaks (frequency, magnitude, dB, annotation)

### Changed
- **Compact FFT output** — `analyze_fft` now returns top-20 peaks + RMS/stats instead of full frequency/magnitude arrays (~200 KB → ~2 KB per call), eliminating LLM context overflow
- **Compact signal resource** — `read_signal_file` returns metadata + statistics only (no raw samples), preventing large JSON payloads
- **Server instructions** updated with output-efficiency policy and RAG documentation guidance
- **`pypdf`** promoted from optional to required dependency

### Fixed
- LLM "output too long" errors caused by full-array serialisation in `FFTResult`

## [0.5.0] - 2025-02-16

### Added
- **Multi-format signal loading** — `load_signal_data()` now supports CSV, TXT, NPY, MAT (MATLAB), WAV, and Parquet formats
- **`__main__.py`** — Server can now be run as `python -m predictive_maintenance_mcp`
- **Ollama Guide** added to documentation table in README

### Changed
- **Unified signal loading** — All 16 `pd.read_csv()` call sites refactored to use `load_signal_data()`, enabling all tools to accept any supported format
- **ML code deduplication** — Extracted 4 helper functions (`_resolve_sampling_rate`, `_segment_and_extract_features`, `_extract_features_from_files`, `_extract_and_transform_validation_features`), reducing ~163 statements in `train_anomaly_model`
- **ISO metadata consolidation** — `evaluate_iso_20816` now reads metadata file once instead of twice
- **PyPDF2 → pypdf migration** — Replaced deprecated PyPDF2 with pypdf in `document_reader.py`
- **Pytest config consolidation** — Merged `pytest.ini` into `pyproject.toml` (`[tool.pytest.ini_options]`)
- **Logging to stderr** — Server logging now uses `stderr` to avoid polluting MCP stdio transport
- **Report filenames** — `report_generator.py` uses `Path.stem` for all filename sanitizations

### Fixed
- **Packaging** — Corrected `pyproject.toml` package-dir mapping (`src/` → `predictive_maintenance_mcp`)
- **Metadata paths** — `get_metadata_path()` now uses `Path.stem` to work with all signal extensions
- **Plot output directories** — Report generator creates output directories before writing files
- **Flaky ML test** — Fixed `test_predict_anomalies` instability with deterministic seed

## [0.4.1] - 2026-02-15

### Fixed
- Aligned `__version__` in `src/__init__.py` and `SERVER_VERSION` in `.env.example` to 0.4.x (were still 0.3.4 after merge)
- Shortened `server.json` description to ≤100 characters (MCP Registry validation requirement)
- Added `0.4.x` to supported versions table in `SECURITY.md`
- PyPI publish: v0.4.0 was uploaded with stale `__init__` version; this release corrects it

## [0.4.0] - 2026-02-15

### Added
- **Persona-Based Documentation System**
  - New `docs/QUICKSTART_ENGINEER.md` — Zero-code guide for maintenance and reliability engineers
  - New `docs/QUICKSTART_DEVELOPER.md` — Architecture guide for AI/software developers with tutorial on creating new MCP tools
  - "Choose Your Path" section in README with two clear entry points

- **"Our Mission" Section in README**
  - Project vision and purpose integrated directly into the repository (previously only on external blog post)
  - Explains the "why" of MCP for industrial diagnostics

- **Ecosystem Architecture Overview**
  - Visual diagram explaining the MCP flow: User → LLM → MCP Server → Data
  - Explanation of MCP as "USB port for AI" — plug-and-play tool integration
  - Clarifies the Resource vs Tool pattern

- **GitHub Issue Templates**
  - Bug Report template with environment details
  - Feature Request template with impact assessment
  - Good First Issue template with effort estimates and mentorship links
  - Domain Validation template for engineers to provide expert feedback (no code required)
  - Pull Request template with standardized checklist
  - Issue template config with contact links to Discussions and guides

- **Revamped CONTRIBUTING.md with Four Contribution Paths**
  - Path 1: Domain Expert (no code required — validate results, provide datasets, review diagnostics)
  - Path 2: Software Developer (add tools, improve architecture, build Docker support)
  - Path 3: Technical Writer (tutorials, translations, case studies)
  - Path 4: Tester / QA (edge cases, cross-platform, ground truth validation)

- **Actionable Roadmap**
  - Roadmap items now link to GitHub Issues/Discussions
  - Priority-based table with Get Involved column
  - Docker image for zero-install setup added as high-priority item

### Changed
- **README.md completely restructured** — Mission → Architecture → Choose Your Path → Content
  - Moved from purely technical README to narrative + technical hybrid
  - Added Documentation table linking all guides by audience
  - Consolidated support links (Issues, Discussions, Blog post) in dedicated section
- **CONTRIBUTING.md rewritten** — From generic PR guide to persona-based contribution manifesto
- Version bump from 0.3.2 to 0.4.0

## [0.2.0] - 2025-11-11

### Added
- **Professional HTML Report Generation System**
  - Interactive Plotly visualizations with modern, responsive design
  - `generate_fft_report()` - FFT spectrum analysis with peak detection
  - `generate_envelope_report()` - Bearing fault detection with frequency markers
  - `generate_iso_report()` - ISO 20816-3 compliance evaluation with zone charts
  - `list_html_reports()` - List all generated reports with metadata
  - `get_report_info()` - Extract metadata without loading full HTML

- **Real Bearing Vibration Dataset**
  - 20 production-quality signals from real machinery tests (train: 14, test: 6)
  - 3 healthy baselines, 7 inner race faults, 10 outer race faults
  - Sampling rates: 48.8-97.7 kHz, durations: 3-6 seconds (varies by signal)
  - Complete metadata with bearing frequencies (BPFO, BPFI, BSF, FTF)

- **Advanced Diagnostics**
  - Evidence-based bearing diagnostic workflow (`diagnose_bearing`)
  - Gear fault detection workflow (`diagnose_gear`)
  - ISO 20816-3 vibration severity assessment
  - Automatic acceleration→velocity conversion

- **Machine Learning Tools**
  - `extract_features_from_signal()` - 17+ statistical features
  - `train_anomaly_model()` - OneClassSVM/LocalOutlierFactor training
  - `predict_anomalies()` - Anomaly detection with confidence scores

- **Comprehensive Test Suite**
  - 80%+ test coverage
  - Real data validation tests
  - CI/CD pipeline with GitHub Actions
  - Automated code quality checks (pytest, flake8, mypy, black)

### Changed
- Migrated from inline HTML artifacts to file-based reports
- Optimized signal processing algorithms for accuracy and performance
- Enhanced documentation with step-by-step tutorials
- Improved diagnostic accuracy with evidence-based workflows

### Fixed
- Signal processing edge cases
- Peak detection accuracy
- ISO 20816-3 zone classification
- Metadata handling for various signal formats

## [0.1.0] - 2025-11-01

### Added
- Initial release of Predictive Maintenance MCP Server
- Core vibration analysis tools (FFT, envelope, statistics)
- Basic MCP server implementation with FastMCP
- Sample signal generation
- Initial documentation and examples

---

## Roadmap

### Planned for v0.7.0
- **📦 Docker image** for zero-install setup
- **📏 Customizable ISO report thresholds**
- Multi-signal comparison tools
- Advanced trending and monitoring
- Additional diagnostic workflows (pumps, motors, gearboxes)
- Extended dataset with more fault types

### Future Enhancements
- Real-time signal streaming support
- Cloud integration options
- Dashboard for multi-asset monitoring
- Mobile-friendly report viewing
- Integration with industrial IoT platforms
- **Multimodal diagnostics**: Combine vibration, temperature, acoustic data
