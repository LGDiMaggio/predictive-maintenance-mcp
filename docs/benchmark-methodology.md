# CWRU Diagnostic Benchmark — Methodology

This document describes how the benchmark in [`benchmarks/cwru/`](https://github.com/LGDiMaggio/predictive-maintenance-mcp/tree/main/benchmarks/cwru)
measures what the bearing check of this server's **deterministic signal-processing
pipeline** reports on the Case Western Reserve University (CWRU) Bearing Data
Center dataset, and how to reproduce every published number.

The benchmark measures the evidence the tool surfaces to an expert: the lines
at the characteristic frequencies that stand above the local noise floor, the
outcome of the check, and the fault type its claim names, if any. It does not
position the tool as an autonomous diagnostician, and it does not measure LLM
orchestration: only the deterministic pipeline (`diagnose_vibration` called as
a library function) is under test.

A second dataset group, the Paderborn (KAt) bearings, is being added. Its record
selection, labels and scoring rules are fixed in
[its own section](#paderborn-kat-group); it has no published results yet. Every
result in this document is one of the CWRU group.

---

## What is measured

- **System under test**: the envelope line test of `check_all_bearing_faults`
  inside `diagnose_vibration`, called deterministically with operational
  context only. Each characteristic line is tested against the local noise
  floor of one envelope spectrum, then the further lines its kinematics
  predict, and the check reports an outcome and a claim from that evidence.
- **Out of scope**: the anomaly-detection stage (its models are not versioned in
  the repository, so including it would break reproducibility — the runner
  replaces its output with a constant
  `{"status": "excluded_unversioned_models"}` marker regardless of local model
  availability), ISO 20816-3 severity (carried in the outcomes as context, never
  scored — the CWRU test rig is not a machine class the standard targets), and
  any LLM-in-the-loop behavior.

## Dataset and access

- **Source**: [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter).
  The site publishes the data as direct `.mat` downloads and, at the time of
  writing, publishes no explicit license text. This repository therefore
  **redistributes no CWRU data** and makes no claim about licensing: files are
  downloaded on demand from the official site, cached locally (gitignored), and
  verified against vendored SHA-256 + byte-size pins
  ([`benchmarks/cwru/checksums.json`](https://github.com/LGDiMaggio/predictive-maintenance-mcp/blob/main/benchmarks/cwru/checksums.json),
  produced once by a maintainer `freeze` step and required thereafter —
  verification fails closed on any missing pin or mismatch).
- **12 kHz DE group (v1)**: the 12 kHz drive-end (DE) fault group — 60 records
  covering inner-race, ball, and outer-race faults (0.007″–0.028″, motor loads
  0–3 hp) — plus the 4 normal baselines (files 97–100, recorded at 48 kHz).
  64 records in this group. The vendored tables assert the official
  per-configuration quirks (0.014″ OR only centred; 0.028″ has no OR records;
  file 157 does not exist).
- **48 kHz DE group (v2 extension)**: the full 48 kHz drive-end fault group
  published on the official CWRU 48 kHz DE page — 52 fault records covering
  inner-race, ball, and outer-race faults (0.007″, 0.014″ with centred-only
  OR, and 0.021″; no 0.028″ records are published at 48 kHz, and file 216 does
  not exist). Total across both groups: 116 records (`cwru_001`…`cwru_116`).
  The 48 kHz DE group is scored and reported strictly as its own group
  (`groups.48k_de` in `results.json`) and is never folded into the 12 kHz
  headline numbers.
- **Known data-quality issues**: per Smith & Randall's Table 3, the documented
  anomalies inside the 12 kHz DE group are clipped sections in the DE channel
  of files 236 and 237. Inside the 48 kHz DE group, 14 records are
  flagged. Each flag was measured on the official `.mat` files and has not been
  checked against the paper's Table 3:
  - clipped drive-end channel: in files 191, 214, 215, 228, and 229
    (`cwru_092`, `cwru_102`, `cwru_107`, `cwru_108`, `cwru_113`) several samples
    stop at the same upper limit, +3.417746, and in all of them except 214 also
    at the same lower limit, -3.417954;
  - noise: file 177 (`cwru_094`) has by far the largest share of its energy
    above 10 kHz;
  - drive-end and fan-end channels identical up to a constant factor of about
    1.0154: files 189, 201, 213, 226, and 238 (`cwru_086`, `cwru_087`,
    `cwru_097`, `cwru_098`, `cwru_099`);
  - variables in the `.mat` file: `174.mat` (`cwru_085`) stores its DE channel
    under `X173_DE_time` with 63,788 samples; `175.mat` (`cwru_088`) carries a
    stray `X217_DE_time` variable alongside `X175_DE_time`; and `217.mat`
    (`cwru_112`) carries a stray `X215_DE_time` variable alongside
    `X217_DE_time`.
  Every `internal_mat_key` is pinned explicitly in `records_ops.json`, and all
  flagged records remain reported, never silently excluded.

## Blind protocol

Fault labels are never visible to the system under test:

- The vendored metadata is split into two files:
  [`records_ops.json`](https://github.com/LGDiMaggio/predictive-maintenance-mcp/blob/main/benchmarks/cwru/records_ops.json) (operational fields
  only — opaque id, download URL, `.mat` variable key, sampling rate, nominal
  rpm, load, cache filename) parsed by the downloader/importer/runner, and
  [`labels.json`](https://github.com/LGDiMaggio/predictive-maintenance-mcp/blob/main/benchmarks/cwru/labels.json) (fault type, size, position,
  diagnosability grade, known anomalies) parsed **only** by the scorer.
- Signals enter the ordinary signal repository under opaque ids
  (`cwru_001`…`cwru_116`) with a minimal companion (`sampling_rate`,
  `signal_unit`) — CWRU's own label-encoding filenames never reach the
  pipeline.
- The pipeline receives exactly: the waveform, sampling rate, nominal rpm,
  bearing designation (SKF 6205, drive end), and declared unit — the same
  operational context a technician would have.
- Blindness is enforced by executable guards, not convention
  (`tests/test_cwru_benchmark_guards.py`): ops/label key disjointness at file
  level, a static scan that no runner-side module references the label
  accessor, companion-content checks, and a call-boundary guard that intercepts
  the actual `diagnose_vibration` invocation and asserts no label-bearing value
  is passed. Each guard is mutation-tested (shown to go red when a leak is
  injected).

## Operational metric definitions

Analyzer parameters in effect (pinned here so a future default change cannot
silently change benchmark semantics): a fundamental search window of **±5 %**
of each line frequency (`tolerance_pct=5.0`), harmonics **2× to 4×** tested as
corroborating lines (`num_harmonics=3`), and the envelope demodulation band
**500 to 5000 Hz**. The fs-dependent default resolves to the same band for
both the 12 kHz fault records and the 48 kHz baselines, so the fault records
and the baselines are tested in a comparable band (noise floors still differ
with fs; treat cross-group comparisons accordingly). Signal unit is taken as
*g* per community convention; CWRU does not state units explicitly. This
assumption does not affect the scored metrics, which rest on line frequencies
and levels over the noise floor.

**Statistical policy.** The line test is an ordered-statistic CFAR test on the
envelope spectrum. Each complete check has a nominal family-wise false-alarm
budget of 1 % (`false_alarm_probability_per_check`), split evenly over the
hypotheses it can test and over the bins of each search window (Bonferroni).
The budget is nominal: it holds under the stated assumptions, chiefly
approximately exponential bin power under a stationary random envelope, and it
does not cover deterministic non-bearing lines (shaft harmonics, mains, gear
mesh), non-stationary records, or repeated checks of the same machine. It is
not the benchmark's false-alarm rate and not a specificity. The full
assumptions and exclusions are in the `evidence_policy` block of every check
result. The evidence and claim policy versions are recorded in every outcome
and in the results' `criteria.policy_versions`; the scorer refuses an outcomes
file measured under another version.

**Hit criterion** (one rule, applied identically everywhere): a fault type
*hits* when its check is *supported*: a line of its own stands above the local
noise floor and at least one further line its kinematics predict is counted,
neither of them shared with another fault type. CWRU publishes the ball
"rolling element" factor as 2×BSF (a ball defect strikes both races once per
spin revolution); the check tests the rolling-element line at twice the ball
spin frequency itself, so no fault type gets a separate harmonic leg. The
**same criterion** counts supported fault types on the fault records and on
the baselines: no asymmetry between what earns a hit and what earns a false
alarm.

- **Frequency detection**: on a fault record, the line tested for the labelled
  fault stands above the local noise floor, whether or not it is supported.
- **Label supported**: on a fault record, the labelled fault meets the hit
  criterion.
- **Outcome against the label**: the check's outcome (`indicated`,
  `several_types`, `inconclusive`, `no_indication`) read against the label:
  indicated with the labelled fault or with another one, several types with or
  without the labelled fault among the candidates. On a baseline, an indicated
  outcome counts as indicated with another fault, and a several-types outcome
  as without the label.
- **Precision of "indicated"**: indicated outcomes whose single candidate is
  the labelled fault, over every indicated outcome of the stratum. On a normal
  baseline no fault is labelled, so an indicated outcome there is never
  counted as correct. A stratum with no indicated outcome has no precision:
  it is published with both counts at zero, never as a percentage, and
  `results.json` records its rate as null.
- **Named fault**: the fault type the check names, `most_likely_fault`, which
  it sets only when its claim level is `single_spectrum_evidence`: the
  labelled one, another one, or none. No other claim level names a single
  fault type.
- **Strongest candidate**: on a fault record, the labelled fault is the first
  candidate the check lists. The check lists its candidates by level over the
  noise floor; that order is not a ranking of likelihood and names no fault.
- **Sensitivity**: on a fault record, the check lists at least one candidate
  (outcome `indicated` or `several_types`).
- **Wrong-type support**: on a fault record, a fault type other than the
  labelled one meets the hit criterion.
- **Normal baselines**: counts of no indication, inconclusive, candidates
  listed and a single fault type named, under the same criterion, and of each
  fault type supported. They are counts on these recordings, never a rate.
- **Classification (secondary)**: a secondary offline scoring analysis kept
  from the earlier scorer, not a ranking the server produces or reports. It
  ranks the supported fault types (evidence grade, then fundamental
  magnitude, then frequency deviation, then a fixed order) and counts a
  record as correct when the first-ranked type is the labelled one. It is
  computed on the fault records only and under the hit criterion above, so
  its values are not comparable with the classification figures published
  before this change. The check names no fault from it, and it is recorded
  only in `results.json`, not published in this document or the README.
- The full criterion and every definition are also recorded in the results
  artifact (`criteria` block) for audit.

## Stratification

Per-record scoring is stratified by the diagnosability grades of
**Smith & Randall (2015)** — the reference benchmark study that applied three
classical diagnostic methods to every CWRU record and graded each outcome
(Y1 clearly diagnosable/classic … N2 not diagnosable/noise-like). Grades are
transcribed from the paper's Appendix Table B2 (drive-end channel, best grade
across the paper's methods). Normal baselines are not fault-graded and appear
in a visible *ungraded* stratum.

- **Headline numbers cover Y1+Y2 only** — records the reference study found
  clearly diagnosable by classical methods.
- **N1/N2 records are reported separately, never silently excluded and never
  counted in the headline**: the reference study itself could not
  diagnose them with any method, so scoring them as plain failures would
  misrepresent any pipeline — honest reporting shows them as their own line.
- **48 kHz DE group grades**: Smith & Randall (2015) grade the 48 kHz DE
  records separately (Appendix Table B3). Until each per-record Table B3 grade
  is transcribed directly from the paper, every 48 kHz DE record carries
  `sr2015_grade: null` and lands in the visible `ungraded` stratum of its own
  `groups.48k_de` report — never guessed and never folded into the 12 kHz
  headline.

## Measured results

Produced by `python -m benchmarks.cwru all` on all 116 records; artifact:
[`benchmarks/cwru/results/results.json`](https://github.com/LGDiMaggio/predictive-maintenance-mcp/blob/main/benchmarks/cwru/results/results.json)
(single source of truth — every number below is bound to a key in that file
and drift-guarded by CI).

<!-- cwru-benchmark:start -->

**Headline (Y1+Y2 strata, <!-- slot: headline.n_records -->44<!-- /slot --> records):**
line tested for the labelled fault above the noise floor <!-- slot: headline.frequency_detection.hits -->44<!-- /slot -->/<!-- slot: headline.frequency_detection.total -->44<!-- /slot -->,
labelled fault supported <!-- slot: headline.label_supported.count -->44<!-- /slot -->/<!-- slot: headline.label_supported.total -->44<!-- /slot -->,
another fault type supported as well <!-- slot: headline.wrong_type_support.records -->44<!-- /slot -->/<!-- slot: headline.wrong_type_support.total -->44<!-- /slot -->,
several types listed with the labelled fault among them <!-- slot: headline.outcomes.several_types_with_label -->44<!-- /slot -->/<!-- slot: headline.outcomes.total -->44<!-- /slot -->,
no single fault type named <!-- slot: headline.named_fault.none -->44<!-- /slot -->/<!-- slot: headline.named_fault.total -->44<!-- /slot -->,
labelled fault first among the candidates <!-- slot: headline.strongest_candidate.correct -->40<!-- /slot -->/<!-- slot: headline.strongest_candidate.total -->44<!-- /slot -->.

Evidence per stratum (fault records):

| Stratum (Smith & Randall 2015) | Records | Line above the floor | Label supported | Another type supported | Labelled fault first candidate |
|---|---|---|---|---|---|
| Y1, clearly diagnosable, classic signature | <!-- slot: strata.Y1.n_records -->9<!-- /slot --> | <!-- slot: strata.Y1.frequency_detection.hits -->9<!-- /slot -->/<!-- slot: strata.Y1.frequency_detection.total -->9<!-- /slot --> | <!-- slot: strata.Y1.label_supported.count -->9<!-- /slot -->/<!-- slot: strata.Y1.label_supported.total -->9<!-- /slot --> | <!-- slot: strata.Y1.wrong_type_support.records -->9<!-- /slot -->/<!-- slot: strata.Y1.wrong_type_support.total -->9<!-- /slot --> | <!-- slot: strata.Y1.strongest_candidate.correct -->9<!-- /slot -->/<!-- slot: strata.Y1.strongest_candidate.total -->9<!-- /slot --> |
| Y2, clearly diagnosable, non-classic | <!-- slot: strata.Y2.n_records -->35<!-- /slot --> | <!-- slot: strata.Y2.frequency_detection.hits -->35<!-- /slot -->/<!-- slot: strata.Y2.frequency_detection.total -->35<!-- /slot --> | <!-- slot: strata.Y2.label_supported.count -->35<!-- /slot -->/<!-- slot: strata.Y2.label_supported.total -->35<!-- /slot --> | <!-- slot: strata.Y2.wrong_type_support.records -->35<!-- /slot -->/<!-- slot: strata.Y2.wrong_type_support.total -->35<!-- /slot --> | <!-- slot: strata.Y2.strongest_candidate.correct -->31<!-- /slot -->/<!-- slot: strata.Y2.strongest_candidate.total -->35<!-- /slot --> |
| P1, partially diagnosable | <!-- slot: strata.P1.n_records -->1<!-- /slot --> | <!-- slot: strata.P1.frequency_detection.hits -->1<!-- /slot -->/<!-- slot: strata.P1.frequency_detection.total -->1<!-- /slot --> | <!-- slot: strata.P1.label_supported.count -->1<!-- /slot -->/<!-- slot: strata.P1.label_supported.total -->1<!-- /slot --> | <!-- slot: strata.P1.wrong_type_support.records -->1<!-- /slot -->/<!-- slot: strata.P1.wrong_type_support.total -->1<!-- /slot --> | <!-- slot: strata.P1.strongest_candidate.correct -->0<!-- /slot -->/<!-- slot: strata.P1.strongest_candidate.total -->1<!-- /slot --> |
| P2, partially diagnosable, smeared | <!-- slot: strata.P2.n_records -->5<!-- /slot --> | <!-- slot: strata.P2.frequency_detection.hits -->4<!-- /slot -->/<!-- slot: strata.P2.frequency_detection.total -->5<!-- /slot --> | <!-- slot: strata.P2.label_supported.count -->3<!-- /slot -->/<!-- slot: strata.P2.label_supported.total -->5<!-- /slot --> | <!-- slot: strata.P2.wrong_type_support.records -->4<!-- /slot -->/<!-- slot: strata.P2.wrong_type_support.total -->5<!-- /slot --> | <!-- slot: strata.P2.strongest_candidate.correct -->0<!-- /slot -->/<!-- slot: strata.P2.strongest_candidate.total -->5<!-- /slot --> |
| N1, not diagnosable by the reference study | <!-- slot: strata.N1.n_records -->10<!-- /slot --> | <!-- slot: strata.N1.frequency_detection.hits -->7<!-- /slot -->/<!-- slot: strata.N1.frequency_detection.total -->10<!-- /slot --> | <!-- slot: strata.N1.label_supported.count -->6<!-- /slot -->/<!-- slot: strata.N1.label_supported.total -->10<!-- /slot --> | <!-- slot: strata.N1.wrong_type_support.records -->10<!-- /slot -->/<!-- slot: strata.N1.wrong_type_support.total -->10<!-- /slot --> | <!-- slot: strata.N1.strongest_candidate.correct -->0<!-- /slot -->/<!-- slot: strata.N1.strongest_candidate.total -->10<!-- /slot --> |

Outcome against the label (fault records):

| Stratum | Indicated, labelled fault | Indicated, another fault | Several types with the label | Several types without it | Inconclusive | No indication |
|---|---|---|---|---|---|---|
| Y1 | <!-- slot: strata.Y1.outcomes.indicated_correct -->0<!-- /slot --> | <!-- slot: strata.Y1.outcomes.indicated_wrong -->0<!-- /slot --> | <!-- slot: strata.Y1.outcomes.several_types_with_label -->9<!-- /slot --> | <!-- slot: strata.Y1.outcomes.several_types_without_label -->0<!-- /slot --> | <!-- slot: strata.Y1.outcomes.inconclusive -->0<!-- /slot --> | <!-- slot: strata.Y1.outcomes.no_indication -->0<!-- /slot --> |
| Y2 | <!-- slot: strata.Y2.outcomes.indicated_correct -->0<!-- /slot --> | <!-- slot: strata.Y2.outcomes.indicated_wrong -->0<!-- /slot --> | <!-- slot: strata.Y2.outcomes.several_types_with_label -->35<!-- /slot --> | <!-- slot: strata.Y2.outcomes.several_types_without_label -->0<!-- /slot --> | <!-- slot: strata.Y2.outcomes.inconclusive -->0<!-- /slot --> | <!-- slot: strata.Y2.outcomes.no_indication -->0<!-- /slot --> |
| P1 | <!-- slot: strata.P1.outcomes.indicated_correct -->0<!-- /slot --> | <!-- slot: strata.P1.outcomes.indicated_wrong -->0<!-- /slot --> | <!-- slot: strata.P1.outcomes.several_types_with_label -->1<!-- /slot --> | <!-- slot: strata.P1.outcomes.several_types_without_label -->0<!-- /slot --> | <!-- slot: strata.P1.outcomes.inconclusive -->0<!-- /slot --> | <!-- slot: strata.P1.outcomes.no_indication -->0<!-- /slot --> |
| P2 | <!-- slot: strata.P2.outcomes.indicated_correct -->0<!-- /slot --> | <!-- slot: strata.P2.outcomes.indicated_wrong -->1<!-- /slot --> | <!-- slot: strata.P2.outcomes.several_types_with_label -->3<!-- /slot --> | <!-- slot: strata.P2.outcomes.several_types_without_label -->0<!-- /slot --> | <!-- slot: strata.P2.outcomes.inconclusive -->1<!-- /slot --> | <!-- slot: strata.P2.outcomes.no_indication -->0<!-- /slot --> |
| N1 | <!-- slot: strata.N1.outcomes.indicated_correct -->0<!-- /slot --> | <!-- slot: strata.N1.outcomes.indicated_wrong -->2<!-- /slot --> | <!-- slot: strata.N1.outcomes.several_types_with_label -->6<!-- /slot --> | <!-- slot: strata.N1.outcomes.several_types_without_label -->2<!-- /slot --> | <!-- slot: strata.N1.outcomes.inconclusive -->0<!-- /slot --> | <!-- slot: strata.N1.outcomes.no_indication -->0<!-- /slot --> |

Precision of an indicated outcome and sensitivity:

| Stratum | Indicated with the labelled fault, of all indicated | Candidates listed, of all fault records |
|---|---|---|
| Y1+Y2 (headline) | <!-- slot: headline.indicated_precision.correct -->0<!-- /slot -->/<!-- slot: headline.indicated_precision.total -->0<!-- /slot --> | <!-- slot: headline.sensitivity.alerts -->44<!-- /slot -->/<!-- slot: headline.sensitivity.total -->44<!-- /slot --> |
| Y1 | <!-- slot: strata.Y1.indicated_precision.correct -->0<!-- /slot -->/<!-- slot: strata.Y1.indicated_precision.total -->0<!-- /slot --> | <!-- slot: strata.Y1.sensitivity.alerts -->9<!-- /slot -->/<!-- slot: strata.Y1.sensitivity.total -->9<!-- /slot --> |
| Y2 | <!-- slot: strata.Y2.indicated_precision.correct -->0<!-- /slot -->/<!-- slot: strata.Y2.indicated_precision.total -->0<!-- /slot --> | <!-- slot: strata.Y2.sensitivity.alerts -->35<!-- /slot -->/<!-- slot: strata.Y2.sensitivity.total -->35<!-- /slot --> |
| P1 | <!-- slot: strata.P1.indicated_precision.correct -->0<!-- /slot -->/<!-- slot: strata.P1.indicated_precision.total -->0<!-- /slot --> | <!-- slot: strata.P1.sensitivity.alerts -->1<!-- /slot -->/<!-- slot: strata.P1.sensitivity.total -->1<!-- /slot --> |
| P2 | <!-- slot: strata.P2.indicated_precision.correct -->0<!-- /slot -->/<!-- slot: strata.P2.indicated_precision.total -->1<!-- /slot --> | <!-- slot: strata.P2.sensitivity.alerts -->4<!-- /slot -->/<!-- slot: strata.P2.sensitivity.total -->5<!-- /slot --> |
| N1 | <!-- slot: strata.N1.indicated_precision.correct -->0<!-- /slot -->/<!-- slot: strata.N1.indicated_precision.total -->2<!-- /slot --> | <!-- slot: strata.N1.sensitivity.alerts -->10<!-- /slot -->/<!-- slot: strata.N1.sensitivity.total -->10<!-- /slot --> |
| Ungraded (normal baselines) | <!-- slot: strata.ungraded.indicated_precision.correct -->0<!-- /slot -->/<!-- slot: strata.ungraded.indicated_precision.total -->1<!-- /slot --> | not applicable |

**Normal baselines** (<!-- slot: strata.ungraded.normals.total -->4<!-- /slot --> records, counts only):
<!-- slot: strata.ungraded.normals.no_indication -->1<!-- /slot --> no indication,
<!-- slot: strata.ungraded.normals.inconclusive -->0<!-- /slot --> inconclusive,
<!-- slot: strata.ungraded.normals.several_types -->2<!-- /slot --> several types listed,
<!-- slot: strata.ungraded.normals.indicated -->1<!-- /slot --> indicated, with a single fault type named on <!-- slot: strata.ungraded.normals.named_fault -->0<!-- /slot -->;
supported on the baselines: outer race <!-- slot: strata.ungraded.normals.supported_counts.BPFO -->3<!-- /slot -->, inner race <!-- slot: strata.ungraded.normals.supported_counts.BPFI -->2<!-- /slot -->, ball <!-- slot: strata.ungraded.normals.supported_counts.BSF -->0<!-- /slot -->, cage <!-- slot: strata.ungraded.normals.supported_counts.FTF -->0<!-- /slot -->.
The change in baselines singling out one fault type (from one to none) comes from the newer claim rules, not from different evidence.

**48 kHz drive-end group (separate group, not folded into the 12 kHz headline; <!-- slot: groups.48k_de.overall.n_records -->52<!-- /slot --> fault records, ungraded pending Table B3 transcription):**
line tested for the labelled fault above the noise floor <!-- slot: groups.48k_de.overall.frequency_detection.hits -->47<!-- /slot -->/<!-- slot: groups.48k_de.overall.frequency_detection.total -->52<!-- /slot -->,
labelled fault supported <!-- slot: groups.48k_de.overall.label_supported.count -->46<!-- /slot -->/<!-- slot: groups.48k_de.overall.label_supported.total -->52<!-- /slot -->,
another fault type supported as well <!-- slot: groups.48k_de.overall.wrong_type_support.records -->49<!-- /slot -->/<!-- slot: groups.48k_de.overall.wrong_type_support.total -->52<!-- /slot -->,
labelled fault first among the candidates <!-- slot: groups.48k_de.overall.strongest_candidate.correct -->40<!-- /slot -->/<!-- slot: groups.48k_de.overall.strongest_candidate.total -->52<!-- /slot -->,
candidates listed (sensitivity) <!-- slot: groups.48k_de.overall.sensitivity.alerts -->50<!-- /slot -->/<!-- slot: groups.48k_de.overall.sensitivity.total -->52<!-- /slot -->,
indicated with the labelled fault <!-- slot: groups.48k_de.overall.indicated_precision.correct -->1<!-- /slot -->/<!-- slot: groups.48k_de.overall.indicated_precision.total -->4<!-- /slot -->,
outcomes: <!-- slot: groups.48k_de.overall.outcomes.indicated_correct -->1<!-- /slot --> indicated with the labelled fault,
<!-- slot: groups.48k_de.overall.outcomes.indicated_wrong -->3<!-- /slot --> indicated with another,
<!-- slot: groups.48k_de.overall.outcomes.several_types_with_label -->45<!-- /slot --> several types with the label,
<!-- slot: groups.48k_de.overall.outcomes.several_types_without_label -->1<!-- /slot --> several types without it,
<!-- slot: groups.48k_de.overall.outcomes.inconclusive -->2<!-- /slot --> inconclusive,
<!-- slot: groups.48k_de.overall.outcomes.no_indication -->0<!-- /slot --> no indication,
no single fault type named on <!-- slot: groups.48k_de.overall.named_fault.none -->52<!-- /slot -->/<!-- slot: groups.48k_de.overall.named_fault.total -->52<!-- /slot -->
(<!-- slot: groups.48k_de.known_anomalies_flagged.n_records -->14<!-- /slot --> records flagged with known anomalies).
The healthy baselines were also recorded at 48 kHz. They are counted only in the
12 kHz group above, so this group has no healthy recordings of its own.

<!-- cwru-benchmark:end -->

Counts are always published with their denominators. The normal baselines are
reported as counts only: four recordings of one test rig cannot support a
false-alarm or specificity rate. On the 48 kHz drive-end group, the labelled
fault was not supported on files 174, 189, 190, 191, 192, and 226. All of them
except 174 are ball faults, and 189 to 192 are all the ball faults at 0.014″ in
this group.

Reading the results: when more than one fault type is supported, the check
lists them as candidates and singles none out. Each of them has lines of its
own, since a line that falls where another detected fault type also predicts
one supports neither (on the 6205, the third outer-race harmonic and the
second inner-race harmonic lie within one percent of each other), and one
spectrum cannot tell which of them, if any, are present: the reference study
reports inner-race and outer-race components on many of the ball-fault
records. A single-record indication therefore asks for confirmation, and the
order in which the candidates are listed, by level over the noise floor, is
reported here as a measurement, not as a basis for naming a fault.

## Honest-benchmarking notes

- **Whole-record scoring, no training, no splits.** Widely-cited 99–100 %
  accuracies on CWRU typically come from slicing recordings into overlapping
  segments and randomly splitting them between training and test — near-
  duplicate leakage that inflates results (Hendriks, Dumond & Knox 2022,
  MSSP 169:108732; see also Smith & Randall 2015). This benchmark has no
  trained component and scores each physical recording exactly once, so those
  numbers are not comparable with these.
- **The reference grading is itself per-method.** Using the best-across-methods
  grade makes the Y1/Y2 strata a *ceiling* claim about record diagnosability,
  which is the conservative direction for headline reporting.
- **The baselines are counts, not a specificity.** Four recordings of one rig
  show how the check behaved on them; they do not estimate how often it would
  list candidates on healthy machines in general, and the nominal budget of
  the check is not such an estimate either. Only validation on further
  datasets can state a real-world specificity.

## Determinism and reproducibility

- The runner performs a byte-identity check: the full record set is executed
  twice and the serialized outcomes must match byte-for-byte
  (`python -m benchmarks.cwru run --check-determinism`). This claim is scoped
  to the measured environment, which is recorded in the artifact metadata
  (platform, Python, NumPy and SciPy versions, git describe of the measured
  tree). Cross-platform re-runs are expected to reproduce **metric-level**
  results (per-record hits and rates), not byte-identical artifacts —
  low-order floating-point bits differ across BLAS builds and operating
  systems.
- **Measurement provenance is recorded with the outcomes.** Each outcomes
  artifact carries a `_provenance` block — date, git describe of the measured
  tree, platform, Python/NumPy/SciPy versions, and the measured pipeline
  version — collected once before the run. `results.json` echoes it as
  `measurement_provenance`, so every published number stays bound to the exact
  environment that measured it.
- An import-provenance tripwire refuses to run if the measured package does not
  resolve to the working tree being benchmarked (guards against measuring a
  different checkout, e.g. from a stale editable install).
- Reproduce end to end:

```bash
python -m benchmarks.cwru all
```

  (downloads ~186 MB from the CWRU site on first run, verifies pins, imports,
  runs the pipeline, scores, and rewrites the results artifact).

- **Imported signals persist locally.** `python -m benchmarks.cwru import`
  (and the `run`/`all` dispatches that invoke it) writes the converted signals
  to `data/signals/cwru/` — gitignored, never committed. These files remain on
  disk after the process exits, so in later sessions on the same machine they
  appear as `cwru_001`…`cwru_116` entries in the MCP server's `list_signals`
  disk scope. There is no built-in cleanup step: delete the
  `data/signals/cwru/` directory to remove them.

## Paderborn (KAt) group

A second dataset group, in [`benchmarks/paderborn/`](../benchmarks/paderborn/):
ball bearings on another test rig, damaged by fatigue and by particles in
accelerated life tests, not only by machining. This section fixes the records,
the labels and the scoring rules. The results follow in a separate change.

**This is a development benchmark.** Recordings of this dataset were already
used while this project was developed, so results on them are not an independent
validation.

### Source, licence and download

- **Source**: the
  [Bearing DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter)
  of the Chair of Design and Drive Technology (KAt), Paderborn University,
  described by Lessmeier et al. (2016): bearings of type 6203, four operating
  conditions, twenty measurements of four seconds per bearing and condition,
  vibration of the bearing housing sampled at 64 kHz. The server of the
  university is the only address the downloader knows.
- **Licence**: CC BY-NC 4.0. Whoever runs this group downloads the recordings
  under that licence, for non-commercial use and with a citation (see
  [References](#references)). This repository **redistributes no recording**: it
  holds checksums, archive positions and the damage listed in the fact sheets.
  CI downloads none either.
- **Pins**: [`checksums.json`](../benchmarks/paderborn/checksums.json) holds the
  SHA-256 and the size of every extracted `.mat` file, and of the packed part of
  the archive it comes from. `python -m benchmarks.paderborn freeze` fetches
  every recording again and compares it with both; if one differs, it says which
  and writes nothing.
- **Partial download**: the dataset is published as one RAR archive per bearing,
  with 80 recordings each. Every recording is packed on its own, so the
  downloader asks for the byte ranges of the recordings it needs, 184 MB instead
  of 3.7 GB. Each part is compared with its pin before another program unpacks
  it, and the unpacked file is compared before it is stored.
- **Unpacking** needs one installed program that reads RAR archives: `bsdtar`,
  `unrar`, or `7z` with its RAR codec. The `tar` of macOS and of Windows 10 or
  later is `bsdtar`. The program is needed for this download only and is not a
  dependency of the package.

### Record selection

The rule was fixed from the tables of the paper on 25 December 2026, before any
recording was downloaded:

- every bearing with real damage (Table 5, fourteen bearings) and every healthy
  bearing (Table 7, six bearings);
- of the artificially damaged bearings (Table 4) only `KA01` and `KI01`, whose
  outer or inner ring carries a trench cut by electrical discharge machining,
  as a control with one sharp, known defect per ring on the same rig;
- all four operating conditions (Table 6), and for each the first of the twenty
  measurements. The others repeat the same bearing under the same condition:
  they would add records, not bearings.

This gives 88 recordings of 22 bearings.

### Labels

The labelled fault types of a bearing are its damaged rings: outer ring BPFO,
inner ring BPFI. Repeated damage on one ring is one fault type. The dataset has
no damaged rolling elements or cages.

The damaged rings are those that the **fact sheet** (PDF) in the archive of the
bearing lists. For two bearings Table 5 of the paper names fewer:

| Bearing | Table 5 of the paper | Fact sheet, first damage | Fact sheet, second damage |
|---|---|---|---|
| `KI04` | inner ring; combination "M" (multiple damage) | component "IR", symptom "Pitting", extent 1 | component "OR", symptom "particle-caused indentations", extent "n/a" |
| `KI14` | inner ring; combination "M" (multiple damage) | component "IR", symptom "Pitting", extent 1 | component "OR", symptom "particle-caused indentations", extent "n/a" |

The table describes a bearing by its largest damage. Both bearings therefore
count as damaged on both rings here, like `KB23`, `KB24` and `KB27`, for which
the paper names both rings itself. This was decided for all bearings alike on
25 December 2026, twenty minutes after the selection and before any outcome of
the bearing check was computed. `labels.json` keeps the rings of the paper in
`paper_rings`, and the results give every affected count with both labels.

**Strata, no grading**: the paper does not grade its recordings by how well a
classical method can diagnose them, as Smith & Randall do for CWRU, and no other
grading is used. The strata say how a bearing was damaged, not how hard its
damage is to find:

| Stratum | Bearings | Recordings | With the labels of the paper |
|---|---|---|---|
| Real damage, one ring | 9 | 36 | 11 bearings, 44 recordings |
| Real damage, both rings | 5 | 20 | 3 bearings, 12 recordings |
| Artificial damage | 2 | 8 | the same |
| Healthy | 6 | 24 | the same |

### Scoring rules

Fixed on 25 December 2026, before the first measurement, except for the count
with both label readings. That one was added on 27 December in the review of
the proposal, when first results were known; it changes no other count.

- **Same check, same criterion**: the system under test, the analyzer
  parameters, the statistical policy and the hit criterion (a fault type hits
  when its check is `supported`) are those of the CWRU group. Nothing is set or
  tuned for this dataset.
- **Bearings damaged on one ring**: the definitions of the
  [CWRU group](#operational-metric-definitions).
- **Bearings damaged on both rings**: three counts that add up to the recordings
  of the stratum: both labelled types supported, exactly one of the two, and
  neither. The same three counts are given for lines above the noise floor. What
  the check reports (its outcome, its first candidate, a named fault) is right
  when it is one of the labelled types.
- **Wrong-type support** counts recordings on which a type that is not labelled
  meets the hit criterion.
- **Healthy bearings** give counts, never a rate.
- **Recordings and bearings**: every count is given per recording and per
  bearing, because four recordings of one bearing are not four independent
  cases.
- **Both label readings**: the counts of the two strata with real damage are
  also given with the labels of the paper.
- **Separate groups**: no number is computed over several strata or over both
  datasets.
- **Traceability**: the results name the commit they were measured with.

### Shaft speed, bearing geometry and signal unit

- **Shaft speed**: the check receives the nominal speed of the operating
  condition, 900 or 1500 rpm. The measured mean speed of each of the 88
  recordings lies within 0.1 % of it.
- **Geometry**: the catalog entry of the 6203. The fact sheets give 8 balls of
  6.75 mm on a pitch circle of 28.55 or 29.05 mm, depending on the manufacturer.
  With these the lines of the two rings lie within 0.6 % of those of the catalog
  entry; the check searches within 5 %.
- **Signal unit**: none is declared. The files leave the unit field empty and the
  paper names no unit. The pipeline then refuses the ISO 20816-3 block, which is
  never scored; the bearing check compares lines with the noise floor around
  them and needs no unit.
- **Sampling rate**: the documented 64 kHz. In some files the time stamps run
  slow for a stretch, so that the file holds more samples than four seconds
  allow. The samples themselves are evenly spaced: counted in samples, the
  frequency of the motor current follows the measured shaft speed in every one
  of the 88 recordings. The importer ignores the stamps.

### Blindness

The dataset puts the damage into every name, `KA...` for the outer ring and
`KI...` for the inner ring, down to the variable in the `.mat` file. There are
therefore three tables: operational data (`records_ops.json`), archive positions
(`locations.json`), which only the downloader reads, and labels (`labels.json`),
which are for the scorer only. Signals carry opaque ids (`pu_001` to `pu_088`,
numbered by checksum), and their companion file holds the sampling rate and
nothing else. The guards, each with a test in which a leak turns it red, are in
`tests/test_paderborn_benchmark_guards.py`, `..._records.py` and
`..._import.py`.

### Preparing the signals

```bash
python -m benchmarks.paderborn download
python -m benchmarks.paderborn import
```

The recordings stay in `data/cache/paderborn/` and the converted signals in
`data/signals/paderborn/`. Both are gitignored and stay until they are deleted.

## References

- Smith, W.A., Randall, R.B. (2015). *Rolling element bearing diagnostics using
  the Case Western Reserve University data: a benchmark study.* Mechanical
  Systems and Signal Processing 64–65, 100–131.
  DOI [10.1016/j.ymssp.2015.04.021](https://doi.org/10.1016/j.ymssp.2015.04.021)
- Hendriks, J., Dumond, P., Knox, D.A. (2022). *Towards better benchmarking
  using the CWRU bearing fault dataset.* Mechanical Systems and Signal
  Processing 169, 108732.
  DOI [10.1016/j.ymssp.2021.108732](https://doi.org/10.1016/j.ymssp.2021.108732)
- CWRU Bearing Data Center: <https://engineering.case.edu/bearingdatacenter>
- Lessmeier, C., Kimotho, J.K., Zimmer, D., Sextro, W. (2016). *Condition
  monitoring of bearing damage in electromechanical drive systems by using motor
  current signals of electric motors: a benchmark data set for data-driven
  classification.* PHM Society European Conference 3(1).
  DOI [10.36001/phme.2016.v3i1.1577](https://doi.org/10.36001/phme.2016.v3i1.1577)
- Christian Lessmeier et al., KAt-DataCenter:
  <https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter>, Chair of
  Design and Drive Technology, Paderborn University (licence CC BY-NC 4.0).
- Lessmeier, C., Kimotho, J.K., Zimmer, D., Sextro, W. (2016). *Condition
  monitoring of bearing damage in electromechanical drive systems by using motor
  current signals of electric motors: a benchmark data set for data-driven
  classification.* PHM Society European Conference 3(1).
  DOI [10.36001/phme.2016.v3i1.1577](https://doi.org/10.36001/phme.2016.v3i1.1577)
- Christian Lessmeier et al., KAt-DataCenter:
  <https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter>, Chair of
  Design and Drive Technology, Paderborn University (licence CC BY-NC 4.0).
