---
name: anomaly-detection
description: >
  ML-based anomaly detection and model training for vibration signals using the
  predictive-maintenance-mcp server. Use this skill when the user says "anomaly
  detection", "train model", "detect anomalies", "outlier detection", "normal vs
  abnormal", "machine learning", "one-class SVM", "LOF", "local outlier factor",
  "train anomaly model", "predict anomalies", "PCA visualization", "clustering",
  or wants to build or use anomaly detection models on vibration data.
---

# Anomaly Detection

Train and use machine learning models to detect anomalous vibration patterns.
Supports OneClassSVM and LocalOutlierFactor novelty detection with PCA
visualization. The models flag statistical outliers for the engineer to
investigate — they supplement, and never replace, physics-based diagnosis.

## Check the tools first

Do this once per session for each workflow listed here, before its first step.
Compare the tools it needs with the tool names you already have, including
names listed for loading on request. Make no call for the check and do not
repeat it before later calls. All the tools must come from the same server; the
part of a name before the last double underscore can differ between
installations.

Needed:

- Training an anomaly model: `list_signals`, `load_signal`,
  `train_anomaly_model`, `predict_anomalies`
- Predicting with an anomaly model: `load_signal`, `predict_anomalies`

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

### Training a New Model

#### Step 1 — Prepare the Healthy Baseline

Gather signals representing NORMAL machine operation. Check what is loaded
with `list_signals(scope="memory")`; browse files with
`list_signals(scope="disk")`. Load the training set in one atomic batch:

Call `load_signal(filepath=["real_train/baseline_1.csv", "real_train/baseline_2.csv"], signal_unit="<unit>")`, where `<unit>` is the unit the sensor recorded in (g, m/s2, mm/s or m/s). Ask the user for it; never assume it.

The batch is fail-fast: if any file is missing or an id collides, ONE error
names the offending entries and nothing is loaded. For raw binary files
(`.bin`/`.raw`/`.dat`), also declare `sample_format` and `sampling_rate`
(broadcast to the whole batch), or provide companion `<stem>_metadata.json`
files — see the signal-management skill.

Ask the user:
- Which signals represent normal/healthy operation?
- Which algorithm? (`"OneClassSVM"` recommended for small datasets,
  `"LocalOutlierFactor"` for larger ones)

#### Step 2 — Screen the Baseline Quality

For each baseline signal, call `analyze_statistics(signal_id="<id>")`.
Signals with very high kurtosis or crest factor may already contain damage
and should be excluded from the healthy baseline — confirm with the user.

#### Step 3 — Train the Model

Call `train_anomaly_model(healthy_signal_ids=["real_train_baseline_1", "real_train_baseline_2"], model_type="OneClassSVM", model_name="pump_a_health")`

Parameters:
- **healthy_signal_ids**: signal_ids of the healthy baseline (training data)
- **model_type**: `"OneClassSVM"` or `"LocalOutlierFactor"`
- **model_name**: name for the saved model files (echoed in the result;
  pass the same name to predict_anomalies later)
- **fault_signal_ids** (optional): known-fault signal_ids used to tune the
  hyperparameters (semi-supervised mode), never to fit the model. The
  reported fault detection rate comes from the same signals, so it is not a
  held-out figure
- **healthy_validation_ids** (optional): held-out healthy signal_ids for the
  specificity check. Without them, the check runs only when
  fault_signal_ids are given, on the last 20% of the training windows
- **segment_duration** / **overlap_ratio**: feature-extraction segmentation
  (defaults 0.1 s / 0.5)

The model, scaler, and PCA transformer are saved to the models/ directory.

#### Step 4 — Validate

Run `predict_anomalies(signal_id="real_train_baseline_1", model_name="pump_a_health")`
on a healthy signal. Most segments should be classified normal (low anomaly
ratio). If too many are flagged, review the baseline data with the user.

### Predicting Anomalies on New Signals

#### Step 1 — Load the Target Signal

Call `load_signal(filepath="<file>", signal_unit="<unit>")` with the unit the sensor recorded in (g, m/s2, mm/s or m/s). Ask the user for it; never assume it.

#### Step 2 — Run Prediction

Call `predict_anomalies(signal_id="<id>", model_name="pump_a_health")`.

The output is bounded (no per-segment arrays): segment counts, anomaly
ratio, score percentiles, and up to 10 worst segments with their time
positions. If the model name is wrong, the error lists the models actually
on disk.

#### Step 3 — Interpret Results

| Anomaly ratio | Classification | Action |
|---|---|---|
| Near 0 | Normal | Continue regular vibration monitoring. This does not show that the machine is free of faults |
| Moderate | Borderline | Check whether speed, load or sensor mounting changed since training; if not, measure more often |
| High | Anomalous | Check whether speed, load or sensor mounting changed since training; if not, investigate the cause with bearing-diagnosis or quick-screening |

An anomaly score is a statistical distance from the healthy baseline — it
says "different", not "why". Always follow up with physics-based analysis
(envelope, characteristic frequencies) before any maintenance decision.

#### Step 4 — Visualize with PCA

Call `generate_pca_visualization_report(model_name="pump_a_health", test_signal_ids=["<id>"], true_labels={"<id>": "<label>"})`

to project the test segments into the model's PCA space. Healthy segments
cluster together; anomalies appear as outliers. The report segments each
signal with the model's training `segment_duration` and `overlap_ratio`:
pass them if they are not the defaults. `true_labels` is optional
annotation for the legend; take a label only from the user, never from a
file name or a signal id. The report accepts healthy, normal or baseline for
a healthy signal and faulty, fault, anomaly or anomalous for a faulty one.

## Important Notes

- Training requires signals from the SAME machine under normal conditions —
  mixing machines produces unreliable models
- predict_anomalies and generate_pca_visualization_report refuse a signal whose sampling rate or unit does not match the model, and a model saved by an earlier version; declare each signal's unit and rate when you load it. diagnose_vibration and generate_diagnostic_report use a model only when you pass its name as anomaly_model_name, and say why when it cannot be used
- Retraining is needed when operating conditions change significantly
- The anomaly model supplements, but does NOT replace, physics-based
  diagnosis and expert judgment
- All ML processing happens locally — no data leaves the machine
