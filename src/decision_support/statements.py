"""The closed list of non-bearing statements of a single-acquisition diagnosis.

Two functions interpret one acquisition today: the synthesis behind
``diagnose_vibration`` (:mod:`.diagnosis_pipeline`) and the advisory behind
``generate_diagnostic_report`` (:mod:`.advisory`). Every sentence and action
they write that the bearing claim does not own comes from ``STATEMENTS``, by
key, except the entry of an ISO zone, which is in ``ZONE_ENTRIES`` of
:mod:`.recommendations`; the bearing sentences come from ``CLAIM_SENTENCES`` in
:mod:`..diagnostics.bearing_claims`, and the reasons and remedies of a stage
that could not run are written by the stage that refused.

Keys start with the tool the wording was written for: ``diagnosis_`` for
``diagnose_vibration`` and ``report_`` for ``generate_diagnostic_report``. The
advisory writes the shaft-order line and every recommendation for both. Where
the two tools say the same thing in different words, both wordings are kept,
each under its own key, until a reviewed wording change brings them together.

``INTERPRETATION_POLICY_VERSION`` identifies this list together with the zone
entries and the evidence-strength rule of :mod:`.advisory`. It changes whenever a statement, a
table entry or a composition rule changes. It is internal: no tool output,
report or rendering carries it.

``rates_text`` and ``shown_rate`` are not statements. They write the sampling
rates that a reason names, for the pipeline and for the refusals of the anomaly
tools alike.
"""

from decimal import Decimal

INTERPRETATION_POLICY_VERSION = 7

STATEMENTS: dict[str, str] = {
    # diagnose_vibration: overall_diagnosis lines
    "diagnosis_iso_refused": "ISO Severity: not assessed — {reason}",
    "diagnosis_iso_assessed": (
        "ISO Severity: Zone {zone} ({severity}) — RMS velocity "
        "{rms_velocity:.2f} mm/s."
    ),
    "diagnosis_iso_assessed_no_severity": (
        "ISO Severity: Zone {zone} — RMS velocity {rms_velocity:.2f} mm/s."
    ),
    "diagnosis_dominant_frequency": (
        "Dominant frequency: {peak_hz:.1f} Hz (shaft: {shaft_hz:.1f} Hz)."
    ),
    # The measured-line sentence for a strongest line near 1x or 2x shaft
    # speed: the window, what the line cannot separate (normal running first),
    # what would narrow it down, and why a second reading is no corroboration.
    "diagnosis_shaft_order_line": (
        "The strongest line of the spectrum is at {ratio:.2f} times the "
        "declared shaft frequency ({window}). Its dominance does not identify "
        "a fault, and it is not counted as a finding. This check cannot "
        "distinguish {readings}. {discrimination} {repeat}"
    ),
    "diagnosis_shaft_order_window_1x": "within 10 % of 1x",
    "diagnosis_shaft_order_window_2x": "within 5 % of 2x",
    "diagnosis_shaft_order_readings_1x": (
        "the 1x response of a machine in normal condition from unbalance, a "
        "bent or bowed rotor, eccentricity, misalignment, mechanical looseness "
        "or a soft foot, a worn or damaged coupling, a resonance near running "
        "speed, vibration transmitted from another machine, or a component at "
        "the electrical supply frequency, which lies close to 1x on a two-pole "
        "motor"
    ),
    "diagnosis_shaft_order_readings_2x": (
        "the 2x response of a machine in normal condition from misalignment, "
        "mechanical looseness, a rub, a shaft crack, a shaft or rotor with "
        "asymmetric stiffness, a resonance near twice running speed, the "
        "passing tone of a rotor with two blades or lobes, vibration "
        "transmitted from another machine, a component at the electrical "
        "supply frequency, which lies close to 2x on a four-pole motor, or, on "
        "a two-pole motor, the electromagnetic vibration at twice the supply "
        "frequency, which lies close to 2x (exactly at 2x on a synchronous "
        "motor)"
    ),
    "diagnosis_shaft_order_discrimination": (
        "Narrowing these down needs more than this check, such as a finer "
        "analysis of the line's frequency, a baseline from the same machine at "
        "the same condition, phase, a second radial or an axial channel, or "
        "several speeds. Establishing a cause needs a physical check of the "
        "machine."
    ),
    "diagnosis_shaft_order_repeat": (
        "Another analysis that reads this same line of the same signal repeats "
        "the observation and does not corroborate it."
    ),
    "diagnosis_bearing_not_computed": (
        "Bearing analysis: not computed. {reason} No bearing check ran, so "
        "this diagnosis says nothing about the condition of the bearing."
    ),
    "diagnosis_anomaly": (
        "Anomaly detection: {health} ({ratio_pct:.1f}% anomalous segments). This label "
        "is reported, not counted in the evidence strength."
    ),
    "diagnosis_anomaly_not_computed": (
        "Anomaly detection was not computed: {reason}. Without a verdict, this check "
        "says nothing about the machine's condition."
    ),
    # diagnose_vibration: the reason and the remedy of an anomaly section that
    # is not computed. The pipeline writes them into the section; the report
    # reads them from it.
    "diagnosis_anomaly_reason_not_found": ("no model named '{model_name}' was found"),
    "diagnosis_anomaly_reason_rate": (
        "the signal's sampling rate is {signal_rate:g} Hz, and model '{model_name}' "
        "was trained at {training_rates}"
    ),
    "diagnosis_anomaly_reason_no_unit": (
        "the signal declares no unit, and model '{model_name}' was trained on signals "
        "in '{training_unit}'"
    ),
    "diagnosis_anomaly_reason_other_unit": (
        "the signal is in '{signal_unit}', and model '{model_name}' was trained on "
        "signals in '{training_unit}'"
    ),
    "diagnosis_anomaly_reason_failed": (
        "the check with model '{model_name}' did not complete"
    ),
    "diagnosis_anomaly_reason_short_record": (
        "the signal holds {n} samples, fewer than one {segment_duration}s segment of "
        "model '{model_name}' at {fs:g} Hz"
    ),
    "diagnosis_anomaly_reason_not_loadable": (
        "model '{model_name}' is on disk but could not be loaded"
    ),
    "diagnosis_anomaly_reason_earlier_version": (
        "model '{model_name}' was saved by an earlier version and has no manifest"
    ),
    "diagnosis_anomaly_reason_hash_mismatch": (
        "the files of model '{model_name}' do not match the hashes in its manifest"
    ),
    "diagnosis_anomaly_reason_feature_version": (
        "model '{model_name}' was built with feature version {model_feature_version}, "
        "and this server computes feature version {server_feature_version}"
    ),
    "diagnosis_anomaly_remedy_not_found": (
        "Pass the model_name that train_anomaly_model returned; predict_anomalies "
        "lists the saved models when a name is not found. If this machine has no "
        "model, train one on healthy signals from this machine."
    ),
    "diagnosis_anomaly_remedy_rate": (
        "Name a model trained at {signal_rate:g} Hz. If there is none, train one with "
        "train_anomaly_model on healthy signals from this machine recorded at that "
        "rate, under another model_name."
    ),
    "diagnosis_anomaly_remedy_no_unit": (
        "Declare the signal's actual unit with load_signal(filepath=..., "
        "sampling_rate=..., signal_unit='g'|'m/s2'|'mm/s'|'m/s', overwrite=True), "
        "passing its sampling rate again because a re-load replaces the stored entry, "
        "or a 'signal_unit' field in the companion _metadata.json. Then re-run the "
        "diagnosis."
    ),
    "diagnosis_anomaly_remedy_other_unit": (
        "Name a model trained on signals in '{signal_unit}'. If there is none, train "
        "one with train_anomaly_model on healthy signals from this machine in that "
        "unit, under another model_name."
    ),
    "diagnosis_anomaly_remedy_failed": (
        "Check the recording for a flat stretch; a disconnected sensor can cause one. "
        "If the recording is sound, retrain the model with train_anomaly_model on "
        "healthy signals from this machine, passing overwrite=True to replace it under "
        "the same name."
    ),
    "diagnosis_anomaly_remedy_short_record": (
        "Provide a recording at least one segment long, or retrain the model with a "
        "smaller segment_duration."
    ),
    "diagnosis_anomaly_remedy_retrain": (
        "Retrain the model with train_anomaly_model on healthy signals from this "
        "machine, passing overwrite=True to replace it under the same name."
    ),
    # Both tools: the recommendation after an anomaly-model label
    "diagnosis_action_anomaly_faulty": (
        "The anomaly model labels this signal 'Faulty' because many of its segments "
        "fall outside the pattern it learned. The label does not identify a fault, and "
        "a sound machine can get it too. Check whether speed, load or sensor mounting "
        "changed since training; if not, investigate the cause."
    ),
    "diagnosis_action_anomaly_suspicious": (
        "The anomaly model labels this signal 'Suspicious' because some of its "
        "segments fall outside the pattern it learned. The label does not identify a "
        "fault, and a sound machine can get it too. Check whether speed, load or "
        "sensor mounting changed since training; if not, measure more often."
    ),
    # diagnose_vibration: the last line of overall_diagnosis
    "diagnosis_evidence_strength": (
        "Combined evidence across the analyses that ran: {strength}. It counts "
        "findings, and only the ISO severity zone counts as one: bearing lines and "
        "anomaly labels are reported, not counted. It is not a probability and does "
        "not identify or confirm a fault type, and 'none' does not mean good "
        "condition."
    ),
    # generate_diagnostic_report: ISO severity block
    "report_iso_refused": "ISO severity was not assessed. {reason}",
    "report_iso_assessed": (
        "ISO 20816-3: RMS velocity {rms_velocity:.2f} mm/s places this machine "
        "in Zone {zone} ({severity}) for machine group {machine_group} on a "
        "{support_type} support. {description}"
    ),
    # generate_diagnostic_report: bearing line-test block
    "report_bearing_not_computed": (
        "Bearing characteristic-frequency matching was not computed. {reason} "
        "No bearing check ran, so this report says nothing about the condition "
        "of the bearing."
    ),
    "report_bearing_absent": (
        "Bearing characteristic-frequency matching was not attempted: no "
        "bearing designation was supplied for this signal, so BPFO, BPFI, BSF "
        "and FTF could not be computed. Without it, a spectral peak cannot be "
        "attributed to a specific bearing element."
    ),
    "report_bearing_absent_remedy": (
        "Re-run generate_diagnostic_report with bearing_id set to the "
        "bearing's designation (search_bearing_catalog lists the designations "
        "the bearing catalog holds)."
    ),
    # generate_diagnostic_report: anomaly block
    "report_anomaly_absent": (
        "No anomaly-model verdict is available for this signal: no anomaly model was "
        "named. Without a verdict, this section says nothing about the machine's "
        "condition."
    ),
    "report_anomaly_absent_remedy": (
        "To add an anomaly-model check, run the same tool again with anomaly_model_name "
        "set to a model trained on healthy signals from this machine; "
        "train_anomaly_model trains one."
    ),
    "report_anomaly_not_computed": (
        "No anomaly-model verdict is available for this signal: {reason}. Without a "
        "verdict, this section says nothing about the machine's condition."
    ),
    "report_anomaly": (
        "Anomaly model verdict: {health}. {counted} ({ratio_pct:.1f}%) fall outside "
        "the learned healthy pattern. This verdict is reported, not counted in the "
        "evidence strength."
    ),
    "report_anomaly_segments_counted": "{count} of {segments} segments",
    "report_anomaly_segments_share": "{ratio_pct:.1f}% of segments",
    # generate_diagnostic_report: spectral energy block. Which band holds the
    # most energy is a measurement and names no source.
    "report_energy_absent": (
        "No spectral energy distribution is available: the STFT band breakdown "
        "was not computed, so the frequency region carrying the signal's "
        "energy cannot be named."
    ),
    "report_energy": (
        "The largest share of STFT energy is in the {band} band ({share:.0f}% "
        "of the total). This percentage describes the measured signal and does "
        "not identify a fault. The relative distribution across frequency "
        "bands can change with the measured physical quantity (for example, "
        "acceleration versus velocity)."
    ),
    # generate_diagnostic_report: verdict when no bearing check ran
    "report_verdict_not_computed": (
        "No bearing fault verdict was reached, because characteristic-frequency "
        "matching was not computed."
    ),
    "report_verdict_not_computed_for_bearing": (
        "No bearing fault verdict was reached, because characteristic-frequency "
        "matching was not computed for bearing {bearing_id!r}."
    ),
    "report_verdict_not_attempted": (
        "No bearing fault verdict was reached, because characteristic-frequency "
        "matching was not attempted."
    ),
    "report_verdict_zone_elevated": (
        " Broadband vibration is nonetheless elevated (Zone {zone}){tail}"
    ),
    "report_verdict_anomaly_flag": (
        " The anomaly model nonetheless flags this signal as departing from "
        "the learned healthy pattern{tail}"
    ),
    "report_verdict_tail_unchecked": (
        ", and the bearing was not checked, so it cannot be excluded as the source."
    ),
    "report_verdict_tail_non_bearing": (
        ", so a non-bearing source should be considered."
    ),
    "report_verdict_tail_outside_bearing": (
        ", so a source outside the bearing's characteristic frequencies should "
        "be considered."
    ),
    # generate_diagnostic_report: evidence
    "report_dominant_frequency": "Dominant frequency in the raw spectrum: {peak_hz:.1f} Hz.",
    # generate_diagnostic_report: the sentence shown beside the grade
    "report_evidence_strength_explanation": (
        "Evidence strength counts the findings of the analyses that ran, and only "
        "the ISO severity zone counts as one: bearing lines and anomaly labels are "
        "reported, not counted. It is not a confidence score, it is not a "
        "probability, and it does not identify or confirm a fault type. 'none' does "
        "not mean good condition."
    ),
    # generate_diagnostic_report: indicator disagreements
    "report_indicator_single_spectrum": "single-spectrum envelope evidence",
    "report_indicator_anomaly_model": "anomaly model",
    "report_indicator_zone": "ISO zone {zone}",
    # generate_diagnostic_report: recommendations
    "report_description_iso_refused": (
        "The severity verdict is unavailable until this is resolved."
    ),
    "report_description_bearing_refused": (
        "The bearing check is unavailable until this is resolved."
    ),
    "report_description_anomaly_absent": (
        "This check is optional. It needs a model trained on healthy signals from this "
        "machine."
    ),
    "report_description_anomaly_not_computed": (
        "The anomaly model gave no verdict for this signal, so it adds nothing to this "
        "assessment."
    ),
    "report_description_anomaly_label": (
        "This label is reported, not counted in the evidence strength."
    ),
    "report_motivation_zone_severity": "ISO Zone {zone} is classified as {severity}.",
    "report_motivation_zone": "ISO Zone {zone}.",
    # generate_diagnostic_report: baseline comparison
    "report_baseline_absent": (
        "No healthy baseline was supplied for this machine, so the readings "
        "below are absolute rather than relative. Whether this condition is "
        "new, stable, or worsening cannot be determined from a single "
        "acquisition."
    ),
    "report_baseline_absent_remedy": (
        "To compare RMS velocity, re-run the diagnosis with a baseline signal id from "
        "the same measurement point under the same declared conditions, in a "
        "known-good state. Both recordings need the same declared unit and a severity "
        "result. To judge a change over time, use assess_asset_change, which compares "
        "a measurement point with several reference measurements and needs a declared "
        "unit on every recording."
    ),
    "report_baseline_refused": (
        "Baseline comparison was refused: {reason} A delta between "
        "measurements taken under different conditions would look like a "
        "change in machine condition."
    ),
    "report_baseline_refused_remedy": (
        "Supply a baseline acquired from the same measurement point under the "
        "same declared conditions."
    ),
    "report_baseline_unit_mismatch": (
        "the signal declares its unit as '{signal_unit}' while the baseline "
        "declares '{baseline_unit}'."
    ),
    "report_baseline_bearing_mismatch": (
        "the signal was analysed against bearing '{signal_bearing}' and the "
        "baseline against '{baseline_bearing}'."
    ),
    "report_baseline_nothing_compared": (
        "A baseline was supplied ({baseline_id}), but no indicator could be "
        "compared: the two diagnoses share no severity or anomaly-model result. "
        "Bearing lines are not compared here. Whether this condition is new, stable, "
        "or worsening cannot be determined."
    ),
    "report_baseline_nothing_compared_remedy": (
        "Ensure both signals declare their unit so the severity block is assessed "
        "rather than refused."
    ),
    "report_baseline_unchanged": (
        "Compared with baseline {baseline_id}: no measurable difference in any "
        "compared indicator. Bearing lines are not compared here. One pair of "
        "recordings does not show whether the condition is stable or changing; "
        "assess_asset_change compares a measurement point with several reference "
        "measurements."
    ),
    "report_baseline_moved": (
        "Compared with baseline {baseline_id}: {moved} of {total} indicators differ. "
        "{headline} Bearing lines are not compared here. One pair of recordings does "
        "not show a change in condition, because two recordings of the same bearing in "
        "good condition differ too; assess_asset_change compares a measurement point "
        "with several reference measurements."
    ),
    "report_baseline_anomaly_not_compared": (
        "The anomaly model gave no verdict for the baseline, so the share of anomalous "
        "segments was not compared. Reason, for the baseline signal: {reason}. To "
        "compare it, supply a baseline that the model can score."
    ),
    "report_baseline_unchanged_partial": (
        "Compared with baseline {baseline_id}: no measurable change in the indicators "
        "that were compared. Bearing lines are not compared here. Whether this "
        "condition is new, stable, or worsening cannot be determined."
    ),
    "report_delta_rms_unchanged": (
        "RMS velocity is unchanged against baseline ({now:.2f} mm/s, was "
        "{then:.2f} mm/s)."
    ),
    "report_delta_rms_moved": (
        "RMS velocity is {delta:.2f} mm/s {direction} than baseline ({now:.2f} "
        "mm/s, was {then:.2f} mm/s)."
    ),
    "report_delta_anomaly_unchanged": (
        "The share of anomalous segments is unchanged against baseline "
        "({now:.0f}%, was {then:.0f}%) — a difference of under one percentage "
        "point."
    ),
    "report_delta_anomaly_moved": (
        "The share of anomalous segments is {delta:.0f} percentage points "
        "{direction} than baseline ({now:.0f}%, was {then:.0f}%)."
    ),
}


def shown_rate(rate: float) -> Decimal:
    """A sampling rate for a ``:g`` field of a refusal, with every digit the
    exact comparison of rates reads: 10000.004 Hz never prints as 10000 Hz.
    A whole rate below one million prints as plain ``:g`` prints it."""
    rate = float(rate)
    return Decimal(int(rate)) if rate.is_integer() else Decimal(repr(rate))


def rates_text(rates: list[float]) -> str:
    """Rates as a refusal names them: "A Hz", "A Hz and B Hz", "A Hz, B Hz and C Hz"."""
    parts = [f"{shown_rate(rate):g} Hz" for rate in rates]
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]
