"""
Pydantic models for structured MCP tool outputs.

These models define the data contracts for all MCP tool responses,
ensuring consistent and well-documented return types.
"""

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, model_serializer, model_validator


class SpectralPeak(BaseModel):
    """A single peak in the frequency spectrum."""

    frequency_hz: float = Field(description="Peak frequency in Hz")
    magnitude: float = Field(description="Peak magnitude (linear)")
    magnitude_db: float = Field(
        description=(
            "Peak level in dB relative to the tool's reference: the strongest "
            "listed peak in analyze_fft, the largest value of the spectrum in "
            "analyze_envelope and compute_power_spectral_density"
        )
    )
    note: str = Field(
        default="",
        description=(
            "Text about the peak. In analyze_fft and analyze_envelope: the "
            "amplitude of the line in the unit of the signal and its "
            "frequency, or what limits that reading. Empty in "
            "compute_power_spectral_density"
        ),
    )
    amplitude: Optional[float] = Field(
        default=None,
        description=(
            "Amplitude of the spectral line in the unit of the signal (see "
            "amplitude_unit of the result), the number the note states: in "
            "analyze_fft the amplitude of the sine, in analyze_envelope the "
            "amplitude of that oscillation of the envelope. For a stationary line "
            "it is the same for any record length, and it does not depend on where "
            "the line falls between two frequency bins; magnitude is the value of "
            "the peak bin on the tool's own scale, which in analyze_envelope grows "
            "with the number of samples. With amplitude_reading `interpolated` it "
            "is interpolated between frequency bins; with `lower_bound` it is the "
            "largest bin corrected for the window gain, which for a single line can "
            "be up to 18 % below the line in analyze_fft and 15 % in "
            "analyze_envelope. "
            "None when the peak is not read as a line of its own "
            "(amplitude_reading `unresolved` or `sidelobe`) and in "
            "compute_power_spectral_density"
        ),
    )
    interpolated_frequency_hz: Optional[float] = Field(
        default=None,
        description=(
            "Frequency of the line (Hz), interpolated between frequency bins. "
            "None unless amplitude_reading is `interpolated`: frequency_hz is "
            "the frequency of the peak bin"
        ),
    )
    amplitude_reading: Optional[
        Literal["interpolated", "lower_bound", "unresolved", "sidelobe"]
    ] = Field(
        default=None,
        description=(
            "How the peak was read as a line. `interpolated`: amplitude and "
            "interpolated_frequency_hz estimate the line. The note can add that the "
            "sidelobes of a stronger line put up to a stated amount in these bins; "
            "that bound has no typed field, so read the note before comparing a "
            "weak peak. `lower_bound`: the estimate does not hold (the note says "
            "why) and amplitude is the largest bin corrected for the window gain, "
            "for a single line a lower bound. `unresolved`: the peak is within "
            "two bins of a stronger line and includes part of it; no amplitude. "
            "`sidelobe`: the peak is within the window sidelobes of a stronger "
            "line and is not a separate line; no amplitude. None in "
            "compute_power_spectral_density"
        ),
    )


class FFTResult(BaseModel):
    """FFT analysis result — compact summary (top peaks + stats, no full arrays).

    Full-length arrays are never returned to the LLM to avoid context overflow.
    Use generate_fft_report() for visual inspection."""

    top_peaks: list[SpectralPeak] = Field(
        description=(
            "Up to 20 spectral lines of the analyzed range (local maxima), "
            "sorted by frequency"
        )
    )
    peak_frequency: float = Field(description="Dominant peak frequency (Hz)")
    peak_magnitude: float = Field(description="Dominant peak magnitude")
    rms_spectral: float = Field(description="RMS of the magnitude spectrum")
    total_bins: int = Field(description="Total number of FFT bins computed")
    freq_range_hz: list[float] = Field(
        description="[min_freq, max_freq] of the spectrum"
    )
    sampling_rate: float = Field(description="Sampling frequency (Hz)")
    num_samples: int = Field(description="Number of analyzed samples")
    frequency_resolution: float = Field(description="Frequency resolution (Hz)")
    amplitude_unit: Optional[str] = Field(
        default=None,
        description=(
            "Unit of each peak's amplitude: the declared unit of the signal ('g', "
            "'m/s2', 'mm/s' or 'm/s'). None when no unit is declared: the "
            "amplitudes are then in the stored signal's own numbers"
        ),
    )


class EnvelopeResult(BaseModel):
    """Unified envelope-spectrum analysis result (U9 merge).

    Compact summary: top peaks + the band ACTUALLY used — no full arrays.
    The envelope FFT is computed after mean subtraction + Hann window
    (audit 2.8 fix), so low-frequency (FTF-zone) peaks are not buried by
    DC leakage.
    """

    signal_id: str = Field(description="Signal identifier used")
    num_samples: int = Field(description="Number of samples analyzed (envelope length)")
    sampling_rate: float = Field(description="Sampling rate (Hz)")
    filter_band: tuple[float, float] = Field(
        description="Bandpass filter band (Hz) actually used — echoed from the request"
    )
    top_peaks: list[SpectralPeak] = Field(
        description="Top peaks in the envelope spectrum, sorted by frequency"
    )
    diagnosis: str = Field(
        description=(
            "Peak listing and comparison guidance. No reference bearing "
            "frequencies are assumed — compare against frequencies computed "
            "for the actual bearing and shaft speed."
        )
    )
    amplitude_unit: Optional[str] = Field(
        default=None,
        description=(
            "Unit of each peak's amplitude: the declared unit of the signal ('g', "
            "'m/s2', 'mm/s' or 'm/s'). None when no unit is declared: the "
            "amplitudes are then in the stored signal's own numbers"
        ),
    )


class StatisticalResult(BaseModel):
    """Statistical analysis result of the signal.

    Values are in the signal's native unit. The unit is reported only when
    DECLARED (companion ``_metadata.json`` or ``load_signal(signal_unit=...)``)
    — it is never guessed from signal amplitude.
    """

    rms: float = Field(description="Root Mean Square (effective value)")
    peak_to_peak: float = Field(description="Peak-to-peak value")
    peak: float = Field(description="Peak value")
    crest_factor: float = Field(description="Crest Factor (Peak/RMS)")
    kurtosis: float = Field(description="Kurtosis (measure of impulsiveness)")
    skewness: float = Field(description="Skewness (asymmetry)")
    mean: float = Field(description="Mean value")
    std_dev: float = Field(description="Standard deviation")
    signal_unit: Optional[str] = Field(
        None,
        description=(
            "Declared signal unit ('g', 'm/s2', 'mm/s', 'm/s') from companion "
            "metadata — never guessed from amplitude. None when not declared."
        ),
    )
    unit_note: str = Field(
        description="Unit declaration status and how to declare the unit for ISO severity assessment"
    )


class FeatureExtractionResult(BaseModel):
    """Result of time-domain feature extraction from signal segments."""

    num_segments: int = Field(description="Number of segments extracted")
    segment_length_samples: int = Field(description="Samples per segment")
    segment_duration_s: float = Field(description="Duration of each segment in seconds")
    overlap_ratio: float = Field(description="Overlap ratio between segments")
    features_shape: list[int] = Field(
        description="Shape of feature matrix [num_segments, num_features]"
    )
    feature_names: list[str] = Field(description="Names of extracted features")
    features_preview: list[dict[str, float]] = Field(
        description="First 5 segments features (preview)"
    )


class AnomalyModelResult(BaseModel):
    """Result of anomaly detection model training."""

    model_name: str = Field(
        description=(
            "Name under which the model was saved — pass this to "
            "predict_anomalies(model_name=...)"
        )
    )
    model_type: str = Field(
        description="Type of model: 'OneClassSVM' or 'LocalOutlierFactor'"
    )
    num_training_samples: int = Field(
        description="Number of healthy samples used for training"
    )
    num_features_original: int = Field(description="Number of original features")
    num_features_pca: int = Field(
        description="Number of PCA components (features after dimensionality reduction)"
    )
    variance_explained: float = Field(
        description="Cumulative variance explained by PCA components"
    )
    model_params: dict[str, Any] = Field(description="Best model hyperparameters")
    model_path: str = Field(description="Path to saved model file (.pkl)")
    scaler_path: str = Field(description="Path to saved scaler file (.pkl)")
    pca_path: str = Field(description="Path to saved PCA file (.pkl)")
    validation_accuracy: Optional[float] = Field(
        None, description="Overall balanced accuracy on healthy + fault validation data"
    )
    validation_details: Optional[str] = Field(
        None, description="Validation details with healthy and fault metrics"
    )
    validation_metrics: Optional[dict[str, Any]] = Field(
        None,
        description="Detailed validation metrics (healthy/fault accuracy breakdown)",
    )


class AnomalyPredictionResult(BaseModel):
    """Result of anomaly detection prediction on new data.

    Bounded output by design: counts, score percentiles, and the worst
    segments only — never per-segment arrays (a 6M-sample signal would
    dump tens of thousands of entries into the chat context).
    """

    model_name: str = Field(description="Name of the trained model used")
    num_segments: int = Field(description="Number of segments analyzed")
    anomaly_count: int = Field(description="Number of anomalies detected")
    anomaly_ratio: float = Field(description="Ratio of anomalies (0-1)")
    segment_duration_s: float = Field(
        description="Segment length in seconds (from the model's training metadata)"
    )
    score_percentiles: Optional[dict[str, float]] = Field(
        None,
        description=(
            "Percentiles (p5/p25/p50/p75/p95) of the model decision scores; "
            "negative = anomalous side. None when the model exposes no "
            "decision_function."
        ),
    )
    worst_segments: list[dict[str, float]] = Field(
        default=[],
        description=(
            "Up to 10 most anomalous segments, each with segment_index, "
            "start_time_s, and score (when available) — enough to locate the "
            "worst regions without dumping per-segment arrays."
        ),
    )
    overall_health: str = Field(
        description=(
            "A label of anomaly_ratio, the share of segments outside the pattern the "
            "model learned: 'Healthy' below 0.1, 'Suspicious' below 0.3, 'Faulty' "
            "from 0.3. The cut-offs are fixed, not calibrated to this model. The "
            "label does not identify a fault: a sound machine can get 'Suspicious' or "
            "'Faulty' too, for example after a change of speed, load or sensor "
            "mounting, or with a model trained on another machine. 'Healthy' does not "
            "show that the machine is free of faults."
        )
    )
    library_version_differences: Optional[dict[str, dict[str, str]]] = Field(
        None,
        description=(
            "Libraries whose installed version differs from the version the model was "
            'trained with, as {library: {"trained": version, "installed": '
            "version}}; None when every version matches. A difference does not stop "
            "the prediction; retraining under the installed versions removes it."
        ),
    )


# ============================================================================
# Phase 1 Models — Signal Repository, Spectral, Bearing, ISO, Diagnosis
# ============================================================================


class StoredSignalInfo(BaseModel):
    """Metadata for a signal stored in the SignalRepository."""

    signal_id: str = Field(description="Unique identifier for the stored signal")
    filepath: str = Field(
        description=(
            "Original file path. For a signal created by import_signal_file it "
            "reads 'import <first 12 characters of the import_id> column "
            "<index>': the file's own name and folders are file text, shown "
            "only by get_signal_imports"
        )
    )
    load_timestamp: str = Field(description="ISO 8601 timestamp when signal was loaded")
    shape: list[int] = Field(description="Shape of the signal array")
    num_samples: int = Field(description="Number of samples")
    sampling_rate: Optional[float] = Field(
        None, gt=0, description="Sampling rate in Hz (must be positive when set)"
    )
    duration_s: Optional[float] = Field(None, description="Duration in seconds")
    size_bytes: int = Field(description="Approximate memory size in bytes")
    signal_unit: Optional[Literal["g", "m/s2", "mm/s", "m/s"]] = Field(
        None,
        description=(
            "DECLARED signal unit — from load_signal(signal_unit=...) or the "
            "companion _metadata.json ('signal_unit' field). Never guessed. "
            "None means undeclared: ISO severity verdicts will be refused "
            "until the unit is declared."
        ),
    )
    source_metadata: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Complete companion _metadata.json of the source file (rpm/"
            "shaft_speed, reference frequencies, ...). Empty when the file "
            "has no companion metadata."
        ),
    )
    raw_format: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "EFFECTIVE raw-binary decode parameters (sample_format, "
            "byte_order, n_channels, channel_index, header_offset, "
            "scale_factor) after the explicit > companion > default merge — "
            "recorded as provenance so get_signal_info can answer 'how was "
            "this file decoded'. None for self-describing formats."
        ),
    )
    measurement: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "Normalized measurement identity declared in the companion's "
            '"measurement" object: asset_id, measurement_point_id, '
            "acquired_at (ISO 8601 normalized to UTC), timezone_declared, "
            "timestamp_suspect, rpm, load, operating_state, sensor_id, "
            "direction, declared_by, measurement_id (first 16 hex of the "
            "SHA-256 of the file bytes plus the channel index), "
            "channel_index, content_sha256 (full digest of the file bytes) "
            "and size_bytes (file size). This block is AUTHORITATIVE over "
            "the verbatim object kept in source_metadata. None when the "
            "companion declares no measurement object (the file behaves "
            "exactly as before). The value RETURNED BY load_signal carries, "
            "in addition, the outcome of the asset-ledger registration: "
            "ledger_status ('recorded' | 'already_recorded' | 'superseded' "
            "| 'not_recorded'), reason (None, or why the status or the "
            "snapshot is not nominal), changed (keys that differ from the "
            "previous declaration of the same measurement, 'location' when "
            "the file moved), reattributed_from (asset the measurement was "
            "recorded under by mistake, or None), declaration_version, "
            "snapshot_status ('complete' | 'partial' | 'failed' | "
            "'skipped'), snapshot_id, processing_id (the snapshot lineage), "
            "comparability ({grade, qualifications} against the current "
            "declaration of the measurement point, informational, never "
            "stored) and missing ({block: {reason, remedy}} of the snapshot "
            "blocks the declared context could not support). "
            "get_signal_info and list_signals show the identity only."
        ),
    )
    companion_warning: Optional[str] = Field(
        None,
        description=(
            "Set when a companion _metadata.json exists but could not be used "
            "(not valid JSON, or not a JSON object): names the file and the "
            "case, and the signal was loaded exactly as if it had no "
            "companion. None when the companion was read fine or is absent."
        ),
    )
    import_provenance: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "Set only for a signal created by import_signal_file: the "
            "import_id, the physical column and its 1-based position, the "
            "column label and file name as escaped file text, the time-base "
            "source, the scaling, the samples digest, the decoder contract, "
            "the confirmation channel, per configured value its basis "
            "(caller_asserted is true when the bases arrived as MCP tool "
            "arguments: they record what the caller claimed, never who the "
            "caller is), and the result of the check for rows left out of the "
            "data range: partial_acquisition (true when rows that could be part "
            "of the acquisition are left out as the user acknowledged, false "
            "when the check found none) and excluded_rows (each block's "
            "first_line, last_line and rows). Both keys are absent for a signal "
            "imported before that check existed, which says nothing about rows "
            "left out. None for every other load."
        ),
    )


class PSDResult(BaseModel):
    """Power Spectral Density (Welch method) result."""

    signal_id: str = Field(description="Signal identifier used")
    num_samples: int = Field(description="Number of samples analyzed")
    sampling_rate: float = Field(description="Sampling rate (Hz)")
    nperseg: int = Field(
        description=(
            "Samples per segment actually used: the requested nperseg, reduced "
            "to the number of samples when larger"
        )
    )
    noverlap: int = Field(
        description=(
            "Overlap between segments actually used, in samples: the requested "
            "noverlap, or half the segment when the request is not smaller than "
            "the segment"
        )
    )
    window: str = Field(description="Window function used")
    top_peaks: list[SpectralPeak] = Field(description="Top spectral peaks by power")
    total_power: float = Field(description="Total integrated power")
    freq_range_hz: list[float] = Field(description="[min_freq, max_freq]")
    frequency_resolution: float = Field(description="Frequency resolution (Hz)")


# One entry of STFTResult.energy_per_band, as compute_stft_spectrogram builds it
# (src/signal_processing/spectral.py): a text band label and a number. No
# docstring or field descriptions yet: pydantic would publish them in the tool's
# outputSchema, and that wording is reviewed separately.
class STFTBandEnergy(BaseModel):
    band: str
    energy: float


class STFTResult(BaseModel):
    """STFT Spectrogram result — summary only, no full 2D arrays."""

    signal_id: str = Field(description="Signal identifier used")
    num_samples: int = Field(description="Number of samples analyzed")
    sampling_rate: float = Field(description="Sampling rate (Hz)")
    nperseg: int = Field(
        description=(
            "Samples per segment actually used: the requested nperseg, reduced "
            "to the number of samples when larger"
        )
    )
    noverlap: int = Field(
        description=(
            "Overlap between segments actually used, in samples: the requested "
            "noverlap, or half the segment when the request is not smaller than "
            "the segment"
        )
    )
    window: str = Field(description="Window function used")
    num_time_bins: int = Field(description="Number of time bins")
    num_freq_bins: int = Field(description="Number of frequency bins")
    freq_range_hz: list[float] = Field(description="[min_freq, max_freq]")
    time_range_s: list[float] = Field(description="[start_time, end_time]")
    max_power_freq_hz: float = Field(description="Frequency with maximum power")
    max_power_time_s: float = Field(description="Time of maximum power")
    energy_per_band: list[STFTBandEnergy] = Field(
        description="Energy in predefined frequency bands"
    )


#: Closed vocabularies of the bearing evidence layer.
BearingEvidenceState = Literal[
    "not_testable", "absent", "unconfirmed", "shared", "supported"
]
BearingEvidenceStateReason = Literal[
    "search_window_too_narrow",
    "noise_floor_not_estimable",
    "outside_usable_envelope_band",
    "above_frequency_range",
    "no_significant_line",
    "line_at_shaft_order",
    "line_shared",
    "no_corroboration",
    "rolling_element_line_present",
    "corroborated",
]
BearingCheckOutcomeName = Literal[
    "no_indication", "inconclusive", "indicated", "several_types"
]
BearingClaimLevel = Literal["withheld", "qualified", "single_spectrum_evidence"]
BearingClaimCondition = Literal[
    "generated_without_noise",
    "several_types",
    "single_record",
    "cage_comb_not_excluded",
    "inner_race_sideband_not_excluded",
    "shaft_tests_not_run",
    "rolling_element_held_back",
    "inconclusive",
    "nothing_testable",
    "no_indication",
]
BearingClaimLimitation = Literal["sideband_only_corroboration", "cage_not_declared"]

#: Closes the description of the evidence summary's outcome texts.
_BEFORE_CLAIM = (
    " It describes the evidence outcome before the claim: do not relay it to name a "
    "fault type or a single element; overall_assessment states what the claim allows."
)


class BearingLineTest(BaseModel):
    """How the line of one hypothesis was tested against the noise floor."""

    search_bins: int = Field(description="Frequency bins searched for the line (M)")
    reference_bins: int = Field(
        description="Reference bins on both sides of the search window (N)"
    )
    reference_rank: int = Field(
        description="Rank k of the reference power taken as the noise floor (the median rank)"
    )
    false_alarm_probability: float = Field(
        description=(
            "Nominal false-alarm budget allocated to this line's test over all its "
            "search bins together: the check's budget split evenly over the "
            "hypotheses it could test. It is not a measured probability for this "
            "record. The per-bin value is this divided by search_bins."
        )
    )


class BearingCorroboratingLine(BaseModel):
    """One further line the kinematics of a detected line predict."""

    kind: Literal["harmonic", "sideband", "subharmonic"] = Field(
        description=(
            "harmonic of the detected line; sideband at the shaft rate (inner "
            "race) or the cage rate (rolling element); subharmonic, the 1 x BSF "
            "line of the rolling element"
        )
    )
    harmonic: Optional[int] = Field(
        None, description="Harmonic number for a harmonic; None otherwise"
    )
    expected_hz: float = Field(
        description="Centre of the search window, anchored at the detected line (Hz)"
    )
    peak_hz: Optional[float] = Field(
        None,
        description="Strongest bin in the window (Hz); None when the window could not be tested",
    )
    level_db: Optional[float] = Field(
        None, description="Power of that bin over the local noise floor (dB)"
    )
    threshold_db: Optional[float] = Field(
        None, description="Level the line had to exceed (dB over the noise floor)"
    )
    significant: bool = Field(
        description="Whether the line is a local maximum above its threshold"
    )
    counted: bool = Field(
        description=(
            "Whether the line counts as corroboration: significant, not at a "
            "shaft order, not shared with another hypothesis and not excluded "
            "by an aggregate rule"
        )
    )
    excluded_by: Optional[Literal["shaft_order", "shared", "aggregate_rule"]] = Field(
        None,
        description=(
            "Why a significant line is not counted, if it is not. aggregate_rule "
            "occurs only under the experimental controlled_union_v1 rule, when "
            "that rule does not corroborate the check"
        ),
    )
    untestable_reason: Optional[
        Literal[
            "search_window_too_narrow",
            "noise_floor_not_estimable",
            "outside_usable_envelope_band",
            "above_frequency_range",
        ]
    ] = Field(
        None, description="Why the line could not be tested; None when it was tested"
    )


class BearingAggregateCorroboration(BaseModel):
    """The decision of the experimental controlled_union_v1 corroboration rule.

    Recorded apart from the lines: a line it pools is not thereby counted.
    Lines of one spectrum are correlated, not independent evidence.
    """

    rule: Literal["controlled_union_v1"] = Field(
        description="The experimental rule that decided this check"
    )
    eligible_lines: int = Field(
        description="Further lines testable, at no shaft order and not shared"
    )
    pooled_lines: int = Field(
        description="Eligible lines that are local maxima, tested together"
    )
    pooled_members: list[int] = Field(
        description="Positions of the pooled lines in the check's corroboration list"
    )
    pooled_kinds: list[str] = Field(description="Kinds of the pooled lines")
    budget: Optional[float] = Field(
        None,
        description=(
            "Nominal budget of the rule over the eligible lines; None without an "
            "eligible line"
        ),
    )
    combined_p_value: Optional[float] = Field(
        None,
        description=(
            "Fisher combination of the pooled lines; None without a pooled line. "
            "It assumes independent lines, so it is not a calibrated probability"
        ),
    )
    combined_level: Optional[float] = Field(
        None, description="Level the combined test had to reach"
    )
    single_line_level: Optional[float] = Field(
        None, description="Level a pooled line had to reach on its own"
    )
    single_lines: int = Field(
        description="Pooled lines that reached single_line_level on their own"
    )
    corroborated: bool = Field(description="Whether the rule corroborates the check")
    basis: Optional[Literal["single_line", "combined"]] = Field(
        None,
        description=(
            "Which of the rule's two tests corroborated it, if one did. With "
            "'combined' and no line counted, the check's evidence_strength is 'low'"
        ),
    )


class BearingCandidate(BaseModel):
    """A hypothesis with a significant line of its own and at least one counted
    corroborating line, or, under the experimental controlled_union_v1 rule
    only, further lines that rule's combined test accepts.

    A significant corroborating line that is shared with another hypothesis or
    lies at a shaft order is not counted and does not make a candidate.
    Evidence in one envelope spectrum, not a confirmed fault.
    """

    fault_type: str = Field(description="Checked label")
    fault_type_canonical: Optional[
        Literal["outer_race", "inner_race", "ball", "cage"]
    ] = Field(None, description="Canonical fault type (None for arbitrary labels)")
    line_frequency_hz: float = Field(description="Frequency of the line tested (Hz)")
    line_peak_hz: float = Field(description="Frequency of the detected line (Hz)")
    level_db: float = Field(
        description="Power of the detected line over the local noise floor (dB)"
    )


class BearingEvidencePolicy(BaseModel):
    """The statistical policy behind the evidence fields, with its assumptions."""

    method: str = Field(description="Name of the line test")
    version: int = Field(description="Version of the evidence policy")
    false_alarm_probability_per_check: float = Field(
        description=(
            "Nominal family-wise false-alarm budget of one complete check, "
            "allocated over its tested hypotheses and their search bins by "
            "Bonferroni. Under the assumptions listed, the probability that the "
            "check finds a significant line at a tested frequency in a record with "
            "no periodic content there is at most this budget; the realized "
            "probability is not asserted to equal it. It is not the false-alarm "
            "rate or the specificity of the system, not the probability of an "
            "indicated outcome, and it applies to one check, not to repeated "
            "checks of one machine."
        )
    )
    false_alarm_probability_meaning: str = Field(
        description="What the per-check budget means, and what it does not"
    )
    false_alarm_probability_per_corroborating_line: float = Field(
        description=(
            "Nominal false-alarm budget of each corroborating line, allocated over "
            "the bins of its window by Bonferroni"
        )
    )
    search_window_pct: float = Field(
        description="Half-width of each fundamental search window (% of its frequency)"
    )
    harmonics_tested: int = Field(
        description=(
            "Number of harmonics tested above each detected line, starting at 2x "
            "(3 means 2x, 3x and 4x)"
        )
    )
    min_search_bins: int = Field(
        description="Fewest bins a search window needs to be testable"
    )
    min_reference_bins: int = Field(
        description="Fewest reference bins the noise floor needs"
    )
    reference_width_fraction: float = Field(
        description="Reference width on each side, as a fraction of the line frequency"
    )
    min_reference_bins_per_side: int = Field(
        description="Least reference width on each side (bins), where the spectrum allows"
    )
    guard_bins: int = Field(
        description="Bins left out between a search window and its reference"
    )
    usable_band_fraction: float = Field(
        description=(
            "Lines and reference bins are used only below this fraction of the "
            "envelope band width (band high minus band low), which bounds the line "
            "frequencies the envelope can carry"
        )
    )
    lowest_reference_bin: int = Field(
        description=(
            "Reference bins start this many bins above 0 Hz, above the leakage of "
            "the removed envelope mean"
        )
    )
    narrow_window_fraction: float = Field(
        description=(
            "Half-width of corroborating and shaft-order windows as a fraction "
            "of their frequency"
        )
    )
    min_narrow_window_bins: int = Field(
        description="Least half-width of corroborating and shaft-order windows (bins)"
    )
    assumptions: list[str] = Field(
        description="Statistical assumptions the nominal budgets rest on"
    )
    exclusions: list[str] = Field(description="What the nominal budgets do not cover")
    corroboration_rule: Optional[Literal["controlled_union_v1"]] = Field(
        None,
        description=(
            "The experimental corroboration rule this check ran with; None for "
            "the released rule. Results of different rules are not comparable"
        ),
    )


class BearingClaim(BaseModel):
    """What the bearing check may state from its significance-tested evidence.

    Derived from outcome, the per-check states, the declared frequencies and
    whether a shaft speed was available; it never changes them.
    most_likely_fault, most_likely_fault_canonical and overall_assessment
    follow it.
    """

    level: BearingClaimLevel = Field(
        description=(
            "withheld (no fault type is named; the statement says why the record "
            "supports none), qualified (the evidence and every competing "
            "explanation the result cannot exclude are named, no single type is "
            "singled out, and it is not a confirmed fault) or "
            "single_spectrum_evidence (the envelope evidence of this single spectrum is "
            "consistent with one type; not produced from claim policy 3, 4 under "
            "controlled_union_v1, where a single-record indication is qualified with "
            "single_record). Both rest on the assumption that the "
            "record's background is random measurement noise, which one "
            "acquisition does not verify. A fourth level, "
            "supported_claim, is reserved for evidence independent of one "
            "spectrum and is never produced by this check."
        )
    )
    conditions: list[BearingClaimCondition] = Field(
        default_factory=list,
        description=(
            "Why the claim is qualified or withheld; empty for "
            "single_spectrum_evidence. generated_without_noise (the signal's own "
            "companion metadata declares a generated signal with noise_level 0, "
            "outside the line test's model; withheld whatever the outcome), "
            "several_types (outcome several_types), single_record (an indicated line "
            "with no other condition: one spectrum cannot tell a defect at that "
            "frequency from another periodic source, so no single fault type is named), "
            "cage_comb_not_excluded (the "
            "cage line was not testable and a multiple of the declared cage "
            "frequency lies in the indicated line's search window), "
            "inner_race_sideband_not_excluded (outer race indicated, the "
            "inner-race line stands above the floor, and the declared BPFI minus "
            "twice the shaft rate lies in the outer-race search window), "
            "shaft_tests_not_run (a check that had no shaft speed available, so "
            "the shaft-order test did not run and an overlap of the bearing lines "
            "the claim names with a shaft harmonic is not excluded: an indicated "
            "bearing type, or beside several_types or rolling_element_held_back, "
            "whose reason it keeps; for an outer-race indication beside an "
            "inner-race line above the floor, the inner-race sideband relation "
            "could not be tested either; never for labels outside the bearing "
            "vocabulary alone), "
            "rolling_element_held_back (a cage held back "
            "because the rolling-element line stands above the floor), "
            "inconclusive, nothing_testable, no_indication (the outcome itself). "
            "The window conditions and shaft_tests_not_run qualify the claim "
            "only: outcome, candidates and states stay as tested."
        ),
    )
    limitations: list[BearingClaimLimitation] = Field(
        default_factory=list,
        description=(
            "Stated with a qualified single_record claim without changing it: "
            "sideband_only_corroboration (an inner race whose only counted "
            "corroborating lines are shaft-rate sidebands, which shaft-rate "
            "modulation of the background can also produce), cage_not_declared "
            "(no cage frequency was declared, so cage-rate lines were not "
            "assessed as an explanation)"
        ),
    )
    acquisition_eligibility: Literal["known_inapplicable", "unknown"] = Field(
        description=(
            "known_inapplicable only when the signal's own companion metadata "
            "declares a generated signal (a generator key) with a numeric "
            "noise_level of 0; unknown otherwise, which is not a validation of the "
            "line test's assumptions: no route records what would establish them"
        )
    )
    basis: Literal["significance_tested"] = Field(
        description=(
            "What the claim rests on: the significance-tested lines of one "
            "envelope spectrum"
        )
    )
    policy_version: int = Field(
        description="Version of the rules that map the evidence to a claim"
    )
    condition_evidence: Literal["not_assessed"] = Field(
        "not_assessed",
        description=(
            "What this result says about the bearing's condition. 'not_assessed', the "
            "only value today: the check reports which lines are present, and a "
            "bearing in good condition can show them too. The bearing evidence is "
            "experimental. Other values may be added."
        ),
    )


class BearingFaultCheckResult(BaseModel):
    """Result of checking for a specific expected fault frequency."""

    signal_id: str = Field(description="Signal identifier used")
    bearing_id: Optional[str] = Field(
        None, description="Bearing designation (None for arbitrary-frequency checks)"
    )
    fault_type: str = Field(
        description=(
            "Checked label: BPFO, BPFI, BSF, FTF, or an arbitrary "
            "user-provided label (e.g. 'GMF')"
        )
    )
    fault_type_canonical: Optional[
        Literal["outer_race", "inner_race", "ball", "cage"]
    ] = Field(
        None,
        description=(
            "Canonical fault vocabulary for the standard acronyms "
            "(BPFO=outer_race, BPFI=inner_race, BSF=ball, FTF=cage); "
            "None for arbitrary labels"
        ),
    )
    expected_frequency_hz: float = Field(description="Expected fault frequency")
    detected: bool = Field(
        description=(
            "Whether the line tested (line_frequency_hz) is significant: the "
            "strongest bin of its search window is a local maximum strictly inside "
            "the window and its level over the local noise floor exceeds "
            "threshold_db. True whatever the later state (unconfirmed, shared or "
            "supported): state says whether the line supports this fault type."
            " It is not fault evidence: supports_fault_type says whether this line "
            "supports the fault type. detected is kept for compatibility and is "
            "deprecated as a reading of fault evidence."
        )
    )
    supports_fault_type: bool = Field(
        description=(
            "True only when state is supported: this hypothesis's line has a "
            "counted corroborating line of its own (or, under the experimental "
            "controlled_union_v1 rule only, that rule's combined test accepts its "
            "further lines). It is line evidence on one envelope spectrum, not a "
            "named fault: claim.level decides what may be said about a fault type."
            " A bearing in good condition can have supported lines too."
        )
    )
    detected_frequency_hz: Optional[float] = Field(
        None,
        description=(
            "Frequency of the detected line (Hz), the strongest bin in the search "
            "window of the line tested; None when detected is false"
        ),
    )
    magnitude: Optional[float] = Field(
        None,
        description=(
            "Envelope amplitude of the detected line (the same value as "
            "line_amplitude); None when detected is false. It is the value of one "
            "bin of the windowed envelope spectrum and grows with the record "
            "length: envelope_line_amplitude does not"
        ),
    )
    deviation_pct: Optional[float] = Field(
        None,
        description=(
            "Deviation of detected_frequency_hz from line_frequency_hz, the line "
            "tested (%), not from expected_frequency_hz: for the rolling element "
            "the line tested is twice the ball spin frequency. None when detected "
            "is false"
        ),
    )
    harmonics_detected: list[dict[str, float]] = Field(
        default=[],
        description=(
            "Counted harmonics of the detected line, each near a whole multiple "
            "of detected_frequency_hz (harmonic: the multiple; expected_hz: that "
            "multiple of the detected line; detected_hz; magnitude: envelope "
            "amplitude): significant, a local maximum inside its window, at no "
            "shaft order and not shared with another tested hypothesis. "
            "Sidebands and the 1 x BSF line are listed only in corroboration. "
            "Lines of one spectrum are correlated, not independent evidence."
        ),
    )
    evidence_strength: str = Field(
        description=(
            "Grade of the significance-tested evidence for this hypothesis, from "
            "its state: 'none' (absent or not_testable), 'low' (unconfirmed or "
            "shared, or, under the experimental controlled_union_v1 rule only, "
            "supported by that rule's combined test with no line counted: state "
            "supported, aggregate_corroboration.basis combined), 'moderate' "
            "(supported, one counted corroborating line), 'high' (supported, two "
            "or more). "
            "It counts lines of one envelope spectrum: it does not grade the bearing's "
            "condition, it is not a probability, and it does not confirm a fault."
            " Each grade describes this hypothesis's own line test only and does not "
            "rank one hypothesis against another: in several_types, a higher grade "
            "does not make one type more likely than another."
        )
    )
    state: Optional[BearingEvidenceState] = Field(
        None,
        description=(
            "Significance-tested evidence for this hypothesis on the check's "
            "envelope spectrum: not_testable (the record cannot test its line), "
            "absent (no eligible peak, a local maximum strictly inside the search "
            "window, above threshold_db), "
            "unconfirmed (a line without a counted corroborating line, a line at "
            "a shaft order, or a cage line that a significant rolling-element line "
            "can explain), shared (another tested hypothesis also predicts a "
            "line where this line lies), supported (a significant line of its own with "
            "at least one counted corroborating line its kinematics predict, or, under "
            "the experimental controlled_union_v1 rule only, further lines that rule's "
            "combined test accepts: see aggregate_corroboration; line evidence, not a "
            "named fault). "
            "detected, supports_fault_type and evidence_strength are derived from it."
        ),
    )
    state_reason: Optional[BearingEvidenceStateReason] = Field(
        None, description="Why the hypothesis is in its state"
    )
    line_frequency_hz: Optional[float] = Field(
        None,
        description=(
            "Frequency of the line tested (Hz): the expected frequency, or twice "
            "the ball spin frequency for the rolling element (detected_frequency_hz "
            "and deviation_pct refer to this line)"
        ),
    )
    line_peak_hz: Optional[float] = Field(
        None,
        description=(
            "Strongest bin in the search window of the line tested (Hz), whether "
            "or not it is significant; None when not testable"
        ),
    )
    line_amplitude: Optional[float] = Field(
        None,
        description=(
            "Envelope amplitude at line_peak_hz; None when not testable. "
            "It grows with the record length and the sampling rate: compare it only "
            "between recordings that share both. It is the value of one bin of the "
            "windowed envelope spectrum: envelope_line_amplitude gives the line in "
            "the unit of the signal."
        ),
    )
    level_db: Optional[float] = Field(
        None,
        description=(
            "Power at line_peak_hz over the local noise floor (dB), reported "
            "whether or not the line is significant: compare it with threshold_db. "
            "It can exceed threshold_db while state is absent when the strongest "
            "bin lies on the edge of the search window, where a line outside the "
            "window leaks in. None when not testable. "
            "It also grows with the record length."
        ),
    )
    threshold_db: Optional[float] = Field(
        None,
        description=(
            "Level the line had to exceed (dB over the local noise floor) for its "
            "share of the check's false-alarm budget; None when not testable"
        ),
    )
    line_test: Optional[BearingLineTest] = Field(
        None, description="How the line was tested; None when not testable"
    )
    corroboration: list[BearingCorroboratingLine] = Field(
        default_factory=list,
        description=(
            "Further lines tested for a significant line, anchored at it; empty "
            "when no significant line was found. Lines of one spectrum are "
            "correlated, not independent evidence."
        ),
    )
    aggregate_corroboration: Optional[BearingAggregateCorroboration] = Field(
        None,
        description=(
            "Decision of the experimental controlled_union_v1 rule, for a check "
            "run with it and a significant line; None otherwise"
        ),
    )
    shared_with: list[str] = Field(
        default_factory=list,
        description=(
            "Labels of the other detected hypotheses whose search window, or the "
            "window of a harmonic, sideband or 1 x BSF line they predict, holds "
            "this hypothesis's detected line"
        ),
    )
    envelope_line_amplitude: Optional[float] = Field(
        None,
        description=(
            "Amplitude of the envelope line at line_peak_hz, read on the whole "
            "record, in the unit of the signal (amplitude_unit of the summary): "
            "the amplitude of that oscillation of the envelope. For a stationary "
            "line it does not grow with the record length, unlike magnitude and "
            "line_amplitude; a line whose frequency wanders over the record "
            "(bearing slip, speed drift) reads lower as the record grows. Given "
            "when state is supported, unconfirmed or shared, the states in which "
            "the check read a significant line; None when state is absent or "
            "not_testable. It is the amplitude of one line of one envelope "
            "spectrum: no state, outcome or claim depends on it, no threshold "
            "applies to it, and it does not grade the bearing's condition."
        ),
    )
    envelope_line_reading: Optional[Literal["interpolated", "lower_bound"]] = Field(
        None,
        description=(
            "`interpolated` when envelope_line_amplitude was interpolated between "
            "frequency bins; `lower_bound` when it could not be and the value is "
            "the largest bin corrected for the window gain, which for a single line "
            "can be up to 15 % below the line; None without "
            "envelope_line_amplitude."
        ),
    )
    envelope_modulation_depth: Optional[float] = Field(
        None,
        description=(
            "envelope_line_amplitude divided by the mean of the envelope of the "
            "record, both read on the band-pass filtered record of this check (its "
            "envelope analysis band): a ratio with no unit, which the unit and the "
            "gain of the signal do not change. For an envelope E0 (1 + m cos(2 pi f "
            "t)) with both sidebands inside the band it is the modulation depth m; "
            "with one sideband outside the band it is about half of m. The envelope "
            "of a train of short impacts is not sinusoidal and its lines can exceed "
            "the mean (up to about twice it): a value above 1 is not a depth. The "
            "mean is that of everything the band holds, so noise and other "
            "components in the band lower the value. Given only when "
            "envelope_line_reading is `interpolated`; None in every other case "
            "(state absent or not_testable, or an amplitude that is a lower bound), "
            "never 0 for a value that was not read. A small value is not evidence "
            "that the bearing is healthy and a large value is not evidence of "
            "damage: no state, outcome, claim or recommendation depends on it, no "
            "threshold or level applies to it, and it does not grade the bearing's "
            "condition."
        ),
    )


class BearingGeometry(BaseModel):
    num_balls: int
    ball_diameter_mm: float
    pitch_diameter_mm: float
    contact_angle_deg: float
    provenance: Literal["catalog", "explicit_geometry"]


# The declared-speed block of a bearing summary: the result of
# diagnostics.speed_check.check_declared_speed. Each description is the text of
# that module's FIELD_DESCRIPTIONS, word for word (tests/
# test_bearing_check_speed_block.py compares them); this module imports nothing
# from the package, so the texts are repeated here.
class BearingSpeedCheck(BaseModel):
    status: Literal[
        "consistent", "deviates", "not_observed", "ambiguous", "unconfirmed"
    ] = Field(
        description=(
            "`consistent`, `deviates`, `not_observed`, `ambiguous` or `unconfirmed`: "
            "what this recording's own spectrum says about the declared shaft speed."
        )
    )
    declared_rpm: float = Field(
        description=(
            "The shaft speed this check was given. Every frequency in this result "
            "was computed for it."
        )
    )
    declared_source: Literal["measured", "nominal", "estimated", "not_stated"] = Field(
        description=(
            "How the declared speed was obtained, as stated with the measurement or "
            "the measurement point: `measured`, `nominal`, `estimated` or "
            "`not_stated`. The server never guesses it."
        )
    )
    estimated_rpm: Optional[float] = Field(
        description=(
            "A speed estimated from this recording: the single line found near the "
            "declared shaft frequency that also has a line at twice or three times "
            "its frequency. An estimate supported by spectral evidence, not a "
            "measured speed. Null when no such line was found."
        )
    )
    deviation_pct: Optional[float] = Field(
        description=(
            "The estimate against the declared speed, in percent, signed. Null "
            "without an estimate."
        )
    )
    resolution_pct: float = Field(
        description=(
            "One frequency bin of this recording's spectrum, as a percentage of the "
            "shaft frequency: the finest difference the estimate can show."
        )
    )
    search_tolerance_pct: float = Field(
        description=(
            "Half-width of the search around the declared shaft frequency, in percent."
        )
    )
    confirming_harmonics: list[int] = Field(
        description="Which of 2 and 3 confirmed the line."
    )
    statement: str = Field(description="One sentence that says the above in words.")


# The baseline block of a bearing summary: the result of
# diagnostics.baseline_lines.compare_with_baseline. Each description is the
# text of that module's REASON_FIELD_DESCRIPTIONS, LINE_FIELD_DESCRIPTIONS and
# FIELD_DESCRIPTIONS, word for word (tests/
# test_bearing_check_baseline_block.py compares them); this module imports
# nothing from the package, so the texts are repeated here.
class BearingBaselineReason(BaseModel):
    record: Literal["current", "baseline"] = Field(
        description=(
            "`current`: found on the current record, graded against the baseline or "
            "read over the compared duration; every difference between the two "
            "records is given here, an asset_id or a measurement_point_id that "
            "differs included. `baseline`: something the baseline itself does not "
            "declare, or found on it over the compared duration."
        )
    )
    code: str = Field(
        description=(
            "The code the comparability rules give this reason, or one of "
            "`asset_id_differs`, `measurement_point_id_differs` and "
            "`compared_duration_too_short`."
        )
    )
    detail: str = Field(
        description=(
            "The rules' own text for it, with the values compared; for "
            "`asset_id_differs` and `measurement_point_id_differs`, a sentence that "
            "names the two values stated; for `compared_duration_too_short`, a "
            "sentence that names the duration."
        )
    )


class BearingBaselineLine(BaseModel):
    label: str = Field(
        description=("Label of the tested frequency, as the check names it.")
    )
    status: Literal[
        "line_in_both", "line_only_now", "line_only_in_baseline", "no_line_in_either"
    ] = Field(
        description=(
            "`line_in_both`, `line_only_now`, `line_only_in_baseline` or "
            "`no_line_in_either`. A record has a line when the check's own state for "
            "this label on the compared part of that record is `supported`; in every "
            "other state (`unconfirmed`, `shared`, `absent`, or a line the record "
            "cannot test) it has none here. The status states where a line was read "
            "and nothing about the machine."
        )
    )
    line_frequency_now_hz: float = Field(
        description=(
            "Frequency of the line tested in the current record (Hz), computed for "
            "its own speed: the expected frequency, or twice the ball spin frequency "
            "for the rolling element."
        )
    )
    line_frequency_in_baseline_hz: float = Field(
        description=(
            "Frequency of the line tested in the baseline record (Hz), computed for "
            "the baseline's own speed. On the explicit-frequencies route it is the "
            "frequency given, scaled by the ratio of the two speeds."
        )
    )
    compared_state_now: BearingEvidenceState = Field(
        description=(
            "The check's state for this label on the compared part of the current "
            "record. When the current record is longer than the baseline, that part "
            "is its first compared_duration_s seconds, and this state can differ "
            "from the state in the check's own row, which describes the whole record."
        )
    )
    compared_state_in_baseline: BearingEvidenceState = Field(
        description=(
            "The state the same check gives this label on the compared part of the "
            "baseline record, at the baseline's own speed."
        )
    )
    amplitude_now: Optional[float] = Field(
        description=(
            "Amplitude of the envelope line in the compared part of the current "
            "record, in the unit of that record; null without a line. It does not "
            "grow with the record length, unlike line_amplitude."
        )
    )
    amplitude_in_baseline: Optional[float] = Field(
        description=(
            "Amplitude of the envelope line in the compared part of the baseline "
            "record, in the unit of that record; null without a line."
        )
    )
    reading_now: Optional[Literal["interpolated", "lower_bound"]] = Field(
        description=(
            "`interpolated` when the amplitude was interpolated between frequency "
            "bins; `lower_bound` when it could not be and the value is the largest "
            "bin, which for a single line can be up to 15 % below the line; null "
            "without a line."
        )
    )
    reading_in_baseline: Optional[Literal["interpolated", "lower_bound"]] = Field(
        description=("The same for the baseline record.")
    )
    ratio_db: Optional[float] = Field(
        description=(
            "20 log10 of the current amplitude over the baseline amplitude, both in "
            "the unit of the baseline; null unless both records have a line and both "
            "amplitudes were interpolated. No threshold applies to it. Repeated "
            "recordings of a machine in which nothing has changed also give ratios "
            "that differ from 0 dB."
        )
    )
    statement: str = Field(
        description=("One sentence that restates the numbers of this row.")
    )


class BearingBaselineComparison(BaseModel):
    baseline_signal_id: str = Field(
        description=("The stored signal the current record was compared with.")
    )
    status: Literal["compared", "not_comparable"] = Field(
        description=(
            "`compared` when the two records do not state different asset_id or "
            "measurement_point_id values, the comparability rules of the asset "
            "history grade the current record against the baseline, and the baseline "
            "itself, as comparable, and the compared duration lets the check test at "
            "least one frequency; otherwise `not_comparable`, with the reasons and "
            "with no line, no amplitude and no ratio."
        )
    )
    rpm_now: float = Field(
        description=(
            "The shaft speed of the current record: the rpm this check was given."
        )
    )
    rpm_in_baseline: Optional[float] = Field(
        description=(
            "The shaft speed stored with the baseline record; null when it stores "
            "none. The speed of the current record is never used in its place."
        )
    )
    length_now_s: float = Field(
        description=("Length of the current record, in seconds.")
    )
    length_in_baseline_s: float = Field(
        description=("Length of the baseline record, in seconds.")
    )
    compared_duration_s: Optional[float] = Field(
        description=(
            "The duration both records were read over, in seconds: the length of the "
            "shorter one. Each record is read over its first compared_duration_s "
            "seconds (its compared part), because a line whose frequency wanders "
            "over the record reads lower on a longer record. Null when a different "
            "asset_id or measurement_point_id, or the comparability rules, stopped "
            "the comparison."
        )
    )
    compared_duration_statement: Optional[str] = Field(
        description=(
            "One sentence saying that both records were read over their first "
            "compared_duration_s seconds and which record was shortened to that "
            "duration, given only when their lengths differ; null otherwise."
        )
    )
    unit_now: Optional[str] = Field(
        description=("Declared unit of the current record; null when not declared.")
    )
    unit_in_baseline: Optional[str] = Field(
        description=("Declared unit of the baseline record; null when not declared.")
    )
    amplitude_conversion_factor: Optional[float] = Field(
        description=(
            "Factor from the unit of the current record to the unit of the baseline, "
            "applied to the current amplitude inside each ratio; null when both "
            "records declare the same unit or the records are not comparable."
        )
    )
    reasons: list[BearingBaselineReason] = Field(
        description=(
            "Why the records are not comparable: an asset_id or a "
            "measurement_point_id that the two records state with different values, "
            "every qualification the comparability rules give, in their words, or "
            "that the compared duration is too short for the check. Empty when "
            "compared."
        )
    )
    not_compared: list[str] = Field(
        description=(
            "Declarations that were not compared because one record or both do not "
            "state them (asset_id, measurement_point_id, sensor_id, operating_state, "
            "load). That is not counted as a difference, and nothing here checked "
            "it. With asset_id or measurement_point_id in the list, that both "
            "records come from the same machine, or from the same measurement point, "
            "is the caller's statement only."
        )
    )
    lines: list[BearingBaselineLine] = Field(
        description=(
            "One row per frequency the check tests, in the order of the check. Empty "
            "when the records are not comparable."
        )
    )
    limitation: str = Field(
        description=(
            "What one baseline recording cannot show. The same sentence always."
        )
    )


class BearingFaultsSummary(BaseModel):
    """Summary of all expected-frequency checks for one bearing/machine."""

    signal_id: str = Field(description="Signal identifier used")
    bearing_id: Optional[str] = Field(
        None,
        description=(
            "Bearing designation (catalog route); None for the "
            "explicit-frequencies and explicit-geometry routes"
        ),
    )
    rpm: float = Field(description="Shaft speed (RPM)")
    shaft_frequency_hz: float = Field(description="Shaft frequency (Hz)")
    bearing_frequencies: dict[str, float] = Field(
        description="Expected frequencies checked (Hz), plus shaft_freq_hz"
    )
    fault_checks: list[BearingFaultCheckResult] = Field(
        description="Results for each checked frequency"
    )
    overall_assessment: str = Field(
        description=(
            "One statement derived from claim: at qualified, the evidence, the "
            "competing explanations it cannot exclude and the assumption it rests on "
            "(for single_record, the line, the defect it is consistent with and the "
            "other periodic sources one spectrum cannot tell apart, with no single "
            "fault type named); at withheld, why no fault type is assessed. "
            "single_spectrum_evidence is not produced from claim policy 3 (4 under "
            "controlled_union_v1). It is not a probability and not a confirmation."
        )
    )
    most_likely_fault: Optional[str] = Field(
        None,
        description=(
            "Not set by a check from claim policy 3 (4 under controlled_union_v1): one "
            "record does not single out a fault type. Kept for compatibility."
        ),
    )
    most_likely_fault_canonical: Optional[
        Literal["outer_race", "inner_race", "ball", "cage"]
    ] = Field(
        None,
        description=(
            "Canonical form of most_likely_fault; None when most_likely_fault is "
            "None or its label is outside the bearing vocabulary"
        ),
    )
    source: Optional[str] = Field(
        None,
        description=(
            "Provenance of the expected frequencies: the catalog entry's "
            "source citation (bearing_id route), or a note for "
            "user-provided geometry/frequencies"
        ),
    )
    bearing_geometry: Optional[BearingGeometry] = Field(
        None,
        description=(
            "The bearing geometry the expected frequencies were computed from, and its "
            "provenance: num_balls, ball_diameter_mm, pitch_diameter_mm, "
            "contact_angle_deg and provenance, 'catalog' (the catalog entry's "
            "geometry; its citation is in source) or 'explicit_geometry' (the geometry "
            "given). None for the explicit-frequencies route. The server checked "
            "neither against the machine."
        ),
    )
    outcome: Optional[BearingCheckOutcomeName] = Field(
        None,
        description=(
            "Significance-tested outcome of the check on one envelope spectrum: "
            "indicated (exactly one hypothesis supported in this spectrum: a statement "
            "about lines, not a fault type; claim.level decides what may be said), "
            "several_types (two or more supported, none singled out), "
            "inconclusive (a line without a counted corroborating line, at a "
            "shaft order or shared, a cage line that a significant rolling-element "
            "line can explain, or nothing testable), no_indication (no "
            "eligible peak at a tested frequency satisfies the detection criteria, "
            "which is not proof that no defect exists). most_likely_fault and "
            "overall_assessment derive from claim."
        ),
    )
    outcome_reason: Optional[str] = Field(
        None,
        description=(
            "Why the check reached its outcome, naming every hypothesis the record "
            "could not test." + _BEFORE_CLAIM
        ),
    )
    next_step: Optional[str] = Field(
        None,
        description=(
            "What to do next for this outcome; None when the check suggests no "
            "step (every hypothesis was tested and none stands out), which does "
            "not mean the bearing is free of defects." + _BEFORE_CLAIM
        ),
    )
    candidates: list[BearingCandidate] = Field(
        default_factory=list,
        description=(
            "Supported hypotheses, listed by level over the noise floor; the order does "
            "not rank which type is more likely or more severe. One entry for "
            "indicated, two or more for several_types, empty otherwise. Line evidence: "
            "a single candidate is the only supported hypothesis of this spectrum, not "
            "a fault type singled out by the check."
        ),
    )
    evidence_policy: Optional[BearingEvidencePolicy] = Field(
        None,
        description="Statistical policy and assumptions behind the evidence fields",
    )
    claim: Optional[BearingClaim] = Field(
        None,
        description=(
            "What the check may state from its significance-tested evidence: "
            "level, conditions, limitations and the acquisition eligibility the "
            "signal's own metadata declares. most_likely_fault, "
            "most_likely_fault_canonical and overall_assessment follow it."
        ),
    )
    speed_check: Optional[BearingSpeedCheck] = Field(
        None,
        description=(
            "What this recording's own spectrum says about the declared shaft speed "
            "(rpm). A report only: no other field of this result depends on it, and "
            "every frequency is computed for the declared speed. None when the record "
            "cannot be given to this check."
        ),
    )
    baseline_comparison: Optional[BearingBaselineComparison] = Field(
        None,
        description=(
            "Only with baseline_signal_id: the envelope line at each tested "
            "frequency in this record and in one baseline record of the same "
            "machine, each read at that record's own speed and both over the "
            "duration of the shorter record, as amplitudes in the unit of the "
            "signal and their ratio in dB. Numbers only: no other "
            "field of this result depends on it, no threshold applies, and a "
            "ratio says nothing about why two records differ. Given only when the "
            "two records do not state different machines or measurement points and "
            "the comparability rules of the asset history allow them to be "
            "compared; otherwise it names the reasons. None without "
            "baseline_signal_id."
        ),
    )
    amplitude_unit: Optional[str] = Field(
        None,
        description=(
            "Unit of envelope_line_amplitude in fault_checks: the declared unit of "
            "the signal ('g', 'm/s2', 'mm/s' or 'm/s'). None when no unit is "
            "declared: the amplitudes are then in the stored signal's own numbers."
        ),
    )


class BearingCatalogMiss(BaseModel):
    """Typed 'not in catalog' result for a bearing catalog lookup.

    A missing catalog entry is a legitimate negative outcome, not a tool
    failure — the catalog is intentionally small (verified geometry only),
    so the miss is expressed in the SCHEMA (status + suggestion) instead of
    an ad-hoc dict with an 'error' key. No geometry is ever invented.
    """

    status: Literal["not_found"] = Field(
        "not_found",
        description="Always 'not_found' — discriminates from a catalog hit",
    )
    bearing_id: str = Field(description="The bearing designation that was searched for")
    suggestion: str = Field(
        description="Concrete next step to obtain the bearing geometry"
    )
    catalog_contains: list[str] = Field(
        description="Designations actually present in the verified catalog"
    )


class ISOSeverityRefusal(BaseModel):
    """Structured refusal of an ISO severity verdict.

    Returned in place of a severity assessment when the verdict cannot be
    produced honestly (undeclared signal unit, sampling rate too low for the
    ISO evaluation band, machine out of scope). The refusal is part of the
    SCHEMA — not prose in a log message — so LLM clients cannot lose it.
    """

    status: Literal["refused"] = Field(
        "refused",
        description="Always 'refused' — discriminates from an assessed result",
    )
    signal_id: str = Field(default="", description="Signal identifier used")
    reason: str = Field(description="Why the ISO severity verdict was refused")
    remedy: str = Field(
        description=(
            "Concrete action to obtain a verdict, e.g. re-load with "
            "load_signal(signal_unit=...) or re-acquire at a higher sampling rate"
        )
    )


class VibrationSeverityResult(BaseModel):
    """Unified severity assessment result (U9 merge — ``assess_severity``).

    Zone boundaries from ISO 10816-3:2009 unless user-defined custom
    thresholds were supplied (see ``threshold_provenance``). Covers both
    input routes: a stored signal (``signal_id`` set) or a direct broadband
    RMS velocity reading (``signal_id`` None). Alert fields
    (``alert_level``, ``exceeded_threshold``) are derived from the zone.
    """

    status: Literal["assessed"] = Field(
        "assessed",
        description="Always 'assessed' — discriminates from a refused result",
    )
    signal_id: Optional[str] = Field(
        None,
        description="Signal identifier used (None for a direct rms_velocity_mm_s reading)",
    )
    rms_velocity_mm_s: float = Field(description="RMS velocity in mm/s")
    machine_group: int = Field(
        description="ISO 20816-3 machine group: 1 (large, >300 kW) or 2 (medium, 15-300 kW)"
    )
    support_type: str = Field(description="Support type: 'rigid' or 'flexible'")
    axis: str = Field(
        "not_declared",
        description=(
            "Measurement direction declared by the stored signal's companion "
            "measurement object, as normalized ('horizontal', 'vertical', 'axial', "
            "'x', 'y' or 'z'); 'not_declared' when none is declared or on the "
            "rms_velocity_mm_s route. This field is informational, does not determine "
            "the ISO severity zone, and does not establish whether the zone "
            "thresholds apply to that measurement direction."
        ),
    )
    axis_source: Literal["measurement", "none"] = Field(
        "none",
        description=(
            "Where axis comes from: 'measurement' (the companion's measurement "
            "object) or 'none' (no direction declared, or the rms_velocity_mm_s "
            "route)"
        ),
    )
    zone: str = Field(description="ISO zone: A, B, C, or D")
    zone_description: str = Field(description="Zone description")
    severity_level: str = Field(
        description="Good, Acceptable, Unsatisfactory, or Unacceptable"
    )
    color_code: str = Field(description="green, yellow, orange, or red")
    boundaries: dict[str, float] = Field(
        description="Zone boundaries {AB, BC, CD} in mm/s (ISO or custom)"
    )
    frequency_range: str = Field(
        description="Actual evaluation band used (may be narrower than the ISO nominal 10-1000 Hz when fs limits it); 'not applicable' for direct RMS readings"
    )
    unit_conversion_performed: bool = Field(
        description="Whether acceleration-to-velocity conversion was done"
    )
    original_unit: Optional[str] = Field(
        None, description="Original signal unit before conversion"
    )
    operating_speed_rpm: Optional[float] = Field(
        None,
        description=(
            "Operating speed in RPM that selected the band's lower edge: passed to "
            "the call, else declared with the recording, else the nominal_rpm of "
            "its measurement point. None when no speed was used. For a direct RMS "
            "reading, the rpm passed, which selects no band"
        ),
    )
    operating_speed_source: Optional[
        Literal["measured", "nominal", "estimated", "not_stated"]
    ] = Field(
        None,
        description=(
            "How operating_speed_rpm was obtained, as stated and never guessed: "
            "'nominal' (the measurement point's nominal_rpm, or an import that says "
            "so), 'measured' or 'estimated' (only when an import says so), or "
            "'not_stated' (passed to the call or declared with the recording). None "
            "without a speed and for direct RMS readings"
        ),
    )
    machine_power_kw: Optional[float] = Field(
        None,
        description=(
            "Declared rated machine power in kW, when provided. Values "
            "below 15 kW are refused as out of ISO 20816-3 scope."
        ),
    )
    alert_level: Optional[Literal["none", "warning", "alarm", "danger"]] = Field(
        None,
        description=(
            "Alert level derived from the zone: A=none, B=warning, "
            "C=alarm, D=danger (filled automatically)"
        ),
    )
    exceeded_threshold: Optional[float] = Field(
        None,
        description=(
            "The boundary (mm/s) exceeded by the reading (None in zone A; "
            "filled automatically from zone + boundaries)"
        ),
    )
    threshold_provenance: str = Field(
        description="Provenance of the zone boundary values (ISO edition note, or custom-threshold note)"
    )

    @model_validator(mode="after")
    def _derive_alert_fields(self):
        """Derive alert_level/exceeded_threshold from zone + boundaries."""
        if self.alert_level is None:
            self.alert_level = {
                "A": "none",
                "B": "warning",
                "C": "alarm",
                "D": "danger",
            }.get(self.zone)
        if self.exceeded_threshold is None and self.zone in ("B", "C", "D"):
            self.exceeded_threshold = {
                "B": self.boundaries.get("AB"),
                "C": self.boundaries.get("BC"),
                "D": self.boundaries.get("CD"),
            }[self.zone]
        return self


#: Where one diagnostic parameter of ``diagnose_vibration`` came from: the
#: closed vocabulary of the values of ``DiagnosisResult.parameter_sources``.
DiagnosisParameterSource = Literal[
    "explicit",
    "measurement",
    "point",
    "default",
    "not_supported_fault_orders",
    "none",
    "explicit_geometry",
]


class BearingCheckOutcome(BaseModel):
    """Whether the bearing check of a diagnosis ran, and why not when it did not.

    ``bearing_faults`` is None both when no bearing check was requested and
    when one was requested but could not run; this block tells the two
    apart, so a check that never ran cannot read as a clean one.
    """

    status: Literal["assessed", "not_requested", "not_computed"] = Field(
        description=(
            "'assessed' (the check ran: see bearing_faults), 'not_requested' (no "
            "bearing_id, no geometry and no fault_orders anywhere) or "
            "'not_computed' (a bearing check was requested, by a bearing_id "
            "or by fault_orders declared on the measurement point, but could "
            "not run: see reason_code, reason and remedy). Only 'assessed' "
            "says anything about the bearing."
        )
    )
    reason_code: Optional[
        Literal[
            "not_in_catalog", "envelope_band_unusable", "fault_orders_not_supported"
        ]
    ] = Field(
        None,
        description=(
            "Why the check was not computed (status 'not_computed' only): "
            "'not_in_catalog' (the designation is not in the bearing "
            "catalog), 'envelope_band_unusable' (the sampling rate leaves the "
            "envelope band empty) or 'fault_orders_not_supported' (the "
            "measurement point declares fault_orders, which this tool does "
            "not check)"
        ),
    )
    reason: Optional[str] = Field(
        None,
        description="Why the check was not computed (status 'not_computed' only)",
    )
    remedy: Optional[str] = Field(
        None,
        description="How to check the bearing instead (status 'not_computed' only)",
    )


AssetHistoryClassification = Literal[
    "no_change",
    "isolated_episode",
    "unconfirmed_single_acquisition",
    "persistent_change",
]


class DiagnosisHistoryReference(BaseModel):
    """The reference the asset history compared against, as the ledger gives it."""

    kind: Literal["automatic_window", "declared_baseline"] = Field(
        description=(
            "`declared_baseline`: the measurements somebody declared as the healthy "
            "reference of the point (declare_healthy_baseline). `automatic_window`: "
            "the first comparable acquisitions of the point, which nobody declared "
            "healthy."
        )
    )
    health_declared: bool = Field(
        description=(
            "True only for a declared baseline. When False, the reference shows what "
            "the point looked like in its first comparable acquisitions and nothing "
            "about its condition then: no change means unchanged against those "
            "recordings."
        )
    )
    count: int = Field(description="Acquisitions in the reference.")
    acquired_from: Optional[str] = Field(
        description="acquired_at of the first reference acquisition; null without one."
    )
    acquired_to: Optional[str] = Field(
        description="acquired_at of the last reference acquisition; null without one."
    )
    provisional: bool = Field(
        description=(
            "True when the point has fewer usable acquisitions than the automatic "
            "window asks for plus one, so the reference is every usable acquisition "
            "but the latest."
        )
    )
    statistics_quality: Optional[Literal["relative_only", "provisional", "full"]] = (
        Field(
            description=(
                "The ledger's label for the size of the reference: `relative_only` "
                "(fewer than 6 acquisitions), `provisional` (6 to 9) or `full` (10 or "
                "more); null for an empty reference."
            )
        )
    )


class DiagnosisHistoryLineage(BaseModel):
    """Which stored snapshots the asset history scored, as the ledger gives it."""

    is_current: bool = Field(
        description=(
            "False when the assessment was made on a processing lineage of the "
            "stored snapshots other than the current one. The amplitude indicators "
            "are then classified as recorded and the bearing evidence is not "
            "classified (basis `legacy`)."
        )
    )
    stale_context: int = Field(
        description=(
            "Evaluated acquisitions scored from a snapshot computed under a "
            "previous declaration of the point or the measurement; 0 when every "
            "one was scored under its current declaration."
        )
    )
    covered: int = Field(
        description=(
            "Evaluated acquisitions (the reference plus the later ones) that "
            "stale_context is counted out of."
        )
    )
    algorithm_version: Optional[int] = Field(
        description=(
            "Algorithm version the snapshots of the lineage assessed record; null "
            "when they record none."
        )
    )


class DiagnosisHistoryIndicator(BaseModel):
    """One amplitude indicator of the asset history: the ledger's numbers."""

    name: str = Field(
        description=(
            "`rms`, `peak`, `one_x`, `iso_velocity`, or `envelope_<label>` for the "
            "envelope amplitude at the tested line of a bearing label."
        )
    )
    available: bool = Field(
        description=(
            "False when the ledger could not compare the indicator: it needs a "
            "usable value in every evaluated acquisition. Then the numbers are null "
            "and unavailable_reason, missing_in and evaluated say why."
        )
    )
    unit: Optional[str] = Field(
        description="Unit of the values below; null when not declared or unavailable."
    )
    reference_mean: Optional[float] = Field(
        description="Mean of the reference acquisitions."
    )
    reference_std: Optional[float] = Field(
        description="Standard deviation of the reference acquisitions."
    )
    reference_n: Optional[int] = Field(
        description="Reference acquisitions the mean was taken over."
    )
    band_low: Optional[float] = Field(
        description="Lower edge of the ledger's reference band for this indicator."
    )
    band_high: Optional[float] = Field(
        description="Upper edge of the ledger's reference band for this indicator."
    )
    latest: Optional[float] = Field(
        description=(
            "Value in the latest assessed acquisition of the point, which is the "
            "diagnosed record only when this_record is `latest`."
        )
    )
    classification: Optional[AssetHistoryClassification] = Field(
        description=(
            "The ledger's classification of this indicator against its band. An "
            "`envelope_<label>` indicator is context: it never drives the overall "
            "classification, and an envelope amplitude at a fault frequency is not "
            "bearing evidence on its own."
        )
    )
    unavailable_reason: Optional[str] = Field(
        description=(
            "Why the indicator is unavailable, in the ledger's words; null when it is "
            "available, or when the ledger records no reason."
        )
    )
    missing_in: Optional[int] = Field(
        description=(
            "Evaluated acquisitions without a usable value of an unavailable "
            "indicator; null when it is available."
        )
    )
    evaluated: Optional[int] = Field(
        description=(
            "Evaluated acquisitions (reference plus later ones) missing_in is counted "
            "out of; null when the indicator is available."
        )
    )


class DiagnosisHistoryEnvelopeQuantity(BaseModel):
    """Which stored reading of the envelope one assessment of the asset history
    uses, the same for every acquisition, and the counts behind it."""

    used: Optional[Literal["line_amplitude", "spectrum_bin"]] = Field(
        description=(
            "Which stored reading the `envelope_<label>` indicators and the bearing "
            "evidence of this assessment hold. `line_amplitude`: the amplitude of "
            "the envelope oscillation in the unit of the point, used only when every "
            "evaluated acquisition with bearing labels holds it. `spectrum_bin`: the "
            "largest bin of the envelope spectrum, which grows with the record "
            "length. Null when no evaluated acquisition has bearing labels."
        )
    )
    slots_with_line_amplitude: int = Field(
        description="Evaluated acquisitions that hold the line amplitude."
    )
    slots_with_bearing_labels: int = Field(
        description="Evaluated acquisitions that have bearing labels."
    )
    slots_evaluated: int = Field(
        description="Evaluated acquisitions (reference plus later ones)."
    )
    slots_not_interpolated: Optional[dict[str, int]] = Field(
        description=(
            "Per label, the evaluated acquisitions whose line amplitude was not "
            "interpolated: it is the amplitude of the largest bin, which for a "
            "single line can be up to 15 percent below the line, or the tested "
            "window holds no bin (amplitude 0, no reading). Null unless used is "
            "`line_amplitude`."
        )
    )


class DiagnosisHistoryBearingLine(BaseModel):
    """The ledger's evidence facts for one bearing label, and one word for them."""

    label: str = Field(description="The bearing label, as the ledger names it.")
    basis: Literal["reference_relative", "legacy", "unavailable"] = Field(
        description=(
            "`reference_relative`: classified against the reference band. `legacy`: "
            "recorded by an earlier algorithm version and not classified. "
            "`unavailable`: not classifiable; the criterion says why. Neither legacy "
            "nor unavailable is a negative result."
        )
    )
    classification: Optional[AssetHistoryClassification] = Field(
        description=(
            "The ledger's classification of the label; null unless the basis is "
            "`reference_relative`. `no_change` is not evidence that the bearing is "
            "free of defects, and `persistent_change` is supported bearing evidence "
            "above the reference band in the acquisitions the criterion counts, not "
            "a confirmed fault."
        )
    )
    reference_present: Optional[int] = Field(
        description=(
            "Reference acquisitions in which the snapshots record the line as "
            "supported, out of reference_count; null on the legacy basis."
        )
    )
    reference_tested: Optional[int] = Field(
        description=(
            "Reference acquisitions whose snapshot tested the line, out of "
            "reference_count; null on the legacy basis. A snapshot tested the line "
            "when it holds a bearing block for the label and does not record the "
            "line as not testable. An acquisition that did not test the line says "
            "nothing about it. When it is below reference_count, the line was not "
            "looked for in every reference acquisition."
        )
    )
    reference_count: int = Field(description="Acquisitions in the reference.")
    present_in_last_k: int = Field(
        description=(
            "Of the last k acquisitions, those in which the snapshots record the "
            "line as supported: a raw count, not the classification."
        )
    )
    tested_in_last_k: int = Field(
        description=(
            "Of the last k acquisitions, those whose snapshot tested the line (see "
            "reference_tested). When it is below k, the line was not looked for in "
            "every one of the last acquisitions."
        )
    )
    k: int = Field(description="The last acquisitions scanned for this label.")
    relative_present_in_last_k: Optional[int] = Field(
        description=(
            "Of the relative_k acquisitions compared, those in which the line is "
            "supported and its envelope amplitude is above the reference band; null "
            "unless the basis is `reference_relative`."
        )
    )
    relative_k: Optional[int] = Field(
        description=(
            "Acquisitions among the last k that were compared with the reference; "
            "one that was not compared is unknown, never counted as absent. Null "
            "unless the basis is `reference_relative`."
        )
    )
    latest_relative_present: Optional[bool] = Field(
        description=(
            "Whether, in the latest assessed acquisition, the line is supported and "
            "its envelope amplitude is above the reference band. Null when that "
            "acquisition was not compared with the reference, or the basis is not "
            "`reference_relative`; null is unknown, never absent."
        )
    )
    envelope_classification: Optional[AssetHistoryClassification] = Field(
        description=(
            "The ledger's classification of the indicator `envelope_<label>` (the "
            "same value as in indicators); null when the ledger classified none. "
            "An envelope amplitude at a fault frequency is not bearing evidence on "
            "its own."
        )
    )
    criterion: str = Field(description="The ledger's criterion for this label.")
    pattern: Literal[
        "stable",
        "emerging",
        "increasing",
        "unconfirmed",
        "absent",
        "not_assessed",
        "not_classified",
    ] = Field(
        description=(
            "One word for the combination of the facts of this row; it adds no "
            "threshold and is derived from these fields alone: basis, "
            "classification, reference_present, reference_tested, reference_count, "
            "present_in_last_k, tested_in_last_k, k and envelope_classification "
            "(present means a count above zero). "
            "`not_classified`: the basis is `legacy` or `unavailable`. `increasing`: "
            "classified `persistent_change`, present in the reference. `emerging`: "
            "classified `persistent_change`, present in no reference acquisition, "
            "with a reference in which every acquisition tested the line. "
            "`unconfirmed`: classified `unconfirmed_single_acquisition` or "
            "`isolated_episode`; classified `persistent_change`, present in no "
            "reference acquisition, with a reference in which at least one "
            "acquisition did not test the line; or "
            "classified `no_change` while present in the last acquisitions, unless "
            "the row is `stable`. `stable`: classified `no_change`, present in the "
            "reference and in the last acquisitions, with envelope_classification "
            "`no_change`: a component this measurement point already showed in its "
            "reference. `absent`: classified `no_change`, tested in every one of the "
            "last k acquisitions and supported in none; this is not evidence that "
            "the bearing is free of defects. `not_assessed`: classified `no_change`, "
            "supported in none of the last k acquisitions, at least one of which did "
            "not test the line. Neither `emerging` nor `increasing` says that the "
            "latest acquisition is above the reference band: a persistent change is "
            "a run of consecutive acquisitions among the last k, and "
            "latest_relative_present says what the latest one holds. `not_assessed` "
            "and `not_classified` are never a negative result and say nothing about "
            "the machine. No word names a fault or a condition of the bearing."
        )
    )


class DiagnosisHistoryQualification(BaseModel):
    """One comparability qualification code and how many acquisitions carry it."""

    code: str = Field(description="The comparability rules' code.")
    count: int = Field(description="Acquisitions of the point that carry the code.")


class DiagnosisHistoryComparability(BaseModel):
    """How comparable the point's acquisitions are, as counts."""

    comparable: int = Field(description="Acquisitions graded comparable.")
    qualified: int = Field(
        description="Acquisitions used with a qualification (see qualifications)."
    )
    non_comparable: int = Field(
        description="Acquisitions the ledger left out of the assessment."
    )
    qualifications: list[DiagnosisHistoryQualification] = Field(
        description="Each qualification code with its count."
    )
    capture_left_out: Optional[int] = Field(
        description=(
            "Evaluated acquisitions whose sampling rate or capture duration differs "
            "from the reference, or is not recorded: the bearing evidence does not "
            "compare them. Null unless the status is `assessed`."
        )
    )
    capture_reasons: Optional[dict[str, int]] = Field(
        description=(
            "Those acquisitions by reason (`sampling_rate_differs`, "
            "`capture_duration_differs`, `capture_not_recorded`); one acquisition "
            "can carry two. Null unless the status is `assessed`."
        )
    )
    capture_list_truncated: Optional[bool] = Field(
        description=(
            "True when the ledger lists fewer such acquisitions than it found, so "
            "capture_left_out and capture_reasons count the listed ones only. Null "
            "unless the status is `assessed`."
        )
    )


class DiagnosisHistoryParameters(BaseModel):
    """The two assessment settings the diagnosis used, the defaults of
    assess_asset_change."""

    reference_measurements: int = Field(
        description="Size of the automatic reference window."
    )
    last_k: int = Field(
        description="Latest acquisitions listed and scanned for bearing evidence."
    )


class DiagnosisAssetHistory(BaseModel):
    """The change assessment of the signal's measurement point, from the asset
    history, or why none was made.

    The asset history compares the recorded acquisitions of one measurement
    point with a reference (assess_asset_change). This block is that
    assessment in compact form, for the point the diagnosed signal declares.
    It is a report: no other field of the diagnosis depends on it.
    """

    status: Literal[
        "assessed",
        "insufficient_history",
        "processing_not_homogeneous",
        "not_found",
        "no_measurement_point",
        "unavailable",
    ] = Field(
        description=(
            "`assessed`: the asset history classified the change of the point. "
            "`insufficient_history`: too few usable acquisitions (available, "
            "required, remedy). `processing_not_homogeneous`: no processing lineage "
            "covers every evaluated acquisition (remedy). `not_found`: the asset "
            "history has no such asset or point (remedy). `no_measurement_point`: "
            "the signal declares no asset_id and measurement_point_id (remedy). "
            "`unavailable`: the asset history could not be read or assessed. Only "
            "`assessed` holds an assessment; every other status says nothing about "
            "the machine."
        )
    )
    asset_id: Optional[str] = Field(
        description="The asset the signal declares; null when it declares none."
    )
    measurement_point_id: Optional[str] = Field(
        description=(
            "The measurement point the signal declares; null when it declares none."
        )
    )
    statement: str = Field(
        description=(
            "Server sentences: quote them, never restate them more strongly. For "
            "`assessed`: the classification with its counts, one sentence for each "
            "reason that makes it provisional (see provisional), what the reference "
            "is and, when this record is not the latest assessed acquisition, that "
            "the history describes the point up to its latest assessed acquisition. "
            "For every other status: that no historical evidence was assessed, why, "
            "and that this says nothing about the condition of the machine."
        )
    )
    provisional: Optional[bool] = Field(
        description=(
            "True when the classification is provisional because of the snapshots "
            "it was scored from: lineage.stale_context is above 0 (some evaluated "
            "acquisitions were scored from snapshots computed under a previous "
            "declaration, so the classification does not reflect the current "
            "declaration yet) or lineage.is_current is false. The statement then "
            "says so, and assess_asset_change says what re-processing needs. False "
            "otherwise; null unless the status is `assessed`. It is not "
            "reference.provisional, which is about the size of the reference."
        )
    )
    reference: Optional[DiagnosisHistoryReference] = Field(
        description=(
            "The reference the history compared against; null for `not_found`, "
            "`no_measurement_point` and `unavailable`."
        )
    )
    lineage: Optional[DiagnosisHistoryLineage] = Field(
        description=(
            "Which stored snapshots the assessment scored, as the asset history "
            "gives it; null unless the status is `assessed`."
        )
    )
    this_record: Optional[
        Literal["latest", "earlier", "not_among_assessed", "not_identified"]
    ] = Field(
        description=(
            "Where the diagnosed record stands in the history, by its measurement "
            "id: `latest` (the latest assessed acquisition), `earlier` (one of the "
            "last acquisitions the assessment lists, not the latest), "
            "`not_among_assessed` (not among them: a reference acquisition, an older "
            "one, one left out, or a record the history does not hold) or "
            "`not_identified` (the signal carries no measurement id). Unless it is "
            "`latest`, the assessment describes the point up to its latest assessed "
            "acquisition, not this record. Null unless the status is `assessed`."
        )
    )
    classification: Optional[AssetHistoryClassification] = Field(
        description=(
            "The asset history's overall classification, unchanged; null unless the "
            "status is `assessed`. `no_change` is not evidence that the machine is "
            "free of defects."
        )
    )
    direction: Optional[str] = Field(
        description=(
            "`increase` or `decrease` of the driving amplitude indicator; null "
            "without one."
        )
    )
    sudden: Optional[bool] = Field(
        description=(
            "Whether a driving amplitude indicator stepped by more than twice its "
            "band half-width between consecutive acquisitions; null unless the "
            "status is `assessed`."
        )
    )
    criterion: Optional[str] = Field(
        description=(
            "The asset history's criterion for the classification, in its words; "
            "null unless the status is `assessed`."
        )
    )
    indicators_driving: list[str] = Field(
        description=(
            "The indicators that give the classification (`evidence_<label>` for "
            "bearing evidence); empty for `no_change` and for every other status."
        )
    )
    indicators: list[DiagnosisHistoryIndicator] = Field(
        description=(
            "Each amplitude indicator the asset history reports, with its reference "
            "statistics, band and latest value, or why it is unavailable. Empty "
            "unless the status is `assessed`."
        )
    )
    envelope_quantity: Optional[DiagnosisHistoryEnvelopeQuantity] = Field(
        description=(
            "Which stored reading of the envelope the `envelope_<label>` indicators "
            "above and the bearing evidence below hold, as the asset history reports "
            "it; null unless the status is `assessed`."
        )
    )
    bearing_lines: list[DiagnosisHistoryBearingLine] = Field(
        description=(
            "The asset history's bearing evidence per label. Empty when the "
            "snapshots hold no bearing block or the status is not `assessed`."
        )
    )
    comparability: Optional[DiagnosisHistoryComparability] = Field(
        description=(
            "Counts of the point's acquisitions per comparability grade and "
            "qualification code; null for `not_found`, `no_measurement_point` and "
            "`unavailable`."
        )
    )
    assessment_parameters: Optional[DiagnosisHistoryParameters] = Field(
        description=(
            "The settings the asset history was read with; null when it was not "
            "read (`no_measurement_point`, `unavailable`)."
        )
    )
    suggested_verification: Optional[str] = Field(
        description=(
            "At most one verification sentence the asset history calls for. It "
            "belongs to this block and is not one of the recommendations of the "
            "diagnosis. Null when none is called for or nothing was assessed."
        )
    )
    remedy: Optional[str] = Field(
        description=(
            "How to get an assessment: the asset history's own remedy for "
            "`insufficient_history` and `processing_not_homogeneous`, its suggestion "
            "for `not_found`, and the steps that give a signal a history for "
            "`no_measurement_point`; null otherwise."
        )
    )
    available: Optional[int] = Field(
        description="Usable acquisitions available (`insufficient_history` only)."
    )
    required: Optional[int] = Field(
        description="Usable acquisitions required (`insufficient_history` only)."
    )
    limitation: str = Field(
        description="What this block is and is not. The same sentence always."
    )


class DiagnosisResult(BaseModel):
    """Full integrated diagnosis pipeline result."""

    signal_id: str = Field(description="Signal identifier used")
    rpm: float = Field(description="Machine speed (RPM)")
    bearing_id: Optional[str] = Field(
        None,
        description=(
            "Bearing designation given (explicit or from the point), whether "
            "or not its check ran; None without one, also for a point that "
            "declares fault_orders only (see bearing_check)"
        ),
    )
    machine_group: int = Field(
        description="ISO 20816-3 machine group used for severity: 1 (large) or 2 (medium)"
    )
    support_type: str = Field(
        description="Support type used for severity: 'rigid' or 'flexible'"
    )
    fft_summary: dict[str, Any] = Field(description="FFT key findings")
    psd_summary: dict[str, Any] = Field(description="PSD key findings")
    stft_summary: dict[str, Any] = Field(description="STFT key findings")
    bearing_faults: Optional[BearingFaultsSummary] = Field(
        None,
        description=(
            "Bearing fault results; None when the check did not run (see "
            "bearing_check)"
        ),
    )
    bearing_check: BearingCheckOutcome = Field(
        description=(
            "Whether the bearing check ran. A bearing_faults of None alone "
            "does not say whether a check was requested: status "
            "'not_computed' means one was (a bearing_id, or fault_orders "
            "declared on the measurement point) and it did not run "
            "(reason_code, reason, remedy)."
        )
    )
    iso_severity: VibrationSeverityResult | ISOSeverityRefusal = Field(
        description=(
            "ISO severity assessment, or a structured refusal "
            "(status='refused' with reason + remedy) when the verdict cannot "
            "be produced honestly — e.g. undeclared signal unit or Nyquist "
            "below the ISO evaluation band. "
            "The spectral and bearing blocks still run; a named anomaly model also "
            "needs the declared unit."
        )
    )
    anomaly_detection: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "Anomaly detection results (health, ratio, score) when the model named in "
            "anomaly_model_name gave a verdict; with status 'not_computed', a reason "
            "and a remedy when it could not; None when no model was named. A verdict "
            "is reported, not counted in evidence_strength; neither None nor "
            "'not_computed' says anything about the machine's condition."
        ),
    )
    overall_diagnosis: str = Field(description="Combined diagnostic text")
    evidence_strength: str = Field(
        description=(
            "Combined evidence across the analyses that ran: 'none', 'weak', "
            "'moderate', or 'strong'. It counts findings, and only ISO severity "
            "zone C or D counts as one. Bearing lines and anomaly-model verdicts "
            "are reported, not counted. "
            "Severity alone grades it 'weak' (zone C) or 'moderate' "
            "(zone D), never 'strong'. A strongest spectral line at 1x or 2x "
            "shaft speed is reported in overall_diagnosis as a measurement and is "
            "not counted. It is not a probability and "
            "does not identify or confirm a fault type. 'none' means the analyses that "
            "ran found nothing to count, which does not establish that the "
            "machine is healthy; a bearing check that was not computed "
            "(bearing_check.status 'not_computed') adds nothing and says "
            "nothing about the bearing."
        )
    )
    recommendations: list[str] = Field(description="Recommended actions")
    parameter_sources: Optional[dict[str, DiagnosisParameterSource]] = Field(
        None,
        description=(
            "Origin of each diagnostic parameter, keyed rpm, bearing_id, "
            "machine_group and support_type. Precedence: 'explicit' (passed "
            "to the call) > 'measurement' (the rpm declared in the "
            "companion's \"measurement\" object) > 'point' (the current "
            "declaration of the measurement point in the asset ledger: "
            "nominal_rpm, bearing_id, machine_group, support_type) > "
            "'default' (the historical machine_group=2 / "
            "support_type='rigid'; rpm has no default and is refused "
            "instead). bearing_id only: 'explicit_geometry' (the geometry given), "
            "'none' (no bearing from any source, "
            "bearing block skipped) or 'not_supported_fault_orders' (the "
            "point declares fault_orders without a bearing_id: the bearing "
            "block was not computed because frequency sets are not "
            "supported by diagnose_vibration in this stage; use "
            "check_bearing_faults(frequencies=...))."
        ),
    )
    asset_history: Optional[DiagnosisAssetHistory] = Field(
        None,
        description=(
            "The change assessment of the signal's measurement point from the asset "
            "history (the assessment assess_asset_change makes, in compact form), or "
            "why none was made; diagnose_vibration always sets it. A report only: no "
            "other field of this result depends on it, and a history that was not "
            "assessed says nothing about the machine."
        ),
    )


# ============================================================================
# Phase 2 Models — Prognostics & Decision Support
# ============================================================================


class RULMeasurement(BaseModel):
    """One measurement of a signal_ids series given to estimate_rul."""

    signal_id: str = Field(
        description="Stored signal the measurement was computed from"
    )
    value: float = Field(
        description=(
            "The recording's feature_name value, computed over the whole stored "
            "recording in its declared unit, with no unit conversion and no "
            "frequency band"
        )
    )
    signal_unit: Optional[Literal["g", "m/s2", "mm/s", "m/s"]] = Field(
        description="Unit the recording declares; None when it declares none"
    )


class RULEstimationResult(BaseModel):
    """Remaining Useful Life estimate from repeated measurements over time.

    RUL is only physically meaningful when fitted on a degradation trend
    across multiple measurements of the same machine (days/weeks/months).
    ``fit_r_squared`` is a goodness-of-fit figure whose meaning depends on
    the status and the method (see its description); it is NOT a
    probability that the estimate is correct.
    Extrapolation beyond the observation horizon is inherently uncertain.
    """

    status: Literal[
        "estimated",
        "no_degradation_trend",
        "model_threshold_crossed",
        "model_not_rising",
        "threshold_already_exceeded",
    ] = Field(
        description=(
            "'estimated' (a time to the threshold was computed); "
            "'no_degradation_trend' (the slope test found no statistically "
            "significant increasing trend, or could not be computed: no time to "
            "the threshold, and nothing about the machine's health follows); "
            "'model_threshold_crossed' (the latest measurement is below "
            "failure_threshold, but the fitted model places the indicator at or "
            "above it at that time: a model estimate, not an observed exceedance "
            "or a confirmed failure); 'model_not_rising' (a significant "
            "increasing trend, but the requested model's rate at the latest "
            "measurement is not positive, so it projects no crossing); or "
            "'threshold_already_exceeded' (the latest measurement is at or above "
            "failure_threshold). For kalman, model_threshold_crossed and "
            "model_not_rising can change with the time unit of the timestamps."
        )
    )
    method: str = Field(
        description="Estimation method used: linear, exponential, or kalman"
    )
    feature_name: Optional[str] = Field(
        description=(
            "On the signal_ids route, the time-domain feature computed over "
            "each whole stored recording (for example 'rms'). None on the "
            "feature_values route, where the values are the caller's own and "
            "the server computes no feature."
        )
    )
    num_measurements: int = Field(description="Number of measurements in the series")
    observation_horizon: float = Field(
        description=(
            "Time span covered by the measurement series (last minus first "
            "timestamp), in time_unit. RUL estimates far beyond this horizon "
            "are extrapolations with low reliability."
        )
    )
    time_unit: str = Field(
        description="Unit of timestamps, observation_horizon, and rul"
    )
    failure_threshold: float = Field(
        description=(
            "Indicator limit set by the caller, in the indicator's units. "
            "Reaching it is not an observed component failure."
        )
    )
    current_value: float = Field(description="Most recent measured indicator value")
    measurements: Optional[list[RULMeasurement]] = Field(
        None,
        description=(
            "Only on the signal_ids route: one entry per measurement, in the order "
            "of timestamps, with the stored signal it came from, the value "
            "estimate_rul computed from it and the unit the recording declares. "
            "None on the feature_values route."
        ),
    )
    modelled_current_value: Optional[float] = Field(
        None,
        description=(
            "Only when status='model_threshold_crossed': the indicator value the "
            "model gives at the time of the latest measurement (the fitted curve "
            "for linear and exponential, the filtered level for kalman, which can "
            "change with the time unit of the timestamps). Compare it with "
            "current_value, the measured value."
        ),
    )
    trend_p_value: Optional[float] = Field(
        None,
        description=(
            "Two-sided p-value of the series' linear slope (None when not "
            "computable). The trend gate requires p < 0.05."
        ),
    )
    rul: Optional[float] = Field(
        None,
        description=(
            "Time from the latest measurement until the model's extrapolation reaches "
            "failure_threshold, in time_unit (only when status='estimated'). An "
            "extrapolation to a caller-set limit, not a predicted failure time."
        ),
    )
    extrapolation_ratio: Optional[float] = Field(
        None,
        description=(
            "Only when status='estimated': rul divided by observation_horizon, "
            "that is how many times the observed time span the estimate reaches "
            "beyond the latest measurement. No cap is applied. Above 1 the "
            "estimate reaches further ahead than the measurements span and the "
            "message adds a caution. For kalman it can change with the time unit "
            "of the timestamps, as rul can."
        ),
    )
    fit_r_squared: Optional[float] = Field(
        None,
        description=(
            "Goodness of fit only, NOT a confidence or probability. With status "
            "'no_degradation_trend' it is the R-squared of the slope test's "
            "straight line through the measured values, for every method (0 "
            "when it is undefined, as for a constant series). With "
            "'estimated', 'model_threshold_crossed' or 'model_not_rising' it "
            "describes the requested model: for linear, the fitted line on the "
            "measured values; for exponential, the straight line fitted to the "
            "logarithm of the values, so it does not measure the fit on the "
            "original scale; None for kalman, which fits no curve. None with "
            "'threshold_already_exceeded'."
        ),
    )
    estimated_rate: Optional[float] = Field(
        None,
        description="Estimated degradation rate in feature units per time_unit (linear/kalman)",
    )
    rul_interval_95: Optional[list[float]] = Field(
        None,
        description=(
            "[lower, upper] nominal 95% band from a first-order (delta-method) "
            "variance of the Kalman filter's state (kalman only). Its empirical "
            "coverage is not validated. The filter's noise settings are fixed, so "
            "the band depends on the time unit and the value scale of the series "
            "and does not widen with the scatter of the measurements."
        ),
    )
    precision_heuristic: Optional[float] = Field(
        None,
        description=(
            "Heuristic in [0,1]: 1 - rul_std/rul, clipped (kalman only). "
            "This is a heuristic, NOT a statistical confidence — do not "
            "present it as a probability of correctness. It comes from the same "
            "variance as rul_interval_95 and changes with the time unit and the "
            "value scale like it."
        ),
    )
    message: str = Field(
        description="Human-readable explanation of the outcome and its caveats"
    )


class TrendAnalysisResult(BaseModel):
    """Within-recording feature trend — screening only, NOT a prognosis.

    Segments a single recording (seconds of data) and fits a trend on the
    per-segment feature values. Use it to screen a recording for a
    within-recording trend or a post-baseline onset. It cannot estimate
    Remaining Useful Life: for RUL, collect repeated measurements over
    days/weeks and pass them to estimate_rul.
    """

    feature_name: str = Field(description="Feature analyzed")
    slope: float = Field(
        description="Trend slope in feature units per second (within the recording)"
    )
    intercept: float = Field(description="Trend intercept")
    r_squared: float = Field(
        description="R-squared goodness of fit of the linear trend"
    )
    trend_direction: str = Field(
        description=(
            "increasing, decreasing, or stable — based on the slope "
            "significance test (p < 0.05), not on an R-squared cutoff. "
            "'stable' means only that no significant slope was found, or that "
            "the test could not be computed (p_value None); it does not show "
            "that the recording is stationary or the machine healthy."
        )
    )
    p_value: Optional[float] = Field(
        None,
        description="Two-sided p-value of the slope (None when not computable)",
    )
    num_segments: int = Field(description="Number of segments analyzed")
    analysis_scope: str = Field(
        description=(
            "Always 'within_recording_screening': this trend spans seconds "
            "of one recording, not the machine's life"
        )
    )
    feature_series: list[float] = Field(
        description=(
            "Per-segment feature values (evenly subsampled to at most 50 "
            "points). One recording yields ONE point for estimate_rul (e.g. "
            "the recording's overall feature value) — accumulate recordings "
            "over time to build its input series."
        )
    )
    segment_times_s: list[float] = Field(
        description="Segment center times in seconds for feature_series (same subsampling)"
    )
    series_truncated: bool = Field(
        description="True when feature_series was subsampled to the 50-point cap"
    )
    # Onset detection (U9 merge: absorbed detect_signal_degradation_onset)
    onset_detected: bool = Field(
        description=(
            "Whether a degradation onset was detected after the baseline "
            "window (first value exceeding baseline mean + "
            "onset_threshold_sigma * std)"
        )
    )
    onset_segment_index: Optional[int] = Field(
        None,
        description=(
            "Segment index where degradation starts (always >= "
            "baseline_segments); None when no onset detected"
        ),
    )
    onset_time_s: Optional[float] = Field(
        None,
        description="Center time (s) of the onset segment within the recording",
    )
    onset_threshold_sigma: float = Field(
        description="Baseline standard deviations used as the onset trigger"
    )
    baseline_segments: int = Field(
        description=(
            "Number of leading segments used as the baseline window. Onset "
            "is only searched AFTER this window; degradation starting inside "
            "the baseline cannot be detected by this method."
        )
    )


ForecastBackend = Literal["naive", "seasonal_naive", "chronos2"]
ForecastReferenceBackend = Literal["naive", "seasonal_naive"]
ForecastAggregation = Literal["mean", "median", "max", "last"]
ForecastStatus = Literal["forecast", "insufficient_history"]
ForecastReasonCode = Literal[
    "too_few_difference_pairs",
    "season_coverage_too_short",
    "season_phase_unobserved",
    "no_variation",
    "horizon_exceeds_history",
]
ForecastWarningCode = Literal[
    "stale_history",
    "observed_after_issued_at",
    "partial_last_bin",
    "isolated_origin",
    "interval_crosses_observed_sign",
    "model_context_truncated",
    "recent_gap_before_origin",
]


def _absent_when_none(value: Any) -> bool:
    """``exclude_if`` predicate: a field present only for some backends is left
    out of the serialized result, not sent as null, when it does not apply."""
    return value is None


class IndicatorForecastWarning(BaseModel):
    """A caveat about the data or the projection, with a closed code."""

    code: ForecastWarningCode = Field(description="Closed warning code")
    detail: str = Field(description="Server-authored explanation of this caveat")


class IndicatorForecastAnchor(BaseModel):
    """One projected step with absolute bin times, for quoting dates."""

    step: int = Field(description="Step number, 1 = the first projected bin")
    bin_start: str = Field(description="Start of the step's bin, UTC ISO 8601")
    bin_end: str = Field(description="End of the step's bin, UTC ISO 8601")
    p10: float = Field(description="Nominal P10 of the step, in the declared unit")
    p50: float = Field(description="P50 (median) of the step, in the declared unit")
    p90: float = Field(description="Nominal P90 of the step, in the declared unit")


class IndicatorForecastHistory(BaseModel):
    """Counts for checking the transcription and the quality of the history."""

    raw_points: int = Field(description="Values received")
    first_observed_at: str = Field(description="First instant received, UTC ISO 8601")
    last_observed_at: str = Field(description="Last instant received, UTC ISO 8601")
    last_value: float = Field(description="Last value received")
    min_value: float = Field(description="Smallest value received")
    max_value: float = Field(description="Largest value received")
    grid_bins: int = Field(description="Bins from the first to the last observed bin")
    observed_bins: int = Field(description="Bins holding at least one value")
    empty_bins: int = Field(description="Bins holding no value; never filled")
    bins_with_several_points: int = Field(
        description="Bins where several values were combined by the aggregation"
    )
    last_bin_points: int = Field(description="Values in the last observed bin")
    median_points_per_observed_bin: float = Field(
        description="Median number of values per observed bin"
    )
    empty_bins_before_last_observed: int = Field(
        description="Empty bins immediately before the last observed bin"
    )
    difference_lag: int = Field(
        description=(
            "Lag in steps of the difference pairs the backend uses; for "
            "'chronos2', the pairs its reference backend uses"
        )
    )
    difference_pairs: int = Field(
        description="Pairs of observed bins exactly difference_lag steps apart"
    )
    zero_difference_share: Optional[float] = Field(
        description=(
            "Share of those pairs whose values are equal; a high share can "
            "indicate held values. None when there are no pairs."
        )
    )
    bin_alignment: str = Field(
        description="'utc_epoch': bins are floor((instant - 1970-01-01T00:00Z) / step)"
    )


class IndicatorForecastDeclaration(BaseModel):
    """The declaration after defaults, as the projection used it."""

    indicator: str = Field(description="What the values measure, as declared")
    unit: str = Field(description="Unit of the values, as declared")
    resolution: str = Field(description="Grid step as declared, for example '1h'")
    resolution_seconds: int = Field(description="Grid step in seconds")
    aggregation: ForecastAggregation = Field(
        description="How several values in one bin were combined"
    )
    horizon_steps: int = Field(description="Steps requested")
    backend: ForecastBackend = Field(description="Backend requested")
    season_length_steps: Optional[int] = Field(
        description="Season in grid steps (seasonal_naive only)"
    )
    quantile_levels: list[float] = Field(description="Quantile levels returned")


_MODEL_VERSION_DESCRIPTION = "Installed version used for this projection"


# No class docstring: it would become a new public schema description.
class IndicatorForecastModel(BaseModel):
    repo_id: str = Field(
        description="Hugging Face repository of the model: 'amazon/chronos-2'"
    )
    revision: str = Field(
        description="Revision whose files were verified by SHA-256 before loading"
    )
    weights_sha256: str = Field(
        description="SHA-256 of model.safetensors, verified before loading"
    )
    config_sha256: str = Field(
        description="SHA-256 of config.json, verified before loading"
    )
    weights_licence: str = Field(
        description=(
            "Licence declared for the model weights in the model card metadata of "
            "amazon/chronos-2: Apache-2.0; the repository ships no LICENSE file"
        )
    )
    chronos_forecasting_version: str = Field(description=_MODEL_VERSION_DESCRIPTION)
    torch_version: str = Field(description=_MODEL_VERSION_DESCRIPTION)
    transformers_version: str = Field(description=_MODEL_VERSION_DESCRIPTION)
    accelerate_version: str = Field(description=_MODEL_VERSION_DESCRIPTION)
    huggingface_hub_version: str = Field(description=_MODEL_VERSION_DESCRIPTION)
    torch_threads: int = Field(
        description="PyTorch threads, as read inside the inference thread"
    )
    context_bins: int = Field(
        description="Grid bins passed to the model, at most 2,048"
    )


class IndicatorForecastProvenance(BaseModel):
    """How the numbers were produced, for reproducing or comparing a run."""

    family: str = Field(
        description=(
            "Algorithm family: 'indicator_forecast' for the reference backends, "
            "'indicator_forecast_chronos2' for backend 'chronos2'"
        )
    )
    algorithm_version: int = Field(
        description=(
            "Version of the numbers; the same inputs give the same numbers "
            "within one version. For 'indicator_forecast_chronos2', the same "
            "inputs give the same numbers only with the same model files, library "
            "versions, thread setting and platform; these are recorded in the "
            "model block, and other settings can change the last digits."
        )
    )
    effective_declaration: IndicatorForecastDeclaration = Field(
        description="The declaration after defaults"
    )
    input_digest: str = Field(
        description=(
            "First 16 hex digits of a SHA-256 over the UTC instants, the "
            "values, the effective declaration and the algorithm version. "
            "Equal digests mean equal inputs."
        )
    )
    server_version: str = Field(description="Server version that produced the result")
    model: Optional[IndicatorForecastModel] = Field(
        None,
        description=(
            "Backend 'chronos2' only: the verified model files and the libraries "
            "that produced the numbers. Version ranges are compatibility "
            "boundaries, not evidence that every combination within them was "
            "tested; the versions recorded here are the ones actually used."
        ),
        exclude_if=_absent_when_none,
    )


# No class docstring: it would become a new public schema description.
class IndicatorForecastReference(BaseModel):
    backend: ForecastReferenceBackend = Field(
        description=(
            "Reference backend used: 'seasonal_naive' when season_length_steps was "
            "given, otherwise 'naive'"
        )
    )
    anchors: list[IndicatorForecastAnchor] = Field(
        description=(
            "The reference's P10, P50 and P90 at the forecast's anchor steps, with "
            "absolute bin times: four steps when the horizon is 5 steps or more, "
            "and every distinct anchor step for shorter horizons"
        )
    )
    note: str


class IndicatorForecastResult(BaseModel):
    """Projection of one indicator series, or why its history cannot support one.

    A projection of the indicator's values, never a fault detection, a
    failure probability or a remaining-useful-life estimate.
    """

    status: ForecastStatus = Field(
        description=(
            "'forecast' (P10, P50 and P90 per step) or 'insufficient_history' "
            "(no projection; reason_code, available, required and remedy say "
            "why and what to change)."
        )
    )
    indicator: str = Field(description="What the values measure, as declared")
    unit: str = Field(description="Unit of the values and quantiles, as declared")
    backend: ForecastBackend = Field(description="Backend that ran")
    resolution: str = Field(description="Grid step as declared")
    horizon_steps: int = Field(description="Steps requested")
    issued_at: str = Field(
        description="Server clock when the result was made, UTC ISO 8601"
    )
    last_observed_at: str = Field(description="Last instant received, UTC ISO 8601")
    steps_since_last_observation: int = Field(
        description="Whole grid steps from the last observation to issued_at; never negative"
    )
    forecast_steps_already_past: int = Field(
        description="Requested steps whose bins ended before issued_at; never negative"
    )
    forecast_start: Optional[str] = Field(
        None,
        description="Start of the first projected bin, UTC (status 'forecast' only)",
    )
    horizon_end: Optional[str] = Field(
        None, description="End of the last projected bin, UTC (status 'forecast' only)"
    )
    p10: Optional[list[float]] = Field(
        None,
        description=(
            "Nominal P10 per step, step 1 first, at least 6 significant digits "
            "(status 'forecast' only)"
        ),
    )
    p50: Optional[list[float]] = Field(
        None,
        description=(
            "P50 (median) per step, step 1 first, at least 6 significant digits "
            "(status 'forecast' only)"
        ),
    )
    p90: Optional[list[float]] = Field(
        None,
        description=(
            "Nominal P90 per step, step 1 first, at least 6 significant digits "
            "(status 'forecast' only)"
        ),
    )
    anchors: Optional[list[IndicatorForecastAnchor]] = Field(
        None,
        description=(
            "First, last and up to two interior steps with absolute bin times "
            "(status 'forecast' only)"
        ),
    )
    reference: Optional[IndicatorForecastReference] = Field(
        None,
        description=(
            "Backend 'chronos2' only: the reference backend's projection from the "
            "full supplied history at the forecast's anchor steps, for comparing "
            "the model with a simple reference at those steps. Not a per-step "
            "comparison."
        ),
        exclude_if=_absent_when_none,
    )
    reason_code: Optional[ForecastReasonCode] = Field(
        None,
        description="Why no projection was made (status 'insufficient_history' only)",
    )
    reason: Optional[str] = Field(
        None, description="Server-authored reason (status 'insufficient_history' only)"
    )
    available: Optional[int] = Field(
        None,
        description=(
            "Amount the history provides, in the unit the reason names (difference "
            "pairs, bins or steps); 0 for no_variation (status 'insufficient_history' "
            "only)"
        ),
    )
    required: Optional[int] = Field(
        None,
        description=(
            "Amount the method needs, in the same unit as available; 1 for "
            "no_variation (status 'insufficient_history' only)"
        ),
    )
    max_supported_horizon_steps: Optional[int] = Field(
        None,
        description=(
            "Most steps the history and the limits allow; a shorter horizon cures "
            "only horizon_exceeds_history (status 'insufficient_history' only)"
        ),
    )
    remedy: Optional[str] = Field(
        None,
        description="What to change in the next call (status 'insufficient_history' only)",
    )
    warnings: list[IndicatorForecastWarning] = Field(
        description="Caveats about the data or the projection; empty when none"
    )
    history: IndicatorForecastHistory = Field(
        description="Counts describing the history"
    )
    provenance: IndicatorForecastProvenance = Field(
        description="How the numbers were produced"
    )
    interpretation: str = Field(
        description="Fixed server-authored statement of what the result is and is not; quote it"
    )
    values_meaning: str = Field(description="What each value and quantile stands for")
    method_note: Optional[str] = Field(
        None,
        description="What the backend's median means by construction (status 'forecast' only)",
    )
    interval_note: Optional[str] = Field(
        None,
        description="What the P10-P90 band assumes and does not mean (status 'forecast' only)",
    )


# ============================================================================
# Phase 3 Models: Asset Health Ledger
# ============================================================================

#: How a caller follows re-processing, stated by every output that names it.
_REPROCESS_STOP_RULE = (
    "A call without reprocess_cursor starts a new re-processing sequence, "
    "including the call a message, a remedy or a declaration names: start one "
    "only when no sequence of the point has ended in the conversation, after "
    "the user took an action a sequence listed, after a load or a declaration "
    "changed the point, once after an environment fix, or when the user asks "
    "to list the blocked measurements again; a named call is an attempt, not a "
    "promise that it succeeds. While the reprocess block gives a next_call, "
    "make exactly that call. When it gives none, read sequence_state: "
    "'complete' (every stale measurement that represents an acquisition slot "
    "has a current snapshot) or 'exhausted' (the measurements under "
    "needs_action stay stale until their action is taken; ask the user before "
    "any action that is theirs). A new sequence attempts again the failures "
    "only an attempt finds (a file rewritten with the same size, a file that "
    "no longer decodes), at most 10 attempts, 500 file checks and 50 failures "
    "per call."
)


class MeasurementPointDeclarationResult(BaseModel):
    """Outcome of ``declare_measurement_point``.

    The declaration is versioned per point in the local append-only asset
    ledger. A re-declaration identical to the current version appends
    nothing and reports the current version; a different one appends the
    next version and names the keys that changed. The count of recorded
    measurements whose snapshot no longer matches the declared context is
    reported, never applied silently, with the exact re-processing call when
    a call can act on one of them. A call without reprocess_cursor starts a
    new re-processing sequence, and a named call is an attempt, not a
    promise that it succeeds; while the reprocess block gives a next_call,
    make exactly that call; when it gives none, read sequence_state and
    report the measurements under needs_action; a new sequence attempts
    again the failures only an attempt finds.
    """

    asset_id: str = Field(description="Asset the point belongs to (ledger id)")
    measurement_point_id: str = Field(description="The declared point (ledger id)")
    declaration_version: int = Field(
        description=(
            "Version of the point's declaration after this call (1-based, "
            "per point); unchanged when nothing was appended"
        )
    )
    appended: bool = Field(
        description=(
            "True when a new declaration version was appended to the ledger; "
            "False when the declaration equals the current version"
        )
    )
    changed: list[str] = Field(
        description=(
            "Declared keys whose value differs from the previous version "
            "(every key declared with a value for version 1; empty when "
            "nothing was appended)"
        )
    )
    previous_version: Optional[int] = Field(
        None,
        description="Version this declaration supersedes; None for a first declaration",
    )
    measurements_with_stale_context: int = Field(
        description=(
            "Recorded measurements of the point that lack a health snapshot "
            "computed with the current declared context and the current "
            "processing lineage; their existing snapshots are kept"
        )
    )
    remedy: Optional[str] = Field(
        None,
        description=(
            "The exact assess_asset_change(..., reprocess=True) call to attempt "
            "the stale snapshots, bounded per call, when a stale measurement "
            "passes the checks re-processing reads from the ledger and is not a "
            "recording collapsed into another acquisition slot; None otherwise, "
            "and the message counts the stale measurements by reason. "
            + _REPROCESS_STOP_RULE
        ),
    )
    declaration: dict[str, Any] = Field(
        description=(
            "The point declaration as recorded in the ledger: "
            "measurement_point_id, declaration_version, bearing_id, "
            "fault_orders, machine_group, support_type, machine_power_kw, "
            "expected_signal_unit, expected_sensor_id, expected_direction, "
            "nominal_rpm (the design speed of the point, distinct from the "
            "observed rpm of a measurement), declared_by, note, changed"
        )
    )
    event_id: Optional[str] = Field(
        None,
        description="Id of the appended ledger event; None when nothing was appended",
    )
    bearing_in_catalog: Optional[bool] = Field(
        None,
        description=(
            "Whether the declared bearing_id is in the verified bearing catalog "
            "(a bearing outside it leaves the bearing block of every snapshot "
            "missing); None when no bearing_id is declared"
        ),
    )
    message: str = Field(description="One-paragraph summary of the outcome")


class BaselineDeclarationResult(BaseModel):
    """Outcome of ``declare_healthy_baseline``.

    A declared baseline is the only reference the assessment reports as
    health_declared; it is attributed to the declarer named in
    ``declared_by`` (a user-supplied string), never to the server. An empty
    measurement list withdraws the active baseline, and later assessments
    fall back to the automatic window while naming the withdrawal.
    """

    asset_id: str = Field(description="Asset the point belongs to (ledger id)")
    measurement_point_id: str = Field(description="The point (ledger id)")
    baseline_id: str = Field(
        description=(
            "Deterministic id of this baseline declaration (hash of the point, "
            "the sorted measurement ids and the declaration instant)"
        )
    )
    measurement_ids: list[str] = Field(
        description=(
            "Members of the baseline in acquisition order; empty for a withdrawal"
        )
    )
    members: list[dict[str, Any]] = Field(
        description=(
            "One entry per member: measurement_id, declaration_version of the "
            "measurement and point_declaration_version it was validated against "
            "(a later re-declaration excludes the member at query time with a "
            "qualification, never silently)"
        )
    )
    declared_by: str = Field(
        description=(
            "Who declared the baseline, as given by the caller; quoted verbatim "
            "in every assessment that uses it"
        )
    )
    note: Optional[str] = Field(
        None, description="Free-text note of the declarer, as given; None when absent"
    )
    declared_at: str = Field(description="Declaration instant (ISO 8601, UTC)")
    superseded_baseline_id: Optional[str] = Field(
        None,
        description=(
            "Id of the baseline that was active before this call; None when "
            "the point had none"
        ),
    )
    withdrawn: bool = Field(
        description="True when this call withdrew the active baseline (empty list)"
    )
    event_id: str = Field(description="Id of the appended ledger event")
    message: str = Field(description="One-paragraph summary of the outcome")


class AssetHistoryResult(BaseModel):
    """Outcome of ``get_asset_history``: the index of the assets, the history
    of one asset, or a typed miss.

    ``status`` discriminates the three shapes: 'index' (no asset_id given:
    ``assets`` lists at most the configured number of assets, ``truncated``
    says whether more exist), 'found' (``asset`` holds the history read from
    that ledger alone) and 'not_found' (an unknown asset or point, with the
    known ids and a suggestion; never an exception).
    """

    status: Literal["index", "found", "not_found"] = Field(
        description="'index', 'found' or 'not_found' (see the class description)"
    )
    assets: list[dict[str, Any]] = Field(
        description=(
            "Index entries (status 'index' only, else empty): asset_id, points "
            "(measurement_point_id, measurement_count, first_acquired_at, "
            "last_acquired_at, latest_lineage, baseline_declared, "
            "declaration_version), point_count, measurement_count, "
            "first_acquired_at, last_acquired_at, reattributed_count, "
            "event_count, ledger_bytes, integrity (counters)"
        )
    )
    asset: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "History of the asset (status 'found' only): summary, measurements "
            "newest first (measurement_id, measurement_point_id, acquired_at, "
            "signal_id, location, declaration_version, rpm, direction, "
            "sensor_id, lineages, snapshot_count, indicators preview from the "
            "latest snapshot, comparability grade and codes against the point, "
            "and acquisition_completeness: whether the import behind the "
            "current declaration leaves out rows that could be part of the "
            "acquisition, as partial_acquisition and excluded_rows, or null "
            "when no result is recorded for it, as for a signal loaded another "
            "way or imported before the check; it is not a health indicator and "
            "is unrelated to snapshot_status), measurement_count, truncated, "
            "point_declarations and baselines (current plus history per point), "
            "reattributed, integrity, event_count, ledger_bytes"
        ),
    )
    known_assets: list[str] = Field(
        description=(
            "Asset ids the ledger directory lists (the listed ones for the "
            "index, every id for a miss; empty for a found asset, whose ledger "
            "is the only one read)"
        )
    )
    known_points: list[str] = Field(
        description=(
            "Points of the asset (declared or named by its measurements) when "
            "the asset is known; empty otherwise"
        )
    )
    suggestion: Optional[str] = Field(
        None, description="Concrete next step on a miss; None otherwise"
    )
    truncated: bool = Field(
        description=(
            "True when the index holds fewer assets than exist, or the history "
            "fewer measurements than max_measurements would have to cover"
        )
    )
    message: str = Field(description="One-paragraph summary of the outcome")


class AssetChangeAssessment(BaseModel):
    """Outcome of ``assess_asset_change``: the change of one measurement point
    against its reference, or a typed reason why it cannot be assessed.

    ``status`` discriminates: 'assessed' fills reference, lineage, observed,
    derived, assessed, comparability and suggested_verification;
    'not_found' names the known assets and points with a suggestion;
    'insufficient_history' reports available versus required with a remedy;
    'processing_not_homogeneous' reports the snapshot lineages and the
    re-processing remedy. The reference is a declared baseline only when
    one was declared (health_declared True); otherwise it is the automatic
    window of the first comparable acquisitions, a relative comparison
    whose health is not declared.
    """

    status: Literal[
        "assessed",
        "not_found",
        "insufficient_history",
        "processing_not_homogeneous",
    ] = Field(description="Outcome discriminator (see the class description)")
    asset_id: str = Field(description="The assessed asset (ledger id)")
    measurement_point_id: str = Field(description="The assessed point (ledger id)")
    reference: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "The reference used: kind ('automatic_window' or "
            "'declared_baseline'), health_declared (True only for a declared "
            "baseline), message (cites declared_by, declared_at and note of a "
            "baseline verbatim), measurement_ids, count, acquired_from, "
            "acquired_to, provisional, statistics_quality ('relative_only', "
            "'provisional', 'full'), qualification_codes of the reference "
            "slots, outside_window, baseline, withdrawn_baseline, "
            "excluded_inside_span; None for a miss"
        ),
    )
    lineage: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "Processing lineage the assessment used: processing_id, "
            "algorithm_version, covered slots, candidates per lineage, "
            "current_processing_id, is_current, missing_for_current, "
            "stale_context; None unless assessed"
        ),
    )
    observed: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "Observed values: reference_statistics per indicator (mean, std, "
            "n, band, unit), latest values, latest_measurement_id, "
            "latest_acquired_at, evidence_presence per bearing label over the "
            "last K acquisitions (the raw presence the snapshots record: "
            "present_in_last_k, k, presence, latest_evidence_strength; "
            "relative_presence, true when the label's state is supported and "
            "its envelope amplitude is above the reference band and null for "
            "an acquisition not compared (left out by capture_comparison or "
            "without an envelope amplitude), and relative_present_in_last_k "
            "of relative_k compared acquisitions, all three null unless the "
            "label's basis in assessed.evidence is reference_relative; "
            "reference_present, the reference acquisitions with raw presence "
            "out of reference.count, null on a lineage other than the "
            "current one; tested_in_last_k and reference_tested, the last K "
            "and the reference acquisitions whose snapshot tested the label's "
            "line, that is, holds the label's bearing block and does not "
            "record the line as not testable, reference_tested null where "
            "reference_present is; an acquisition that did not test the line "
            "is unknown, never absent), capture_comparison (the "
            "reference median sampling rate and capture duration, the "
            "tolerance in percent, and the acquisitions whose capture differs "
            "or is not recorded, with their reasons: sampling_rate_differs, "
            "capture_duration_differs, capture_not_recorded), "
            "envelope_quantity (which stored reading of the envelope the "
            "envelope indicators and the bearing evidence of this assessment "
            "use, the same for every acquisition: used is 'line_amplitude', "
            "the amplitude of the envelope oscillation in the unit of the "
            "point, 'spectrum_bin', the largest bin of the envelope spectrum, "
            "which grows with the record length, or null when no evaluated "
            "acquisition has bearing labels; the line amplitude is used only "
            "when every evaluated acquisition with bearing labels holds it: "
            "slots_with_line_amplitude of slots_with_bearing_labels, out of "
            "slots_evaluated; slots_not_interpolated, per label the evaluated "
            "acquisitions whose line amplitude was not interpolated: the "
            "amplitude of the largest bin, which for a single line can be up "
            "to 15 percent below the line, or a tested window that holds no "
            "bin (amplitude 0, no reading); null for 'spectrum_bin'), "
            "indicators_unavailable with reasons (an envelope indicator needs "
            "a usable value in every evaluated acquisition: one missing, or "
            "listed in capture_comparison, makes it unavailable while it "
            "stays in the evaluated history), "
            "acquisitions_assessed, slots_assessed, measurement_ids_assessed; "
            "None unless assessed"
        ),
    )
    derived: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "Derived comparisons: deltas per indicator against the reference "
            "mean, exceedance_runs, drift regressions, iso_change (change "
            "against 25 percent of the ISO 20816-3 B/C boundary when group and "
            "support are known) and per_indicator classifications with their "
            "criterion; None unless assessed"
        ),
    )
    assessed: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "The verdict: classification ('no_change', 'isolated_episode', "
            "'unconfirmed_single_acquisition', 'persistent_change'), direction "
            "('increase' or 'decrease'), sudden, criterion, "
            "indicators_driving, onset_measurement_id, onset_acquired_at, "
            "onset_coincides_with (qualifications of the onset acquisition) "
            "and evidence per bearing label with its basis: "
            "'reference_relative' (classified on the current lineage from the "
            "reference-relative presence, relative_present_in_last_k of "
            "relative_k; an acquisition not compared is unknown, never "
            "counted as absent, and interrupts consecutive presence), 'legacy' "
            "(the evidence of an earlier lineage as "
            "recorded; the current algorithm's evidence is unavailable until "
            "re-processing) or 'unavailable' (not classifiable on the current "
            "lineage, the reason in its criterion); for legacy and unavailable "
            "evidence classification, persistent, consecutive, "
            "relative_present_in_last_k and relative_k are null, it is never "
            "in indicators_driving, and it is not a negative result; "
            "algorithm_version is the lineage's recorded algorithm version on "
            "every basis (null when not recorded); present_in_last_k and k "
            "keep the raw count; None unless assessed"
        ),
    )
    comparability: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "Comparability of the point's acquisitions: counts per grade, "
            "qualifications (code, count, detail), excluded measurements with "
            "reasons and collapsed duplicates; None for a miss"
        ),
    )
    suggested_verification: Optional[str] = Field(
        None,
        description=(
            "At most ONE verification sentence the evidence calls for; None "
            "when no verification is needed or the point was not assessed"
        ),
    )
    remedy: Optional[str] = Field(
        None,
        description=(
            "Concrete action for 'insufficient_history' or "
            "'processing_not_homogeneous': for the latter, the exact "
            "re-processing call while a call can act on an evaluated "
            "acquisition missing the current lineage, else the actions that "
            "close the gap with counts and measurement ids; None otherwise. "
            + _REPROCESS_STOP_RULE
        ),
    )
    suggestion: Optional[str] = Field(
        None, description="Concrete next step on 'not_found'; None otherwise"
    )
    known_assets: list[str] = Field(
        description="Asset ids the ledger directory lists (for a miss); else empty"
    )
    known_points: list[str] = Field(
        description="Points of a known asset when the point is unknown; else empty"
    )
    available: Optional[int] = Field(
        None,
        description="Usable acquisition slots available ('insufficient_history')",
    )
    required: Optional[int] = Field(
        None, description="Slots required ('insufficient_history')"
    )
    lineages: Optional[dict[str, int]] = Field(
        None,
        description=(
            "Covered evaluated slots per processing lineage "
            "('processing_not_homogeneous')"
        ),
    )
    evaluated_slots: Optional[int] = Field(
        None,
        description="Evaluated slots, reference plus post-reference ('processing_not_homogeneous')",
    )
    missing_for_current: Optional[int] = Field(
        None,
        description=(
            "Evaluated slots without a snapshot on the current lineage "
            "('processing_not_homogeneous')"
        ),
    )
    current_processing_id: Optional[str] = Field(
        None,
        description="The current processing lineage ('processing_not_homogeneous')",
    )
    reprocess: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "Outcome of the re-processing call run before the assessment when "
            "reprocess=True, None when reprocess was False: processing_id; the "
            "counts stale, reprocessed, not_reprocessable, up_to_date, "
            "remaining, unresolved, superseded and earlier_in_sequence; "
            "sequence_state ('continue', 'complete' or 'exhausted'); groups "
            "(the point's measurements in six groups, each with its count, at "
            "most 50 measurement_ids and truncated); results (each measurement "
            "attempted or found not reprocessable in this call: outcome, "
            "reason_code, reason, action_id, location, location_used, "
            "attempted, snapshot_id); needs_action (one entry per reason_code "
            "with its exact count, at most 50 ids in all, and actions: a list "
            "of {action_id, action} that gives once the text of each action_id "
            "a failure of this response references, or the plain action of the "
            "code when none of its failures is detailed here); earlier_failures "
            "(each with reason_code, action_id and "
            "location), earlier_by_reason and earlier_not_detailed (what earlier "
            "calls of the sequence found; the reasons of failures not detailed "
            "are in the responses that found them, or one new sequence lists "
            "them again); cursor (the token received), restarted (why a token "
            "was not used), next_cursor, next_call (the exact call to make "
            "next, or None once the sequence is complete or exhausted) and "
            "message. " + _REPROCESS_STOP_RULE
        ),
    )
    message: str = Field(description="One-paragraph summary of the outcome")


# ---------------------------------------------------------------------------
# Shaft-order evidence (experimental)
# ---------------------------------------------------------------------------

ShaftOrderUntestableReason = Literal[
    "above_frequency_range",
    "order_windows_overlap",
    "search_window_too_narrow",
    "noise_floor_not_estimable",
]
ShaftFaultFamily = Literal["unbalance", "misalignment", "looseness", "resonance"]
ShaftFaultStatus = Literal[
    "insufficient_data",
    "not_observed",
    "inconclusive",
    "not_assessable_from_record",
]
ShaftDirection = Literal["horizontal", "vertical", "axial", "x", "y", "z"]
ShaftParameterSource = Literal["explicit", "measurement", "point", "none"]
ShaftDetail = Literal["summary", "full"]
ShaftObservationCode = Literal[
    "one_x_dominant",
    "harmonic_at_least_one_x",
    "harmonic_above_floor_without_one_x",
    "axial_exceeds_radial",
    "half_order_lines",
    "half_orders_present",
]
ShaftFaultReason = Literal[
    "generated_without_noise",
    "one_x_untestable",
    "unit_undeclared",
    "no_half_order_testable",
    "level_unit_undeclared",
    "level_class_undeclared",
    "level_outside_scope",
    "level_not_evaluable",
    "level_not_elevated",
    "conflicting_observations",
    "axial_channel_missing",
    "radial_channel_undeclared",
    "direction_undeclared",
    "shaft_frequency_declared",
    "line_frequency_multiple",
    "single_record_insufficient",
    "half_orders_not_specific",
    "attribution_not_validated",
    "speed_changed",
]


class ShaftLineFrequencyMultiple(BaseModel):
    """A multiple of the electrical line frequency inside an order window."""

    line_frequency_hz: float = Field(description="Line frequency checked (Hz)")
    multiple: int = Field(description="Multiple of the line frequency (1 to 4)")
    frequency_hz: float = Field(description="multiple x line_frequency_hz (Hz)")
    declared: bool = Field(
        description=(
            "True for the declared line frequency; False when none was declared and "
            "50 or 60 Hz was checked"
        )
    )


class ShaftOrderLine(BaseModel):
    """The line test of one shaft order on the amplitude spectrum.

    Serialized without its null and empty fields (all of them optional), so an
    untestable or non-significant line stays short in the response.
    """

    @model_serializer(mode="wrap")
    def _omit_empty(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        return {k: v for k, v in data.items() if v is not None and v != []}

    order: float = Field(description="Shaft order (0.5, 1, 1.5, ...)")
    expected_hz: float = Field(description="order x shaft_hz (Hz)")
    half_width_hz: float = Field(description="Half-width of the search window (Hz)")
    testable: bool = Field(description="Whether the record could test this line")
    untestable_reason: Optional[ShaftOrderUntestableReason] = Field(
        None, description="Why the line could not be tested"
    )
    significant: bool = Field(
        description=(
            "The strongest bin of the window is a local maximum above the threshold: a "
            "periodic component stands above the local noise floor. Not abnormality."
        )
    )
    frequency_hz: Optional[float] = Field(
        None, description="Interpolated frequency of the strongest bin (Hz)"
    )
    amplitude: Optional[float] = Field(
        None,
        description=(
            "Peak-bin amplitude in the server's FFT convention (Hamming, 2|X|/N, no gain "
            "correction: a sinusoid of amplitude A on a bin reads about 0.54 A), in the "
            "signal's unit"
        ),
    )
    amplitude_estimate: Optional[float] = Field(
        None,
        description=(
            "Significant lines only: 0-to-peak amplitude of the sinusoid from the "
            "main-lobe power less the noise floor, independent of where it falls between "
            "bins, in the signal's unit"
        ),
    )
    velocity_amplitude_mm_s: Optional[float] = Field(
        None,
        description=(
            "amplitude_estimate as a 0-to-peak velocity in mm/s (declared unit only; an "
            "acceleration divided by 2 pi f)"
        ),
    )
    level_db: Optional[float] = Field(
        None, description="Power of the strongest bin over the local noise floor (dB)"
    )
    threshold_db: Optional[float] = Field(
        None, description="Threshold the level had to exceed (dB over the floor)"
    )
    beyond_conventional_bandwidth: bool = Field(
        description=(
            "The window reaches above fs / 2.56, where an acquisition anti-aliasing filter "
            "may attenuate the line"
        )
    )
    line_frequency_multiples: list[ShaftLineFrequencyMultiple] = Field(
        default_factory=list,
        description="Line-frequency multiples inside this window (integer orders only)",
    )


class ShaftSpeedSearch(BaseModel):
    """The search for the 1x line in the declared speed's window."""

    status: Literal["located", "not_significant", "ambiguous", "untestable"] = Field(
        description=(
            "'located' (exactly one significant line), 'not_significant', 'ambiguous' "
            "(several competing significant lines; none is taken as 1x) or 'untestable'"
        )
    )
    half_width_hz: float = Field(description="Half-width of the 1x search window (Hz)")
    peak_hz: Optional[float] = Field(
        None, description="Strongest bin in the window (Hz)"
    )
    level_db: Optional[float] = Field(None, description="Its level over the floor (dB)")
    threshold_db: Optional[float] = Field(
        None, description="Threshold (dB over the floor)"
    )
    competing_hz: list[float] = Field(
        default_factory=list,
        description="Competing significant lines (Hz), at most the five strongest",
    )
    competing_count: int = Field(0, description="Number of competing significant lines")
    untestable_reason: Optional[ShaftOrderUntestableReason] = Field(
        None, description="Why the window could not be tested"
    )


class ShaftSpeed(BaseModel):
    """The shaft frequency the orders are measured from, and where it came from."""

    declared_rpm: float = Field(description="Speed used (rpm); see parameter_sources")
    declared_shaft_hz: float = Field(description="declared_rpm / 60 (Hz)")
    tolerance_pct: float = Field(description="Declared speed uncertainty (percent)")
    shaft_hz: float = Field(description="Shaft frequency used for the orders (Hz)")
    source: Literal["located_line", "declared"] = Field(
        description=(
            "'located_line' (interpolated 1x line, one bin of uncertainty) or 'declared' "
            "(declared speed with its full uncertainty)"
        )
    )
    uncertainty_hz: float = Field(description="Uncertainty of shaft_hz (Hz)")
    deviation_from_declared_pct: float = Field(
        description="(shaft_hz - declared_shaft_hz) / declared_shaft_hz in percent"
    )
    search: ShaftSpeedSearch = Field(description="The 1x search")


class ShaftOrderAnalysis(BaseModel):
    """What was analyzed."""

    samples: int = Field(description="Samples analyzed")
    total_samples: int = Field(description="Samples in the record")
    truncated: bool = Field(
        description="True when only the leading samples were analyzed (bounded length)"
    )
    sampling_rate_hz: float = Field(description="Sampling rate (Hz)")
    duration_s: float = Field(description="Duration analyzed (s)")
    frequency_resolution_hz: float = Field(description="fs / samples (Hz)")
    revolutions: float = Field(description="Shaft revolutions at the declared speed")
    conventional_bandwidth_hz: float = Field(description="fs / 2.56 (Hz)")


class ShaftUnit(BaseModel):
    signal_unit: Optional[str] = Field(None, description="Declared unit, or None")
    quantity: Optional[Literal["acceleration", "velocity"]] = Field(
        None, description="Quantity of the declared unit, or None"
    )


class ShaftVelocityBand(BaseModel):
    """Velocity power of the ISO 20816-3 band and the 1X share of it."""

    status: Literal["computed", "not_computed"] = Field(
        description="Whether it was computed"
    )
    reason: Optional[Literal["unit_undeclared", "band_empty"]] = Field(
        None, description="Why it was not computed"
    )
    low_hz: float = Field(description="Lower band edge (Hz)")
    high_hz: float = Field(
        description="Upper band edge, at most half the sampling rate (Hz)"
    )
    truncated: bool = Field(
        description="True when half the sampling rate is below 1 kHz"
    )
    velocity_rms_mm_s: Optional[float] = Field(
        None,
        description=(
            "RMS velocity of the band from the amplitude spectrum, the denominator of "
            "one_x_share; not the ISO severity value (see level_context)"
        ),
    )
    one_x_share: Optional[float] = Field(
        None,
        description="Share of the band's velocity power carried by the 1X line (0 to 1)",
    )


class ShaftTimeDomain(BaseModel):
    """Screening statistics of the analyzed samples (never diagnostic alone)."""

    rms: Optional[float] = Field(None, description="RMS in the signal's unit")
    kurtosis_excess: Optional[float] = Field(
        None, description="Excess kurtosis (0 for a Gaussian signal)"
    )
    crest_factor: Optional[float] = Field(
        None, description="Peak over RMS; None for a constant record"
    )


class ShaftStationarity(BaseModel):
    """Whether the 1x frequency differs between the two halves of the record."""

    status: Literal["assessed", "not_assessed"] = Field(
        description="Whether it was assessed"
    )
    reason: Optional[Literal["record_too_short", "1x_not_located_in_both_halves"]] = (
        Field(None, description="Why it was not assessed")
    )
    frequency_hz: Optional[list[float]] = Field(
        None, description="1x frequency per half (Hz)"
    )
    amplitude: Optional[list[float]] = Field(
        None, description="1x peak-bin amplitude per half (server FFT convention)"
    )
    frequency_resolution_hz: Optional[float] = Field(
        None, description="Frequency resolution of a half (Hz)"
    )
    drift_hz: Optional[float] = Field(
        None, description="Difference of the two frequencies (Hz)"
    )
    speed_changed: Optional[bool] = Field(
        None, description="True when the drift exceeds one bin of a half"
    )


class ShaftOrderChannel(BaseModel):
    """The shaft-order measurements of one channel."""

    signal_id: str = Field(description="Stored signal")
    direction: Optional[ShaftDirection] = Field(
        None,
        description="Declared direction (horizontal, vertical, axial, x, y, z) or None",
    )
    direction_source: ShaftParameterSource = Field(
        "none",
        description=(
            "'explicit' (the directions argument), 'measurement' (the companion's "
            "declaration) or 'none'"
        ),
    )
    location: Optional[str] = Field(
        None,
        description=(
            "Declared measurement point (asset/point), or None; channels declaring "
            "different locations are never compared"
        ),
    )
    analysis: ShaftOrderAnalysis
    speed: ShaftSpeed
    unit: ShaftUnit
    line_frequency_hz: Optional[float] = Field(
        None,
        description="Declared electrical supply frequency (Hz), or None",
    )
    lines: list[ShaftOrderLine] = Field(
        description=(
            "detail 'full': one entry per order, in order; detail 'summary': the "
            "significant lines only"
        )
    )
    untestable_orders: list[float] = Field(
        default_factory=list, description="Orders the record could not test"
    )
    significant_orders: list[float] = Field(
        description="Orders with a significant line"
    )
    velocity_band: ShaftVelocityBand
    time_domain: ShaftTimeDomain
    stationarity: ShaftStationarity


class ShaftCrossChannelRatio(BaseModel):
    """A velocity amplitude ratio between declared directions (descriptor only)."""

    kind: Literal["axial_over_radial", "horizontal_over_vertical"]
    order: float = Field(description="Shaft order compared")
    numerator_signal_id: str
    denominator_signal_id: str
    status: Literal[
        "computed", "not_computed", "not_comparable_speed", "not_comparable_location"
    ] = Field(
        description=(
            "'not_computed' when a line is not significant in both channels or a unit is "
            "undeclared; 'not_comparable_speed' when the channels see different shaft "
            "frequencies; 'not_comparable_location' when they declare different "
            "measurement points"
        )
    )
    ratio: Optional[float] = Field(None, description="Velocity amplitude ratio")


class ShaftLevelZone(BaseModel):
    signal_id: str
    zone: Literal["A", "B", "C", "D"]
    rms_velocity_mm_s: float


class ShaftLevelContext(BaseModel):
    """Overall vibration severity (ISO 20816-3) used as context, never as a fault."""

    status: Literal["assessed", "not_assessed"]
    reason: Optional[ShaftFaultReason] = Field(
        None, description="Why it was not assessed"
    )
    zone: Optional[Literal["A", "B", "C", "D"]] = Field(
        None,
        description=(
            "Highest zone over the steady channels with a declared horizontal or "
            "vertical direction. ISO 20816-3 zones apply to machines above 15 kW, "
            "120 to 30 000 r/min, in steady state; outside that scope the zone is not "
            "a valid context"
        ),
    )
    rms_velocity_mm_s: Optional[float] = Field(
        None, description="RMS velocity of that channel"
    )
    signal_id: Optional[str] = Field(None, description="Channel with the highest zone")
    machine_group: Optional[int] = Field(
        None, description="Declared machine group, or None"
    )
    support_type: Optional[str] = Field(
        None, description="Declared support type, or None"
    )
    machine_power_kw: Optional[float] = Field(
        None, description="Declared machine power (kW), or None"
    )
    detail: Optional[str] = Field(
        None,
        description="The severity evaluation's own refusal for a channel it could not assess",
    )
    zones: list[ShaftLevelZone] = Field(
        default_factory=list, description="Zone per channel"
    )


class ShaftEvidenceObservation(BaseModel):
    """One observation of the record, with the values behind it."""

    code: ShaftObservationCode = Field(description="Closed observation code")
    statement: str = Field(
        description="Server sentence fragment stating the observation"
    )
    channels: list[str] = Field(description="Signals the observation rests on")
    values: dict[str, Any] = Field(description="Computed values behind the statement")
    sources: list[str] = Field(description="Keys into the result's sources")


class ShaftFaultHypothesis(BaseModel):
    """The evidence assessment of one fault family (experimental)."""

    family: ShaftFaultFamily
    status: ShaftFaultStatus = Field(
        description=(
            "'inconclusive' (pattern observed; no fault is attributed, see reasons), "
            "'not_observed' (pattern absent; does not exclude the fault), "
            "'insufficient_data', or 'not_assessable_from_record' (resonance, "
            "always). No status attributes a fault."
        )
    )
    pattern_observed: Optional[bool] = Field(
        None,
        description=(
            "True when the pattern this assessment uses is observed, False when it is "
            "absent (not_observed), None when it could not be assessed. An observed "
            "pattern is evidence, not a fault attribution"
        ),
    )
    statement: str = Field(
        description="Server sentence; quote it, never restate it more strongly"
    )
    pattern_definition: str = Field(
        description=(
            "How this assessment defines the family's pattern: its own fixed cut "
            "points, not validated thresholds"
        )
    )
    reasons: list[ShaftFaultReason] = Field(
        description="Why inconclusive or insufficient"
    )
    supporting: list[ShaftEvidenceObservation] = Field(
        description="Observations that match the pattern this assessment uses"
    )
    conflicting: list[ShaftEvidenceObservation] = Field(
        description="Observations the family's mechanism alone does not explain"
    )
    missing: list[str] = Field(description="Measurements that would discriminate")
    alternatives: list[str] = Field(
        description="Other explanations the record cannot exclude"
    )
    sources: list[str] = Field(description="Keys into the result's sources")


class ShaftEvidenceSource(BaseModel):
    key: str
    citation: str
    access: str = Field(description="How much of the source was read")
    supports: Optional[str] = Field(
        None,
        description="What the assessment takes from it (detail 'full' only)",
    )


class ShaftFaultEvidenceResult(BaseModel):
    """Experimental shaft-order evidence assessment for unbalance, misalignment, looseness.

    Measured lines, a severity context and, per fault family, supporting and
    conflicting observations, missing measurements and alternatives. No
    outcome is a diagnosis.
    """

    experimental: Literal[True] = Field(
        description="Always True: patterns not validated"
    )
    detail: ShaftDetail = Field(
        description=(
            "'summary' (default: hypotheses, severity context, limitations and the "
            "significant lines) or 'full' (every order line, every cross-channel "
            "comparison, the full line-test policy and source texts)"
        )
    )
    assessment_version: int = Field(description="Version of the assessment rules")
    scope_statement: str = Field(description="What the assessment is and is not")
    limitations: list[str] = Field(
        description="What the result cannot establish, stated with every result"
    )
    summary: str = Field(
        description="Server sentence; quote it, never restate it more strongly"
    )
    rpm: float = Field(description="Speed used (rpm); see parameter_sources")
    parameter_sources: dict[str, ShaftParameterSource] = Field(
        description=(
            "Where rpm, machine_group, support_type and machine_power_kw came from: "
            "'explicit', 'measurement' (rpm only), 'point' or 'none'"
        )
    )
    channels: list[ShaftOrderChannel]
    cross_channel: list[ShaftCrossChannelRatio] = Field(
        description=(
            "Velocity ratios between declared directions (descriptors only); detail "
            "'summary' keeps the computed ones"
        )
    )
    level_context: ShaftLevelContext
    hypotheses: list[ShaftFaultHypothesis] = Field(
        description="One entry per family: unbalance, misalignment, looseness, resonance"
    )
    order_line_policy: dict[str, Any] = Field(
        description=(
            "Line test policy and its limits; detail 'summary' keeps the method, the "
            "version, the nominal budget and the measured false-alarm rates"
        )
    )
    sources: list[ShaftEvidenceSource]
