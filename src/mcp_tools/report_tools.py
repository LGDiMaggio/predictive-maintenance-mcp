"""MCP tools for report generation and visualization (ISO 13374 Block 6).

Logging note
------------
Every tool here takes a ``ctx`` parameter it never uses. That is deliberate,
not leftover: ``tests/fixtures/tool_inventory.json`` pins ``context_kwarg``
per tool, so dropping the parameter would be a protocol-visible change to
the tool surface.

What changed in 0.12.0 is *how* progress is emitted, not whether tools
accept a context. SEP-2577 deprecated the MCP logging capability with no
in-protocol replacement, so narration goes to this module's logger, which
``server.configure_logging`` binds to stderr — stdout is the stdio
transport's JSON-RPC channel. Clients no longer receive progress
notifications; any fact a caller needs is carried by the return value.
"""

import logging
import json
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from mcp.server.mcpserver import MCPServer, Context

from .. import config
from ..config import MODELS_DIR, REPORTS_DIR
from ..decision_support.advisory import build_advisory
from ..decision_support.anomaly_labels import expected_prediction
from ..decision_support.diagnosis_pipeline import (
    diagnose_vibration as _diagnose_vibration,
)
from ..diagnostics.bearing_analyzer import check_frequency_set
from ..diagnostics.bearing_claims import (
    CLAIM_SENTENCES,
    acquisition_eligibility_from_companion,
)
from ..figures import build_annotated_envelope_figure
from ..models import StoredSignalInfo
from ..path_safety import safe_resolve
from ..report_generator import (
    save_fft_report,
    save_envelope_report,
    save_integrated_diagnostic_report,
    save_iso_report,
    read_report_metadata,
    list_reports,
    save_diagnostic_report_docx,
    timestamped_report_name,
)
from ..signal_processing.features import (
    MODEL_SEGMENT_REMEDY,
    extract_time_domain_features,
    plan_segments,
    segment_features,
)
from ..signal_validation import (
    InvalidInputError,
    validate_expected_frequencies,
    validate_overlap_ratio,
    validate_rpm,
    validate_segment_duration,
)
from ._call_origin import SignalFileAccess, signal_file_access
from ._utils import refusal_boundary, resolve_model_paths, resolve_signal

# Canonical modular twin of the ISO evaluation tool (module-level function
# since U6) — replaces the former runtime import from the deprecated monolith.
from .diagnostics_tools import (
    assess_severity,
    asset_history_of,
    checked_anomaly_model,
    declared_rpm,
    load_anomaly_model,
    refuse_incompatible_signal,
)
from ..signal_processing.spectral import (
    amplitude_spectrum,
    envelope_analysis_arrays,
    envelope_spectrum_arrays,
    resolve_envelope_band,
    validate_bandpass_band,
)

logger = logging.getLogger(__name__)


def _companion_metadata(
    info: StoredSignalInfo, access: SignalFileAccess = "all"
) -> dict:
    """Read the companion _metadata.json of a stored signal's source file.

    Used only for OPTIONAL extras (e.g. reference bearing frequencies) —
    sampling rate and unit always come from the repository entry itself. The
    import never reads a companion, so an imported signal has none. A file
    that cannot be read, or holds anything but a JSON object, supplies
    nothing. *access* is the caller's (see ``signal_file_access``).
    """
    if access == "none" or info.import_provenance:
        return {}
    src = Path(info.filepath)
    meta_path = src.parent / f"{src.stem}_metadata.json"
    if access == "data_dir":
        try:
            safe_resolve(config.DATA_DIR, str(meta_path))
        except (ValueError, OSError, RuntimeError):
            return {}
    if not meta_path.exists():
        return {}
    try:
        with open(meta_path, encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception as exc:
        # The kind of failure only: the path and the parser's message are
        # file text.
        logger.warning(
            "Companion metadata of signal '%s' could not be read (%s)",
            info.signal_id,
            type(exc).__name__,
        )
        return {}
    return metadata if isinstance(metadata, dict) else {}


async def generate_diagnostic_report_docx(
    signal_id: str,
    sections: dict[str, Any],
    title: str | None = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """
    Generate a structured Word (.docx) diagnostic report for a stored signal.

    Requires: ``pip install predictive-maintenance-mcp[docx]``

    ``sections`` is a dict whose keys define what to include (all optional):
      - statistics:           dict  (RMS, Kurtosis, Crest Factor …)
      - fft_peaks:            list  [{frequency, magnitude_db, note}, …]
      - envelope_peaks:       list  [{frequency, magnitude_db, match}, …]
      - bearing_frequencies:  dict  {BPFO, BPFI, BSF, FTF}
      - iso:                  dict  (mapped from assess_severity output)
      - diagnosis:            str   (free-text diagnostic summary)

    Args:
        signal_id: ID of the stored signal (from load_signal); used for
            the report title / filename.
        sections: Content sections to include (see above)
        title: Optional custom report title
        ctx: MCP context. Unused — see this module's docstring on logging.

    Returns:
        Dictionary with file_path, file_name, and per-section summary.

    Raises:
        ValueError: If the signal_id is not loaded, or python-docx is
            not installed.
    """
    # Validate the handle: reports are only produced for loaded signals.
    resolve_signal(signal_id, require_sampling_rate=False)

    logger.info(f"Generating DOCX diagnostic report for '{signal_id}'")

    # Raises ValueError when the optional python-docx dependency is missing
    # (error contract: failures raise, never error-shaped dicts).
    result = save_diagnostic_report_docx(signal_id, sections, title=title)

    logger.info(f"DOCX report saved: {result['file_name']}")

    return result


async def plot_signal(
    signal_id: str,
    time_range: Optional[list[float]] = None,
    show_statistics: bool = True,
    title: Optional[str] = None,
    ctx: Context | None = None,
) -> str:
    """
    Generate interactive time-domain plot for a stored signal.

    Creates an interactive HTML plot showing the signal in the time domain.
    Useful for inspecting signal quality, identifying anomalies, and
    visualizing transients. Requires the signal loaded via load_signal()
    first; the sampling rate comes from the stored signal metadata.

    Args:
        signal_id: ID of the stored signal (from load_signal).
        time_range: [start_time, end_time] in seconds to zoom on a portion (optional)
        show_statistics: Show RMS, peak levels as horizontal lines (default: True)
        title: Custom plot title (optional)
        ctx: MCP context. Unused — see this module's docstring on logging.

    Returns:
        Path to generated HTML file

    Raises:
        ValueError: If the signal_id is not loaded, or the stored signal
            has no sampling rate.

    Example:
        plot_signal(
            "bearing_signal",
            time_range=[0.1, 0.3],  # Zoom on 100-300 ms
            show_statistics=True
        )
    """
    logger.info(f"Generating time-domain plot for '{signal_id}'...")

    signal_data, info = resolve_signal(signal_id)
    sampling_rate = info.sampling_rate

    # Time array
    n = len(signal_data)
    time = np.arange(n) / sampling_rate

    # Apply time range filter if specified
    if time_range:
        mask = (time >= time_range[0]) & (time <= time_range[1])
        time_plot = time[mask]
        signal_plot = signal_data[mask]
    else:
        time_plot = time
        signal_plot = signal_data

    # Calculate statistics
    rms = np.sqrt(np.mean(signal_plot**2))
    peak_pos = np.max(signal_plot)
    peak_neg = np.min(signal_plot)
    mean_val = np.mean(signal_plot)

    # Create plot
    fig = go.Figure()

    # Main signal
    fig.add_trace(
        go.Scatter(
            x=time_plot,
            y=signal_plot,
            mode="lines",
            name="Signal",
            line=dict(color="blue", width=1),
            hovertemplate="Time: %{x:.4f} s<br>Amplitude: %{y:.4f}<extra></extra>",
        )
    )

    # Add statistical reference lines if requested
    if show_statistics:
        # RMS lines
        fig.add_trace(
            go.Scatter(
                x=[time_plot[0], time_plot[-1]],
                y=[rms, rms],
                mode="lines",
                name=f"RMS (+{rms:.4f})",
                line=dict(color="green", width=2, dash="dash"),
                hovertemplate=f"RMS: {rms:.4f}<extra></extra>",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[time_plot[0], time_plot[-1]],
                y=[-rms, -rms],
                mode="lines",
                name=f"RMS (−{rms:.4f})",
                line=dict(color="green", width=2, dash="dash"),
                showlegend=False,
                hovertemplate=f"RMS: -{rms:.4f}<extra></extra>",
            )
        )

        # Peak lines
        fig.add_trace(
            go.Scatter(
                x=[time_plot[0], time_plot[-1]],
                y=[peak_pos, peak_pos],
                mode="lines",
                name=f"Peak (+{peak_pos:.4f})",
                line=dict(color="red", width=1, dash="dot"),
                hovertemplate=f"Peak: {peak_pos:.4f}<extra></extra>",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[time_plot[0], time_plot[-1]],
                y=[peak_neg, peak_neg],
                mode="lines",
                name=f"Peak (−{abs(peak_neg):.4f})",
                line=dict(color="red", width=1, dash="dot"),
                hovertemplate=f"Peak: {peak_neg:.4f}<extra></extra>",
            )
        )

        # Mean line
        if abs(mean_val) > 1e-6:  # Only show if mean is significant
            fig.add_trace(
                go.Scatter(
                    x=[time_plot[0], time_plot[-1]],
                    y=[mean_val, mean_val],
                    mode="lines",
                    name=f"Mean ({mean_val:.4f})",
                    line=dict(color="orange", width=1, dash="dashdot"),
                    hovertemplate=f"Mean: {mean_val:.4f}<extra></extra>",
                )
            )

    # Layout
    plot_title = title or f"Time-Domain Signal - {signal_id}"
    duration = time_plot[-1] - time_plot[0]

    fig.update_layout(
        title=plot_title,
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        hovermode="x unified",
        template="plotly_white",
        width=1200,
        height=600,
        showlegend=True,
        annotations=[
            dict(
                text=f"Duration: {duration:.3f} s | Samples: {len(signal_plot)} | Fs: {sampling_rate} Hz",
                xref="paper",
                yref="paper",
                x=0.5,
                y=-0.15,
                showarrow=False,
                font=dict(size=10, color="gray"),
            )
        ],
    )

    # Save HTML to reports directory (timestamped: runs never overwrite)
    output_file = REPORTS_DIR / timestamped_report_name("plot_signal", signal_id)
    fig.write_html(str(output_file))

    logger.info(f"Plot saved to {output_file.name}")
    logger.info("To view report metadata: list_html_reports(file_name=...)")

    return f"Interactive plot saved to: {output_file}\nUse list_html_reports() to see all reports, or open file in browser"


async def generate_fft_report(
    signal_id: str,
    max_freq: float = 5000.0,
    num_peaks: int = 15,
    rpm: Optional[float] = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """
    Generate an interactive FFT spectrum report (HTML) for a stored signal.

    Saves a self-contained Plotly HTML report (spectrum in dB, automatic
    peak detection, harmonic labels) to the reports/ directory with a
    timestamped filename — consecutive runs produce distinct files.
    Requires the signal loaded via load_signal() first; the sampling
    rate comes from the stored signal metadata.

    Args:
        signal_id: ID of the stored signal (from load_signal).
        max_freq: Maximum frequency to display (Hz). Default 5000 Hz
        num_peaks: Number of peaks to detect and label. Default 15
        rpm: Optional shaft speed in RPM — peaks at integer multiples
            of rpm/60 Hz are labeled as 1x/2x/... harmonics. Omit it when
            unknown; a given value must be positive and finite.
        ctx: MCP context. Unused — see this module's docstring on logging.

    Returns:
        Dictionary with file path, metadata, and summary (NO HTML content)

    Raises:
        ValueError: If a given rpm is not a positive finite number, if the
            signal_id is not loaded, or if the stored signal has no
            sampling rate.
    """
    if rpm is not None:
        validate_rpm(rpm, source="the rpm parameter", optional=True)

    logger.info(f"Generating FFT report for '{signal_id}'...")

    signal_data, info = resolve_signal(signal_id)
    sampling_rate = info.sampling_rate

    # Amplitude spectrum over the whole signal: the shared core of
    # spectral.py (Hamming window, 2|X|/N), the same one analyze_fft plots.
    frequencies, magnitudes = amplitude_spectrum(signal_data, sampling_rate)

    # Generate and save report (signal_id is the report's signal label).
    # rpm is user-facing; the engine labels harmonics in Hz.
    result = save_fft_report(
        signal_file=signal_id,
        sampling_rate=sampling_rate,
        frequencies=frequencies,
        magnitudes=magnitudes,
        signal_data=signal_data,
        max_freq=max_freq,
        num_peaks=num_peaks,
        rotation_freq=(rpm / 60.0) if rpm is not None else None,
    )

    logger.info(result["message"])
    logger.info(f"Report location: {result['file_path']}")

    return result


async def generate_envelope_report(
    signal_id: str,
    filter_low: float = 500.0,
    filter_high: Optional[float] = None,
    max_freq: float = 500.0,
    num_peaks: int = 15,
    bearing_freqs: Optional[dict[str, float]] = None,
    ctx: Context | None = None,
    rpm: Optional[float] = None,
) -> dict[str, Any]:
    """
    Generate professional envelope analysis report (HTML) for a stored signal.

    Generates a professional HTML report file instead of inline content.
    Saves to reports/ directory. Requires the signal loaded via
    load_signal() first; the sampling rate comes from the stored signal
    metadata. Reference bearing frequencies (BPFO/BPFI/BSF/FTF) can be
    passed explicitly or, if omitted, are read from the source file's
    companion _metadata.json when present.

    With reference frequencies, the report runs the bearing line test of
    check_bearing_faults on the envelope spectrum it plots (same band) and
    marks only the candidate lines of that test's claim; it states the claim
    and draws each window at the line tested (2 x BSF for the rolling
    element). The shaft speed of the sideband and shaft-order tests is the
    rpm parameter when given, else the one the signal declares (the rpm of
    the companion's "measurement" object, else the measurement point's
    nominal_rpm); it is never estimated, and never inferred from the
    reference frequencies. Without a speed those tests do not run, the
    report and every label say so, and an indicated bearing type is stated
    as qualified (shaft_tests_not_run), never as single-spectrum evidence.
    The bearing evidence is experimental: it reports lines that a bearing in
    good condition can show too.
    Without reference frequencies no line test runs: the report shows the
    spectrum and its peaks and states no claim, with or without rpm.

    Args:
        signal_id: ID of the stored signal (from load_signal).
        filter_low: Bandpass filter low cutoff (Hz). Default 500 Hz
        filter_high: Bandpass filter high cutoff (Hz). Default (None)
            adapts to the signal: min(5000, Nyquist-1). An explicit value
            above Nyquist is rejected, never clamped.
        max_freq: Max envelope spectrum frequency to display. Default 500 Hz
        num_peaks: Number of peaks to detect. Default 15
        bearing_freqs: Optional dict with BPFO, BPFI, BSF, FTF in Hz, each
            positive and finite
        ctx: MCP context. Unused — see this module's docstring on logging.
        rpm: Optional measured shaft speed in RPM for the line test's
            sideband and shaft-order tests; it takes precedence over the
            speed the signal declares. Omit it when unknown; a given value
            must be positive and finite.

    Returns:
        Dictionary with file path, metadata, and summary (NO HTML content):
        bearing_matches holds one label per marked line, bearing_assessment
        the line test's claim statement (None without reference
        frequencies). metadata.rpm is the shaft speed the line test used and
        metadata.rpm_source where it came from ("explicit", "measurement" or
        "point", as diagnose_vibration's parameter_sources name them); both
        None when no line test ran or it ran without a speed.

    Raises:
        ValueError: If a given rpm is not a positive finite number, if
            bearing_freqs holds a value that is not a positive finite number
            (every such label is listed), if the signal_id is not loaded, if
            the stored signal has no sampling rate, or if no rpm is given and
            the signal's declared speed is malformed.

    Example:
        >>> # Bearing frequencies computed for YOUR bearing and rpm (example values at 1797 RPM)
        >>> result = generate_envelope_report(
        ...     "real_train_OuterRaceFault_1",
        ...     bearing_freqs={"BPFO": 107.36, "BPFI": 162.19, "BSF": 70.58, "FTF": 11.93},
        ...     rpm=1797,
        ... )
    """
    if rpm is not None:
        rpm = validate_rpm(rpm, source="the rpm parameter", optional=True)
    if bearing_freqs is not None:
        validate_expected_frequencies(bearing_freqs, name="bearing_freqs")

    logger.info(f"Generating envelope analysis report for '{signal_id}'...")

    signal_data, info = resolve_signal(signal_id)
    sampling_rate = info.sampling_rate

    # Resolve the default upper edge fs-aware: the fixed 5000 Hz default used
    # to exceed Nyquist on sub-10 kHz signals and raise. A None (default)
    # filter_high adapts to the signal; an explicit value is honored as-is and
    # still validated (an over-Nyquist band the caller asked for is never
    # clamped silently). min(5000, Nyquist-1) matches the digital-filter
    # corner realized below and compute_envelope_spectrum's own default.
    if filter_high is None:
        default_high = min(5000.0, sampling_rate / 2 - 1.0)
        if 0 < filter_low < 5000.0 and default_high <= filter_low:
            raise ValueError(
                f"At fs={sampling_rate:g} Hz the envelope band of this report, "
                f"from {filter_low:g} Hz to just below the Nyquist frequency "
                f"({sampling_rate / 2:g} Hz), is empty, so no envelope spectrum "
                f"can be computed. Re-acquire the signal at a higher sampling "
                f"rate, then re-run the report, or pass filter_low and "
                f"filter_high below the Nyquist frequency, with filter_low below "
                f"filter_high."
            )
        filter_high = default_high

    # U9 band-validation sweep: an invalid band vs Nyquist raises — this
    # used to feed scipy an unnormalizable corner (or silently mis-filter).
    validate_bandpass_band(filter_low, filter_high, sampling_rate)

    # Optional extras: reference bearing frequencies from the companion
    # metadata of the source file (never required).
    if bearing_freqs is None:
        metadata = _companion_metadata(info, signal_file_access(ctx))
        if any(k in metadata for k in ("BPFO", "BPFI", "BSF", "FTF")):
            bearing_freqs = {
                k: metadata[k]
                for k in ("BPFO", "BPFI", "BSF", "FTF")
                if metadata.get(k) is not None
            }
            validate_expected_frequencies(
                bearing_freqs, name="The companion metadata of this signal"
            )

    band = (filter_low, filter_high)

    # Explicit rpm, else the declared speed, else None (the line test then
    # runs without its shaft tests). A malformed declared speed is refused
    # before the filter runs; an explicit rpm never reads it.
    rpm_source = None if rpm is None else "explicit"
    if rpm is None and bearing_freqs:
        rpm, rpm_source = declared_rpm(signal_id, info)

    # One pass: the time-domain view (band-pass filtered signal and its
    # envelope), the plotted envelope spectrum and the spectrum the line test
    # reads all come from the same filter on the same band.
    filtered_signal, envelope, env_frequencies, env_magnitudes = (
        envelope_analysis_arrays(signal_data, sampling_rate, band)
    )

    line_check = None
    if bearing_freqs:
        line_check = check_frequency_set(
            signal_data,
            sampling_rate,
            bearing_freqs,
            rpm,
            signal_id=signal_id,
            envelope_freq_range=band,
            acquisition_eligibility=acquisition_eligibility_from_companion(
                info.source_metadata
            ),
            spectrum=(env_frequencies, env_magnitudes),
        )
    else:
        # No line test used a speed, so the report records none.
        rpm = rpm_source = None

    # Generate and save report (signal_id is the report's signal label)
    result = save_envelope_report(
        signal_file=signal_id,
        sampling_rate=sampling_rate,
        filter_band=band,
        filtered_signal=filtered_signal,
        envelope=envelope,
        env_frequencies=env_frequencies,
        env_magnitudes=env_magnitudes,
        bearing_freqs=bearing_freqs,
        max_freq=max_freq,
        num_peaks=num_peaks,
        line_check=line_check,
        rpm=rpm,
        rpm_source=rpm_source,
    )

    logger.info(result["message"])
    logger.info(f"Report location: {result['file_path']}")
    if line_check is not None:
        logger.info(f"Bearing line test: {result['bearing_assessment']}")

    return result


async def generate_iso_report(
    signal_id: str,
    machine_group: Literal[1, 2] = 2,
    support_type: Literal["rigid", "flexible"] = "rigid",
    rpm: Optional[float] = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """
    Generate an ISO 20816-3 evaluation report (HTML) for a stored signal.

    Saves a self-contained Plotly HTML report (color-coded A-D zone
    chart with the measured RMS marker, boundaries, severity text) to
    the reports/ directory with a timestamped filename. The evaluation
    itself is delegated to assess_severity — requires the signal loaded
    via load_signal() first with sampling rate AND a declared unit
    (units are never guessed).

    Args:
        signal_id: ID of the stored signal (from load_signal).
        machine_group: 1 (large, >300 kW) or 2 (medium, 15-300 kW)
        support_type: 'rigid' or 'flexible'
        rpm: Operating speed in RPM (optional; below 600 RPM the band starts
            at 2 Hz instead of 10 Hz). When omitted, the declared speed is
            used as in assess_severity. A given value must be positive and
            finite.
        ctx: MCP context. Unused — see this module's docstring on logging.

    Returns:
        Dictionary with file path, metadata, and summary (NO HTML content)

    Raises:
        ValueError: If a given rpm is not a positive finite number, if the
            signal_id is not loaded, or if the stored signal has no sampling
            rate or no declared unit.
    """
    logger.info(f"Generating ISO 20816-3 report for '{signal_id}'...")

    # Perform ISO evaluation via the unified severity tool (U9 merge).
    sev = await assess_severity(
        ctx=ctx,
        signal_id=signal_id,
        machine_group=machine_group,
        support_type=support_type,
        rpm=rpm,
    )

    # Map the unified model onto the report template's expected keys.
    iso_dict = {
        "rms_velocity": sev.rms_velocity_mm_s,
        "zone": sev.zone,
        "zone_description": sev.zone_description,
        "severity_level": sev.severity_level,
        "color_code": sev.color_code,
        "machine_group": sev.machine_group,
        "support_type": sev.support_type,
        "boundary_ab": sev.boundaries["AB"],
        "boundary_bc": sev.boundaries["BC"],
        "boundary_cd": sev.boundaries["CD"],
        "frequency_range": sev.frequency_range,
        "operating_speed_rpm": sev.operating_speed_rpm,
        "operating_speed_source": sev.operating_speed_source,
        "threshold_provenance": sev.threshold_provenance,
    }

    # Generate and save report (signal_id is the report's signal label)
    result = save_iso_report(signal_file=signal_id, iso_result=iso_dict)

    logger.info(result["message"])
    logger.info(f"Report location: {result['file_path']}")

    return result


def list_html_reports(
    file_name: Optional[str] = None,
) -> list[dict[str, Any]] | dict[str, Any]:
    """
    List HTML reports, or get one report's embedded metadata.

    Without file_name: lists every report in reports/ with file name,
    type, signal, and size. With file_name: returns that report's
    embedded metadata block (absorbed get_report_info). Never returns
    HTML content — metadata only, to avoid token consumption.

    Args:
        file_name: Optional report filename inside reports/ — returns
            its metadata instead of the listing.

    Returns:
        List of report summaries (no file_name), or a dict with the
        single report's metadata (file_name given).

    Raises:
        ValueError: If file_name escapes the reports directory, does
            not exist, or carries no metadata block.
    """
    if file_name is not None:
        # Single-report route (former get_report_info). The read path stays
        # on read_report_metadata, which contains the user-supplied name via
        # safe_resolve(REPORTS_DIR, file_name) — U1 security fix preserved.
        return read_report_metadata(file_name)
    return list_reports()


async def generate_pca_visualization_report(
    model_name: str,
    test_signal_ids: Optional[list[str]] = None,
    true_labels: Optional[dict[str, str]] = None,
    segment_duration: float = 0.1,
    overlap_ratio: float = 0.5,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """
    Generate PCA visualization HTML report showing test data in 2D PCA space.

    Creates interactive scatter plot with:
    - Test/prediction data (green = predicted healthy, red = predicted anomaly)
    - PC1 vs PC2 axes with variance explained
    - Hover information showing segment details and prediction status

    **IMPORTANT**: Labels show MODEL PREDICTIONS, not ground truth. Use `true_labels`
    parameter to provide actual labels for validation visualization.

    Requires the test signals loaded via load_signal() first; each
    signal's sampling rate comes from its stored metadata. Each signal is
    segmented with the model's training segment_duration and overlap_ratio,
    at the signal's own stored rate, so both parameters must equal the values
    the model recorded at training.

    Args:
        model_name: Name of trained model (e.g., 'bearing_health_model')
        test_signal_ids: Optional list of stored signal IDs to predict and visualize
        true_labels: Optional dict mapping signal_ids to true labels.
                    Format: {"<signal id>": "healthy", "<other signal id>": "faulty"}
                    Accepted labels, in any case: healthy, normal or baseline for a
                    healthy signal; faulty, fault, anomaly or anomalous for a faulty one.
                    When provided, legend shows both true and predicted labels for validation.
        segment_duration: Segment duration in seconds; must equal the model's
            training segment_duration (default: 0.1, the training default)
        overlap_ratio: Overlap ratio, at least 0 and below 1; must equal the
            model's training overlap_ratio (default: 0.5, the training default)
        ctx: MCP context. Unused — see this module's docstring on logging.

    Returns:
        Dictionary with file path, metadata, and summary (includes validation metrics if true_labels provided)

    Raises:
        FileNotFoundError: If the model does not exist.
        ValueError: If a signal_id is not loaded; a test signal has no stored
            sampling rate or one the model was not trained at, or declares no
            unit or another unit than the model's; the model was saved by an
            earlier version, cannot be read, or does not match its manifest;
            overlap_ratio is not at least 0 and below 1; segment_duration is
            not above 0; segment_duration or overlap_ratio differs from the
            model's training values; a true label is not one of the accepted
            labels; or the model kept only one PCA component.

    Example (with validation; each signal at a sampling rate and in the unit
    the model was trained on):
        >>> generate_pca_visualization_report(
        ...     model_name="bearing_health_model",
        ...     test_signal_ids=["<signal id>", "<other signal id>"],
        ...     true_labels={"<signal id>": "healthy", "<other signal id>": "faulty"}
        ... )
    """
    overlap_refusal: Optional[InvalidInputError] = None
    try:
        overlap_ratio = validate_overlap_ratio(overlap_ratio)
    except InvalidInputError as refusal:
        # A ratio of 1 or above is decided once the model's files are checked,
        # so a model saved by an earlier version, which can record one, gets
        # its own refusal; a checked model keeps it only if its metadata
        # records exactly that ratio. Every other value is refused here,
        # before any read.
        if not (
            isinstance(overlap_ratio, (int, float))
            and not isinstance(overlap_ratio, bool)
            and overlap_ratio >= 1
        ):
            raise
        overlap_refusal = refusal
    segment_duration = validate_segment_duration(segment_duration)
    expected_by_signal = {
        sid: expected_prediction(sid, label)
        for sid, label in (true_labels or {}).items()
    }
    logger.info(f"Generating PCA visualization for model '{model_name}'...")

    # Validate the name and contain every derived path before reading
    # (single source of truth in path_safety).
    _model_paths = resolve_model_paths(MODELS_DIR, model_name)
    model_path = _model_paths.model

    if not model_path.exists():
        if overlap_refusal is not None:
            raise overlap_refusal
        raise FileNotFoundError(f"Model not found: {model_path}")

    saved = checked_anomaly_model(_model_paths, model_name)
    model_metadata = saved.metadata
    if overlap_refusal is not None:
        # Only exactly the recorded ratio is accepted; the model is then
        # scored one sample apart, as predict_anomalies scores it.
        if float(overlap_ratio) != float(model_metadata["overlap_ratio"]):
            raise overlap_refusal
        overlap_ratio = float(overlap_ratio)

    test_signals = []
    for sid in test_signal_ids or []:
        signal_data, sig_info = resolve_signal(sid, require_sampling_rate=False)
        fs = refuse_incompatible_signal(sid, sig_info, saved.manifest, model_name)
        test_signals.append((sid, signal_data, fs))

    model, scaler, pca = load_anomaly_model(saved, model_name)

    if pca.n_components_ < 2:
        raise InvalidInputError(
            f"Model '{model_name}' kept one PCA component, so the report has no "
            f"second component to plot. Retrain it with a higher pca_variance to "
            f"keep at least two components."
        )
    trained_duration = float(model_metadata["segment_duration"])
    trained_overlap = float(model_metadata["overlap_ratio"])
    if (segment_duration, overlap_ratio) != (trained_duration, trained_overlap):
        raise InvalidInputError(
            f"Model '{model_name}' was trained on segments of {trained_duration:g} s "
            f"with overlap_ratio {trained_overlap:g}, and this call passed "
            f"segment_duration={segment_duration:g} and "
            f"overlap_ratio={overlap_ratio:g}. The report scores a signal only "
            f"with the segmentation the model was trained on: pass "
            f"segment_duration={trained_duration:g} and "
            f"overlap_ratio={trained_overlap:g}."
        )

    # Collect training data (reconstruct from model metadata if available)
    # For now, we'll just note that training data would be visualized
    # In production, you'd save training features during train_anomaly_model

    training_pca_data = []  # Placeholder - would load from saved training features

    # Process test signals if provided
    test_data_list = []
    last_sampling_rate: Optional[float] = None

    if test_signals:
        for sid, signal_data, fs in test_signals:
            last_sampling_rate = fs

            # Segment and extract features (per-signal sampling rate) by the
            # segmentation every anomaly consumer shares.
            plan = plan_segments(
                fs, segment_duration, overlap_ratio, remedy=MODEL_SEGMENT_REMEDY
            )

            # Guard: a signal shorter than one segment yields an empty feature
            # matrix and an opaque sklearn "X has 0 features" error at
            # scaler.transform. Fail early with an actionable message instead.
            if len(signal_data) < plan.length:
                raise ValueError(
                    f"Signal '{sid}' ({len(signal_data)} samples) is shorter "
                    f"than one {segment_duration}s segment at {fs:g} Hz. "
                    f"Provide a recording at least one segment long, or retrain "
                    f"the model with a smaller segment_duration."
                )

            X_test = pd.DataFrame(segment_features(signal_data, plan)).values

            # Apply preprocessing
            X_scaled = scaler.transform(X_test)
            X_pca = pca.transform(X_scaled)

            # Predict
            predictions = model.predict(X_pca)

            test_data_list.append(
                {"signal_id": sid, "pca_data": X_pca, "predictions": predictions}
            )

    # Create Plotly figure
    fig = go.Figure()

    # Plot test data
    for test_data in test_data_list:
        X_pca = test_data["pca_data"]
        predictions = test_data["predictions"]
        sid = test_data["signal_id"]

        # Determine true label if provided (keyed by signal_id)
        true_label = None
        if true_labels and sid in true_labels:
            true_label = true_labels[sid].lower()

        # Separate healthy and anomalous predictions
        healthy_idx = predictions == 1
        anomaly_idx = predictions == -1

        # Create legend labels
        if true_label:
            # Show both true and predicted labels for validation
            healthy_legend = f"{sid} (True: {true_label}, Predicted: Healthy)"
            anomaly_legend = f"{sid} (True: {true_label}, Predicted: Anomaly)"

            # Update hover template to show both
            healthy_hover = f"<b>{sid}</b><br>PC1: %{{x:.3f}}<br>PC2: %{{y:.3f}}<br>True Label: {true_label}<br>Predicted: Healthy<extra></extra>"
            anomaly_hover = f"<b>{sid}</b><br>PC1: %{{x:.3f}}<br>PC2: %{{y:.3f}}<br>True Label: {true_label}<br>Predicted: ANOMALY<extra></extra>"
        else:
            # Show only predictions (no ground truth assumed)
            healthy_legend = f"{sid} (Predicted: Healthy)"
            anomaly_legend = f"{sid} (Predicted: Anomaly)"

            # Hover template clarifies these are predictions
            healthy_hover = f"<b>{sid}</b><br>PC1: %{{x:.3f}}<br>PC2: %{{y:.3f}}<br>Predicted: Healthy<extra></extra>"
            anomaly_hover = f"<b>{sid}</b><br>PC1: %{{x:.3f}}<br>PC2: %{{y:.3f}}<br>Predicted: ANOMALY<extra></extra>"

        if np.any(healthy_idx):
            fig.add_trace(
                go.Scatter(
                    x=X_pca[healthy_idx, 0],
                    y=X_pca[healthy_idx, 1],
                    mode="markers",
                    name=healthy_legend,
                    marker=dict(color="green", size=8, opacity=0.6),
                    hovertemplate=healthy_hover,
                )
            )

        if np.any(anomaly_idx):
            fig.add_trace(
                go.Scatter(
                    x=X_pca[anomaly_idx, 0],
                    y=X_pca[anomaly_idx, 1],
                    mode="markers",
                    name=anomaly_legend,
                    marker=dict(color="red", size=8, opacity=0.6, symbol="x"),
                    hovertemplate=anomaly_hover,
                )
            )

    # Layout
    variance_explained = pca.explained_variance_ratio_
    fig.update_layout(
        title=f"PCA Visualization - {model_name}",
        xaxis_title=f"PC1 ({variance_explained[0]*100:.1f}% variance)",
        yaxis_title=f"PC2 ({variance_explained[1]*100:.1f}% variance)",
        hovermode="closest",
        template="plotly_white",
        width=1000,
        height=700,
        showlegend=True,
    )

    # Save HTML report (timestamped: consecutive runs never overwrite)
    output_file = REPORTS_DIR / timestamped_report_name("pca_visualization", model_name)
    fig.write_html(str(output_file))

    # Prepare metadata - convert all numpy types to Python natives
    metadata = {
        "report_type": "pca_visualization",
        "model_name": model_name,
        "test_signals": test_signal_ids or [],
        "pca_components": int(pca.n_components_),
        "variance_explained_pc1": float(variance_explained[0]),
        "variance_explained_pc2": float(variance_explained[1]),
        "total_variance_2d": float(variance_explained[0] + variance_explained[1]),
        "segment_duration": float(segment_duration),
        "sampling_rate": (
            float(last_sampling_rate) if last_sampling_rate is not None else None
        ),
        "validation_mode": true_labels is not None,
    }

    # Calculate summary statistics - convert numpy int to Python int
    total_segments = int(sum(len(td["predictions"]) for td in test_data_list))
    total_anomalies = int(sum(np.sum(td["predictions"] == -1) for td in test_data_list))

    summary = {
        "total_segments": int(total_segments),
        "total_anomalies": int(total_anomalies),
        "anomaly_ratio": (
            float(total_anomalies / total_segments) if total_segments > 0 else 0.0
        ),
    }

    # Calculate validation metrics if true labels provided
    if true_labels:
        correct_predictions = 0
        total_with_labels = 0
        per_file_accuracy = {}

        for test_data in test_data_list:
            sid = test_data["signal_id"]

            if sid in true_labels:
                predictions = test_data["predictions"]
                true_label = true_labels[sid].lower()

                # Expected predictions (1 = healthy, -1 = anomaly)
                expected = expected_by_signal[sid]

                # Count correct predictions
                file_correct = int(np.sum(predictions == expected))
                file_total = len(predictions)
                correct_predictions += file_correct
                total_with_labels += file_total

                per_file_accuracy[sid] = {
                    "correct": file_correct,
                    "total": file_total,
                    "accuracy": (
                        float(file_correct / file_total) if file_total > 0 else 0.0
                    ),
                    "true_label": true_label,
                }

        overall_accuracy = (
            float(correct_predictions / total_with_labels)
            if total_with_labels > 0
            else 0.0
        )

        summary["validation_metrics"] = {
            "overall_accuracy": overall_accuracy,
            "total_labeled_segments": total_with_labels,
            "correct_predictions": correct_predictions,
            "per_file_accuracy": per_file_accuracy,
        }

        logger.info(f"Validation Mode: Overall accuracy = {overall_accuracy*100:.2f}%")
        for fname, acc_info in per_file_accuracy.items():
            logger.info(
                f"  - {fname}: {acc_info['accuracy']*100:.1f}% ({acc_info['correct']}/{acc_info['total']})"
            )

    message = f"PCA visualization report saved: {output_file.name}"
    logger.info(message)
    logger.info(f"PC1+PC2 explain {metadata['total_variance_2d']*100:.1f}% of variance")
    logger.info(
        f"Analyzed {total_segments} segments, {total_anomalies} anomalies detected"
    )

    return {
        "file_path": str(output_file),
        "file_name": output_file.name,
        "message": message,
        "metadata": metadata,
        "summary": summary,
    }


async def generate_feature_comparison_report(
    signal_groups: dict[str, list[str]],
    segment_duration: float = 0.1,
    overlap_ratio: float = 0.5,
    features_to_plot: Optional[list[str]] = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """
    Generate feature comparison report with violin plots comparing time-domain features.

    Creates interactive HTML report with violin plots showing distribution of 17
    time-domain features across different signal groups (e.g., Healthy vs Faulty).
    Requires every signal loaded via load_signal() first; each signal's
    sampling rate comes from its stored metadata.

    **Strategy**: Same HTML report approach as other reports. Useful for understanding
    which features are most discriminative for fault detection.

    Args:
        signal_groups: Dictionary mapping group names to lists of stored
                      signal IDs.
                      Example: {"Healthy": ["real_train_baseline_1"],
                               "Faulty": ["real_train_OuterRaceFault_1"]}
        segment_duration: Segment duration in seconds (default: 0.1s for ML)
        overlap_ratio: Overlap ratio, at least 0 and below 1 (default: 0.5)
        features_to_plot: List of feature names to plot (default: all 17 features)
        ctx: MCP context. Unused — see this module's docstring on logging.

    Returns:
        Dictionary with file path, metadata, and summary

    Raises:
        ValueError: If a signal_id is not loaded or has no sampling rate, or overlap_ratio is not at least 0 and below 1.

    Example:
        >>> generate_feature_comparison_report(
        ...     signal_groups={
        ...         "Healthy": ["real_train_baseline_1", "real_train_baseline_2"],
        ...         "Inner Fault": ["real_train_InnerRaceFault_vload_1"],
        ...         "Outer Fault": ["real_train_OuterRaceFault_1"]
        ...     }
        ... )
    """
    overlap_ratio = validate_overlap_ratio(overlap_ratio)
    logger.info(
        f"Generating feature comparison report for {len(signal_groups)} groups..."
    )

    # All possible features
    all_feature_names = [
        "mean",
        "std",
        "var",
        "mean_abs",
        "rms",
        "max",
        "min",
        "range",
        "crest_factor",
        "kurtosis",
        "skewness",
        "shape_factor",
        "impulse_factor",
        "clearance_factor",
        "power",
        "entropy",
        "zero_crossing_rate",
    ]

    if features_to_plot is None:
        features_to_plot = all_feature_names

    # Extract features from all signal groups
    group_features = {}
    last_sampling_rate: Optional[float] = None

    for group_name, signal_ids in signal_groups.items():
        all_features_for_group = []

        for sid in signal_ids:
            signal_data, sig_info = resolve_signal(sid)
            fs = sig_info.sampling_rate
            last_sampling_rate = fs

            # Segment and extract features (per-signal sampling rate); at least
            # one sample between segment starts, as above.
            segment_length_samples = int(segment_duration * fs)
            hop_length = int(segment_length_samples * (1 - overlap_ratio))
            if segment_length_samples >= 1:
                hop_length = max(1, hop_length)

            for start in range(
                0, len(signal_data) - segment_length_samples + 1, hop_length
            ):
                segment = signal_data[start : start + segment_length_samples]
                features = extract_time_domain_features(segment)
                all_features_for_group.append(features)

        group_features[group_name] = pd.DataFrame(all_features_for_group)

    # Create subplots - one violin plot per feature
    num_features = len(features_to_plot)
    rows = (num_features + 2) // 3  # 3 columns
    cols = min(3, num_features)

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=features_to_plot,
        vertical_spacing=0.12,
        horizontal_spacing=0.10,
    )

    colors = ["blue", "red", "green", "orange", "purple", "brown", "pink"]

    for idx, feature in enumerate(features_to_plot):
        row = idx // 3 + 1
        col = idx % 3 + 1

        for group_idx, (group_name, features_df) in enumerate(group_features.items()):
            if feature not in features_df.columns:
                continue

            fig.add_trace(
                go.Violin(
                    y=features_df[feature],
                    name=group_name,
                    box_visible=True,
                    meanline_visible=True,
                    fillcolor=colors[group_idx % len(colors)],
                    opacity=0.6,
                    showlegend=(idx == 0),  # Show legend only once
                    hovertemplate=f"<b>{group_name}</b><br>{feature}: %{{y:.4f}}<extra></extra>",
                ),
                row=row,
                col=col,
            )

    # Update layout
    fig.update_layout(
        title="Time-Domain Feature Comparison (Violin Plots)",
        height=400 * rows,
        width=1400,
        template="plotly_white",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )

    # Save HTML report (timestamped: consecutive runs never overwrite)
    group_names_safe = "_vs_".join(
        [name.replace(" ", "_") for name in signal_groups.keys()]
    )
    output_file = REPORTS_DIR / timestamped_report_name(
        "feature_comparison", group_names_safe
    )
    fig.write_html(str(output_file))

    # Prepare metadata
    metadata = {
        "report_type": "feature_comparison",
        "groups": {name: len(ids) for name, ids in signal_groups.items()},
        "features_plotted": features_to_plot,
        "segment_duration": segment_duration,
        "sampling_rate": last_sampling_rate,
        "segments_per_group": {name: len(df) for name, df in group_features.items()},
    }

    message = f"Feature comparison report saved: {output_file.name}"
    logger.info(message)
    logger.info(
        f"Compared {len(signal_groups)} groups across {len(features_to_plot)} features"
    )

    return {
        "file_path": str(output_file),
        "file_name": output_file.name,
        "message": message,
        "metadata": metadata,
    }


#: Search-window half-width (percent of each tested line) of the bearing check
#: diagnose_vibration runs. The figure draws this exact value, so a reader
#: sees the windows the check searched.
_SEARCH_WINDOW_PCT = 5.0

#: Renderings this tool can emit. HTML is self-contained and needs nothing
#: extra; PDF needs the optional ``[pdf]`` extra.
_SUPPORTED_FORMATS = ("html", "pdf")


def _envelope_figure(
    signal: np.ndarray, fs: float, diagnosis: dict[str, Any]
) -> dict[str, Any]:
    """Build the annotated envelope spectrum for this diagnosis.

    Uses the same spectrum computation the bearing check consumed, so the
    figure cannot show a line the check never tested; its windows and their
    emphasis follow the check's tested lines and claim.

    When the default envelope band (500 Hz to ``min(5000, fs/2 - 1)``) is
    empty, at fs <= 1002 Hz, there is no spectrum to draw: the description
    then holds only its caption, the statement of why the report carries no
    figure, which the report returns and renders in the figure's place.
    """
    if min(5000.0, fs / 2.0 - 1.0) <= 500.0:
        return {
            "caption": CLAIM_SENTENCES["figure_absent_empty_band"].format(
                fs=fs, nyquist=fs / 2.0
            )
        }
    band = resolve_envelope_band(fs, None)
    env_frequencies, env_magnitudes = envelope_spectrum_arrays(signal, fs, band)
    check = diagnosis.get("bearing_check") or {}
    not_computed_reason = (
        check.get("reason") if check.get("status") == "not_computed" else None
    )
    return build_annotated_envelope_figure(
        env_frequencies,
        env_magnitudes,
        diagnosis.get("bearing_faults"),
        tolerance_pct=_SEARCH_WINDOW_PCT,
        no_bands_reason=not_computed_reason,
    )


async def generate_diagnostic_report(
    signal_id: str,
    rpm: float,
    bearing_id: Optional[str] = None,
    machine_group: Literal[1, 2] = 2,
    support_type: Literal["rigid", "flexible"] = "rigid",
    baseline_signal_id: Optional[str] = None,
    formats: Optional[list[str]] = None,
    ctx: Context | None = None,
    anomaly_model_name: Optional[str] = None,
) -> dict[str, Any]:
    """Generate the integrated diagnostic report — one document, whole case.

    Runs the full diagnosis, then renders signal overview, ISO severity,
    anomaly state, characteristic-frequency matching, spectral energy, and
    recommended actions into a single self-contained document. An annotated
    envelope spectrum is included when the default envelope band is usable;
    otherwise, the report explains why the envelope spectrum figure is absent.

    AUTHORSHIP CONTRACT — this matters more than it may appear. Every
    evaluative sentence in the returned ``statements`` list was written by
    this server. Reuse them verbatim when presenting the result. Do NOT coin
    standard names, machine classes, severity zones, or confidence levels of
    your own: this server deliberately publishes no confidence figure, and
    the standards caveat that travels with every severity verdict must not be
    dropped or paraphrased. If a question is not answered by these
    statements, say so rather than filling the gap.

    Unlike ``generate_diagnostic_report_docx``, this tool takes no content
    sections from the caller. Supply the analysis inputs; the wording is the
    server's.

    Args:
        signal_id: ID of the stored signal (from load_signal).
        rpm: Machine operating speed in RPM, positive and finite: the speed
            measured during the recording, not the nameplate value. A speed
            that is off by a percent or two can make other lines look like
            bearing lines.
        bearing_id: Bearing designation for characteristic-frequency
            matching. Omitted means the matching section states why it was
            not attempted rather than disappearing. A designation that is
            not in the bearing catalog makes the section say the matching was
            not computed and how to check the bearing instead. The bearing
            evidence is experimental: it reports lines that a bearing in good
            condition can show too.
        machine_group: ISO 20816-3 group — 1 (large, >300 kW) or 2 (medium,
            15-300 kW). Default 2.
        support_type: 'rigid' or 'flexible'. Default 'rigid'.
        baseline_signal_id: Optional stored signal from the same machine in a
            known-good state. Adds the difference in RMS velocity, and in the
            share of anomalous segments when a model ran for both. It does not
            compare bearing lines, and one pair of recordings does not show
            whether a condition is new or stable.
        anomaly_model_name: Name of a model trained with train_anomaly_model on
            healthy signals from this machine. Optional: without it no anomaly
            model is used or loaded, and the report says so. Pass it only when
            the user names the model; never guess one. The same model is
            applied to the baseline. A named model that cannot be used is
            stated in the report with its reason and remedy.
        formats: Renderings to produce — any of 'html', 'pdf'. Defaults to
            ['html']. 'pdf' requires
            ``pip install predictive-maintenance-mcp[pdf]``.
        ctx: MCP context. Unused — see this module's docstring on logging.

    Returns:
        Dict with ``statements`` (every authored sentence, in document
        order), ``files`` (one entry per rendering), ``verdict``,
        ``evidence_strength``, ``bearing_check`` (the same block
        diagnose_vibration returns: whether the bearing check ran, and
        why not), ``asset_history`` (also as diagnose_vibration returns
        it; shown in its own section, not in ``statements``), and
        ``provenance``.

    Raises:
        ValueError: If an unsupported format is requested, if rpm is not a
            positive finite number, if a signal id is not loaded or has no
            sampling rate, or if the bearing check refuses an expected
            frequency computed from rpm.
    """
    requested = [fmt.lower() for fmt in (formats or ["html"])]
    unsupported = [fmt for fmt in requested if fmt not in _SUPPORTED_FORMATS]
    if unsupported:
        raise ValueError(
            f"Unsupported report format(s) {unsupported} — choose from "
            f"{list(_SUPPORTED_FORMATS)}."
        )
    # One rpm feeds both diagnoses: refused before either one runs.
    validate_rpm(rpm, source="the rpm parameter")

    signal_data, info = resolve_signal(signal_id)
    logger.info(f"Diagnosing '{signal_id}' at {rpm} RPM")

    diagnosis = _diagnose_vibration(
        signal=signal_data,
        fs=info.sampling_rate,
        rpm=rpm,
        signal_id=signal_id,
        bearing_id=bearing_id,
        machine_group=machine_group,
        support_type=support_type,
        signal_unit=info.signal_unit,
        anomaly_model_name=anomaly_model_name,
        acquisition_eligibility=acquisition_eligibility_from_companion(
            info.source_metadata
        ),
    )

    baseline_diagnosis = None
    if baseline_signal_id:
        baseline_data, baseline_info = resolve_signal(baseline_signal_id)
        logger.info(f"Diagnosing baseline '{baseline_signal_id}'")
        baseline_diagnosis = _diagnose_vibration(
            signal=baseline_data,
            fs=baseline_info.sampling_rate,
            rpm=rpm,
            signal_id=baseline_signal_id,
            bearing_id=bearing_id,
            machine_group=machine_group,
            support_type=support_type,
            signal_unit=baseline_info.signal_unit,
            anomaly_model_name=anomaly_model_name,
            acquisition_eligibility=acquisition_eligibility_from_companion(
                baseline_info.source_metadata
            ),
        )

    advisory = build_advisory(diagnosis, baseline_diagnosis)
    figure = _envelope_figure(signal_data, info.sampling_rate, diagnosis)
    asset_history = asset_history_of(signal_id, info.measurement).model_dump(
        mode="json"
    )

    saved = save_integrated_diagnostic_report(
        advisory, figure, formats=requested, asset_history=asset_history
    )
    files = saved["files"]

    for entry in files:
        logger.info(f"{entry['format'].upper()} report: {entry['file_name']}")

    return {
        "signal_id": signal_id,
        "verdict": advisory["verdict"]["statement"],
        "fault_canonical": advisory["verdict"]["fault_canonical"],
        "evidence_strength": advisory["evidence"]["strength"],
        "evidence_strength_note": advisory["evidence"]["strength_explanation"],
        "bearing_check": diagnosis["bearing_check"],
        "asset_history": asset_history,
        "statements": saved["statements"],
        "recommendations": advisory["recommendations"],
        "provenance": advisory["provenance"],
        "files": files,
        "authorship_note": (
            "These statements were authored by the server. Reuse them "
            "verbatim; do not introduce standard names, machine classes, "
            "zones, or confidence levels that do not appear here."
        ),
    }


def register(mcp: MCPServer) -> None:
    """Register report generation and visualization tools with the MCP server."""
    mcp.tool()(refusal_boundary(generate_diagnostic_report))
    mcp.tool()(refusal_boundary(generate_diagnostic_report_docx))
    mcp.tool()(refusal_boundary(plot_signal))
    mcp.tool()(refusal_boundary(generate_fft_report))
    mcp.tool()(refusal_boundary(generate_envelope_report))
    mcp.tool()(refusal_boundary(generate_iso_report))
    mcp.tool()(refusal_boundary(list_html_reports))
    mcp.tool()(refusal_boundary(generate_pca_visualization_report))
    mcp.tool()(refusal_boundary(generate_feature_comparison_report))
