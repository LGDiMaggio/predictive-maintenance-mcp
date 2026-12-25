"""Integrated diagnostic report template.

This module places strings; it never composes them. Every evaluative sentence
it renders arrives already written from
:mod:`.decision_support.advisory`, or, for the asset history section, from
:mod:`.asset_ledger.history_summary`, and the template's only job is layout.

The analogy that shaped it is the radiology report: an annotated image, the
findings, the impression, the recommendation — and nobody expects the imaging
software to write the impression. What this template contributes is the
annotation and the arrangement, not the judgement.

It lives outside :mod:`.html_templates` for two reasons: that module is
already long and is excluded from the coverage gate, and this one is the
report whose contract most needs test coverage.
"""

from __future__ import annotations

import html
from typing import Any, Optional

from .figures import figure_to_svg
from .html_templates import get_base_template

_URGENCY_BADGE = {
    "low": "badge-success",
    "medium": "badge-warning",
    "high": "badge-warning",
    "critical": "badge-danger",
}

_STATUS_BADGE = {
    "assessed": "badge-info",
    "refused": "badge-warning",
    "absent": "badge-warning",
}

_MUTED = "color:var(--text-secondary);"


def _esc(value: Any) -> str:
    """Escape a value for HTML. Signal ids reach this template from user input."""
    return html.escape(str(value if value is not None else ""))


def _remedy_paragraph(remedy: Optional[str]) -> str:
    if not remedy:
        return ""
    return (
        f'<p style="margin-top:0.75rem;{_MUTED}">'
        f"<strong>To resolve:</strong> {_esc(remedy)}</p>"
    )


def _status_badge(status: Optional[str]) -> str:
    css = _STATUS_BADGE.get(status or "", "badge-info")
    return (
        f'<span class="badge {css}" style="margin-left:0.5rem;">'
        f"{_esc(status)}</span>"
    )


def _block_card(title: str, block: dict[str, Any]) -> str:
    """Render one indicator block, including its authored absence statement.

    A block whose input was missing still renders. A silently omitted section
    reads as "nothing to report", which is a different claim from "this could
    not be determined, and here is what that costs you".
    """
    return (
        '<div class="card">'
        f'<h2 class="card-title">{_esc(title)}'
        f'{_status_badge(block.get("status"))}</h2>'
        f'<p>{_esc(block.get("statement"))}</p>'
        f'{_remedy_paragraph(block.get("remedy"))}'
        "</div>"
    )


def _bearing_table(block: dict[str, Any]) -> str:
    """The line test per element: the line tested, the strongest bin of its
    window, its level above the local noise floor and the state's badge.

    Putting the numbers side by side is what lets a reader check the line
    test rather than accept it. The badge text is authored by the advisory.
    Every line gets the neutral badge: a line that stands above the floor is
    present, which is no warning by itself.
    """
    rows = block.get("rows") or []
    if not rows:
        return ""

    cells = []
    for row in rows:
        peak = (
            f"{row['peak_hz']:.2f} Hz" if row.get("peak_hz") is not None else "&mdash;"
        )
        level = (
            f"{row['level_db']:.1f} dB"
            if row.get("level_db") is not None
            else "&mdash;"
        )
        cells.append(
            "<tr>"
            f"<td>{_esc(row['fault_type'])}</td>"
            f"<td>{row['line_hz']:.2f} Hz</td>"
            f"<td>{peak}</td>"
            f"<td>{level}</td>"
            f'<td><span class="badge badge-info">{_esc(row["badge"])}</span></td>'
            "</tr>"
        )

    return (
        '<div class="card">'
        '<h2 class="card-title">Line test per element</h2>'
        '<table style="width:100%;border-collapse:collapse;">'
        '<thead><tr style="text-align:left;border-bottom:2px solid var(--border-color);">'
        "<th>Element</th><th>Line tested</th><th>Strongest bin</th>"
        "<th>Level above floor</th><th>State</th></tr></thead>"
        f'<tbody>{"".join(cells)}</tbody>'
        "</table></div>"
    )


def _figure_card(figure: Optional[dict[str, Any]]) -> str:
    """The figure of the line tests, or a note that it is absent."""
    if figure and "kind" in figure:
        return (
            '<div class="chart-container">'
            '<h2 class="card-title">Envelope spectrum</h2>'
            f"{figure_to_svg(figure)}"
            f'<p style="margin-top:1rem;{_MUTED}font-size:0.9rem;">'
            f'{_esc(figure["caption"])}</p>'
            "</div>"
        )

    if figure:
        note = figure["caption"]
    else:
        note = (
            "This report carries no envelope spectrum figure, so the line "
            "tests can be checked only against the values in the table above."
        )
    return (
        '<div class="card">'
        '<h2 class="card-title">Envelope spectrum</h2>'
        f"<p>{_esc(note)}</p>"
        "</div>"
    )


def _recommendations_card(recommendations: list[dict[str, Any]]) -> str:
    """Each action with the reasoning and the evidence it rests on."""
    if not recommendations:
        return ""

    items = []
    for rec in recommendations:
        urgency = rec.get("urgency", "medium")
        badge = _URGENCY_BADGE.get(urgency, "badge-info")
        evidence = "".join(
            f'<p style="margin-top:0.25rem;{_MUTED}font-size:0.9rem;">'
            f"Evidence: {_esc(item)}</p>"
            for item in rec.get("evidence", [])
        )
        items.append(
            '<div style="padding:1rem 0;border-bottom:1px solid var(--border-color);">'
            '<p style="font-weight:600;font-size:1.05rem;">'
            f'<span class="badge {badge}" style="margin-right:0.5rem;">'
            f"{_esc(urgency)}</span>{_esc(rec['action'])}</p>"
            f'<p style="margin-top:0.4rem;">{_esc(rec.get("description"))}</p>'
            f'<p style="margin-top:0.4rem;{_MUTED}">'
            f"<strong>Why:</strong> {_esc(rec.get('motivation'))}</p>"
            f"{evidence}</div>"
        )

    return (
        '<div class="card">'
        '<h2 class="card-title">Recommended actions</h2>'
        f'{"".join(items)}</div>'
    )


def _baseline_card(baseline: dict[str, Any]) -> str:
    deltas = "".join(
        f'<li style="margin-bottom:0.4rem;">{_esc(delta["statement"])}</li>'
        for delta in baseline.get("deltas", [])
    )
    delta_list = (
        f'<ul style="margin-top:0.75rem;padding-left:1.25rem;">{deltas}</ul>'
        if deltas
        else ""
    )
    return (
        '<div class="card">'
        '<h2 class="card-title">Comparison with baseline'
        f'{_status_badge(baseline.get("status"))}</h2>'
        f'<p>{_esc(baseline.get("statement"))}</p>'
        f"{delta_list}"
        f'{_remedy_paragraph(baseline.get("remedy"))}'
        "</div>"
    )


def _count_of(count: Any, total: Any) -> str:
    """``count of total``, or a dash for a count the asset history does not give."""
    if count is None or total is None:
        return "&mdash;"
    return f"{_esc(count)} of {_esc(total)}"


def _asset_history_card(history: Optional[dict[str, Any]]) -> str:
    """The asset history of the signal's measurement point, or why it has none.

    The block is the one diagnose_vibration returns
    (``DiagnosisResult.asset_history``); its sentences were written by
    ``asset_ledger.history_summary`` and the asset history itself, and are
    placed here unchanged. A history that was not assessed still renders,
    with its statement and remedy: an omitted section would read as nothing
    to report. Without a block (a caller that passes none) there is no
    section.
    """
    if not history:
        return ""
    reference = history.get("reference") or {}
    facts = ""
    if history.get("status") == "assessed":
        classification = _esc(history.get("classification"))
        if history.get("direction"):
            classification += f" ({_esc(history['direction'])})"
        fields = [
            ("Classification", classification),
            ("Reference", _esc(reference.get("kind"))),
            ("Reference acquisitions", _esc(reference.get("count"))),
            (
                "Reference period",
                f"{_esc(reference.get('acquired_from'))} to "
                f"{_esc(reference.get('acquired_to'))}",
            ),
            (
                "Declared healthy",
                "yes" if reference.get("health_declared") is True else "no",
            ),
        ]
        envelope_reading = (history.get("envelope_quantity") or {}).get("used")
        if envelope_reading is not None:
            fields.append(
                ("Envelope reading", _esc(str(envelope_reading).replace("_", " ")))
            )
        cells = "".join(
            '<div class="info-item">'
            f'<div class="info-label">{_esc(label)}</div>'
            f'<div class="info-value" style="font-size:1rem;">{value}</div>'
            "</div>"
            for label, value in fields
        )
        facts = (
            f'<div class="info-grid" style="margin-top:0.75rem;">{cells}</div>'
            f'<p style="margin-top:0.75rem;"><strong>Criterion:</strong> '
            f'{_esc(history.get("criterion"))}</p>'
        )

    rows = "".join(
        "<tr>"
        f"<td>{_esc(row.get('label'))}</td>"
        f"<td>{_esc(row.get('pattern'))}</td>"
        f"<td>{_count_of(row.get('reference_present'), row.get('reference_count'))}</td>"
        f"<td>{_count_of(row.get('present_in_last_k'), row.get('k'))}</td>"
        "<td>"
        f"{_count_of(row.get('relative_present_in_last_k'), row.get('relative_k'))}"
        "</td>"
        "</tr>"
        for row in history.get("bearing_lines") or []
    )
    table = (
        '<table style="width:100%;border-collapse:collapse;margin-top:0.75rem;">'
        '<thead><tr style="text-align:left;border-bottom:2px solid var(--border-color);">'
        "<th>Bearing label</th><th>Pattern</th><th>Supported in the reference</th>"
        "<th>Supported in the last acquisitions</th>"
        "<th>Above the reference band</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
        if rows
        else ""
    )
    verification = (
        f'<p style="margin-top:0.75rem;"><strong>Suggested verification:</strong> '
        f'{_esc(history["suggested_verification"])}</p>'
        if history.get("suggested_verification")
        else ""
    )
    remedy = (
        f'<p style="margin-top:0.75rem;{_MUTED}">{_esc(history["remedy"])}</p>'
        if history.get("remedy")
        else ""
    )
    return (
        '<div class="card">'
        '<h2 class="card-title">Asset history'
        f'{_status_badge(history.get("status"))}</h2>'
        f'<p>{_esc(history.get("statement"))}</p>'
        f"{facts}{table}{verification}{remedy}"
        f'<p style="margin-top:0.75rem;font-size:0.875rem;{_MUTED}">'
        f'{_esc(history.get("limitation"))}</p>'
        "</div>"
    )


def _iso_card(iso: dict[str, Any]) -> str:
    note = (
        f'<p style="margin-top:0.75rem;font-size:0.875rem;{_MUTED}">'
        f'{_esc(iso["standard_note"])}</p>'
        if iso.get("standard_note")
        else ""
    )
    return (
        '<div class="card">'
        '<h2 class="card-title">ISO severity'
        f'{_status_badge(iso.get("status"))}</h2>'
        f'<p>{_esc(iso.get("statement"))}</p>'
        f"{note}"
        f'{_remedy_paragraph(iso.get("remedy"))}'
        "</div>"
    )


def _evidence_card(evidence: dict[str, Any]) -> str:
    items = "".join(
        f'<li style="margin-bottom:0.5rem;">{_esc(item)}</li>'
        for item in evidence["statements"]
    )
    return (
        '<div class="card">'
        '<h2 class="card-title">Evidence</h2>'
        f'<p><strong>Evidence strength: {_esc(evidence["strength"])}</strong></p>'
        f'<p style="{_MUTED}font-size:0.9rem;margin-top:0.25rem;">'
        f'{_esc(evidence["strength_explanation"])}</p>'
        f'<ul style="margin-top:0.9rem;padding-left:1.25rem;">{items}</ul>'
        "</div>"
    )


def _provenance_card(provenance: dict[str, Any], generated_at: str) -> str:
    fields = [
        ("Signal", provenance.get("signal_id")),
        ("Shaft speed (RPM)", provenance.get("rpm")),
        ("Bearing", provenance.get("bearing_id")),
        (
            "ISO machine group / support",
            f"{provenance.get('machine_group')} / {provenance.get('support_type')}",
        ),
        ("Server version", provenance.get("server_version")),
        ("Generated", generated_at),
    ]
    cells = "".join(
        '<div class="info-item">'
        f'<div class="info-label">{_esc(label)}</div>'
        f'<div class="info-value" style="font-size:1rem;">{_esc(value)}</div>'
        "</div>"
        for label, value in fields
    )
    return (
        '<div class="card">'
        '<h2 class="card-title">Provenance</h2>'
        f'<div class="info-grid">{cells}</div>'
        "</div>"
    )


def create_integrated_diagnostic_report(
    advisory: dict[str, Any],
    figure: Optional[dict[str, Any]] = None,
    generated_at: str = "",
    asset_history: Optional[dict[str, Any]] = None,
) -> str:
    """Render the server-authored advisory as one integrated document.

    Args:
        advisory: Payload from
            :func:`.decision_support.advisory.build_advisory`. Every
            evaluative string rendered here comes from it, except those of
            the asset history section.
        figure: Optional description from
            :func:`.figures.build_annotated_envelope_figure`.
        generated_at: Generation timestamp, passed in rather than read from
            the clock. Reproducibility is a claim about content, and a
            template that reads the clock cannot make it.
        asset_history: Optional ``asset_history`` block of the diagnosis of
            the same signal (``DiagnosisResult.asset_history`` as a dict).
            Its sentences are rendered unchanged in an "Asset history"
            section; without it the document has no such section.

    Returns:
        A complete, self-contained HTML document with no external references.
    """
    verdict = advisory["verdict"]

    disagreements = "".join(
        '<div class="card" style="border-left:4px solid var(--warning-color);">'
        '<h2 class="card-title">Indicators disagree</h2>'
        f'<p>{_esc(entry["statement"])}</p></div>'
        for entry in advisory["disagreements"]
    )

    content = (
        '<div class="header"><div class="header-content">'
        f'<h1>Diagnostic report &mdash; {_esc(advisory["signal_id"])}</h1>'
        f'<p class="subtitle">{_esc(verdict["statement"])}</p>'
        "</div></div>"
        '<div class="container">'
        f"{_evidence_card(advisory['evidence'])}"
        f"{_iso_card(advisory['iso'])}"
        f"{disagreements}"
        f"{_block_card('Bearing envelope line test', advisory['bearing_match'])}"
        f"{_bearing_table(advisory['bearing_match'])}"
        f"{_figure_card(figure)}"
        f"{_block_card('Anomaly detection', advisory['anomaly'])}"
        f"{_block_card('Spectral energy distribution', advisory['spectral_energy'])}"
        f"{_baseline_card(advisory['baseline_comparison'])}"
        f"{_asset_history_card(asset_history)}"
        f"{_recommendations_card(advisory['recommendations'])}"
        f"{_provenance_card(advisory['provenance'], generated_at)}"
        "</div>"
    )

    return get_base_template(
        title=f"Diagnostic report - {advisory['signal_id']}",
        content=content,
        metadata={
            "report_type": "integrated_diagnostic",
            "provenance": advisory["provenance"],
            "verdict": verdict,
            "evidence_strength": advisory["evidence"]["strength"],
        },
        include_plotly=False,
    )
