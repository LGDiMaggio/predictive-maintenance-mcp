"""
Tests for DOCX diagnostic report generation.

Covers:
- Basic DOCX creation with all sections
- Partial sections (some missing)
- Empty sections
- File path sanitization (no path traversal)
- Missing python-docx graceful error
- What the document holds, and that the reply lists nothing else
"""

import asyncio

import pytest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from _word_report import write_real, write_stand_in

# Check availability before importing
try:
    from docx import Document as DocxDocument  # noqa: F401  (availability probe)

    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

from predictive_maintenance_mcp.mcp_tools import diagnostics_tools
from predictive_maintenance_mcp.report_generator import (
    save_diagnostic_report_docx,
    REPORTS_DIR,
)

# ── DOCX generation ───────────────────────────────────────────────────────


@pytest.mark.skipif(not HAS_DOCX, reason="python-docx not installed")
class TestDocxReportGeneration:

    def _full_sections(self):
        return {
            "statistics": {
                "RMS": 5.234,
                "Crest Factor": 3.2,
                "Kurtosis": 4.1,
                "Skewness": 0.05,
            },
            "fft_peaks": [
                {"frequency": 120.5, "magnitude_db": 5.2, "note": "shaft freq"},
                {"frequency": 241.0, "magnitude_db": 3.1, "note": "2x shaft"},
            ],
            "envelope_peaks": [
                {"frequency": 107.36, "magnitude_db": 2.5, "match": "BPFO"},
                {"frequency": 214.72, "magnitude_db": 1.8, "match": "2x BPFO"},
            ],
            "bearing_frequencies": {
                # 6205 (CWRU geometry) at 1797 RPM
                "BPFO": 107.36,
                "BPFI": 162.19,
                "BSF": 70.58,
                "FTF": 11.93,
            },
            "iso": {
                "zone": "B",
                "severity_level": "Acceptable",
                "rms_velocity": 3.5,
                "thresholds": "2.3 - 4.5 mm/s",
            },
            "diagnosis": "Bearing shows early-stage outer race fault. Monitor closely.",
        }

    def test_full_report(self, tmp_path):
        """Generate report with all sections."""
        with patch.object(
            type(REPORTS_DIR),
            "__fspath__",
            return_value=str(tmp_path),
            create=True,
        ):
            pass  # We'll use the real REPORTS_DIR but clean up

        result = save_diagnostic_report_docx(
            signal_file="test_signal.csv",
            sections=self._full_sections(),
        )
        assert "error" not in result
        assert "file_path" in result
        assert result["file_path"].endswith(".docx")
        output = Path(result["file_path"])
        assert output.exists()
        assert output.stat().st_size > 0

        # Clean up
        output.unlink(missing_ok=True)

    def test_empty_sections(self):
        """Report with no sections should still create a file (just title)."""
        result = save_diagnostic_report_docx(
            signal_file="minimal.csv",
            sections={},
        )
        assert "error" not in result
        output = Path(result["file_path"])
        assert output.exists()
        output.unlink(missing_ok=True)

    def test_partial_sections(self):
        """Report with only statistics and diagnosis."""
        result = save_diagnostic_report_docx(
            signal_file="partial_test.csv",
            sections={
                "statistics": {"RMS": 2.5, "Kurtosis": 3.0},
                "diagnosis": "No issues detected.",
            },
        )
        assert "error" not in result
        output = Path(result["file_path"])
        assert output.exists()
        output.unlink(missing_ok=True)

    def test_custom_title(self):
        """Report with custom title."""
        result = save_diagnostic_report_docx(
            signal_file="titled.csv",
            sections={"diagnosis": "All clear."},
            title="Custom Report Title",
        )
        assert "error" not in result
        output = Path(result["file_path"])
        assert output.exists()
        output.unlink(missing_ok=True)

    def test_filename_sanitized(self):
        """Path traversal in signal_file should be sanitized."""
        result = save_diagnostic_report_docx(
            signal_file="../../etc/passwd.csv",
            sections={"diagnosis": "test"},
        )
        assert "error" not in result
        output = Path(result["file_path"])
        # Should NOT be outside REPORTS_DIR
        assert output.parent == REPORTS_DIR
        assert ".." not in output.name
        output.unlink(missing_ok=True)

    def test_result_metadata(self):
        """Result dict should contain metadata."""
        result = save_diagnostic_report_docx(
            signal_file="meta_test.csv",
            sections={"statistics": {"RMS": 1.0}},
        )
        assert "file_name" in result
        assert "file_size_kb" in result
        assert result["file_size_kb"] > 0
        Path(result["file_path"]).unlink(missing_ok=True)


# ── Missing python-docx ───────────────────────────────────────────────────


def test_missing_docx_raises():
    """When HAS_DOCX is False, raise ValueError (never an error dict)."""
    with patch("predictive_maintenance_mcp.report_generator.HAS_DOCX", False):
        with pytest.raises(ValueError, match="python-docx"):
            save_diagnostic_report_docx(
                signal_file="test.csv",
                sections={"statistics": {"RMS": 1.0}},
            )


# ── What the document holds ───────────────────────────────────────────────


@pytest.fixture(params=[write_stand_in, write_real], ids=["stand-in", "python-docx"])
def write(request, monkeypatch, tmp_path):
    """The writer with a recording document, and with python-docx if present."""
    return lambda sections: request.param(sections, monkeypatch, tmp_path)


class TestWhatTheDocumentHolds:
    def test_a_severity_result_keeps_its_velocity(self, write):
        """The tool's description says `iso` is the output of assess_severity."""
        severity = asyncio.run(
            diagnostics_tools.assess_severity(AsyncMock(), rms_velocity_mm_s=6.0)
        ).model_dump(mode="json")

        texts, reply = write({"iso": severity})

        assert "Zone D  —  Unacceptable  (RMS velocity: 6.000 mm/s)" in texts
        assert reply["sections_included"] == ["iso"]

    def test_the_velocity_is_the_given_one_or_not_given(self, write):
        zone = {"zone": "B", "severity_level": "Acceptable"}
        for given, printed in (
            ({"rms_velocity_mm_s": 2.0}, "2.000 mm/s"),
            ({"rms_velocity": 3.5}, "3.500 mm/s"),
            ({"rms_velocity_mm_s": 0.0}, "0.000 mm/s"),
            ({"rms_velocity_mm_s": None}, "not given"),
            ({}, "not given"),
        ):
            texts, _ = write({"iso": {**zone, **given}})
            assert f"Zone B  —  Acceptable  (RMS velocity: {printed})" in texts

    def test_other_sections_come_last_under_their_own_names(self, write):
        texts, reply = write(
            {
                "Summary": "Line at 107 Hz.",
                "diagnosis": "Monitor the point.",
                "Findings": "Second line at 215 Hz.",
            }
        )

        assert texts[2:] == [
            "Diagnostic Summary",
            "Monitor the point.",
            "Summary",
            "Line at 107 Hz.",
            "Findings",
            "Second line at 215 Hz.",
        ]
        assert reply["sections_included"] == ["Summary", "diagnosis", "Findings"]

    @pytest.mark.parametrize("name", ["statistics", "bearing_frequencies", "iso"])
    def test_a_known_section_given_as_text_is_printed_too(self, write, name):
        texts, reply = write({name: "Given as text.", "diagnosis": ""})

        assert texts[2:] == [name, "Given as text."]
        assert reply["sections_included"] == [name]
