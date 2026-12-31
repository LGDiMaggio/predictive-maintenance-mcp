"""
Tests for the Document Reader module.

Covers:
- Bearing characteristic frequency calculations (BPFO, BPFI, BSF, FTF)
- PDF text extraction (basic, missing file, OCR fallback)
- A PDF whose character map is far too large: refused at a bounded memory cost
- Edge cases: zero contact angle, high contact angle, zero RPM
"""

import math
import tomllib
import tracemalloc
import zlib
from itertools import chain
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

from predictive_maintenance_mcp.document_reader import (
    calculate_bearing_frequencies,
    extract_text_from_pdf,
    HAS_PDF,
)

# ── Bearing frequency calculations ─────────────────────────────────────────


class TestBearingFrequencies:
    """Tests against known bearing geometry values."""

    def test_standard_deep_groove_6205(self):
        """6205 (CWRU-documented geometry): Z=9, Bd=7.94mm, Pd=39.04mm, RPM=1797.

        The CWRU Bearing Data Center publishes BPFO=3.5848x and BPFI=5.4152x
        shaft speed for this bearing (SKF 6205-2RS JEM, drive end).
        """
        freqs = calculate_bearing_frequencies(
            num_balls=9,
            ball_diameter_mm=7.94,
            pitch_diameter_mm=39.04,
            contact_angle_deg=0.0,
            shaft_speed_rpm=1797,
        )
        shaft_freq = 1797 / 60.0  # 29.95 Hz

        assert "BPFO" in freqs
        assert "BPFI" in freqs
        assert "BSF" in freqs
        assert "FTF" in freqs
        assert "shaft_freq_hz" in freqs
        assert abs(freqs["shaft_freq_hz"] - shaft_freq) < 0.01

        # CWRU published factors: BPFO = 3.5848 x 29.95 Hz = 107.36 Hz
        assert freqs["BPFO"] == pytest.approx(107.36, rel=0.005)
        assert freqs["BPFI"] == pytest.approx(162.19, rel=0.005)
        # BPFI > BPFO always (inner race spins faster relative to rolling elements)
        assert freqs["BPFI"] > freqs["BPFO"]
        # FTF < shaft frequency
        assert freqs["FTF"] < shaft_freq

    def test_all_frequencies_positive(self):
        freqs = calculate_bearing_frequencies(
            num_balls=8,
            ball_diameter_mm=12.0,
            pitch_diameter_mm=50.0,
            contact_angle_deg=0.0,
            shaft_speed_rpm=3000,
        )
        assert all(freqs[k] > 0 for k in ("BPFO", "BPFI", "BSF", "FTF"))

    def test_angular_contact_bearing(self):
        """Non-zero contact angle (angular contact bearing)."""
        freqs_zero = calculate_bearing_frequencies(
            num_balls=16,
            ball_diameter_mm=12.7,
            pitch_diameter_mm=71.5,
            contact_angle_deg=0.0,
            shaft_speed_rpm=2000,
        )
        freqs_15 = calculate_bearing_frequencies(
            num_balls=16,
            ball_diameter_mm=12.7,
            pitch_diameter_mm=71.5,
            contact_angle_deg=15.0,
            shaft_speed_rpm=2000,
        )
        # cos(15°) < cos(0°), so d_ratio*cos(alpha) is smaller
        # → BPFO should increase, BPFI should decrease compared to alpha=0
        # Actually: BPFO = (Z/2)*fs*(1 - d_ratio*cos(a)) → larger with smaller cos
        assert freqs_15["BPFO"] > freqs_zero["BPFO"]
        assert freqs_15["BPFI"] < freqs_zero["BPFI"]

    def test_high_contact_angle(self):
        """45° contact angle (thrust bearing)."""
        freqs = calculate_bearing_frequencies(
            num_balls=12,
            ball_diameter_mm=10.0,
            pitch_diameter_mm=60.0,
            contact_angle_deg=45.0,
            shaft_speed_rpm=1500,
        )
        assert all(freqs[k] > 0 for k in ("BPFO", "BPFI", "BSF", "FTF"))

    def test_frequency_ratios(self):
        """BPFI/BPFO ratio should be > 1 for typical bearings."""
        freqs = calculate_bearing_frequencies(
            num_balls=8,
            ball_diameter_mm=10.0,
            pitch_diameter_mm=50.0,
            shaft_speed_rpm=1500,
        )
        assert freqs["BPFI"] / freqs["BPFO"] > 1.0

    @pytest.mark.parametrize(
        "rpm",
        [0.0, -1500.0, math.nan, math.inf],
        ids=["zero", "negative", "nan", "inf"],
    )
    def test_invalid_shaft_speed_is_refused(self, rpm):
        """Issue #83: a speed that is not positive and finite gives no table
        (0 Hz, negative or NaN frequencies would read as a healthy bearing)."""
        with pytest.raises(ValueError, match="rpm must be positive and finite"):
            calculate_bearing_frequencies(
                num_balls=9,
                ball_diameter_mm=7.94,
                pitch_diameter_mm=39.04,
                shaft_speed_rpm=rpm,
            )

    def test_input_parameters_returned(self):
        """Verify input parameters are echoed in result dict."""
        freqs = calculate_bearing_frequencies(
            num_balls=9,
            ball_diameter_mm=7.94,
            pitch_diameter_mm=39.04,
            contact_angle_deg=0.0,
            shaft_speed_rpm=1797,
        )
        params = freqs.get("input_parameters", {})
        assert params.get("num_balls") == 9
        assert params.get("shaft_speed_rpm") == 1797

    def test_different_speeds(self):
        """Frequencies should scale linearly with RPM."""
        freqs_1000 = calculate_bearing_frequencies(
            num_balls=8,
            ball_diameter_mm=10.0,
            pitch_diameter_mm=50.0,
            shaft_speed_rpm=1000,
        )
        freqs_2000 = calculate_bearing_frequencies(
            num_balls=8,
            ball_diameter_mm=10.0,
            pitch_diameter_mm=50.0,
            shaft_speed_rpm=2000,
        )
        # Double RPM → double all frequencies
        assert abs(freqs_2000["BPFO"] / freqs_1000["BPFO"] - 2.0) < 0.01
        assert abs(freqs_2000["BPFI"] / freqs_1000["BPFI"] - 2.0) < 0.01
        assert abs(freqs_2000["BSF"] / freqs_1000["BSF"] - 2.0) < 0.01


# ── PDF text extraction ────────────────────────────────────────────────────


class TestExtractTextFromPdf:

    @pytest.mark.skipif(not HAS_PDF, reason="pypdf not installed")
    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            extract_text_from_pdf(Path("nonexistent_file.pdf"))

    @pytest.mark.skipif(not HAS_PDF, reason="pypdf not installed")
    def test_real_catalog_if_available(self):
        """Extract text from a real bearing catalog in the repo."""
        catalogs_dir = Path(__file__).parent.parent / "resources" / "bearing_catalogs"
        pdfs = list(catalogs_dir.glob("*.pdf")) if catalogs_dir.exists() else []
        if not pdfs:
            pytest.skip("No PDF catalogs found in resources/")

        text = extract_text_from_pdf(pdfs[0], max_pages=3)
        assert isinstance(text, str)
        assert len(text) > 50  # Should have some content

    @pytest.mark.skipif(not HAS_PDF, reason="pypdf not installed")
    def test_max_pages_limits_extraction(self):
        """max_pages should limit processing."""
        catalogs_dir = Path(__file__).parent.parent / "resources" / "bearing_catalogs"
        pdfs = list(catalogs_dir.glob("*.pdf")) if catalogs_dir.exists() else []
        if not pdfs:
            pytest.skip("No PDF catalogs found in resources/")

        text_1 = extract_text_from_pdf(pdfs[0], max_pages=1)
        text_3 = extract_text_from_pdf(pdfs[0], max_pages=3)
        # More pages should produce more (or equal) text
        assert len(text_3) >= len(text_1)

    def test_no_pypdf_raises_import_error(self):
        """When pypdf not installed, should raise ImportError."""
        if HAS_PDF:
            pytest.skip("pypdf IS installed — can't test missing path")
        with pytest.raises(ImportError, match="pypdf"):
            extract_text_from_pdf(Path("test.pdf"))


# ── Oversized character maps (CVE-2026-150312) ─────────────────────────────

#: pypdf 7.3.1 limits this work earlier, so the minimum and the tests use it.
MINIMUM = Version("7.3.1")
#: More entries than the 100,000 pypdf accepts, in a file of a few kilobytes.
TOO_MANY_ENTRIES = 150_000


def _pdf_with_character_map(cmap: bytes) -> bytes:
    """One page that reads "Bearing 6205", its font carrying ``cmap``."""
    page = b"BT /F1 12 Tf 72 720 Td (Bearing 6205) Tj ET"
    packed = zlib.compress(cmap, 9)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
        b" /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(page), page),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica"
        b" /Encoding /WinAnsiEncoding /ToUnicode 6 0 R >>",
        b"<< /Length %d /Filter /FlateDecode >>\nstream\n%s\nendstream"
        % (len(packed), packed),
    ]
    out, offsets = b"%PDF-1.7\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    size = len(objects) + 1
    return out + (
        b"xref\n0 %d\n0000000000 65535 f \n%s"
        b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
        % (size, table, size, len(out))
    )


@pytest.mark.skipif(not HAS_PDF, reason="pypdf not installed")
class TestOversizedCharacterMap:
    """A PDF of a few kilobytes can hold a character map that needs a lot of
    memory to split. Manuals come from outside, so the reader must refuse it."""

    def test_a_normal_character_map_is_read(self, tmp_path):
        entries = b"\n".join(b"<%02X> <%04X>" % (c, c) for c in range(32, 127))
        manual = tmp_path / "manual.pdf"
        manual.write_bytes(
            _pdf_with_character_map(b"95 beginbfchar\n%s\nendbfchar" % entries)
        )
        assert extract_text_from_pdf(manual).strip() == "Bearing 6205"

    @pytest.mark.parametrize("entry", [b"41 0041 ", b"<41> <0041> "])
    def test_an_oversized_one_is_refused_early(self, tmp_path, entry):
        from pypdf.errors import LimitReachedError

        cmap = b"beginbfchar\n%s\nendbfchar" % (entry * TOO_MANY_ENTRIES)
        manual = tmp_path / "manual.pdf"
        manual.write_bytes(_pdf_with_character_map(cmap))
        assert manual.stat().st_size < 10_000

        tracemalloc.start()
        try:
            with pytest.raises(LimitReachedError):
                extract_text_from_pdf(manual)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        # About 4 times the map with pypdf 7.4.2, 17 to 24 times with 6.21.4.
        assert peak < 8 * len(cmap)

    def test_every_installation_gets_the_minimum(self):
        root = Path(__file__).parent.parent
        lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
        locked = [p["version"] for p in lock["package"] if p["name"] == "pypdf"]
        assert locked and all(Version(v) >= MINIMUM for v in locked), locked

        project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        extras = project["project"]["optional-dependencies"].values()
        listed = [*project["project"]["dependencies"], *chain.from_iterable(extras)]
        declared = [r for r in map(Requirement, listed) if r.name == "pypdf"]
        lowest = [
            Version(s.version)
            for r in declared
            for s in r.specifier
            if s.operator == ">="
        ]
        assert declared and len(lowest) == len(declared), declared
        assert min(lowest) >= MINIMUM, lowest
