"""
Tests for jarvis/kb/convert.py — PDF-to-Markdown conversion via pymupdf4llm.

pymupdf4llm is a pure-Python extraction library (no ML models, no network),
so these tests run the real converter against tiny PDFs generated in-test
with PyMuPDF — no binary fixtures committed, no mocking.
"""

from pathlib import Path

import pymupdf
import pytest

from jarvis.core.errors import ConversionError
from jarvis.kb.convert import drop_reference_list, pdf_to_markdown


def _make_text_pdf(path: Path, text: str) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=12)
    doc.save(path)
    doc.close()
    return path


def test_pdf_to_markdown_extracts_text(tmp_path):
    """
    A PDF with a known sentence converts to markdown containing that sentence.

    Input:  one-page PDF with 'The quick brown fox jumps over the lazy dog.'
    Expected output: markdown string containing the sentence
    """
    pdf_path = _make_text_pdf(tmp_path / "sample.pdf", "The quick brown fox jumps over the lazy dog.")
    markdown = pdf_to_markdown(pdf_path)
    assert "quick brown fox" in markdown


def test_pdf_to_markdown_returns_string_no_files(tmp_path):
    """
    Conversion is purely in-memory: no .md or image artifacts appear next to
    the source PDF.

    Input:  a text PDF in an otherwise empty directory
    Expected output: str result; directory still contains only the PDF
    """
    pdf_path = _make_text_pdf(tmp_path / "sample.pdf", "Hello conversion.")
    result = pdf_to_markdown(pdf_path)
    assert isinstance(result, str)
    assert [p.name for p in tmp_path.iterdir()] == ["sample.pdf"]


def test_scanned_pdf_raises_conversion_error(tmp_path):
    """
    A PDF with no text layer (blank page, as in a scan without OCR) must fail
    visibly rather than index an empty document.

    Input:  one-page PDF with no text objects
    Expected output: ConversionError naming the file
    """
    doc = pymupdf.open()
    doc.new_page()
    pdf_path = tmp_path / "scanned.pdf"
    doc.save(pdf_path)
    doc.close()

    with pytest.raises(ConversionError, match="scanned.pdf"):
        pdf_to_markdown(pdf_path)


# ── drop_reference_list ───────────────────────────────────────────────────────

BODY = "# Introduction\n\nGrid cells fire in a hexagonal pattern.\n\n"
REFERENCES = "[1] A. Author. Place fields in the hippocampus. Neuron, 2008.\n"


@pytest.mark.parametrize("heading", [
    "## References",
    "# **References** ",  # pymupdf4llm's own form: bold, with a trailing space
    "## 7 References",
    "## VII. References",
    "## Bibliographical References",
    "### Bibliography",
])
def test_reference_list_is_dropped_under_any_common_heading(heading):
    """
    The reference list is removed whatever form its heading takes.

    Input:  a body, then a reference-list heading and one reference
    Expected output: the body alone
    """
    assert drop_reference_list(f"{BODY}{heading}\n\n{REFERENCES}") == BODY


def test_an_appendix_after_the_references_is_kept():
    """
    Only the reference list goes. A section after it, such as an appendix,
    is still indexed.

    Input:  body, references, then "## A Proofs" with its text
    Expected output: body and appendix, without the reference
    """
    appendix = "## A Proofs\n\nThe bound follows from Lemma 2.\n"
    result = drop_reference_list(f"{BODY}## References\n\n{REFERENCES}\n{appendix}")
    assert result == BODY + appendix


def test_a_references_line_without_heading_markup_is_dropped():
    """
    Some PDFs come out with "References" as a plain line, not a heading.
    That line still starts the reference list.

    Input:  body, a plain "References" line, one reference
    Expected output: the body alone
    """
    assert drop_reference_list(f"{BODY}References\n\n{REFERENCES}") == BODY


def test_text_without_a_reference_list_is_unchanged():
    """
    The word "references" inside a sentence, or in a longer heading, does not
    start a reference list, so nothing is removed.

    Input:  a body mentioning references, and a heading "## References and notes on data"
    Expected output: the same text
    """
    text = (f"{BODY}Earlier work gives references for each claim.\n\n"
            "## References and notes on data\n\nThe data are public.\n")
    assert drop_reference_list(text) == text


def test_the_last_reference_heading_is_the_one_removed():
    """
    A "References" heading early in a paper (for example in a table of
    contents) is left alone. The list near the end is the one removed.

    Input:  "## References" early with a short note, the body, then "## References" with a reference
    Expected output: everything before the last heading
    """
    early = "## References\n\nSee the end of the paper.\n\n"
    assert drop_reference_list(f"{early}{BODY}## References\n\n{REFERENCES}") == early + BODY
