"""
PDF to Markdown via pymupdf4llm. It runs on the CPU, using the small layout
model that pymupdf4llm installs (pymupdf-layout) to find headings and
tables. Returns the Markdown as a string, so indexing never needs an
intermediate file.

drop_reference_list() then removes a paper's reference list before it is
indexed.
"""

import re
from pathlib import Path

from jarvis.core.errors import ConversionError

# A heading that starts a reference list, as pymupdf4llm writes it.
# It may be bold ("## **References**"), numbered ("## 7 References",
# "## VII. References") or have one word in front ("## Bibliographical References").
# "[ \t]" rather than "\s", so a match never runs onto the next line.
_REFERENCE_HEADING = re.compile(
    r"^#{1,6}[ \t]*(?:\*\*)?[ \t]*(?:[0-9IVX]+\.?[ \t]*)?(?:[A-Za-z]+[ \t]+)?"
    r"(?:references|bibliography)[ \t]*(?:\*\*)?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
# The same word on a line of its own, for papers where it was not marked as a heading.
_REFERENCE_LINE = re.compile(
    r"^[ \t]*(?:\*\*)?[ \t]*(?:references|bibliography)[ \t]*(?:\*\*)?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
_ANY_HEADING = re.compile(r"^#{1,6}\s", re.MULTILINE)


def pdf_to_markdown(pdf_path: Path) -> str:
    """
    Convert a PDF to Markdown text and return it as a string.

    Raises ConversionError when the PDF yields no extractable text — typically
    a scanned/image-only PDF with no OCR text layer, which pymupdf4llm cannot
    read. Failing loudly beats silently indexing an empty document.
    """
    import pymupdf4llm

    markdown_text = pymupdf4llm.to_markdown(str(pdf_path))
    if not markdown_text.strip():
        raise ConversionError(
            f"No extractable text in {pdf_path.name} — likely a scanned/image-only "
            "PDF. pymupdf4llm has no OCR fallback."
        )
    return markdown_text


def drop_reference_list(markdown_text: str) -> str:
    """
    Remove a paper's reference list from its Markdown, and return the rest.

    A reference list is full of other papers' titles, so it matches many
    searches without answering any of them. In a benchmark on 259 arXiv
    papers, it made up about a sixth of the text and 15% of the top search
    results. See docs/blog/posts/chunking-pdfs.md.

    The list starts at the last heading named "References" or "Bibliography".
    If there is no such heading, it starts at the last line that holds only
    one of those words. It ends at the next heading, so an appendix after the
    references is kept. Text with no reference list is returned unchanged.
    """
    # The last match, because a paper's reference list comes near its end.
    start = None
    for pattern in (_REFERENCE_HEADING, _REFERENCE_LINE):
        matches = list(pattern.finditer(markdown_text))
        if matches:
            start = matches[-1]
            break
    if start is None:
        return markdown_text
    next_heading = _ANY_HEADING.search(markdown_text, start.end())
    end = next_heading.start() if next_heading else len(markdown_text)
    return markdown_text[:start.start()] + markdown_text[end:]
