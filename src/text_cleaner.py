"""Text cleaning and normalization pipeline for extracted document pages."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import List, Set

from src.document_loader import LoadedDocument, PageContent

_PAGE_NUMBER_PATTERNS = [
    re.compile(r"^\s*page\s+\d+\s*(?:/|of|sur)\s*\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*[-–—]\s*\d+\s*[-–—]\s*$"),
    re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),
    re.compile(r"^\s*\d{1,4}\s*$"),
]

_UNICODE_REPLACEMENTS = {
    "\u00a0": " ",  # non-breaking space
    "\u200b": "",  # zero-width space
    "\u200e": "",
    "\u200f": "",
    "\ufeff": "",  # BOM
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2022": "- ",  # bullet
    "\u00ad": "",  # soft hyphen
    "\u2026": "...",
}


def detect_repeated_headers_footers(
    pages: List[PageContent],
    min_pages: int = 3,
    threshold_ratio: float = 0.6,
    max_line_length: int = 120,
) -> Set[str]:
    """Identify verbatim lines repeating across most pages (running headers/footers)."""
    if len(pages) < min_pages:
        return set()

    line_page_counts: Counter[str] = Counter()
    for page in pages:
        unique_lines = {
            line.strip()
            for line in page.raw_text.splitlines()
            if line.strip() and len(line.strip()) <= max_line_length
        }
        for line in unique_lines:
            line_page_counts[line] += 1

    min_count = max(2, int(round(len(pages) * threshold_ratio)))
    return {line for line, count in line_page_counts.items() if count >= min_count}


def _strip_markdown_noise(text: str) -> str:
    """Convert Markdown formatting into clean readable prose while retaining semantics."""
    # Remove HTML comments
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    # Remove fenced code markers (keep code text lightly readable)
    text = re.sub(r"```[a-zA-Z0-9_-]*", "\n", text)
    # Convert Markdown links [label](url) -> label
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Remove image tags ![alt](url) -> alt
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    # Remove heading hashes at start of line
    text = re.sub(r"^\s{0,3}#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Remove blockquote prefixes
    text = re.sub(r"^\s*>\s?", "", text, flags=re.MULTILINE)
    # Remove horizontal rules
    text = re.sub(r"^\s*([-*_])\1{2,}\s*$", "", text, flags=re.MULTILINE)
    # Remove emphasis markers **text**, *text*, __text__, `code`
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"__([^_]+)__", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    # Remove markdown table separator rows like |---|---|
    text = re.sub(r"^\s*\|?[\s:|-]+\|[\s:|-]+\s*$", "", text, flags=re.MULTILINE)
    return text


def clean_text(
    text: str,
    file_type: str = "txt",
    repeated_lines: Set[str] | None = None,
) -> str:
    """Clean extracted text while preserving sentence and paragraph boundaries."""
    if not text:
        return ""

    cleaned = unicodedata.normalize("NFC", text)
    for src, dst in _UNICODE_REPLACEMENTS.items():
        cleaned = cleaned.replace(src, dst)

    # Remove control characters except newline and tab
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)

    if file_type == "md":
        cleaned = _strip_markdown_noise(cleaned)

    # Fix hyphenated line breaks produced by PDF layout extraction
    cleaned = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", cleaned)

    # Filter out standalone page numbers and repeated running headers/footers
    kept_lines: List[str] = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        if not stripped:
            kept_lines.append("")
            continue
        if repeated_lines and stripped in repeated_lines:
            continue
        if any(pat.match(stripped) for pat in _PAGE_NUMBER_PATTERNS):
            continue
        # Remove decorative separator lines (e.g., "======" or "------")
        if re.match(r"^[\s=\-_*~•·.]{4,}$", stripped):
            continue
        kept_lines.append(stripped)

    cleaned = "\n".join(kept_lines)

    # Merge single line breaks inside paragraphs while keeping double line breaks
    paragraphs = re.split(r"\n\s*\n+", cleaned)
    normalized_paragraphs: List[str] = []
    for para in paragraphs:
        lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
        if not lines:
            continue
        # Preserve list items or short standalone headings as distinct sentence units
        merged = " ".join(lines)
        merged = re.sub(r"[ \t]{2,}", " ", merged).strip()
        if merged:
            normalized_paragraphs.append(merged)

    return "\n\n".join(normalized_paragraphs).strip()


def clean_document(document: LoadedDocument) -> List[PageContent]:
    """Clean all pages of a LoadedDocument, stripping cross-page headers/footers."""
    if document.status != "ok" or not document.pages:
        return []

    repeated_lines = (
        detect_repeated_headers_footers(document.pages)
        if document.file_type == "pdf"
        else set()
    )

    cleaned_pages: List[PageContent] = []
    for page in document.pages:
        text = clean_text(
            page.raw_text,
            file_type=document.file_type,
            repeated_lines=repeated_lines,
        )
        if text:
            cleaned_pages.append(
                PageContent(
                    page_number=page.page_number,
                    raw_text=text,
                    image_count=page.image_count,
                    ocr_applied=page.ocr_applied,
                )
            )
    return cleaned_pages
