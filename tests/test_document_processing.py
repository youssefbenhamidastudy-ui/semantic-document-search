"""Unit tests for document loading, cleaning, and sentence-aware chunking."""

from __future__ import annotations

from pathlib import Path

import pytest

from src import DEMO_DIR
from src.chunking import chunk_document, chunk_text, detect_language_hint, split_into_sentences
from src.document_loader import load_document, load_documents_from_directory
from src.text_cleaner import clean_document, clean_text, detect_repeated_headers_footers

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_load_demo_corpus_all_formats():
    docs = load_documents_from_directory(DEMO_DIR, source_type="demo")
    assert len(docs) == 12
    formats = {d.file_type for d in docs}
    assert formats == {"pdf", "docx", "md", "txt"}
    for doc in docs:
        assert doc.status == "ok", f"{doc.filename} failed: {doc.message}"
        assert doc.page_count >= 1
        assert doc.total_words > 80
        assert len(doc.sha256) == 64


def test_pdf_preserves_page_numbers():
    pdf_path = DEMO_DIR / "northbridge_ai_data_msc_en.pdf"
    doc = load_document(pdf_path, source_type="demo")
    assert doc.status == "ok"
    assert doc.page_count == 3
    assert [p.page_number for p in doc.pages] == [1, 2, 3]
    assert "Admissions" in doc.pages[2].raw_text


def test_docx_preserves_page_breaks():
    docx_path = DEMO_DIR / "helios_robotics_vision_msc_en.docx"
    doc = load_document(docx_path, source_type="demo")
    assert doc.status == "ok"
    assert doc.page_count == 2
    assert "ROS2" in doc.pages[1].raw_text


def test_scanned_pdf_detection():
    scanned = FIXTURES_DIR / "scanned_image_only.pdf"
    assert scanned.exists(), "Run scripts/build_demo_corpus.py first"
    doc = load_document(scanned, source_type="user", enable_ocr=False)
    assert doc.status == "scanned_no_text"
    assert doc.is_scanned is True
    assert "scanned" in doc.message.lower()


def test_empty_file_detection():
    empty = FIXTURES_DIR / "empty_file.txt"
    assert empty.exists(), "Run scripts/build_demo_corpus.py first"
    doc = load_document(empty, source_type="user")
    assert doc.status == "empty"


def test_unsupported_extension_error(tmp_path: Path):
    bad = tmp_path / "archive.zip"
    bad.write_bytes(b"PK\x03\x04")
    doc = load_document(bad, source_type="user")
    assert doc.status == "error"
    assert "unsupported" in doc.message.lower()


def test_header_footer_cleaning_on_pdf():
    pdf_path = DEMO_DIR / "guide_recherche_information_fr.pdf"
    doc = load_document(pdf_path, source_type="demo")
    repeated = detect_repeated_headers_footers(doc.pages)
    assert any("DEMO CORPUS" in line for line in repeated)
    cleaned_pages = clean_document(doc)
    for page in cleaned_pages:
        assert "DEMO CORPUS" not in page.raw_text
        assert f"Page {page.page_number} / 3" not in page.raw_text


def test_clean_text_markdown_and_hyphenation():
    raw = "# Heading\nSee [BERT](https://example.com) and inter-\naction.\n\n**Bold** text.\nPage 1 / 2"
    cleaned = clean_text(raw, file_type="md")
    assert "interaction" in cleaned
    assert "https://example.com" not in cleaned
    assert "**" not in cleaned
    assert "Page 1 / 2" not in cleaned


def test_sentence_splitting_respects_abbreviations():
    sample = "Dr. Smith studied NLP at MIT. It ran fast (e.g. on CPU). Next sentence!"
    sents = split_into_sentences(sample)
    assert len(sents) == 3
    assert sents[0].startswith("Dr. Smith")


def test_chunking_size_overlap_and_metadata():
    doc = load_document(DEMO_DIR / "northbridge_ai_data_msc_en.pdf", source_type="demo")
    chunks = chunk_document(doc, chunk_size=90, chunk_overlap=25)
    assert len(chunks) >= 3
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "Chunk IDs must be unique"
    for ch in chunks:
        assert ch.doc_id == doc.doc_id
        assert ch.filename == doc.filename
        assert 1 <= ch.page_number <= 3
        assert ch.word_count <= 90
        assert ch.language_hint == "en"


def test_chunk_text_invalid_params():
    with pytest.raises(ValueError):
        chunk_text("Some text.", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_text("Some text.", chunk_size=50, chunk_overlap=50)


def test_language_hint_fr_en():
    assert detect_language_hint("Les étudiants de la formation en informatique dans cette université.") == "fr"
    assert detect_language_hint("The graduate students study machine learning with neural networks.") == "en"
