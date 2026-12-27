"""Sentence-aware overlapping text chunking with rich metadata preservation."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List

from src import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src.document_loader import LoadedDocument
from src.text_cleaner import clean_document

_ABBREVIATIONS = {
    "dr",
    "mr",
    "mrs",
    "ms",
    "prof",
    "st",
    "etc",
    "vs",
    "fig",
    "ref",
    "no",
    "vol",
    "pp",
    "al",
    "e.g",
    "i.e",
    "cf",
    "m",
    "mme",
    "mlle",
    "ex",
}

_FR_STOPWORDS = {
    "le",
    "la",
    "les",
    "des",
    "une",
    "dans",
    "pour",
    "avec",
    "sur",
    "par",
    "est",
    "sont",
    "qui",
    "que",
    "aux",
    "plus",
    "nous",
    "vous",
    "cette",
    "ces",
    "donc",
    "mais",
    "comme",
    "être",
    "avoir",
}

_EN_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "are",
    "was",
    "were",
    "have",
    "has",
    "been",
    "will",
    "into",
    "more",
    "their",
    "which",
    "about",
    "between",
    "through",
    "such",
    "also",
    "can",
}


@dataclass
class TextChunk:
    """A single indexed text passage linked back to its source document and page."""

    chunk_id: str
    doc_id: str
    filename: str
    file_type: str
    page_number: int
    chunk_index: int
    text: str
    word_count: int
    char_count: int
    language_hint: str
    source_type: str
    title: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "TextChunk":
        return cls(
            chunk_id=str(data["chunk_id"]),
            doc_id=str(data["doc_id"]),
            filename=str(data["filename"]),
            file_type=str(data["file_type"]),
            page_number=int(data["page_number"]),
            chunk_index=int(data["chunk_index"]),
            text=str(data["text"]),
            word_count=int(data["word_count"]),
            char_count=int(data["char_count"]),
            language_hint=str(data.get("language_hint", "unknown")),
            source_type=str(data.get("source_type", "demo")),
            title=str(data.get("title", "")),
        )


def detect_language_hint(text: str) -> str:
    """Lightweight heuristic classifying a passage as 'fr', 'en', or 'mixed'."""
    tokens = re.findall(r"[a-zA-ZÀ-ÿ]+", text.lower())
    if not tokens:
        return "unknown"
    fr_hits = sum(1 for tok in tokens if tok in _FR_STOPWORDS)
    en_hits = sum(1 for tok in tokens if tok in _EN_STOPWORDS)
    if fr_hits == 0 and en_hits == 0:
        return "unknown"
    if fr_hits > en_hits * 1.25:
        return "fr"
    if en_hits > fr_hits * 1.25:
        return "en"
    return "mixed"


def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences while respecting paragraphs and abbreviations."""
    sentences: List[str] = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]

    for para in paragraphs:
        raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ0-9\"'(])", para)
        buffer = ""
        for part in raw_parts:
            part = part.strip()
            if not part:
                continue
            if buffer:
                last_word = buffer.rstrip(".!?").split()[-1].lower() if buffer.split() else ""
                if last_word in _ABBREVIATIONS or (len(last_word) == 1 and last_word.isalpha()):
                    buffer = f"{buffer} {part}"
                    continue
                sentences.append(buffer)
                buffer = part
            else:
                buffer = part
        if buffer:
            sentences.append(buffer)

    return sentences


def _split_long_sentence(sentence: str, max_words: int, overlap_words: int) -> List[str]:
    """Fallback word-window splitter only for single sentences exceeding max_words."""
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]
    step = max(1, max_words - overlap_words)
    parts: List[str] = []
    for start in range(0, len(words), step):
        segment = words[start : start + max_words]
        if segment:
            parts.append(" ".join(segment))
        if start + max_words >= len(words):
            break
    return parts


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """Chunk text into overlapping sentence-aligned passages measured in words."""
    if not text or not text.strip():
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")

    raw_sentences = split_into_sentences(text)
    sentences: List[str] = []
    for sent in raw_sentences:
        if len(sent.split()) > chunk_size:
            sentences.extend(_split_long_sentence(sent, chunk_size, chunk_overlap))
        else:
            sentences.append(sent)

    chunks: List[str] = []
    current_sents: List[str] = []
    current_words = 0

    for sent in sentences:
        sent_words = len(sent.split())
        if current_sents and current_words + sent_words > chunk_size:
            chunks.append(" ".join(current_sents).strip())

            # Carry over trailing sentences up to chunk_overlap words
            overlap_sents: List[str] = []
            overlap_count = 0
            for prev in reversed(current_sents):
                prev_words = len(prev.split())
                if overlap_sents and overlap_count + prev_words > chunk_overlap:
                    break
                if prev_words <= chunk_overlap or not overlap_sents:
                    overlap_sents.insert(0, prev)
                    overlap_count += prev_words
                if overlap_count >= chunk_overlap:
                    break

            current_sents = overlap_sents
            current_words = sum(len(s.split()) for s in current_sents)

            # Prevent infinite growth if overlap + next sentence exceeds chunk_size
            while current_sents and current_words + sent_words > chunk_size:
                removed = current_sents.pop(0)
                current_words -= len(removed.split())

        current_sents.append(sent)
        current_words += sent_words

    if current_sents:
        last_chunk = " ".join(current_sents).strip()
        if last_chunk and (not chunks or last_chunk != chunks[-1]):
            chunks.append(last_chunk)

    return chunks


def chunk_document(
    document: LoadedDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[TextChunk]:
    """Clean and split a LoadedDocument into metadata-rich TextChunk passages."""
    cleaned_pages = clean_document(document)
    if not cleaned_pages:
        return []

    title = document.metadata.get("title") or document.filename
    all_chunks: List[TextChunk] = []
    global_idx = 0

    for page in cleaned_pages:
        page_chunks = chunk_text(
            page.raw_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for text in page_chunks:
            words = text.split()
            if len(words) < 5 and len(page_chunks) > 1:
                continue
            chunk_id = f"{document.doc_id}::p{page.page_number:02d}::c{global_idx:03d}"
            all_chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    doc_id=document.doc_id,
                    filename=document.filename,
                    file_type=document.file_type,
                    page_number=page.page_number,
                    chunk_index=global_idx,
                    text=text,
                    word_count=len(words),
                    char_count=len(text),
                    language_hint=detect_language_hint(text),
                    source_type=document.source_type,
                    title=title,
                )
            )
            global_idx += 1

    return all_chunks


def chunk_documents(
    documents: List[LoadedDocument],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[TextChunk]:
    """Chunk a collection of LoadedDocument instances."""
    chunks: List[TextChunk] = []
    for doc in documents:
        if doc.status == "ok":
            chunks.extend(
                chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            )
    return chunks
