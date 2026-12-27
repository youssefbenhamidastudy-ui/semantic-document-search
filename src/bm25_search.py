"""Classical lexical Information Retrieval using BM25 Okapi."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set

import numpy as np
from rank_bm25 import BM25Okapi

from src.chunking import TextChunk

# Light bilingual stopword set to reduce noise on high-frequency function words
BILINGUAL_STOPWORDS: Set[str] = {
    # English
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "this", "these", "those", "which", "who", "what", "when", "where",
    "how", "can", "into", "their", "them", "they", "been", "also", "about",
    # French
    "au", "aux", "avec", "ce", "ces", "cet", "cette", "dans", "de", "des", "du",
    "en", "est", "et", "il", "ils", "elle", "elles", "je", "la", "le", "les", "leur",
    "leurs", "lui", "mais", "ne", "nos", "notre", "nous", "on", "ou", "par", "pas",
    "plus", "pour", "qu", "que", "quel", "quelle", "quelles", "quels", "qui", "sa",
    "se", "ses", "son", "sont", "sur", "un", "une", "vos", "votre", "vous", "y",
    "ete", "etre", "avoir", "d", "l", "n", "s", "c", "j", "m", "t",
}


@dataclass
class SearchResult:
    """Unified ranked search result structure across retrieval methods."""

    rank: int
    score: float
    score_type: str  # "cosine_similarity", "bm25_okapi", "rrf", "hybrid_linear"
    chunk: TextChunk
    details: Dict[str, object] | None = None


def strip_accents(text: str) -> str:
    """Fold Unicode accents (e.g. 'intelligence artificié' -> 'intelligence artificie')."""
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def tokenize(
    text: str,
    remove_stopwords: bool = True,
    fold_accents: bool = True,
) -> List[str]:
    """Tokenize multilingual text for BM25 while preserving technical identifiers."""
    if not text:
        return []
    processed = text.lower()
    if fold_accents:
        processed = strip_accents(processed)
    # Keep alphanumeric tokens and compact technical identifiers like sha-256 or c++
    tokens = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", processed)
    if remove_stopwords:
        filtered = [tok for tok in tokens if tok not in BILINGUAL_STOPWORDS and len(tok) > 1]
        # Avoid returning empty tokens for ultra-short stopword-only queries
        return filtered if filtered else [tok for tok in tokens if len(tok) > 1]
    return [tok for tok in tokens if len(tok) > 1]


class BM25SearchEngine:
    """BM25 Okapi lexical search engine over indexed TextChunk passages."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        remove_stopwords: bool = True,
        fold_accents: bool = True,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords
        self.fold_accents = fold_accents
        self.chunks: List[TextChunk] = []
        self.tokenized_corpus: List[List[str]] = []
        self.bm25: Optional[BM25Okapi] = None

    @property
    def is_built(self) -> bool:
        return self.bm25 is not None and len(self.chunks) > 0

    def build_index(self, chunks: Sequence[TextChunk]) -> None:
        """Build the BM25 Okapi inverted index from TextChunk passages."""
        self.chunks = list(chunks)
        if not self.chunks:
            self.tokenized_corpus = []
            self.bm25 = None
            return
        self.tokenized_corpus = [
            tokenize(
                chunk.text,
                remove_stopwords=self.remove_stopwords,
                fold_accents=self.fold_accents,
            )
            for chunk in self.chunks
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)

    def get_scores(self, query: str) -> np.ndarray:
        """Compute raw BM25 Okapi scores for all indexed passages."""
        if not self.is_built or self.bm25 is None:
            return np.zeros(0, dtype=np.float32)
        query_tokens = tokenize(
            query,
            remove_stopwords=self.remove_stopwords,
            fold_accents=self.fold_accents,
        )
        if not query_tokens:
            return np.zeros(len(self.chunks), dtype=np.float32)
        return np.asarray(self.bm25.get_scores(query_tokens), dtype=np.float32)

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """Return top-K passages ranked by BM25 Okapi score."""
        if not self.is_built or top_k <= 0:
            return []
        scores = self.get_scores(query)
        if scores.size == 0:
            return []

        k = min(top_k, len(self.chunks))
        top_indices = np.argsort(-scores, kind="mergesort")[:k]

        query_terms = set(
            tokenize(
                query,
                remove_stopwords=self.remove_stopwords,
                fold_accents=self.fold_accents,
            )
        )
        results: List[SearchResult] = []
        for rank, idx in enumerate(top_indices, start=1):
            doc_terms = set(self.tokenized_corpus[int(idx)])
            matched = sorted(query_terms & doc_terms)
            results.append(
                SearchResult(
                    rank=rank,
                    score=float(scores[int(idx)]),
                    score_type="bm25_okapi",
                    chunk=self.chunks[int(idx)],
                    details={"matched_terms": matched, "bm25_score": float(scores[int(idx)])},
                )
            )
        return results
