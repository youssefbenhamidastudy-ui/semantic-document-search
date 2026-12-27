"""Hybrid retrieval combining BM25 lexical search and FAISS semantic search."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

import numpy as np

from src.bm25_search import BM25SearchEngine, SearchResult
from src.vector_search import FAISSVectorStore

FusionMethod = Literal["rrf", "linear"]


def _min_max_normalize(scores: np.ndarray) -> np.ndarray:
    """Scale a 1D score array into [0, 1]; returns zeros if constant."""
    if scores.size == 0:
        return scores
    s_min = float(np.min(scores))
    s_max = float(np.max(scores))
    if s_max - s_min <= 1e-12:
        return np.zeros_like(scores, dtype=np.float32)
    return ((scores - s_min) / (s_max - s_min)).astype(np.float32)


class HybridSearchEngine:
    """Combines BM25 Okapi and dense cosine similarity via RRF or weighted fusion.

    Methods:
        - "rrf": Reciprocal Rank Fusion
            score(d) = alpha * (1 / (k + rank_sem(d))) + (1 - alpha) * (1 / (k + rank_bm25(d)))
          Wait: standard unweighted RRF corresponds to alpha = 0.5!
        - "linear": Min-max normalized weighted linear combination
            score(d) = alpha * norm_sem(d) + (1 - alpha) * norm_bm25(d)
    """

    def __init__(
        self,
        bm25_engine: BM25SearchEngine,
        vector_store: FAISSVectorStore,
        default_alpha: float = 0.5,
        default_fusion: FusionMethod = "rrf",
        rrf_k: int = 60,
    ) -> None:
        self.bm25_engine = bm25_engine
        self.vector_store = vector_store
        self.default_alpha = default_alpha
        self.default_fusion = default_fusion
        self.rrf_k = rrf_k

    @property
    def is_built(self) -> bool:
        return self.bm25_engine.is_built and self.vector_store.is_built

    def search(
        self,
        query: str,
        query_embedding: np.ndarray,
        top_k: int = 5,
        alpha: Optional[float] = None,
        fusion: Optional[FusionMethod] = None,
        rrf_k: Optional[int] = None,
    ) -> List[SearchResult]:
        """Execute hybrid search and return ranked SearchResult items."""
        if not self.is_built or top_k <= 0:
            return []

        w_sem = self.default_alpha if alpha is None else float(alpha)
        if not 0.0 <= w_sem <= 1.0:
            raise ValueError("alpha must be within [0.0, 1.0].")
        w_bm25 = 1.0 - w_sem
        mode: FusionMethod = self.default_fusion if fusion is None else fusion
        k_rrf = self.rrf_k if rrf_k is None else int(rrf_k)

        chunks = self.vector_store.chunks
        if len(chunks) != len(self.bm25_engine.chunks):
            raise ValueError("BM25 and FAISS indices are out of sync.")

        sem_scores = self.vector_store.get_all_scores(query_embedding)
        bm25_scores = self.bm25_engine.get_scores(query)
        n = len(chunks)

        # Compute 1-indexed ranks for every passage
        sem_order = np.argsort(-sem_scores, kind="mergesort")
        bm25_order = np.argsort(-bm25_scores, kind="mergesort")

        sem_ranks = np.empty(n, dtype=np.int32)
        bm25_ranks = np.empty(n, dtype=np.int32)
        sem_ranks[sem_order] = np.arange(1, n + 1, dtype=np.int32)
        bm25_ranks[bm25_order] = np.arange(1, n + 1, dtype=np.int32)

        if mode == "rrf":
            # Only reward BM25 rank meaningfully when BM25 score > 0 (lexical match exists)
            rrf_sem = 1.0 / (k_rrf + sem_ranks.astype(np.float32))
            rrf_bm25 = np.where(
                bm25_scores > 0.0,
                1.0 / (k_rrf + bm25_ranks.astype(np.float32)),
                0.0,
            ).astype(np.float32)
            fused = (w_sem * rrf_sem + w_bm25 * rrf_bm25).astype(np.float32)
            score_type = "rrf"
        elif mode == "linear":
            norm_sem = _min_max_normalize(sem_scores)
            norm_bm25 = _min_max_normalize(bm25_scores)
            fused = (w_sem * norm_sem + w_bm25 * norm_bm25).astype(np.float32)
            score_type = "hybrid_linear"
        else:
            raise ValueError(f"Unknown fusion method '{mode}'. Use 'rrf' or 'linear'.")

        k = min(top_k, n)
        top_indices = np.argsort(-fused, kind="mergesort")[:k]

        results: List[SearchResult] = []
        for rank, idx in enumerate(top_indices, start=1):
            i = int(idx)
            s_bm25 = float(bm25_scores[i])
            s_sem = float(sem_scores[i])
            details: Dict[str, object] = {
                "fusion_method": mode,
                "alpha_semantic": w_sem,
                "cosine_similarity": s_sem,
                "bm25_score": s_bm25,
                "semantic_rank": int(sem_ranks[i]),
                "bm25_rank": int(bm25_ranks[i]),
                "bm25_matched": s_bm25 > 0.0,
                "rrf_k": k_rrf if mode == "rrf" else None,
            }
            results.append(
                SearchResult(
                    rank=rank,
                    score=float(fused[i]),
                    score_type=score_type,
                    chunk=chunks[i],
                    details=details,
                )
            )
        return results
