"""FAISS dense vector search using exact cosine similarity (IndexFlatIP)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence

import faiss
import numpy as np

from src.bm25_search import SearchResult
from src.chunking import TextChunk
from src.embeddings import l2_normalize


class FAISSVectorStore:
    """FAISS IndexFlatIP wrapper for normalized embeddings (= cosine similarity)."""

    def __init__(self, model_name: str = "") -> None:
        self.model_name = model_name
        self.index: Optional[faiss.Index] = None
        self.chunks: List[TextChunk] = []
        self.dimension: Optional[int] = None

    @property
    def is_built(self) -> bool:
        return (
            self.index is not None
            and self.index.ntotal > 0
            and self.index.ntotal == len(self.chunks)
        )

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal) if self.index is not None else 0

    def build_index(
        self,
        embeddings: np.ndarray,
        chunks: Sequence[TextChunk],
        model_name: Optional[str] = None,
    ) -> None:
        """Build an exact inner-product FAISS index over L2-normalized vectors."""
        chunk_list = list(chunks)
        if embeddings.shape[0] != len(chunk_list):
            raise ValueError(
                f"Embedding count ({embeddings.shape[0]}) does not match "
                f"chunk count ({len(chunk_list)})."
            )
        if model_name is not None:
            self.model_name = model_name

        if not chunk_list:
            self.index = None
            self.chunks = []
            self.dimension = None
            return

        normalized = np.ascontiguousarray(l2_normalize(embeddings), dtype=np.float32)
        dim = int(normalized.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(normalized)

        self.index = index
        self.chunks = chunk_list
        self.dimension = dim

    def get_all_scores(self, query_embedding: np.ndarray) -> np.ndarray:
        """Compute exact cosine similarity between query and every indexed chunk."""
        if not self.is_built or self.index is None:
            return np.zeros(0, dtype=np.float32)
        q_vec = np.ascontiguousarray(
            l2_normalize(query_embedding).reshape(1, -1), dtype=np.float32
        )
        if q_vec.shape[1] != self.dimension:
            raise ValueError(
                f"Query embedding dim ({q_vec.shape[1]}) != index dim ({self.dimension})."
            )
        scores, indices = self.index.search(q_vec, self.index.ntotal)
        aligned = np.full(len(self.chunks), -1.0, dtype=np.float32)
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.chunks):
                aligned[int(idx)] = float(score)
        return aligned

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        """Return top-K passages ranked by exact cosine similarity."""
        if not self.is_built or self.index is None or top_k <= 0:
            return []

        q_vec = np.ascontiguousarray(
            l2_normalize(query_embedding).reshape(1, -1), dtype=np.float32
        )
        if q_vec.shape[1] != self.dimension:
            raise ValueError(
                f"Query embedding dim ({q_vec.shape[1]}) != index dim ({self.dimension})."
            )

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q_vec, k)

        results: List[SearchResult] = []
        rank = 1
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            sim = float(score)
            results.append(
                SearchResult(
                    rank=rank,
                    score=sim,
                    score_type="cosine_similarity",
                    chunk=self.chunks[int(idx)],
                    details={"cosine_similarity": sim, "faiss_id": int(idx)},
                )
            )
            rank += 1
        return results

    def save(self, directory: str | Path) -> None:
        """Persist FAISS index and aligned chunk metadata to disk."""
        if not self.is_built or self.index is None:
            raise ValueError("Cannot save an empty or unbuilt FAISS index.")
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out_dir / "index.faiss"))
        meta = {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "ntotal": int(self.index.ntotal),
            "metric": "cosine_similarity_via_IndexFlatIP",
            "chunks": [c.to_dict() for c in self.chunks],
        }
        (out_dir / "index_metadata.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> "FAISSVectorStore":
        """Load a persisted FAISS index and aligned chunk metadata."""
        in_dir = Path(directory)
        index_path = in_dir / "index.faiss"
        meta_path = in_dir / "index_metadata.json"
        if not index_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"FAISS index files missing in '{in_dir}'. Expected index.faiss and index_metadata.json."
            )
        index = faiss.read_index(str(index_path))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = [TextChunk.from_dict(item) for item in meta.get("chunks", [])]
        if index.ntotal != len(chunks):
            raise ValueError(
                f"Index integrity check failed: FAISS ntotal={index.ntotal} != metadata count={len(chunks)}."
            )
        store = cls(model_name=str(meta.get("model_name", "")))
        store.index = index
        store.chunks = chunks
        store.dimension = int(index.d)
        return store
