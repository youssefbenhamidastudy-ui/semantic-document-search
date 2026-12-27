"""Multilingual semantic embeddings via Sentence Transformers with disk caching."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src import DEFAULT_MODEL_NAME
from src.chunking import TextChunk

logger = logging.getLogger(__name__)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize 1D or 2D float32 arrays along the last axis safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr if norm == 0.0 else (arr / norm).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / safe_norms).astype(np.float32)


def compute_corpus_fingerprint(
    chunks: Sequence[TextChunk],
    model_name: str,
    extra_config: Optional[Dict[str, object]] = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint over chunk IDs, text, and config."""
    hasher = hashlib.sha256()
    hasher.update(model_name.encode("utf-8"))
    if extra_config:
        hasher.update(json.dumps(extra_config, sort_keys=True).encode("utf-8"))
    for chunk in chunks:
        hasher.update(chunk.chunk_id.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(chunk.text.encode("utf-8"))
        hasher.update(b"\x01")
    return hasher.hexdigest()


class EmbeddingModel:
    """Manages SentenceTransformer loading, normalization, and cached embedding I/O."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model = None
        self._dimension: Optional[int] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _read_model_dim(self) -> int:
        if hasattr(self._model, "get_embedding_dimension"):
            return int(self._model.get_embedding_dimension())
        return int(self._model.get_sentence_embedding_dimension())

    @property
    def dimension(self) -> Optional[int]:
        if self._dimension is not None:
            return self._dimension
        if self._model is not None:
            self._dimension = self._read_model_dim()
        return self._dimension

    def load(self) -> None:
        """Lazily load the Sentence Transformers model with clear error reporting."""
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self.model_name)
            kwargs = {}
            if self.device:
                kwargs["device"] = self.device
            self._model = SentenceTransformer(self.model_name, **kwargs)
            self._dimension = self._read_model_dim()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load SentenceTransformer model '{self.model_name}'. "
                f"Verify network access for first-time download or local Hugging Face cache. "
                f"Details: {exc}"
            ) from exc

    def encode_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        normalize: bool = True,
        show_progress_bar: bool = False,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> np.ndarray:
        """Encode a list of texts into L2-normalized float32 embeddings."""
        if not texts:
            dim = self.dimension or 384
            return np.zeros((0, dim), dtype=np.float32)

        self.load()
        assert self._model is not None

        text_list = list(texts)
        total = len(text_list)

        if progress_callback is None or total <= batch_size:
            raw = self._model.encode(
                text_list,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                convert_to_numpy=True,
                normalize_embeddings=False,
            )
            vectors = np.asarray(raw, dtype=np.float32)
            if progress_callback:
                progress_callback(1.0, f"Encoded {total}/{total} passages")
        else:
            batches: List[np.ndarray] = []
            for start in range(0, total, batch_size):
                end = min(start + batch_size, total)
                batch_raw = self._model.encode(
                    text_list[start:end],
                    batch_size=batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                )
                batches.append(np.asarray(batch_raw, dtype=np.float32))
                progress_callback(end / total, f"Encoded {end}/{total} passages")
            vectors = np.vstack(batches)

        if normalize:
            vectors = l2_normalize(vectors)
        self._dimension = int(vectors.shape[1])
        return vectors

    def encode_query(self, query: str) -> np.ndarray:
        """Encode and L2-normalize a single query string into shape (dim,)."""
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        return self.encode_texts([query.strip()], batch_size=1, normalize=True)[0]

    def encode_chunks_cached(
        self,
        chunks: Sequence[TextChunk],
        cache_dir: str | Path,
        batch_size: int = 32,
        force_recompute: bool = False,
        extra_config: Optional[Dict[str, object]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[np.ndarray, bool]:
        """Return normalized embeddings for chunks, reusing disk cache when unchanged.

        Returns:
            Tuple of (embeddings_array, cache_hit_bool).
        """
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        npy_file = cache_path / "embeddings.npy"
        manifest_file = cache_path / "embeddings_manifest.json"

        fingerprint = compute_corpus_fingerprint(
            chunks, model_name=self.model_name, extra_config=extra_config
        )
        chunk_ids = [c.chunk_id for c in chunks]

        if not chunks:
            return np.zeros((0, self.dimension or 384), dtype=np.float32), False

        if not force_recompute and npy_file.exists() and manifest_file.exists():
            try:
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                if (
                    manifest.get("fingerprint") == fingerprint
                    and manifest.get("model_name") == self.model_name
                    and manifest.get("chunk_ids") == chunk_ids
                ):
                    vectors = np.load(npy_file).astype(np.float32)
                    if vectors.shape[0] == len(chunks):
                        self._dimension = int(vectors.shape[1])
                        if progress_callback:
                            progress_callback(1.0, f"Reused cached embeddings ({len(chunks)} passages)")
                        return l2_normalize(vectors), True
            except Exception as exc:
                logger.warning("Ignoring invalid embedding cache: %s", exc)

        vectors = self.encode_texts(
            [c.text for c in chunks],
            batch_size=batch_size,
            normalize=True,
            progress_callback=progress_callback,
        )
        np.save(npy_file, vectors)
        manifest = {
            "model_name": self.model_name,
            "fingerprint": fingerprint,
            "num_chunks": len(chunks),
            "embedding_dim": int(vectors.shape[1]),
            "normalized": True,
            "chunk_ids": chunk_ids,
        }
        manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return vectors, False
