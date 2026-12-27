"""High-level document manager and search pipeline orchestrator."""

from __future__ import annotations

import html
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from src import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MODEL_NAME,
    DEMO_DIR,
    INDEX_DIR,
    SUPPORTED_EXTENSIONS,
    USER_UPLOADS_DIR,
)
from src.bm25_search import BM25SearchEngine, SearchResult, tokenize
from src.chunking import TextChunk, chunk_documents
from src.document_loader import LoadedDocument, load_documents_from_directory
from src.embeddings import EmbeddingModel, compute_corpus_fingerprint
from src.hybrid_search import FusionMethod, HybridSearchEngine
from src.vector_search import FAISSVectorStore


@dataclass
class IndexStatus:
    """Snapshot describing current corpus and search index health."""

    ready: bool
    num_documents: int
    num_demo_docs: int
    num_user_docs: int
    num_skipped_docs: int
    num_chunks: int
    model_name: str
    embedding_dim: int
    chunk_size: int
    chunk_overlap: int
    cache_reused: bool
    last_indexed_at: str
    faiss_metric: str = "Cosine Similarity (IndexFlatIP on L2-normalized vectors)"
    message: str = ""


def sanitize_filename(name: str) -> str:
    """Sanitize uploaded filename to prevent path traversal or illegal characters."""
    base = Path(name).name
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(base).stem).strip("._-")
    ext = Path(base).suffix.lower()
    if not stem:
        stem = "uploaded_document"
    return f"{stem}{ext}"


def highlight_matching_terms(text: str, query: str) -> str:
    """Return HTML-escaped text with query tokens subtly highlighted."""
    escaped = html.escape(text)
    terms = sorted(set(tokenize(query, remove_stopwords=True, fold_accents=False)), key=len, reverse=True)
    # Also include raw words >= 3 chars for exact French accented matches
    raw_words = sorted(
        {w for w in re.findall(r"[a-zA-ZÀ-ÿ0-9_-]{3,}", query) if len(w) >= 3},
        key=len,
        reverse=True,
    )
    candidates = list(dict.fromkeys(raw_words + terms))
    if not candidates:
        return escaped

    pattern = re.compile(
        r"(?i)\b(" + "|".join(re.escape(term) for term in candidates[:16]) + r")\b"
    )
    return pattern.sub(
        r'<mark style="background-color:#fde68a;color:#111827;padding:0 2px;border-radius:3px;">\1</mark>',
        escaped,
    )


class DocumentManager:
    """Coordinates demo/user documents, chunking, embeddings, FAISS, BM25, and Hybrid."""

    def __init__(
        self,
        demo_dir: str | Path = DEMO_DIR,
        user_dir: str | Path = USER_UPLOADS_DIR,
        index_dir: str | Path = INDEX_DIR,
        model_name: str = DEFAULT_MODEL_NAME,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        self.demo_dir = Path(demo_dir)
        self.user_dir = Path(user_dir)
        self.index_dir = Path(index_dir)
        self.model_name = model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.demo_dir.mkdir(parents=True, exist_ok=True)
        self.user_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.embedding_model = EmbeddingModel(model_name=model_name)
        self.vector_store = FAISSVectorStore(model_name=model_name)
        self.bm25_engine = BM25SearchEngine()
        self.hybrid_engine = HybridSearchEngine(self.bm25_engine, self.vector_store)

        self.documents: List[LoadedDocument] = []
        self.chunks: List[TextChunk] = []
        self.status = IndexStatus(
            ready=False,
            num_documents=0,
            num_demo_docs=0,
            num_user_docs=0,
            num_skipped_docs=0,
            num_chunks=0,
            model_name=model_name,
            embedding_dim=0,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            cache_reused=False,
            last_indexed_at="",
            message="Index not built yet.",
        )

    def load_provenance(self) -> Dict[str, Dict[str, str]]:
        """Read provenance metadata for the demo corpus if available."""
        prov_file = self.demo_dir / "provenance.json"
        if not prov_file.exists():
            return {}
        try:
            raw = json.loads(prov_file.read_text(encoding="utf-8"))
            items = raw.get("documents", [])
            return {str(item["filename"]): item for item in items if "filename" in item}
        except Exception:
            return {}

    def discover_documents(
        self,
        include_demo: bool = True,
        include_user: bool = True,
        enable_ocr: bool = False,
    ) -> List[LoadedDocument]:
        """Load all documents from enabled corpus directories."""
        docs: List[LoadedDocument] = []
        if include_demo:
            prov_map = self.load_provenance()
            docs.extend(
                load_documents_from_directory(
                    self.demo_dir,
                    source_type="demo",
                    enable_ocr=enable_ocr,
                    provenance_map=prov_map,
                )
            )
        if include_user:
            docs.extend(
                load_documents_from_directory(
                    self.user_dir,
                    source_type="user",
                    enable_ocr=enable_ocr,
                )
            )
        return docs

    def save_uploaded_file(self, filename: str, content: bytes) -> Path:
        """Validate and persist a user-uploaded document into the gitignored user folder."""
        safe_name = sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. Allowed: {', '.join(SUPPORTED_EXTENSIONS)}."
            )
        if not content:
            raise ValueError("Uploaded file is empty.")
        dest = self.user_dir / safe_name
        dest.write_bytes(content)
        return dest

    def delete_user_document(self, filename: str) -> bool:
        """Delete a user-uploaded document (demo corpus documents are protected)."""
        safe_name = Path(filename).name
        target = self.user_dir / safe_name
        if target.exists() and target.is_file() and target.resolve().parent == self.user_dir.resolve():
            target.unlink()
            return True
        return False

    def build_or_load_index(
        self,
        include_demo: bool = True,
        include_user: bool = True,
        force_recompute: bool = False,
        enable_ocr: bool = False,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> IndexStatus:
        """Load documents, chunk them, reuse or compute embeddings, and build indices."""
        if progress_callback:
            progress_callback(0.1, "Loading and extracting documents...")

        docs = self.discover_documents(
            include_demo=include_demo,
            include_user=include_user,
            enable_ocr=enable_ocr,
        )
        self.documents = docs
        valid_docs = [d for d in docs if d.status == "ok"]
        skipped_docs = [d for d in docs if d.status != "ok"]
        demo_count = sum(1 for d in valid_docs if d.source_type == "demo")
        user_count = sum(1 for d in valid_docs if d.source_type == "user")

        if progress_callback:
            progress_callback(0.25, f"Chunking {len(valid_docs)} valid document(s)...")

        chunks = chunk_documents(
            valid_docs,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        self.chunks = chunks

        if not chunks:
            self.vector_store = FAISSVectorStore(model_name=self.model_name)
            self.bm25_engine = BM25SearchEngine()
            self.hybrid_engine = HybridSearchEngine(self.bm25_engine, self.vector_store)
            self.status = IndexStatus(
                ready=False,
                num_documents=len(valid_docs),
                num_demo_docs=demo_count,
                num_user_docs=user_count,
                num_skipped_docs=len(skipped_docs),
                num_chunks=0,
                model_name=self.model_name,
                embedding_dim=0,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                cache_reused=False,
                last_indexed_at=datetime.now(timezone.utc).isoformat(),
                message="No extractable text passages found to index.",
            )
            return self.status

        def _emb_progress(frac: float, msg: str) -> None:
            if progress_callback:
                progress_callback(0.3 + 0.55 * frac, msg)

        extra_cfg = {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "include_demo": include_demo,
            "include_user": include_user,
        }
        embeddings, cache_reused = self.embedding_model.encode_chunks_cached(
            chunks=chunks,
            cache_dir=self.index_dir / "cache",
            force_recompute=force_recompute,
            extra_config=extra_cfg,
            progress_callback=_emb_progress,
        )

        if progress_callback:
            progress_callback(0.9, "Building FAISS and BM25 indices...")

        self.vector_store = FAISSVectorStore(model_name=self.model_name)
        self.vector_store.build_index(embeddings, chunks, model_name=self.model_name)
        self.vector_store.save(self.index_dir)

        self.bm25_engine = BM25SearchEngine()
        self.bm25_engine.build_index(chunks)
        self.hybrid_engine = HybridSearchEngine(self.bm25_engine, self.vector_store)

        now_iso = datetime.now(timezone.utc).isoformat()
        fingerprint = compute_corpus_fingerprint(
            chunks, model_name=self.model_name, extra_config=extra_cfg
        )
        self.status = IndexStatus(
            ready=True,
            num_documents=len(valid_docs),
            num_demo_docs=demo_count,
            num_user_docs=user_count,
            num_skipped_docs=len(skipped_docs),
            num_chunks=len(chunks),
            model_name=self.model_name,
            embedding_dim=int(self.vector_store.dimension or 0),
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            cache_reused=cache_reused,
            last_indexed_at=now_iso,
            message=(
                f"Index ready ({len(chunks)} passages). "
                + ("Reused cached embeddings." if cache_reused else "Computed fresh embeddings.")
            ),
        )
        status_payload = {**asdict(self.status), "fingerprint": fingerprint}
        (self.index_dir / "index_status.json").write_text(
            json.dumps(status_payload, indent=2), encoding="utf-8"
        )

        if progress_callback:
            progress_callback(1.0, self.status.message)
        return self.status

    def search(
        self,
        query: str,
        method: str = "hybrid",
        top_k: int = 5,
        alpha: float = 0.5,
        fusion: FusionMethod = "rrf",
    ) -> List[SearchResult]:
        """Run search using 'bm25', 'semantic', or 'hybrid' retrieval."""
        if not query or not query.strip():
            return []
        if not self.status.ready:
            raise RuntimeError("Search index is not ready. Please index documents first.")

        method_key = method.strip().lower()
        if method_key == "bm25":
            return self.bm25_engine.search(query, top_k=top_k)
        if method_key == "semantic":
            q_vec = self.embedding_model.encode_query(query)
            return self.vector_store.search(q_vec, top_k=top_k)
        if method_key == "hybrid":
            q_vec = self.embedding_model.encode_query(query)
            return self.hybrid_engine.search(
                query=query,
                query_embedding=q_vec,
                top_k=top_k,
                alpha=alpha,
                fusion=fusion,
            )
        raise ValueError(f"Unknown retrieval method '{method}'. Use 'bm25', 'semantic', or 'hybrid'.")

    def compare_methods(
        self,
        query: str,
        top_k: int = 5,
        alpha: float = 0.5,
        fusion: FusionMethod = "rrf",
    ) -> Dict[str, List[SearchResult]]:
        """Execute BM25, Semantic, and Hybrid search on the exact same query."""
        if not self.status.ready:
            raise RuntimeError("Search index is not ready. Please index documents first.")
        q_vec = self.embedding_model.encode_query(query)
        return {
            "BM25": self.bm25_engine.search(query, top_k=top_k),
            "Semantic": self.vector_store.search(q_vec, top_k=top_k),
            "Hybrid": self.hybrid_engine.search(
                query=query,
                query_embedding=q_vec,
                top_k=top_k,
                alpha=alpha,
                fusion=fusion,
            ),
        }

    def get_corpus_dataframe_rows(self) -> List[Dict[str, object]]:
        """Return tabular metadata rows for all discovered documents."""
        chunk_counts: Dict[str, int] = {}
        for ch in self.chunks:
            chunk_counts[ch.doc_id] = chunk_counts.get(ch.doc_id, 0) + 1

        rows: List[Dict[str, object]] = []
        for doc in self.documents:
            rows.append(
                {
                    "doc_id": doc.doc_id,
                    "filename": doc.filename,
                    "source": doc.source_type,
                    "format": doc.file_type.upper(),
                    "pages": doc.page_count,
                    "words": doc.total_words,
                    "chunks": chunk_counts.get(doc.doc_id, 0),
                    "size_kb": round(doc.file_size_bytes / 1024.0, 1),
                    "status": doc.status,
                    "title": doc.metadata.get("title", doc.filename),
                    "author": doc.metadata.get("author", "N/A"),
                    "license": doc.metadata.get("license", "User-provided" if doc.source_type == "user" else "N/A"),
                    "origin_url": doc.metadata.get("origin_url", "Local upload" if doc.source_type == "user" else "N/A"),
                    "retrieved_at": doc.metadata.get("retrieved_at", "N/A"),
                    "message": doc.message,
                }
            )
        return rows


def load_saved_manager_if_available(
    index_dir: str | Path = INDEX_DIR,
) -> Optional[Tuple[FAISSVectorStore, BM25SearchEngine, HybridSearchEngine]]:
    """Utility helper to load persisted FAISS index and rebuild BM25 from its chunks."""
    try:
        store = FAISSVectorStore.load(index_dir)
        bm25 = BM25SearchEngine()
        bm25.build_index(store.chunks)
        hybrid = HybridSearchEngine(bm25, store)
        return store, bm25, hybrid
    except Exception:
        return None
