"""Unit tests for BM25, FAISS vector search, embedding cache, hybrid fusion, and manager."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.bm25_search import BM25SearchEngine, tokenize
from src.chunking import TextChunk
from src.document_manager import DocumentManager, sanitize_filename
from src.embeddings import EmbeddingModel, l2_normalize
from src.hybrid_search import HybridSearchEngine
from src.vector_search import FAISSVectorStore


def _sample_chunks() -> list[TextChunk]:
    texts = [
        ("doc_ai", "Northbridge offers a Master in artificial intelligence, deep learning, and Apache Spark big data."),
        ("doc_cyber", "Alpine Polytechnic teaches cryptography, AES-GCM, TLS 1.3, SHA-256, and network defense."),
        ("doc_ir", "BM25 Okapi uses k1=1.5 and b=0.75 while FAISS IndexFlatIP computes cosine similarity."),
        ("doc_fr", "L'Institut Lumière propose un master en apprentissage automatique et données massives."),
    ]
    return [
        TextChunk(
            chunk_id=f"{did}::p01::c{i:03d}",
            doc_id=did,
            filename=f"{did}.pdf",
            file_type="pdf",
            page_number=1,
            chunk_index=i,
            text=txt,
            word_count=len(txt.split()),
            char_count=len(txt),
            language_hint="fr" if did == "doc_fr" else "en",
            source_type="demo",
        )
        for i, (did, txt) in enumerate(texts)
    ]


def test_bm25_tokenization_and_accent_folding():
    toks = tokenize("Intelligence artificielle et données massives, SHA-256!")
    assert "intelligence" in toks
    assert "donnees" in toks
    assert "sha-256" in toks
    assert "et" not in toks


def test_bm25_ranking():
    engine = BM25SearchEngine()
    engine.build_index(_sample_chunks())
    results = engine.search("AES-GCM SHA-256 cryptography", top_k=2)
    assert len(results) == 2
    assert results[0].chunk.doc_id == "doc_cyber"
    assert results[0].score > results[1].score


def test_l2_normalize_unit_vectors():
    raw = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, -1.0]], dtype=np.float32)
    normed = l2_normalize(raw)
    assert np.isclose(np.linalg.norm(normed[0]), 1.0, atol=1e-6)
    assert np.isclose(np.linalg.norm(normed[1]), 0.0, atol=1e-6)
    assert np.isclose(np.linalg.norm(normed[2]), 1.0, atol=1e-6)


def test_faiss_cosine_search_and_persistence(tmp_path: Path):
    chunks = _sample_chunks()
    vectors = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.85, 0.0, 0.0, 0.5],  # close to doc_ai
        ],
        dtype=np.float32,
    )
    store = FAISSVectorStore(model_name="unit-test-model")
    store.build_index(vectors, chunks)
    assert store.is_built and store.ntotal == 4

    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    hits = store.search(q, top_k=2)
    assert hits[0].chunk.doc_id == "doc_ai"
    assert np.isclose(hits[0].score, 1.0, atol=1e-5)
    assert hits[1].chunk.doc_id == "doc_fr"
    assert 0.8 < hits[1].score < 1.0

    save_dir = tmp_path / "faiss_idx"
    store.save(save_dir)
    reloaded = FAISSVectorStore.load(save_dir)
    assert reloaded.ntotal == 4
    assert reloaded.model_name == "unit-test-model"
    hits2 = reloaded.search(q, top_k=2)
    assert hits2[0].chunk.chunk_id == hits[0].chunk.chunk_id
    assert np.isclose(hits2[0].score, hits[0].score, atol=1e-6)


def test_hybrid_fusion_rrf_and_linear():
    chunks = _sample_chunks()
    vectors = l2_normalize(
        np.array(
            [
                [0.9, 0.1, 0.0, 0.0],  # doc_ai
                [0.1, 0.9, 0.0, 0.0],  # doc_cyber
                [0.0, 0.0, 1.0, 0.0],  # doc_ir
                [0.8, 0.1, 0.0, 0.5],  # doc_fr
            ],
            dtype=np.float32,
        )
    )
    store = FAISSVectorStore(model_name="mock")
    store.build_index(vectors, chunks)
    bm25 = BM25SearchEngine()
    bm25.build_index(chunks)
    hybrid = HybridSearchEngine(bm25, store, default_alpha=0.5)

    q_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    res_rrf = hybrid.search("BM25 Okapi", q_vec, top_k=4, alpha=0.5, fusion="rrf")
    assert len(res_rrf) == 4
    assert res_rrf[0].score_type == "rrf"
    assert "semantic_rank" in (res_rrf[0].details or {})

    # alpha=1.0 linear should match semantic ranking
    res_sem_only = hybrid.search("BM25 Okapi", q_vec, top_k=2, alpha=1.0, fusion="linear")
    assert res_sem_only[0].chunk.doc_id == "doc_ai"

    # alpha=0.0 linear should match BM25 top hit
    res_bm_only = hybrid.search("BM25 Okapi", q_vec, top_k=2, alpha=0.0, fusion="linear")
    assert res_bm_only[0].chunk.doc_id == "doc_ir"


def test_embedding_cache_hit_and_invalidation(tmp_path: Path, monkeypatch):
    chunks = _sample_chunks()
    model = EmbeddingModel(model_name="mock-model")
    call_count = {"n": 0}

    def fake_encode(texts, batch_size=32, normalize=True, show_progress_bar=False, progress_callback=None):
        call_count["n"] += 1
        rng = np.random.default_rng(42)
        return l2_normalize(rng.normal(size=(len(texts), 8)).astype(np.float32))

    monkeypatch.setattr(model, "encode_texts", fake_encode)

    v1, hit1 = model.encode_chunks_cached(chunks, tmp_path / "cache")
    assert not hit1 and call_count["n"] == 1
    assert v1.shape == (4, 8)

    v2, hit2 = model.encode_chunks_cached(chunks, tmp_path / "cache")
    assert hit2 and call_count["n"] == 1
    assert np.allclose(v1, v2)

    # Modifying a chunk must invalidate cache
    changed = list(chunks)
    changed[0] = TextChunk(**{**changed[0].to_dict(), "text": "Changed passage content."})
    _, hit3 = model.encode_chunks_cached(changed, tmp_path / "cache")
    assert not hit3 and call_count["n"] == 2


def test_sanitize_filename_prevents_path_traversal():
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename("my report (final).pdf") == "my_report_final.pdf"


def test_document_manager_upload_and_delete(tmp_path: Path):
    mgr = DocumentManager(
        demo_dir=tmp_path / "demo",
        user_dir=tmp_path / "user",
        index_dir=tmp_path / "idx",
    )
    saved = mgr.save_uploaded_file("notes.txt", b"Sample document text about machine learning.")
    assert saved.exists()
    with pytest.raises(ValueError):
        mgr.save_uploaded_file("bad.exe", b"binary")
    assert mgr.delete_user_document("notes.txt") is True
    assert mgr.delete_user_document("notes.txt") is False
