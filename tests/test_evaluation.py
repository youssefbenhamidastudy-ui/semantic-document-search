"""Unit tests for IR evaluation metrics and benchmark dataset integrity."""

from __future__ import annotations

import math

from src import DEMO_DIR, EVAL_DIR
from src.bm25_search import SearchResult
from src.chunking import TextChunk
from src.document_loader import load_documents_from_directory
from src.evaluation import (
    deduplicate_doc_ids,
    load_evaluation_dataset,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_exact_metric_formulas():
    rel_map = {"d1": 2, "d3": 1, "d5": 2}
    ranked = ["d2", "d1", "d4", "d3", "d6"]

    # Precision@K (binary rel >= 1)
    assert math.isclose(precision_at_k(ranked, rel_map, 1), 0.0)
    assert math.isclose(precision_at_k(ranked, rel_map, 2), 0.5)
    assert math.isclose(precision_at_k(ranked, rel_map, 4), 0.5)

    # Recall@K (3 total relevant)
    assert math.isclose(recall_at_k(ranked, rel_map, 2), 1 / 3)
    assert math.isclose(recall_at_k(ranked, rel_map, 4), 2 / 3)

    # MRR (first relevant d1 at rank 2)
    assert math.isclose(reciprocal_rank(ranked, rel_map), 0.5)
    assert math.isclose(reciprocal_rank(["x", "y"], rel_map), 0.0)

    # nDCG@4
    # DCG = (2^2 - 1)/log2(3) + (2^1 - 1)/log2(5)
    dcg = 3.0 / math.log2(3.0) + 1.0 / math.log2(5.0)
    # IDCG = (2^2 - 1)/log2(2) + (2^2 - 1)/log2(3) + (2^1 - 1)/log2(4)
    idcg = 3.0 / math.log2(2.0) + 3.0 / math.log2(3.0) + 1.0 / math.log2(4.0)
    assert math.isclose(ndcg_at_k(ranked, rel_map, 4), dcg / idcg, rel_tol=1e-9)

    # Perfect ranking gives nDCG = 1.0
    assert math.isclose(ndcg_at_k(["d1", "d5", "d3"], rel_map, 3), 1.0, rel_tol=1e-9)


def test_deduplicate_doc_ids():
    def _res(cid: str, did: str, rank: int) -> SearchResult:
        ch = TextChunk(cid, did, f"{did}.pdf", "pdf", 1, 0, "text", 1, 4, "en", "demo")
        return SearchResult(rank=rank, score=1.0 / rank, score_type="cosine_similarity", chunk=ch)

    hits = [_res("a1", "d1", 1), _res("a2", "d1", 2), _res("b1", "d2", 3), _res("a3", "d1", 4)]
    assert deduplicate_doc_ids(hits) == ["d1", "d2"]


def test_evaluation_dataset_integrity():
    docs = load_documents_from_directory(DEMO_DIR, source_type="demo")
    valid_doc_ids = {d.doc_id for d in docs if d.status == "ok"}

    queries, qrels = load_evaluation_dataset(EVAL_DIR)
    assert len(queries) == 24
    categories = {}
    for q in queries:
        categories[q.category] = categories.get(q.category, 0) + 1
        assert q.query_id in qrels, f"Missing qrels for {q.query_id}"
        assert len(qrels[q.query_id]) >= 1
        for doc_id, grade in qrels[q.query_id].items():
            assert doc_id in valid_doc_ids, f"Unknown doc_id '{doc_id}' in qrels for {q.query_id}"
            assert grade in (1, 2)
    assert categories == {"lexical": 6, "semantic": 6, "cross_lingual": 6, "hybrid": 6}
