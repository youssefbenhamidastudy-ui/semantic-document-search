"""Information Retrieval evaluation protocol with standard IR metrics."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from src.bm25_search import SearchResult


@dataclass
class EvaluationQuery:
    """Single benchmark query with category and language annotations."""

    query_id: str
    text: str
    language: str
    category: str  # "lexical", "semantic", "cross_lingual", "hybrid"
    target_language: str = "both"
    notes: str = ""


def load_evaluation_dataset(
    eval_dir: str | Path,
) -> Tuple[List[EvaluationQuery], Dict[str, Dict[str, int]]]:
    """Load queries.json and qrels.json from the evaluation directory."""
    path = Path(eval_dir)
    queries_raw = json.loads((path / "queries.json").read_text(encoding="utf-8"))
    qrels_raw = json.loads((path / "qrels.json").read_text(encoding="utf-8"))

    queries = [
        EvaluationQuery(
            query_id=str(q["query_id"]),
            text=str(q["text"]),
            language=str(q.get("language", "unknown")),
            category=str(q.get("category", "general")),
            target_language=str(q.get("target_language", "both")),
            notes=str(q.get("notes", "")),
        )
        for q in queries_raw["queries"]
    ]

    qrels: Dict[str, Dict[str, int]] = {}
    for qid, rel_map in qrels_raw["qrels"].items():
        qrels[str(qid)] = {str(doc_id): int(grade) for doc_id, grade in rel_map.items()}
    return queries, qrels


def deduplicate_doc_ids(results: Sequence[SearchResult]) -> List[str]:
    """Collapse chunk-level hits into unique doc_ids ordered by best rank."""
    seen: set[str] = set()
    ordered_docs: List[str] = []
    for res in results:
        doc_id = res.chunk.doc_id
        if doc_id not in seen:
            seen.add(doc_id)
            ordered_docs.append(doc_id)
    return ordered_docs


def precision_at_k(ranked_docs: Sequence[str], rel_map: Mapping[str, int], k: int) -> float:
    """Binary Precision@K (documents with grade >= 1 count as relevant)."""
    if k <= 0:
        return 0.0
    top_k = ranked_docs[:k]
    hits = sum(1 for doc_id in top_k if rel_map.get(doc_id, 0) >= 1)
    return hits / float(k)


def recall_at_k(ranked_docs: Sequence[str], rel_map: Mapping[str, int], k: int) -> float:
    """Binary Recall@K over all documents annotated with grade >= 1."""
    total_relevant = sum(1 for grade in rel_map.values() if grade >= 1)
    if total_relevant == 0 or k <= 0:
        return 0.0
    top_k = ranked_docs[:k]
    hits = sum(1 for doc_id in top_k if rel_map.get(doc_id, 0) >= 1)
    return hits / float(total_relevant)


def reciprocal_rank(
    ranked_docs: Sequence[str], rel_map: Mapping[str, int], k: Optional[int] = None
) -> float:
    """Reciprocal Rank (1 / rank of first relevant document, 0 if absent)."""
    window = ranked_docs[:k] if k is not None else ranked_docs
    for rank, doc_id in enumerate(window, start=1):
        if rel_map.get(doc_id, 0) >= 1:
            return 1.0 / float(rank)
    return 0.0


def dcg_at_k(ranked_docs: Sequence[str], rel_map: Mapping[str, int], k: int) -> float:
    """Discounted Cumulative Gain with exponential gain (2^rel - 1)."""
    if k <= 0:
        return 0.0
    score = 0.0
    for idx, doc_id in enumerate(ranked_docs[:k]):
        rel = rel_map.get(doc_id, 0)
        if rel > 0:
            score += (2.0**rel - 1.0) / math.log2(idx + 2.0)
    return score


def ndcg_at_k(ranked_docs: Sequence[str], rel_map: Mapping[str, int], k: int) -> float:
    """Normalized Discounted Cumulative Gain @K using graded relevance judgments."""
    if k <= 0:
        return 0.0
    ideal_grades = sorted((g for g in rel_map.values() if g > 0), reverse=True)[:k]
    if not ideal_grades:
        return 0.0
    idcg = sum((2.0**rel - 1.0) / math.log2(idx + 2.0) for idx, rel in enumerate(ideal_grades))
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(ranked_docs, rel_map, k) / idcg


def evaluate_retriever(
    method_name: str,
    retrieve_fn: Callable[[str, int], List[SearchResult]],
    queries: Sequence[EvaluationQuery],
    qrels: Mapping[str, Mapping[str, int]],
    k_values: Sequence[int] = (1, 3, 5),
    fetch_k: int = 50,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Evaluate a retrieval function on all queries and return summary + per-query table."""
    k_list = sorted(set(int(k) for k in k_values if k > 0))
    max_k = max(k_list) if k_list else 5
    rows: List[Dict[str, object]] = []

    for q in queries:
        rel_map = qrels.get(q.query_id)
        if not rel_map:
            continue
        raw_hits = retrieve_fn(q.text, max(fetch_k, max_k * 5))
        ranked_docs = deduplicate_doc_ids(raw_hits)

        row: Dict[str, object] = {
            "method": method_name,
            "query_id": q.query_id,
            "query": q.text,
            "category": q.category,
            "language": q.language,
            "num_relevant": sum(1 for g in rel_map.values() if g >= 1),
            "retrieved_docs": ranked_docs[:max_k],
            "mrr": reciprocal_rank(ranked_docs, rel_map, k=None),
        }
        for k in k_list:
            row[f"precision@{k}"] = precision_at_k(ranked_docs, rel_map, k)
            row[f"recall@{k}"] = recall_at_k(ranked_docs, rel_map, k)
            row[f"ndcg@{k}"] = ndcg_at_k(ranked_docs, rel_map, k)
        rows.append(row)

    per_query_df = pd.DataFrame(rows)
    summary: Dict[str, float] = {}
    if not per_query_df.empty:
        summary["MRR"] = float(per_query_df["mrr"].mean())
        for k in k_list:
            summary[f"Precision@{k}"] = float(per_query_df[f"precision@{k}"].mean())
            summary[f"Recall@{k}"] = float(per_query_df[f"recall@{k}"].mean())
            summary[f"nDCG@{k}"] = float(per_query_df[f"ndcg@{k}"].mean())

    return summary, per_query_df


def run_benchmark(
    retrievers: Mapping[str, Callable[[str, int], List[SearchResult]]],
    queries: Sequence[EvaluationQuery],
    qrels: Mapping[str, Mapping[str, int]],
    k_values: Sequence[int] = (1, 3, 5),
    fetch_k: int = 60,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare multiple retrievers and return overall, by-category, and per-query DataFrames."""
    summary_rows: List[Dict[str, object]] = []
    detail_frames: List[pd.DataFrame] = []

    for method_name, fn in retrievers.items():
        summary, df_q = evaluate_retriever(
            method_name=method_name,
            retrieve_fn=fn,
            queries=queries,
            qrels=qrels,
            k_values=k_values,
            fetch_k=fetch_k,
        )
        summary_rows.append({"Method": method_name, **summary})
        detail_frames.append(df_q)

    overall_df = pd.DataFrame(summary_rows)
    per_query_df = pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame()

    if not per_query_df.empty:
        metric_cols = [
            col
            for col in per_query_df.columns
            if col == "mrr" or col.startswith(("precision@", "recall@", "ndcg@"))
        ]
        by_category_df = (
            per_query_df.groupby(["category", "method"], as_index=False)[metric_cols]
            .mean()
            .sort_values(["category", "method"])
        )
    else:
        by_category_df = pd.DataFrame()

    return overall_df, by_category_df, per_query_df


def run_alpha_sweep(
    alpha_values: Iterable[float],
    make_retriever_fn: Callable[[float], Callable[[str, int], List[SearchResult]]],
    queries: Sequence[EvaluationQuery],
    qrels: Mapping[str, Mapping[str, int]],
    primary_k: int = 5,
) -> pd.DataFrame:
    """Evaluate hybrid retrieval across semantic weight alpha values in [0, 1]."""
    rows: List[Dict[str, object]] = []
    for alpha in alpha_values:
        alpha_f = round(float(alpha), 2)
        summary, _ = evaluate_retriever(
            method_name=f"alpha={alpha_f:.2f}",
            retrieve_fn=make_retriever_fn(alpha_f),
            queries=queries,
            qrels=qrels,
            k_values=(1, 3, primary_k),
        )
        rows.append(
            {
                "alpha": alpha_f,
                "MRR": summary.get("MRR", 0.0),
                f"Precision@{primary_k}": summary.get(f"Precision@{primary_k}", 0.0),
                f"Recall@{primary_k}": summary.get(f"Recall@{primary_k}", 0.0),
                f"nDCG@{primary_k}": summary.get(f"nDCG@{primary_k}", 0.0),
            }
        )
    return pd.DataFrame(rows)
