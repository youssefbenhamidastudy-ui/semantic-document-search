"""Run full scientific retrieval experiments and generate report figures.

Outputs saved to reports/:
    - evaluation_results.json
    - fig_overall_metrics.png
    - fig_category_ndcg.png
    - fig_alpha_sweep.png
    - fig_chunk_ablation.png
    - fig_corpus_overview.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_MODEL_NAME, DEMO_DIR, EVAL_DIR, REPORTS_DIR
from src.bm25_search import BM25SearchEngine
from src.chunking import chunk_documents
from src.document_loader import load_documents_from_directory
from src.document_manager import DocumentManager
from src.embeddings import EmbeddingModel
from src.evaluation import load_evaluation_dataset, run_alpha_sweep, run_benchmark
from src.hybrid_search import HybridSearchEngine
from src.vector_search import FAISSVectorStore

# Clean academic matplotlib styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
)

COLORS = {
    "BM25 Okapi": "#D97706",
    "Semantic (FAISS)": "#2563EB",
    "Hybrid (RRF, k=60)": "#059669",
    "Hybrid (Linear, α=0.5)": "#0F172A",
}


def plot_overall_metrics(overall_df: pd.DataFrame, out_path: Path) -> None:
    metrics = ["MRR", "Precision@1", "Precision@3", "Recall@3", "Recall@5", "nDCG@3", "nDCG@5"]
    methods = overall_df["Method"].tolist()
    x = np.arange(len(metrics))
    width = 0.19

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=180)
    for i, method in enumerate(methods):
        row = overall_df[overall_df["Method"] == method].iloc[0]
        vals = [float(row[m]) for m in metrics]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=method, color=COLORS.get(method, "#64748B"))
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=0,
            )

    ax.set_ylabel("Score")
    ax.set_title("Overall Retrieval Performance Across 24 Bilingual Queries")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.15)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_category_breakdown(by_cat_df: pd.DataFrame, out_path: Path) -> None:
    categories = ["lexical", "semantic", "cross_lingual", "hybrid"]
    cat_labels = ["Lexical\n(Exact Terms)", "Semantic\n(Paraphrase)", "Cross-Lingual\n(FR ↔ EN)", "Hybrid\n(Multi-Facet)"]
    methods = ["BM25 Okapi", "Semantic (FAISS)", "Hybrid (RRF, k=60)", "Hybrid (Linear, α=0.5)"]

    x = np.arange(len(categories))
    width = 0.19
    fig, ax = plt.subplots(figsize=(10.0, 4.8), dpi=180)

    for i, method in enumerate(methods):
        vals = []
        for cat in categories:
            sub = by_cat_df[(by_cat_df["category"] == cat) & (by_cat_df["method"] == method)]
            vals.append(float(sub["ndcg@5"].iloc[0]) if not sub.empty else 0.0)
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=method, color=COLORS.get(method, "#64748B"))
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.set_ylabel("Mean nDCG@5")
    ax.set_title("Retrieval Performance (nDCG@5) by Query Category")
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels)
    ax.set_ylim(0, 1.15)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_alpha_sweep(sweep_rrf: pd.DataFrame, sweep_lin: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 4.5), dpi=180)
    ax.plot(sweep_rrf["alpha"], sweep_rrf["nDCG@5"], "-o", color="#059669", lw=2.2, label="RRF · nDCG@5")
    ax.plot(sweep_rrf["alpha"], sweep_rrf["MRR"], "--s", color="#059669", lw=1.6, alpha=0.85, label="RRF · MRR")
    ax.plot(sweep_lin["alpha"], sweep_lin["nDCG@5"], "-o", color="#2563EB", lw=2.2, label="Linear · nDCG@5")
    ax.plot(sweep_lin["alpha"], sweep_lin["MRR"], "--s", color="#2563EB", lw=1.6, alpha=0.85, label="Linear · MRR")

    ax.set_xlabel("Semantic Weight α (0.0 = BM25 only, 1.0 = Semantic only)")
    ax.set_ylabel("Metric Score")
    ax.set_title("Hybrid Fusion Sensitivity to Semantic Weight (α)")
    ax.set_xticks(sweep_rrf["alpha"].tolist())
    ax.set_ylim(0.45, 1.04)
    ax.legend(ncol=2, loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_chunk_ablation(ablation_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=180)
    for method in ablation_df["method"].unique():
        sub = ablation_df[ablation_df["method"] == method].sort_values("chunk_size")
        ax.plot(
            sub["chunk_size"],
            sub["nDCG@5"],
            "-o",
            lw=2.2,
            color=COLORS.get(method, "#64748B"),
            label=method,
        )
    ax.set_xlabel("Chunk Size (words, ~20% overlap)")
    ax.set_ylabel("Mean nDCG@5")
    ax.set_title("Chunk Size Ablation Study Across Retrieval Methods")
    ax.set_xticks(sorted(ablation_df["chunk_size"].unique().tolist()))
    ax.set_ylim(0.5, 1.04)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_corpus_overview(doc_rows: list[dict], out_path: Path) -> None:
    df = pd.DataFrame(doc_rows).sort_values("chunks", ascending=True)
    fmt_colors = {"PDF": "#2563EB", "DOCX": "#059669", "MD": "#D97706", "TXT": "#64748B"}
    colors = [fmt_colors.get(f, "#64748B") for f in df["format"]]

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=180)
    bars = ax.barh(df["filename"], df["chunks"], color=colors)
    for bar, words in zip(bars, df["words"]):
        ax.text(
            bar.get_width() + 0.12,
            bar.get_y() + bar.get_height() / 2,
            f"{int(bar.get_width())} chunks ({int(words)}w)",
            va="center",
            fontsize=7.5,
            color="#334155",
        )
    ax.set_xlabel("Number of Passages (160w chunk size, 35w overlap)")
    ax.set_title("Demo Corpus Composition by Document and Format")
    ax.set_xlim(0, max(df["chunks"]) + 2.6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in fmt_colors.values()]
    ax.legend(handles, fmt_colors.keys(), title="Format", loc="lower right", frameon=True)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Building index with DocumentManager (downloads MiniLM-L12-v2 if needed)...")
    t0 = time.perf_counter()
    manager = DocumentManager(
        model_name=DEFAULT_MODEL_NAME,
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    )
    status = manager.build_or_load_index(include_demo=True, include_user=False, force_recompute=False)
    index_time_s = time.perf_counter() - t0
    print(f"   {status.message} (took {index_time_s:.2f}s)")

    queries, qrels = load_evaluation_dataset(EVAL_DIR)
    print(f"2. Loaded {len(queries)} evaluation queries and {len(qrels)} qrel maps.")

    # Measure online query encoding + search latencies
    q_embs = {}
    t_enc = time.perf_counter()
    for q in queries:
        q_embs[q.text] = manager.embedding_model.encode_query(q.text)
    avg_q_encode_ms = ((time.perf_counter() - t_enc) / len(queries)) * 1000.0

    t_bm = time.perf_counter()
    for q in queries:
        manager.bm25_engine.search(q.text, top_k=10)
    avg_bm25_ms = ((time.perf_counter() - t_bm) / len(queries)) * 1000.0

    t_fa = time.perf_counter()
    for q in queries:
        manager.vector_store.search(q_embs[q.text], top_k=10)
    avg_faiss_ms = ((time.perf_counter() - t_fa) / len(queries)) * 1000.0

    retrievers = {
        "BM25 Okapi": lambda q, k: manager.bm25_engine.search(q, top_k=k),
        "Semantic (FAISS)": lambda q, k: manager.vector_store.search(q_embs[q], top_k=k),
        "Hybrid (RRF, k=60)": lambda q, k: manager.hybrid_engine.search(
            q, q_embs[q], top_k=k, alpha=0.5, fusion="rrf"
        ),
        "Hybrid (Linear, α=0.5)": lambda q, k: manager.hybrid_engine.search(
            q, q_embs[q], top_k=k, alpha=0.5, fusion="linear"
        ),
    }

    print("3. Running main retrieval benchmark (K=1, 3, 5)...")
    overall_df, by_cat_df, per_query_df = run_benchmark(
        retrievers=retrievers,
        queries=queries,
        qrels=qrels,
        k_values=(1, 3, 5),
        fetch_k=len(manager.chunks),
    )
    print("\n--- OVERALL METRICS ---")
    print(overall_df.to_string(index=False))

    print("\n--- BY CATEGORY (nDCG@5 & MRR) ---")
    print(by_cat_df[["category", "method", "mrr", "ndcg@5", "recall@5"]].to_string(index=False))

    print("\n4. Running hybrid alpha sweep (0.0 -> 1.0)...")
    alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    sweep_rrf = run_alpha_sweep(
        alphas,
        lambda a: (lambda q, k, _a=a: manager.hybrid_engine.search(q, q_embs[q], top_k=k, alpha=_a, fusion="rrf")),
        queries,
        qrels,
        primary_k=5,
    )
    sweep_lin = run_alpha_sweep(
        alphas,
        lambda a: (lambda q, k, _a=a: manager.hybrid_engine.search(q, q_embs[q], top_k=k, alpha=_a, fusion="linear")),
        queries,
        qrels,
        primary_k=5,
    )

    print("5. Running chunk size ablation (80, 160, 240 words)...")
    prov_map = manager.load_provenance()
    docs = load_documents_from_directory(DEMO_DIR, source_type="demo", provenance_map=prov_map)
    ablation_rows = []
    for c_size, c_ov in [(80, 16), (160, 35), (240, 48)]:
        ch = chunk_documents(docs, chunk_size=c_size, chunk_overlap=c_ov)
        embs = manager.embedding_model.encode_texts([c.text for c in ch], batch_size=32, normalize=True)
        vs = FAISSVectorStore(model_name=DEFAULT_MODEL_NAME)
        vs.build_index(embs, ch)
        bm = BM25SearchEngine()
        bm.build_index(ch)
        hyb = HybridSearchEngine(bm, vs)
        sub_ret = {
            "BM25 Okapi": lambda q, k, _bm=bm: _bm.search(q, top_k=k),
            "Semantic (FAISS)": lambda q, k, _vs=vs: _vs.search(q_embs[q], top_k=k),
            "Hybrid (RRF, k=60)": lambda q, k, _h=hyb: _h.search(q, q_embs[q], top_k=k, alpha=0.5, fusion="rrf"),
        }
        ov_sub, _, _ = run_benchmark(sub_ret, queries, qrels, k_values=(1, 3, 5), fetch_k=len(ch))
        for _, r in ov_sub.iterrows():
            ablation_rows.append(
                {
                    "chunk_size": c_size,
                    "chunk_overlap": c_ov,
                    "num_chunks": len(ch),
                    "method": r["Method"],
                    "MRR": float(r["MRR"]),
                    "Recall@5": float(r["Recall@5"]),
                    "nDCG@5": float(r["nDCG@5"]),
                }
            )
    ablation_df = pd.DataFrame(ablation_rows)
    print("\n--- CHUNK SIZE ABLATION ---")
    print(ablation_df.to_string(index=False))

    # Flagship cross-lingual qualitative example (Q13)
    flagship_q = "Quelles universités proposent des formations spécialisées en intelligence artificielle et Big Data ?"
    flagship_cmp = manager.compare_methods(flagship_q, top_k=3, alpha=0.5, fusion="rrf")
    flagship_summary = {
        method: [
            {
                "rank": r.rank,
                "filename": r.chunk.filename,
                "page": r.chunk.page_number,
                "score": round(float(r.score), 4),
                "score_type": r.score_type,
                "snippet": r.chunk.text[:180] + ("..." if len(r.chunk.text) > 180 else ""),
            }
            for r in hits
        ]
        for method, hits in flagship_cmp.items()
    }

    # Language breakdown (EN vs FR queries)
    metric_cols = ["mrr", "precision@1", "precision@3", "recall@5", "ndcg@5"]
    by_lang_df = (
        per_query_df.groupby(["language", "method"], as_index=False)[metric_cols]
        .mean()
        .sort_values(["language", "method"])
    )

    payload = {
        "corpus_size_docs": status.num_documents,
        "corpus_size_chunks": status.num_chunks,
        "corpus_total_words": sum(d.total_words for d in docs if d.status == "ok"),
        "corpus_total_pages": sum(d.page_count for d in docs if d.status == "ok"),
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
        "num_queries": len(queries),
        "model_name": DEFAULT_MODEL_NAME,
        "embedding_dim": status.embedding_dim,
        "index_build_time_s": round(index_time_s, 2),
        "latency_ms": {
            "bm25_search_avg": round(avg_bm25_ms, 3),
            "query_embedding_avg": round(avg_q_encode_ms, 2),
            "faiss_search_avg": round(avg_faiss_ms, 3),
            "semantic_total_avg": round(avg_q_encode_ms + avg_faiss_ms, 2),
        },
        "overall": overall_df.to_dict(orient="records"),
        "by_category": by_cat_df.to_dict(orient="records"),
        "by_language": by_lang_df.to_dict(orient="records"),
        "per_query": per_query_df.to_dict(orient="records"),
        "alpha_sweep_rrf": sweep_rrf.to_dict(orient="records"),
        "alpha_sweep_linear": sweep_lin.to_dict(orient="records"),
        "chunk_ablation": ablation_df.to_dict(orient="records"),
        "flagship_q13": flagship_summary,
    }

    (REPORTS_DIR / "evaluation_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    overall_df.to_csv(REPORTS_DIR / "overall_metrics.csv", index=False)

    print("6. Generating publication-ready figures in reports/...")
    plot_overall_metrics(overall_df, REPORTS_DIR / "fig_overall_metrics.png")
    plot_category_breakdown(by_cat_df, REPORTS_DIR / "fig_category_ndcg.png")
    plot_alpha_sweep(sweep_rrf, sweep_lin, REPORTS_DIR / "fig_alpha_sweep.png")
    plot_chunk_ablation(ablation_df, REPORTS_DIR / "fig_chunk_ablation.png")
    plot_corpus_overview(manager.get_corpus_dataframe_rows(), REPORTS_DIR / "fig_corpus_overview.png")
    print("Done! Saved evaluation_results.json and 5 PNG figures to reports/.")


if __name__ == "__main__":
    main()
