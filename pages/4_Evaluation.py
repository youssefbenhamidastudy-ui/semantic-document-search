"""Page 5 - Retrieval Evaluation (Precision@K, Recall@K, MRR, nDCG@K)."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import EVAL_DIR, REPORTS_DIR
from src.evaluation import load_evaluation_dataset, run_alpha_sweep, run_benchmark
from src.ui_helpers import apply_theme, ensure_index_ready, get_manager, render_sidebar_status

st.set_page_config(
    page_title="Evaluation | Semantic Search",
    page_icon="📊",
    layout="wide",
)

apply_theme()
manager = get_manager()
if not ensure_index_ready(manager):
    st.stop()
render_sidebar_status(manager)

st.title("Retrieval Evaluation")
st.caption(
    "Controlled quantitative comparison of BM25 Okapi, Semantic Search (FAISS), Hybrid RRF, "
    "and Hybrid Linear Fusion on the bilingual 24-query benchmark."
)

st.markdown(
    """
    <div class="disclaimer-box">
        <b>Methodology & Annotation Notice:</b> Relevance judgments (<code>data/evaluation/qrels.json</code>)
        are <b>reference annotations</b> (graded 0/1/2) created specifically for this 12-document demo corpus—not
        universal ground truth. Evaluation deduplicates chunk hits to the document level (best rank per
        <code>doc_id</code>) so metrics remain comparable across chunking configurations.
    </div>
    """,
    unsafe_allow_html=True,
)

cache_json = REPORTS_DIR / "evaluation_results.json"


def _run_live_eval() -> dict:
    queries, qrels = load_evaluation_dataset(EVAL_DIR)
    retrievers = {
        "BM25 Okapi": lambda q, k: manager.bm25_engine.search(q, top_k=k),
        "Semantic (FAISS)": lambda q, k: manager.vector_store.search(
            manager.embedding_model.encode_query(q), top_k=k
        ),
        "Hybrid (RRF, k=60)": lambda q, k: manager.hybrid_engine.search(
            q, manager.embedding_model.encode_query(q), top_k=k, alpha=0.5, fusion="rrf"
        ),
        "Hybrid (Linear, α=0.5)": lambda q, k: manager.hybrid_engine.search(
            q, manager.embedding_model.encode_query(q), top_k=k, alpha=0.5, fusion="linear"
        ),
    }
    overall_df, by_cat_df, per_query_df = run_benchmark(
        retrievers=retrievers,
        queries=queries,
        qrels=qrels,
        k_values=(1, 3, 5),
        fetch_k=len(manager.chunks),
    )

    # Pre-encode queries once for fast alpha sweep
    q_embs = {q.text: manager.embedding_model.encode_query(q.text) for q in queries}
    sweep_rrf = run_alpha_sweep(
        alpha_values=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        make_retriever_fn=lambda a: (
            lambda q, k, _a=a: manager.hybrid_engine.search(
                q, q_embs[q], top_k=k, alpha=_a, fusion="rrf"
            )
        ),
        queries=queries,
        qrels=qrels,
        primary_k=5,
    )
    sweep_lin = run_alpha_sweep(
        alpha_values=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        make_retriever_fn=lambda a: (
            lambda q, k, _a=a: manager.hybrid_engine.search(
                q, q_embs[q], top_k=k, alpha=_a, fusion="linear"
            )
        ),
        queries=queries,
        qrels=qrels,
        primary_k=5,
    )
    return {
        "corpus_size_docs": manager.status.num_documents,
        "corpus_size_chunks": manager.status.num_chunks,
        "num_queries": len(queries),
        "model_name": manager.model_name,
        "overall": overall_df.to_dict(orient="records"),
        "by_category": by_cat_df.to_dict(orient="records"),
        "per_query": per_query_df.to_dict(orient="records"),
        "alpha_sweep_rrf": sweep_rrf.to_dict(orient="records"),
        "alpha_sweep_linear": sweep_lin.to_dict(orient="records"),
    }


col_run, col_info = st.columns([1.2, 2.8])
with col_run:
    run_btn = st.button("Run Live Benchmark on Current Index", type="primary", width="stretch")

data = None
if run_btn:
    with st.spinner("Evaluating 24 queries across 4 methods and sweeping hybrid weights..."):
        data = _run_live_eval()
        st.session_state["eval_results_cache"] = data
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        cache_json.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
elif "eval_results_cache" in st.session_state:
    data = st.session_state["eval_results_cache"]
elif cache_json.exists():
    data = json.loads(cache_json.read_text(encoding="utf-8"))
    st.session_state["eval_results_cache"] = data
else:
    with st.spinner("Running initial evaluation benchmark..."):
        data = _run_live_eval()
        st.session_state["eval_results_cache"] = data

with col_info:
    st.caption(
        f"**Benchmark Snapshot:** {data['num_queries']} queries · "
        f"{data['corpus_size_docs']} documents · {data['corpus_size_chunks']} passages · "
        f"Model: `{data['model_name'].split('/')[-1]}`"
    )

overall_df = pd.DataFrame(data["overall"])
by_cat_df = pd.DataFrame(data["by_category"])
per_query_df = pd.DataFrame(data["per_query"])
sweep_rrf_df = pd.DataFrame(data["alpha_sweep_rrf"])
sweep_lin_df = pd.DataFrame(data["alpha_sweep_linear"])

# Overall table
st.subheader("1. Overall Retrieval Metrics")
metric_cols = [c for c in overall_df.columns if c != "Method"]
fmt_dict = {c: "{:.4f}" for c in metric_cols}
st.dataframe(overall_df.style.format(fmt_dict).highlight_max(subset=metric_cols, color="#dcfce7"), width="stretch", hide_index=True)

# Overall bar chart
primary_metrics = ["MRR", "Precision@1", "Precision@3", "Recall@3", "Recall@5", "nDCG@3", "nDCG@5"]
avail_metrics = [m for m in primary_metrics if m in overall_df.columns]
melted = overall_df.melt(id_vars="Method", value_vars=avail_metrics, var_name="Metric", value_name="Score")
fig_overall = px.bar(
    melted,
    x="Metric",
    y="Score",
    color="Method",
    barmode="group",
    color_discrete_sequence=["#D97706", "#2563EB", "#059669", "#0F172A"],
    text_auto=".3f",
)
fig_overall.update_layout(
    height=400,
    yaxis=dict(range=[0, 1.12]),
    plot_bgcolor="#FFFFFF",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
fig_overall.update_traces(textposition="outside", textfont_size=9)
st.plotly_chart(fig_overall, width="stretch")

# Category breakdown
st.subheader("2. Breakdown by Query Category")
chosen_metric = st.selectbox(
    "Metric to display across query categories",
    options=["ndcg@5", "mrr", "recall@5", "precision@1", "precision@3"],
    index=0,
    format_func=lambda s: s.upper().replace("@", "@"),
)
fig_cat = px.bar(
    by_cat_df,
    x="category",
    y=chosen_metric,
    color="method",
    barmode="group",
    color_discrete_sequence=["#D97706", "#2563EB", "#059669", "#0F172A"],
    labels={"category": "Query Category", chosen_metric: chosen_metric.upper(), "method": "Method"},
    text_auto=".3f",
)
fig_cat.update_layout(
    height=390,
    yaxis=dict(range=[0, 1.12]),
    plot_bgcolor="#FFFFFF",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
fig_cat.update_traces(textposition="outside", textfont_size=9)
st.plotly_chart(fig_cat, width="stretch")

# Hybrid alpha sweep
st.subheader("3. Hybrid Weight Sensitivity (α = Semantic Weight)")
fig_alpha = go.Figure()
fig_alpha.add_trace(
    go.Scatter(
        x=sweep_rrf_df["alpha"],
        y=sweep_rrf_df["nDCG@5"],
        mode="lines+markers",
        name="RRF · nDCG@5",
        line=dict(color="#059669", width=2.5),
    )
)
fig_alpha.add_trace(
    go.Scatter(
        x=sweep_rrf_df["alpha"],
        y=sweep_rrf_df["MRR"],
        mode="lines+markers",
        name="RRF · MRR",
        line=dict(color="#059669", width=2, dash="dash"),
    )
)
fig_alpha.add_trace(
    go.Scatter(
        x=sweep_lin_df["alpha"],
        y=sweep_lin_df["nDCG@5"],
        mode="lines+markers",
        name="Linear · nDCG@5",
        line=dict(color="#2563EB", width=2.5),
    )
)
fig_alpha.add_trace(
    go.Scatter(
        x=sweep_lin_df["alpha"],
        y=sweep_lin_df["MRR"],
        mode="lines+markers",
        name="Linear · MRR",
        line=dict(color="#2563EB", width=2, dash="dash"),
    )
)
fig_alpha.update_layout(
    xaxis_title="Semantic Weight α (0.0 = BM25 only, 1.0 = Semantic only)",
    yaxis_title="Score",
    yaxis=dict(range=[0, 1.05]),
    height=360,
    plot_bgcolor="#FFFFFF",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig_alpha, width="stretch")

# Interpretation dynamically derived from actual results
st.subheader("4. Performance Interpretation")
if not by_cat_df.empty:
    piv = by_cat_df.pivot(index="category", columns="method", values="ndcg@5")
    col_i1, col_i2 = st.columns(2)
    with col_i1:
        st.markdown("**Observed Strengths & Trade-offs (from actual benchmark runs):**")
        for cat in piv.index:
            best_m = piv.loc[cat].idxmax()
            best_v = piv.loc[cat].max()
            st.markdown(f"- **{cat.replace('_', ' ').title()}** queries: highest nDCG@5 achieved by **{best_m}** ({best_v:.3f}).")
    with col_i2:
        st.markdown("**Key Scientific Takeaways:**")
        st.markdown(
            "- **Lexical BM25** remains strong and interpretable on exact acronyms, codes, and rare identifiers, "
            "with near-zero compute overhead, but suffers severely on vocabulary mismatch and cross-lingual queries.\n"
            "- **Semantic Search (MiniLM + FAISS)** captures paraphrases and FR↔EN meaning alignment, "
            "yet can occasionally dilute exact rare token matches.\n"
            "- **Hybrid Fusion** combines both orthogonal signals; note that results vary with the corpus, "
            "fusion formula (RRF vs Linear), and semantic weight `α`."
        )

# Per-query error analysis table
st.subheader("5. Per-Query Inspection & Error Analysis")
f1, f2 = st.columns(2)
with f1:
    sel_cat = st.multiselect(
        "Filter category",
        options=sorted(per_query_df["category"].unique().tolist()),
        default=sorted(per_query_df["category"].unique().tolist()),
    )
with f2:
    sel_method = st.selectbox(
        "Filter method",
        options=["All"] + sorted(per_query_df["method"].unique().tolist()),
    )

filtered = per_query_df[per_query_df["category"].isin(sel_cat)]
if sel_method != "All":
    filtered = filtered[filtered["method"] == sel_method]

cols_show = ["query_id", "method", "category", "language", "query", "mrr", "precision@3", "recall@5", "ndcg@5"]
cols_show = [c for c in cols_show if c in filtered.columns]
st.dataframe(filtered[cols_show].sort_values(["query_id", "method"]), width="stretch", hide_index=True)
