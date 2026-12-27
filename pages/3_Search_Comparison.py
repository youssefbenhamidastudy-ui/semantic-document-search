"""Page 4 - Search Comparison (BM25 vs Semantic vs Hybrid side by side)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ui_helpers import (
    apply_theme,
    ensure_index_ready,
    get_manager,
    render_result_card,
    render_sidebar_status,
)

st.set_page_config(
    page_title="Search Comparison | Semantic Search",
    page_icon="⚖️",
    layout="wide",
)

apply_theme()
manager = get_manager()
if not ensure_index_ready(manager):
    st.stop()
render_sidebar_status(manager)

st.title("Search Comparison")
st.caption(
    "Execute the exact same query with BM25, Semantic (FAISS), and Hybrid search to inspect "
    "ranking differences, lexical gaps, and cross-lingual behavior."
)

PRESET_QUERIES = {
    "Cross-lingual (FR -> EN/FR): AI & Big Data degrees": (
        "Quelles universités proposent des formations spécialisées en intelligence artificielle et Big Data ?"
    ),
    "Semantic paraphrase (EN): Defend networks from intrusions": (
        "Which degree trains students to defend corporate networks against digital intrusions and ransomware?"
    ),
    "Lexical exact terms (FR): BM25 Okapi parameters": "BM25 Okapi k1 1.5 b 0.75 TF-IDF",
    "Hybrid multi-facet (EN): Northbridge tuition & capstone": (
        "Northbridge MSc tuition fees, merit scholarships, and Capstone Thesis ECTS requirements"
    ),
    "Cross-lingual (EN -> FR): AI Act & data minimization": (
        "What are the European rules for high-risk artificial intelligence audits and data minimization?"
    ),
}

preset_choice = st.selectbox("Quick test preset (optional)", options=["Custom query"] + list(PRESET_QUERIES.keys()))
default_q = PRESET_QUERIES.get(preset_choice, "")

query = st.text_input(
    "Comparison query",
    value=default_q,
    placeholder="Enter a French or English query to compare all three retrieval engines...",
)

c1, c2, c3 = st.columns([1.0, 1.1, 1.1])
with c1:
    top_k = st.slider("Top K per method", min_value=3, max_value=10, value=5)
with c2:
    fusion_mode = st.selectbox(
        "Hybrid Fusion",
        options=["rrf", "linear"],
        format_func=lambda x: "RRF (k=60)" if x == "rrf" else "Linear (Min-Max)",
    )
with c3:
    alpha = st.slider("Hybrid semantic weight (α)", 0.0, 1.0, 0.5, 0.05)

if query.strip():
    try:
        compared = manager.compare_methods(
            query=query.strip(),
            top_k=top_k,
            alpha=alpha,
            fusion=fusion_mode,
        )
    except Exception as exc:
        st.error(f"Comparison failed: {exc}")
        st.stop()

    # Overlap KPIs
    bm_chunks = {r.chunk.chunk_id for r in compared["BM25"]}
    sem_chunks = {r.chunk.chunk_id for r in compared["Semantic"]}
    hyb_chunks = {r.chunk.chunk_id for r in compared["Hybrid"]}

    bm_docs = {r.chunk.doc_id for r in compared["BM25"]}
    sem_docs = {r.chunk.doc_id for r in compared["Semantic"]}

    def _jaccard(a: set, b: set) -> float:
        return len(a & b) / len(a | b) if (a | b) else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Passage Overlap (BM25 ∩ Semantic)", f"{len(bm_chunks & sem_chunks)} / {top_k}")
    m2.metric("Document Overlap (BM25 ∩ Semantic)", f"{len(bm_docs & sem_docs)} unique")
    m3.metric("Jaccard (BM25 vs Semantic)", f"{_jaccard(bm_chunks, sem_chunks):.2f}")
    m4.metric("Hybrid shared w/ Semantic", f"{len(hyb_chunks & sem_chunks)} / {top_k}")

    # Side-by-side result columns
    st.subheader("Side-by-Side Ranked Passages")
    col_bm, col_sem, col_hyb = st.columns(3)
    with col_bm:
        st.markdown("#### BM25 (Lexical)")
        for res in compared["BM25"]:
            render_result_card(res, query.strip(), css_variant="bm25")
    with col_sem:
        st.markdown("#### Semantic (FAISS)")
        for res in compared["Semantic"]:
            render_result_card(res, query.strip(), css_variant="semantic")
    with col_hyb:
        st.markdown("#### Hybrid")
        for res in compared["Hybrid"]:
            render_result_card(res, query.strip(), css_variant="hybrid")

    # Rank matrix comparison
    st.subheader("Rank Shift Matrix Across Methods")
    all_cids = list(
        dict.fromkeys(
            [r.chunk.chunk_id for r in compared["Hybrid"]]
            + [r.chunk.chunk_id for r in compared["Semantic"]]
            + [r.chunk.chunk_id for r in compared["BM25"]]
        )
    )
    bm_rank = {r.chunk.chunk_id: r.rank for r in compared["BM25"]}
    sem_rank = {r.chunk.chunk_id: r.rank for r in compared["Semantic"]}
    hyb_rank = {r.chunk.chunk_id: r.rank for r in compared["Hybrid"]}
    chunk_meta = {}
    for lst in compared.values():
        for r in lst:
            chunk_meta[r.chunk.chunk_id] = (r.chunk.filename, r.chunk.page_number)

    matrix_rows = []
    for cid in all_cids:
        fname, pnum = chunk_meta[cid]
        label = f"{fname} (p.{pnum}) [{cid.split('::')[-1]}]"
        matrix_rows.append(
            {
                "Passage": label,
                "BM25 Rank": bm_rank.get(cid, None),
                "Semantic Rank": sem_rank.get(cid, None),
                "Hybrid Rank": hyb_rank.get(cid, None),
            }
        )
    df_matrix = pd.DataFrame(matrix_rows)
    st.dataframe(df_matrix, width="stretch", hide_index=True)

    # Visualization of score profiles
    st.subheader("Score Profiles (Normalized Only for Visual Comparison)")
    fig = go.Figure()
    color_map = {"BM25": "#D97706", "Semantic": "#2563EB", "Hybrid": "#059669"}
    for method_name, res_list in compared.items():
        ranks = [r.rank for r in res_list]
        scores = [r.score for r in res_list]
        max_s = max(scores) if scores and max(scores) > 0 else 1.0
        norm_s = [s / max_s if s > 0 else 0.0 for s in scores]
        hover = [f"{r.chunk.filename} (p.{r.chunk.page_number})<br>Raw score: {r.score:.4f}" for r in res_list]
        fig.add_trace(
            go.Scatter(
                x=ranks,
                y=norm_s,
                mode="lines+markers",
                name=method_name,
                line=dict(color=color_map[method_name], width=2.5),
                marker=dict(size=8),
                hovertext=hover,
                hoverinfo="text+name",
            )
        )
    fig.update_layout(
        xaxis_title="Result Rank",
        yaxis_title="Score Relative to Rank #1 (visual only)",
        xaxis=dict(dtick=1),
        yaxis=dict(range=[0, 1.08]),
        height=340,
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, width="stretch")

    # Document-level bar chart
    st.subheader("Top-K Score Distribution by Method (Raw Scores)")
    sc_cols = st.columns(3)
    for col, (m_name, res_list) in zip(sc_cols, compared.items()):
        with col:
            df_s = pd.DataFrame(
                {
                    "Rank": [f"#{r.rank} (p.{r.chunk.page_number})" for r in res_list],
                    "Score": [r.score for r in res_list],
                    "Document": [r.chunk.filename for r in res_list],
                }
            )
            fig_s = px.bar(
                df_s,
                x="Rank",
                y="Score",
                color="Document",
                title=f"{m_name} Raw Scores",
                hover_data=["Document"],
            )
            fig_s.update_layout(height=280, showlegend=False, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_s, width="stretch")
else:
    st.info("Enter a query above or choose a preset to run a side-by-side comparison.")
