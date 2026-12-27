"""Page 3 - Intelligent Search (BM25, Semantic FAISS, Hybrid)."""

from __future__ import annotations

import time

import streamlit as st

from src.ui_helpers import (
    apply_theme,
    ensure_index_ready,
    get_manager,
    render_result_card,
    render_sidebar_status,
)

st.set_page_config(
    page_title="Intelligent Search | Semantic Search",
    page_icon="🔍",
    layout="wide",
)

apply_theme()
manager = get_manager()
if not ensure_index_ready(manager):
    st.stop()
render_sidebar_status(manager)

st.title("Intelligent Search")
st.caption(
    "Query documents in English or French using lexical BM25, multilingual dense embeddings (FAISS), "
    "or Hybrid fusion."
)

EXAMPLE_QUERIES = [
    "Quelles universités proposent des formations spécialisées en intelligence artificielle et Big Data ?",
    "Which degree trains students to defend corporate networks against digital intrusions?",
    "How can I reduce memory pressure when running sentence embedding models locally?",
    "Comment encadrer légalement la protection de la vie privée et les risques des algorithmes ?",
    "BM25 Okapi k1 1.5 b 0.75 TF-IDF",
    "ROS2 SLAM LiDAR obstacle avoidance",
]

with st.expander("Try an example query (FR / EN)", expanded=False):
    ex_cols = st.columns(2)
    for idx, q_text in enumerate(EXAMPLE_QUERIES):
        with ex_cols[idx % 2]:
            if st.button(q_text, key=f"ex_q_{idx}", width="stretch"):
                st.session_state["search_query_input"] = q_text

query = st.text_input(
    "Enter your search question (French or English)",
    key="search_query_input",
    placeholder="e.g., Quelles universités proposent des formations en IA et Big Data ?",
)

c1, c2, c3, c4 = st.columns([1.4, 1.0, 1.2, 1.2])
with c1:
    method_label = st.selectbox(
        "Retrieval Method",
        options=["Hybrid", "Semantic", "BM25"],
        index=0,
    )
with c2:
    top_k = st.slider("Top K results", min_value=1, max_value=15, value=5)
with c3:
    fusion_mode = st.selectbox(
        "Hybrid Fusion",
        options=["rrf", "linear"],
        index=0,
        disabled=(method_label != "Hybrid"),
        format_func=lambda x: "RRF (Reciprocal Rank)" if x == "rrf" else "Linear (Min-Max)",
    )
with c4:
    alpha = st.slider(
        "Semantic Weight (α)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        disabled=(method_label != "Hybrid"),
        help="0.0 = BM25 only, 1.0 = Semantic only, 0.5 = Balanced.",
    )

search_clicked = st.button("Search", type="primary")

if (search_clicked or query) and query.strip():
    method_key = method_label.lower()
    variant = {"bm25": "bm25", "semantic": "semantic", "hybrid": "hybrid"}[method_key]

    t0 = time.perf_counter()
    try:
        results = manager.search(
            query=query.strip(),
            method=method_key,
            top_k=top_k,
            alpha=alpha,
            fusion=fusion_mode,
        )
    except Exception as exc:
        st.error(f"Search failed: {exc}")
        st.stop()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    score_note = {
        "bm25": "BM25 Okapi lexical scores (unbounded; higher means stronger term overlap).",
        "semantic": "Cosine similarity scores in [-1, 1] (geometric proximity, NOT a probability of relevance).",
        "hybrid": (
            "Reciprocal Rank Fusion scores (1 / (60 + rank), scale-invariant)."
            if fusion_mode == "rrf"
            else f"Min-max normalized linear blend (α={alpha:.2f} semantic + {1-alpha:.2f} BM25)."
        ),
    }[method_key]

    st.markdown(
        f'<div class="disclaimer-box"><b>Method:</b> {method_label} · '
        f'<b>Latency:</b> {elapsed_ms:.1f} ms · <b>Scoring:</b> {score_note}</div>',
        unsafe_allow_html=True,
    )

    if not results:
        st.info("No matching passages found.")
    else:
        for res in results:
            render_result_card(res, query.strip(), css_variant=variant)
elif search_clicked:
    st.warning("Please enter a non-empty query.")
