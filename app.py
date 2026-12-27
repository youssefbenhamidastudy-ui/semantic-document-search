"""Page 1 - Home / Overview for Semantic Document Search Engine."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui_helpers import (
    apply_theme,
    ensure_index_ready,
    get_manager,
    render_metric_card,
    render_sidebar_status,
)

st.set_page_config(
    page_title="Semantic Document Search Engine",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()
manager = get_manager()
ensure_index_ready(manager)
render_sidebar_status(manager)

st.markdown(
    """
    <div class="hero-card">
        <h1>Semantic Document Search Engine</h1>
        <p>
            Intelligent multilingual document retrieval comparing lexical <b>BM25 Okapi</b>,
            dense <b>Sentence Transformers + FAISS</b> cosine similarity, and <b>Hybrid Search</b>
            (Reciprocal Rank Fusion / linear score fusion) across PDF, DOCX, TXT, and Markdown collections.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

status = manager.status

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        render_metric_card(
            "Indexed Documents",
            str(status.num_documents),
            f"{status.num_demo_docs} demo · {status.num_user_docs} user uploaded",
        ),
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        render_metric_card(
            "Indexed Passages",
            str(status.num_chunks),
            f"{status.chunk_size}w chunks · {status.chunk_overlap}w overlap",
        ),
        unsafe_allow_html=True,
    )
with c3:
    short_model = status.model_name.split("/")[-1]
    st.markdown(
        render_metric_card(
            "Embedding Model",
            f"{status.embedding_dim}d" if status.embedding_dim else "—",
            short_model,
        ),
        unsafe_allow_html=True,
    )
with c4:
    faiss_state = "Active" if status.ready else "Offline"
    cache_note = "Cache reused" if status.cache_reused else "Freshly encoded"
    st.markdown(
        render_metric_card(
            "FAISS Vector Index",
            faiss_state,
            f"IndexFlatIP · {cache_note}" if status.ready else "Build index to search",
        ),
        unsafe_allow_html=True,
    )

st.markdown("")

if status.num_skipped_docs > 0:
    st.warning(
        f"{status.num_skipped_docs} document(s) could not be indexed (empty, unreadable, or scanned PDF). "
        "Inspect details on the **Document Management** page."
    )

st.markdown(
    """
    <div class="disclaimer-box">
        <b>Corpus & Scoring Transparency:</b> The built-in 12-document bilingual demo corpus consists strictly
        of original synthetic educational documents (MIT License) created for reproducible benchmarking—never
        real scientific publications or official university brochures. Cosine similarity scores measure vector
        proximity in <code>[-1, 1]</code>, not calibrated probabilities of relevance.
    </div>
    """,
    unsafe_allow_html=True,
)

# Corpus breakdown charts
rows = manager.get_corpus_dataframe_rows()
if rows:
    df_docs = pd.DataFrame(rows)
    valid_df = df_docs[df_docs["status"] == "ok"]

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Passages per Document")
        if not valid_df.empty:
            fig_chunks = px.bar(
                valid_df.sort_values("chunks", ascending=True),
                x="chunks",
                y="filename",
                color="format",
                orientation="h",
                color_discrete_sequence=["#2563EB", "#059669", "#D97706", "#64748B"],
                labels={"chunks": "Number of Chunks", "filename": "Document", "format": "Format"},
            )
            fig_chunks.update_layout(
                height=370,
                margin=dict(l=10, r=15, t=10, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                plot_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_chunks, width="stretch")

    with col_right:
        st.subheader("Corpus Composition")
        tab_fmt, tab_lang = st.tabs(["By Format", "By Language Hint"])
        with tab_fmt:
            fmt_counts = valid_df["format"].value_counts().reset_index()
            fmt_counts.columns = ["Format", "Documents"]
            fig_fmt = px.pie(
                fmt_counts,
                names="Format",
                values="Documents",
                hole=0.48,
                color_discrete_sequence=["#1E3A8A", "#2563EB", "#059669", "#D97706"],
            )
            fig_fmt.update_layout(height=310, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_fmt, width="stretch")
        with tab_lang:
            if manager.chunks:
                lang_series = pd.Series([c.language_hint.upper() for c in manager.chunks])
                lang_counts = lang_series.value_counts().reset_index()
                lang_counts.columns = ["Language Hint", "Passages"]
                fig_lang = px.pie(
                    lang_counts,
                    names="Language Hint",
                    values="Passages",
                    hole=0.48,
                    color_discrete_sequence=["#2563EB", "#059669", "#64748B", "#D97706"],
                )
                fig_lang.update_layout(height=310, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_lang, width="stretch")

    st.subheader("Navigation Guide")
    nav_cols = st.columns(5)
    nav_items = [
        ("Document Management", "Upload local files, inspect provenance metadata, remove uploads, and re-index."),
        ("Intelligent Search", "Query in French or English with BM25, Semantic FAISS, or Hybrid search."),
        ("Search Comparison", "Run the same query across all three methods side by side and inspect rank shifts."),
        ("Evaluation", "Review Precision@K, Recall@K, MRR, nDCG@K, and hybrid alpha sensitivity."),
        ("Methodology", "Explore architecture, chunking, vector math, BM25 formulation, and limitations."),
    ]
    for col, (title, desc) in zip(nav_cols, nav_items):
        with col:
            st.markdown(f"**{title}**")
            st.caption(desc)
else:
    st.info("No documents found. Open **Document Management** to upload files or enable the Demo Corpus.")
