"""Shared Streamlit styling, session state management, and reusable UI widgets."""

from __future__ import annotations

from typing import Dict

import streamlit as st

from src import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_MODEL_NAME
from src.bm25_search import SearchResult
from src.document_manager import DocumentManager, highlight_matching_terms

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: #f8fafc;
        padding: 1.75rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.4rem;
    }
    .hero-card h1 {
        color: #ffffff;
        font-size: 1.85rem;
        margin: 0 0 0.45rem 0;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero-card p {
        color: #cbd5e1;
        margin: 0;
        font-size: 0.98rem;
        line-height: 1.5;
    }
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        height: 100%;
    }
    .metric-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .metric-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 0.2rem;
    }
    .result-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.9rem;
    }
    .result-card.bm25 {
        border-left-color: #d97706;
    }
    .result-card.hybrid {
        border-left-color: #059669;
    }
    .result-header {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.8rem;
        margin-bottom: 0.45rem;
        flex-wrap: wrap;
    }
    .result-title {
        font-weight: 600;
        font-size: 0.98rem;
        color: #0f172a;
    }
    .result-badge {
        display: inline-block;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        background: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
    }
    .result-badge.bm25 {
        background: #fffbeb;
        color: #b45309;
        border-color: #fde68a;
    }
    .result-badge.hybrid {
        background: #ecfdf5;
        color: #047857;
        border-color: #a7f3d0;
    }
    .result-meta {
        font-size: 0.8rem;
        color: #475569;
        margin-bottom: 0.5rem;
    }
    .result-text {
        font-size: 0.92rem;
        color: #1e293b;
        line-height: 1.55;
        background: #f8fafc;
        padding: 0.7rem 0.85rem;
        border-radius: 6px;
        border: 1px solid #f1f5f9;
    }
    .disclaimer-box {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 3px solid #475569;
        border-radius: 6px;
        padding: 0.65rem 0.9rem;
        font-size: 0.84rem;
        color: #334155;
        margin-bottom: 1rem;
    }
</style>
"""

SCORE_LABELS: Dict[str, str] = {
    "cosine_similarity": "Cosine Similarity",
    "bm25_okapi": "BM25 Score",
    "rrf": "RRF Score",
    "hybrid_linear": "Hybrid Score",
}


def apply_theme() -> None:
    """Inject sober portfolio CSS styling once per page run."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def get_manager() -> DocumentManager:
    """Return the persistent DocumentManager stored in Streamlit session state."""
    if "doc_manager" not in st.session_state:
        st.session_state["doc_manager"] = DocumentManager(
            model_name=DEFAULT_MODEL_NAME,
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        )
    if "include_demo" not in st.session_state:
        st.session_state["include_demo"] = True
    if "include_user" not in st.session_state:
        st.session_state["include_user"] = True
    return st.session_state["doc_manager"]


def ensure_index_ready(manager: DocumentManager) -> bool:
    """Auto-build or load cached index on first visit when documents exist."""
    if manager.status.ready:
        return True
    include_demo = st.session_state.get("include_demo", True)
    include_user = st.session_state.get("include_user", True)
    with st.spinner("Initializing search index (reusing cached embeddings if available)..."):
        try:
            manager.build_or_load_index(
                include_demo=include_demo,
                include_user=include_user,
                force_recompute=False,
            )
        except Exception as exc:
            st.error(f"Could not initialize search index: {exc}")
            return False
    return manager.status.ready


def render_sidebar_status(manager: DocumentManager) -> None:
    """Render compact live index status in the sidebar."""
    with st.sidebar:
        st.markdown("### Index Status")
        status = manager.status
        if status.ready:
            st.success("FAISS + BM25 Ready")
            st.caption(
                f"**Documents:** {status.num_documents} "
                f"({status.num_demo_docs} demo, {status.num_user_docs} user)  \n"
                f"**Passages:** {status.num_chunks}  \n"
                f"**Model:** `{status.model_name.split('/')[-1]}`  \n"
                f"**Dimension:** {status.embedding_dim}d"
            )
        else:
            st.warning("Index Not Built")
            st.caption("Visit **Document Management** or wait for automatic indexing.")
        st.divider()
        st.caption(
            "Local multilingual retrieval with zero external API keys. "
            "User uploads remain strictly local and are excluded from Git."
        )


def render_metric_card(label: str, value: str, subtitle: str = "") -> str:
    """Return HTML markup for a clean KPI card."""
    sub_html = f'<div class="metric-sub">{subtitle}</div>' if subtitle else ""
    return (
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )


def render_result_card(result: SearchResult, query: str, css_variant: str = "semantic") -> None:
    """Render a single ranked retrieval passage card with highlighting."""
    chunk = result.chunk
    score_label = SCORE_LABELS.get(result.score_type, result.score_type)
    score_fmt = f"{result.score:.4f}" if result.score_type != "bm25_okapi" else f"{result.score:.3f}"

    extra_meta = ""
    if result.details:
        if "semantic_rank" in result.details and "bm25_rank" in result.details:
            sem_r = result.details["semantic_rank"]
            bm_r = result.details["bm25_rank"]
            cos_s = float(result.details.get("cosine_similarity", 0.0))
            bm_s = float(result.details.get("bm25_score", 0.0))
            extra_meta = (
                f" · Sem rank #{sem_r} ({cos_s:.3f}) · "
                f"BM25 rank #{bm_r} ({bm_s:.2f})"
            )
        elif "matched_terms" in result.details and result.details["matched_terms"]:
            terms = ", ".join(result.details["matched_terms"][:6])
            extra_meta = f" · Matched terms: {terms}"

    highlighted = highlight_matching_terms(chunk.text, query)
    source_tag = "Demo" if chunk.source_type == "demo" else "User upload"
    card_cls = f"result-card {css_variant}" if css_variant in ("bm25", "hybrid") else "result-card"
    badge_cls = f"result-badge {css_variant}" if css_variant in ("bm25", "hybrid") else "result-badge"

    card_html = (
        f'<div class="{card_cls}">'
        f'  <div class="result-header">'
        f'    <div class="result-title">#{result.rank} &nbsp; {chunk.filename}</div>'
        f'    <span class="{badge_cls}">{score_label}: {score_fmt}</span>'
        f'  </div>'
        f'  <div class="result-meta">'
        f'    Page <b>{chunk.page_number}</b> · {chunk.file_type.upper()} · {source_tag} · '
        f'    Lang hint: {chunk.language_hint.upper()} · {chunk.word_count} words{extra_meta}'
        f'  </div>'
        f'  <div class="result-text">{highlighted}</div>'
        f'</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)
