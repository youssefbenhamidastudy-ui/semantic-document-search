"""Page 6 - Methodology, Architecture, Algorithms & Limitations."""

from __future__ import annotations

import streamlit as st

from src.ui_helpers import apply_theme, get_manager, render_sidebar_status

st.set_page_config(
    page_title="Methodology | Semantic Search",
    page_icon="📘",
    layout="wide",
)

apply_theme()
manager = get_manager()
render_sidebar_status(manager)

st.title("Methodology & System Architecture")
st.caption(
    "Technical documentation covering document processing, sentence embeddings, FAISS vector indexing, "
    "BM25 Okapi, hybrid rank fusion, evaluation metrics, and known limitations."
)

st.subheader("1. End-to-End Retrieval Architecture")
st.markdown(
    """
    ```
    [PDF / DOCX / TXT / MD Files]
                 │
                 ▼
    ┌──────────────────────────────────────────┐
    │  Document Loader (PyMuPDF / python-docx) │──► SHA-256 hash, page numbers,
    │  + Empty / Scanned-PDF detection         │    metadata & optional OCR fallback
    └──────────────────────────────────────────┘
                 │
                 ▼
    ┌──────────────────────────────────────────┐
    │  Text Cleaner & Normalizer               │──► Unicode NFC, hyphen-break repair,
    │  + Repeated header/footer stripping      │    Markdown syntax cleanup
    └──────────────────────────────────────────┘
                 │
                 ▼
    ┌──────────────────────────────────────────┐
    │  Sentence-Aware Overlapping Chunker      │──► 160 words, 35w overlap,
    │  + Metadata & language hint preservation │    unique IDs: doc::pXX::cYYY
    └──────────────────────────────────────────┘
           │                            │
           ▼                            ▼
    ┌──────────────────┐      ┌──────────────────────────┐
    │  BM25 Okapi      │      │  Sentence Transformers   │
    │  Inverted Index  │      │  MiniLM-L12-v2 (384d)    │
    │  (rank_bm25)     │      │  + Disk Embedding Cache  │
    └──────────────────┘      └──────────────────────────┘
           │                            │
           │                            ▼
           │                  ┌──────────────────────────┐
           │                  │  FAISS IndexFlatIP       │
           │                  │  (L2-norm = Cosine Sim.) │
           │                  └──────────────────────────┘
           └──────────────┬─────────────┘
                          ▼
               ┌────────────────────┐
               │   Hybrid Fusion    │──► Reciprocal Rank Fusion (RRF, k=60)
               │  (BM25 + Semantic) │    or Min-Max Weighted Linear Blend
               └────────────────────┘
                          │
                          ▼
              [Ranked Passages + Page + Score + Evaluation Suite]
    ```
    """
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("2. Document Processing & Chunking")
    st.markdown(
        """
        - **PDF Extraction:** `PyMuPDF` (`fitz`) preserves exact 1-indexed page numbers and embedded document metadata.
          PDFs with images and fewer than 30 extracted characters are explicitly flagged as `scanned_no_text`.
          Optional OCR runs automatically only when Tesseract and `pytesseract`/`Pillow` are installed.
        - **DOCX / TXT / MD:** `python-docx` extracts paragraphs, tables, and explicit XML page breaks.
          Plain text and Markdown files decode via UTF-8 with graceful `cp1252` / `latin-1` fallback.
        - **Cleaning:** Unicode NFC normalization, smart punctuation folding, hyphenation repair across PDF line breaks,
          removal of standalone page numbers and running headers/footers repeated across ≥60% of pages.
        - **Chunking:** Sentence-aligned sliding window (`chunk_size=160` words, `chunk_overlap=35` words).
          Avoids mid-sentence splits except when a single sentence exceeds `chunk_size`.
        """
    )

    st.subheader("3. Semantic Embeddings")
    st.markdown(
        """
        We use **`paraphrase-multilingual-MiniLM-L12-v2`** (Sentence Transformers, bi-encoder architecture):
        - Maps **50+ languages** (including French and English) into a shared **384-dimensional** dense vector space.
        - Runs fully **locally on CPU** with zero paid API dependency.
        - Vectors are **L2-normalized** to unit length:
        """
    )
    st.latex(r"\hat{v} = \frac{v}{\|v\|_2}, \quad \|\hat{v}\|_2 = 1")
    st.markdown(
        "A SHA-256 fingerprint over chunk IDs, text content, model name, and chunking settings caches "
        "`embeddings.npy` on disk so unchanged documents are never re-encoded."
    )

with col2:
    st.subheader("4. Vector Search with FAISS")
    st.markdown(
        """
        Passages are indexed using `faiss.IndexFlatIP` (exact Inner Product search). Because both document
        and query embeddings are L2-normalized, the inner product equals **exact cosine similarity**:
        """
    )
    st.latex(r"\cos(\hat{q}, \hat{d}) = \hat{q}^\top \hat{d} \in [-1, 1]")
    st.markdown(
        """
        **Important interpretation note:** Cosine similarity is a geometric proximity metric in the embedding
        space—**not** a calibrated probability that a passage answers the user's question.

        For collections exceeding ~100k passages, `IndexFlatIP` can be swapped for approximate indices
        such as `IndexIVFFlat` or `IndexHNSWFlat` to trade minor recall loss for sub-linear latency.
        """
    )

    st.subheader("5. BM25 Okapi (Lexical IR)")
    st.markdown(
        """
        Implemented with `rank_bm25.BM25Okapi` using Unicode accent-folding and light bilingual FR/EN
        stopword removal while retaining technical identifiers (`ros2`, `sha-256`, `tls`):
        """
    )
    st.latex(
        r"\text{BM25}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot "
        r"\frac{f(t, D) \cdot (k_1 + 1)}{f(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}"
    )
    st.caption("Default hyperparameters: k₁ = 1.5 (term-frequency saturation), b = 0.75 (length normalization).")

st.subheader("6. Hybrid Search Fusion")
hc1, hc2 = st.columns(2)
with hc1:
    st.markdown("**Reciprocal Rank Fusion (RRF, default)** — scale-invariant, no score distribution mismatch:")
    st.latex(
        r"\text{RRF}(d) = \alpha \cdot \frac{1}{k + r_{\text{sem}}(d)} + (1 - \alpha) \cdot \mathbb{1}_{\text{bm25}(d)>0} \cdot \frac{1}{k + r_{\text{bm25}}(d)}"
    )
    st.caption("Default: k = 60, α = 0.5. Only documents with at least one lexical match receive the BM25 rank boost.")
with hc2:
    st.markdown("**Linear Min-Max Normalized Fusion** — blends rescaled raw scores directly:")
    st.latex(
        r"s_{\text{hybrid}}(d) = \alpha \cdot \hat{s}_{\text{sem}}(d) + (1 - \alpha) \cdot \hat{s}_{\text{bm25}}(d)"
    )
    st.caption("Sensitive to score outliers in BM25, but preserves magnitude differences when margins are wide.")

st.subheader("7. Evaluation Metrics")
st.latex(r"\text{Precision@K} = \frac{|\text{Rel} \cap \text{Top}_K|}{K}, \qquad \text{Recall@K} = \frac{|\text{Rel} \cap \text{Top}_K|}{|\text{Rel}|}")
st.latex(r"\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_1(q)}, \qquad \text{nDCG@K} = \frac{1}{\text{IDCG@K}} \sum_{i=1}^{K} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}")

st.subheader("8. Known Limitations")
st.markdown(
    """
    1. **Small controlled demo corpus:** Benchmark metrics measure performance on 12 synthetic bilingual documents
       and 24 reference-annotated queries. Rankings can shift substantially on larger, noisier real-world archives.
    2. **Reference annotations:** `qrels.json` reflects single-annotator relevance judgments (0/1/2) rather than
       multi-annotator adjudicated ground truth (no inter-annotator Cohen's κ computed).
    3. **Bi-encoder context window & lack of reranking:** `MiniLM-L12-v2` truncates long inputs beyond its token limit
       and encodes queries independently of passages. Adding a multilingual **cross-encoder reranker** would likely
       improve top-rank precision at the cost of higher CPU latency.
    4. **No built-in Tesseract binary:** Scanned image-only PDFs are reliably detected and flagged, but OCR extraction
       requires installing Tesseract separately on the host machine.
    5. **Exact flat search scaling:** `IndexFlatIP` performs exhaustive linear scan over all vectors—exact and instant
       for thousands of passages, but suboptimal at multi-million-passage scale.
    6. **Privacy scope:** While uploaded files stay local and gitignored, this app is designed as a single-user local
       research tool without authentication, encryption at rest, or multi-tenant access controls.
    """
)
