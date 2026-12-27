# Semantic Document Search Engine

**Intelligent Multilingual Document Retrieval — BM25 Okapi vs. Sentence Transformers + FAISS vs. Hybrid Fusion**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS%20CPU-00599C.svg)](https://github.com/facebookresearch/faiss)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, fully local multilingual Information Retrieval application and scientific benchmark built as a portfolio project for Master's applications in **Computer Science, Data Science, and Artificial Intelligence**.

Query heterogeneous collections (**PDF, DOCX, TXT, Markdown**) in **French and English** and inspect the most relevant passages with document name, page number, similarity/ranking score, and rigorous comparative evaluation—with **zero paid APIs**.

---

## Key Features

- **Multi-Format Document Pipeline:** Extracts text and metadata from PDF (`PyMuPDF`), DOCX (`python-docx`, including tables and page breaks), Markdown, and TXT (`UTF-8` / `cp1252` / `latin-1`).
- **Robust Cleaning & Edge-Case Handling:** Unicode NFC normalization, PDF hyphenation repair, automatic removal of repeated running headers/footers, empty-file detection, and **scanned/image-only PDF detection** (with optional Tesseract OCR fallback when installed).
- **Sentence-Aware Overlapping Chunking:** Abbreviation-aware sentence splitting with configurable chunk size & overlap, deterministic unique IDs (`doc_id::pXX::cYYY`), exact page preservation, and FR/EN language hints.
- **Multilingual Semantic Search:** Local `paraphrase-multilingual-MiniLM-L12-v2` embeddings (384 dimensions, L2-normalized), SHA-256 corpus fingerprinting, persistent disk caching (`embeddings.npy`), and exact cosine similarity via **FAISS `IndexFlatIP`**.
- **Classical Lexical Baseline:** **BM25 Okapi** (`rank_bm25`) with Unicode accent-folding, technical identifier preservation (`sha-256`, `ros2`, `tls`), and bilingual stopword filtering.
- **Hybrid Search Fusion:** Both **Reciprocal Rank Fusion (RRF, k=60)** (with lexical-match gating) and **Min-Max Normalized Linear Blending** with tunable semantic weight `α`.
- **Rigorous IR Evaluation:** Balanced 24-query bilingual benchmark (lexical, semantic, cross-lingual, hybrid) with graded relevance judgments (`0/1/2`), reporting **Precision@K**, **Recall@K**, **MRR**, and **nDCG@K**, plus hybrid `α` sensitivity sweep and chunk-size ablation.
- **6-Page Interactive Streamlit App:** Overview, Document Management, Intelligent Search, Search Comparison, Evaluation, and Methodology.
- **Reproducible Science:** Standalone executed Jupyter notebook (`notebooks/retrieval_experiments.ipynb`) and generated academic PDF report (`reports/technical_report.pdf`).

---

## Experimental Results (24 Bilingual Queries, 12-Document Demo Corpus)

> **Transparency Notice:** All documents in `data/demo/` are original synthetic educational documents (MIT License) authored specifically for this project—not real scientific papers or official university brochures. Relevance judgments (`data/evaluation/qrels.json`) are reference annotations for this controlled benchmark, not universal ground truth. Cosine similarity scores represent geometric proximity in `[-1, 1]`, **not** calibrated probabilities.

### Overall Retrieval Metrics (`chunk_size = 160` words, `overlap = 35` words, 32 passages)

| Method | MRR | Precision@1 | Precision@3 | Recall@3 | Recall@5 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BM25 Okapi** | 0.9208 | 0.8750 | 0.4028 | 0.8125 | 0.8333 | 0.8673 | 0.8783 |
| **Semantic (FAISS)** | 0.8625 | 0.7917 | 0.4028 | 0.8125 | 0.9167 | 0.8111 | 0.8415 |
| **Hybrid (RRF, k=60)** | **0.9722** | **0.9583** | 0.4167 | 0.8542 | 0.8958 | 0.9196 | 0.9290 |
| **Hybrid (Linear, α=0.5)** | **0.9722** | **0.9583** | **0.4306** | **0.8750** | **0.9792** | **0.9205** | **0.9493** |

### nDCG@5 by Query Category (6 queries each: 3 EN, 3 FR)

| Query Category | BM25 Okapi | Semantic (FAISS) | Hybrid (RRF, k=60) | Hybrid (Linear, α=0.5) |
|---|---:|---:|---:|---:|
| **Lexical** (exact acronyms/params) | **1.0000** | 0.8273 | **1.0000** | 0.9940 |
| **Semantic** (paraphrased intent) | 0.8842 | 0.8387 | 0.9217 | **0.9604** |
| **Cross-Lingual** (FR ↔ EN) | 0.6716 | **0.9577** | 0.8877 | 0.8672 |
| **Hybrid** (entities + concepts) | 0.9577 | 0.7424 | 0.9066 | **0.9754** |

### Key Scientific Finding — Chunk Size vs. Model Sequence Limit

| Chunk Size (words) | Overlap | Passages | BM25 nDCG@5 | Semantic nDCG@5 | Semantic MRR | Hybrid RRF nDCG@5 |
|---:|---:|---:|---:|---:|---:|---:|
| **80** | 16 | 65 | 0.8544 | **0.9154** | **0.9722** | 0.9242 |
| **160** | 35 | 32 | 0.8783 | 0.8415 | 0.8625 | **0.9290** |
| **240** | 48 | 26 | **0.8801** | 0.7998 | 0.8243 | 0.9264 |

Because `paraphrase-multilingual-MiniLM-L12-v2` enforces a 128-token default input limit, longer chunks (160–240 words) suffer silent tail truncation during dense encoding. Shorter chunks (80 words) dramatically lift Semantic search performance, while **Hybrid RRF remains consistently strong across all granularities**.

![Overall Retrieval Metrics](reports/fig_overall_metrics.png)
![nDCG@5 by Query Category](reports/fig_category_ndcg.png)

---

## Project Architecture

```text
Semantic-Document-Search/
├── app.py                              # Page 1: Home / Overview
├── pages/
│   ├── 1_Document_Management.py        # Page 2: Upload, metadata, deletion, re-indexing
│   ├── 2_Intelligent_Search.py         # Page 3: FR/EN search (BM25, Semantic, Hybrid)
│   ├── 3_Search_Comparison.py          # Page 4: Side-by-side comparison & rank shift matrix
│   ├── 4_Evaluation.py                 # Page 5: Metrics, charts, alpha sweep, error analysis
│   └── 5_Methodology.py                # Page 6: Architecture, math formulas, limitations
├── src/
│   ├── document_loader.py              # PyMuPDF, python-docx, TXT, MD + scanned PDF check
│   ├── text_cleaner.py                 # Normalization & repeated header/footer stripping
│   ├── chunking.py                     # Sentence-aware overlapping chunker
│   ├── embeddings.py                   # Sentence Transformers + L2 norm + SHA-256 disk cache
│   ├── vector_search.py                # FAISS IndexFlatIP persistence & cosine search
│   ├── bm25_search.py                  # BM25 Okapi + accent folding + bilingual stopwords
│   ├── hybrid_search.py                # RRF & Linear Min-Max fusion
│   ├── evaluation.py                   # P@K, R@K, MRR, nDCG@K, alpha sweep
│   ├── document_manager.py             # Orchestration, upload sanitization, cache lifecycle
│   └── ui_helpers.py                   # Shared Streamlit theme & components
├── scripts/
│   ├── build_demo_corpus.py            # Generates the 12 demo docs + provenance + test fixtures
│   ├── run_experiments.py              # Runs benchmark, ablations, saves JSON & PNG plots
│   ├── generate_report.py              # Generates reports/technical_report.pdf
│   └── build_notebook.py               # Builds standalone retrieval_experiments.ipynb
├── data/
│   ├── demo/                           # Original bilingual demo corpus + provenance.json
│   ├── evaluation/                     # queries.json (24 queries) & qrels.json (graded 0/1/2)
│   └── README.md                       # Provenance & privacy documentation
├── notebooks/
│   └── retrieval_experiments.ipynb     # Executed reproducible experiment notebook
├── reports/
│   ├── technical_report.pdf            # 16-section academic PDF report
│   ├── evaluation_results.json         # Full machine-readable benchmark output
│   └── fig_*.png                       # Publication-ready figures
├── tests/                              # Automated pytest suite (23 tests)
├── .streamlit/config.toml              # Clean light theme & upload settings
├── requirements.txt
├── .gitignore
├── CONTRIBUTING.md
└── LICENSE                             # MIT License
```

---

## Quick Start

### 1. Clone & Install

Requires **Python 3.11 or 3.12** (recommended for `faiss-cpu` and PyTorch wheel compatibility).

```bash
git clone https://github.com/youssefbenhamidastudy-ui/semantic-document-search.git
cd semantic-document-search

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the Streamlit Application

```bash
streamlit run app.py
```

On first launch, `paraphrase-multilingual-MiniLM-L12-v2` (~470 MB) is downloaded once from Hugging Face and cached locally. Passages are encoded and persisted inside `data/index/` (gitignored) so subsequent startups load instantly.

### 3. Reproduce Experiments, Report & Tests

```bash
# Run the full retrieval benchmark & regenerate figures
python scripts/run_experiments.py

# Regenerate the 16-section technical PDF report
python scripts/generate_report.py

# Run the automated test suite
pytest -v

# Execute the standalone notebook
jupyter notebook notebooks/retrieval_experiments.ipynb
```

---

## Privacy & Security

- **User-uploaded documents** are saved strictly in `data/user_uploads/`, which is excluded by `.gitignore` and never committed to GitHub.
- **Local runtime artifacts** (`data/index/`, `*.faiss`, `*.npy`, `.env`, `secrets.toml`) are excluded by `.gitignore`.
- Uploaded filenames are sanitized to prevent path traversal, and built-in demo corpus files are protected from accidental deletion in the UI.

---

## Known Limitations

- The demo corpus is intentionally compact (12 synthetic documents, 24 queries); results should not be extrapolated blindly to million-document enterprise archives.
- Relevance judgments are single-annotator reference annotations (no multi-rater κ agreement).
- Adding a multilingual **cross-encoder reranker** on Top-20 candidates is a natural next step to further boost top-rank precision.
- Scanned image-only PDFs are detected and flagged cleanly, but OCR extraction requires Tesseract to be installed separately on the host machine.

---

## License

Released under the [MIT License](LICENSE).
