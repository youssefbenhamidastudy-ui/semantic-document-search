# Data Directory & Provenance

This directory separates **redistributable demo data**, **evaluation annotations**, and **private runtime directories**.

## Folder Layout

| Folder | Purpose | Committed to Git? |
|---|---|---|
| `data/demo/` | Original bilingual demo corpus (12 documents across PDF, DOCX, MD, TXT) + `provenance.json` | Yes |
| `data/evaluation/` | Benchmark queries (`queries.json`) and graded relevance judgments (`qrels.json`) | Yes |
| `data/user_uploads/` | User-imported local files uploaded through Streamlit | **No** (gitignored) |
| `data/index/` | Persisted FAISS index, embedding cache, and status metadata | **No** (gitignored) |

## Demo Corpus Provenance Notice

> **Important:** All 12 documents in `data/demo/` are **original synthetic / educational demo documents** authored locally via `scripts/build_demo_corpus.py` under the MIT License. Fictional institutions (e.g., *Northbridge Institute of Technology*, *Institut Lumière*, *Alpine Polytechnic*, *Helios University*, *École Supérieure du Rhône*, *Université du Sud*) are used exclusively to illustrate multilingual document search and **must never be presented as real publications or official university brochures**.

Detailed per-document metadata (filename, title, format, language, origin, author, license, and creation date) is stored in `data/demo/provenance.json`.

## Evaluation Data Notice

Relevance judgments in `data/evaluation/qrels.json` are **reference annotations** constructed manually for this demo corpus using a 3-point graded scale:

- `0`: Not relevant (omitted from `qrels.json`)
- `1`: Partially relevant (secondary or supporting passage)
- `2`: Highly relevant (direct primary answer)

They are **not universal ground truth**; evaluation metrics reflect performance strictly on this controlled 12-document bilingual benchmark (24 queries across 4 categories: `lexical`, `semantic`, `cross_lingual`, and `hybrid`).
