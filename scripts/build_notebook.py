"""Build the standalone reproducible Jupyter notebook: notebooks/retrieval_experiments.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = PROJECT_ROOT / "notebooks" / "retrieval_experiments.ipynb"


def build_notebook() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
    }

    cells = []

    def md(text: str):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(src: str):
        cells.append(nbf.v4.new_code_cell(src.strip()))

    md("""
# Semantic Document Search Engine — Reproducible Retrieval Experiments

This standalone notebook reproduces the full multilingual Information Retrieval pipeline independently of the Streamlit UI:

1. Loading heterogeneous documents (PDF, DOCX, Markdown, TXT) and provenance metadata.
2. Text cleaning (Unicode normalization, hyphen repair, repeated header/footer removal).
3. Sentence-aware overlapping chunking.
4. Multilingual embedding generation with `paraphrase-multilingual-MiniLM-L12-v2` (local CPU + disk cache).
5. Dense vector indexing with FAISS (`IndexFlatIP` on L2-normalized vectors = exact cosine similarity).
6. Classical lexical retrieval with `BM25Okapi`.
7. Hybrid search combining BM25 and dense vectors (**Reciprocal Rank Fusion** and **Linear Min-Max Fusion**).
8. Rigorous evaluation with **Precision@K**, **Recall@K**, **MRR**, and **nDCG@K** across 24 bilingual queries (reference annotations in `data/evaluation/qrels.json`).
9. Category breakdown, hybrid weight (`alpha`) sensitivity sweep, and qualitative error inspection.

> **Transparency Notice:** All documents in `data/demo/` are original synthetic educational documents created specifically for this portfolio project (MIT License). Relevance judgments in `data/evaluation/qrels.json` are reference annotations, not universal ground truth.
""")

    code("""
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Resolve repository root regardless of working directory
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_MODEL_NAME, DEMO_DIR, EVAL_DIR, INDEX_DIR
from src.bm25_search import BM25SearchEngine
from src.chunking import chunk_documents
from src.document_loader import load_documents_from_directory
from src.embeddings import EmbeddingModel
from src.evaluation import load_evaluation_dataset, run_alpha_sweep, run_benchmark
from src.hybrid_search import HybridSearchEngine
from src.text_cleaner import clean_document
from src.vector_search import FAISSVectorStore

plt.rcParams.update({"figure.facecolor": "#FFFFFF", "axes.grid": True, "grid.alpha": 0.35})
print(f"Project root: {PROJECT_ROOT}")
print(f"Embedding model: {DEFAULT_MODEL_NAME}")
""")

    md("""
## 1. Document Loading & Provenance Inspection

We load all supported documents from `data/demo/` along with their recorded provenance metadata (`data/demo/provenance.json`).
""")

    code("""
prov_path = DEMO_DIR / "provenance.json"
prov_raw = json.loads(prov_path.read_text(encoding="utf-8"))
prov_map = {item["filename"]: item for item in prov_raw["documents"]}

docs = load_documents_from_directory(DEMO_DIR, source_type="demo", provenance_map=prov_map)
doc_summary = pd.DataFrame([
    {
        "doc_id": d.doc_id,
        "filename": d.filename,
        "format": d.file_type.upper(),
        "pages": d.page_count,
        "words": d.total_words,
        "status": d.status,
        "language": prov_map.get(d.filename, {}).get("language", "unknown").upper(),
    }
    for d in docs
])
display(doc_summary)
print(f"Loaded {len(docs)} documents | Total pages: {doc_summary['pages'].sum()} | Total words: {doc_summary['words'].sum():,}")
""")

    md("""
## 2. Text Cleaning Verification

Below we inspect a multi-page PDF before and after cleaning to verify that repeated running headers (`DEMO CORPUS - ...`) and footers (`Page X / Y`) are stripped while content paragraphs remain intact.
""")

    code("""
sample_pdf = next(d for d in docs if d.filename == "guide_recherche_information_fr.pdf")
cleaned_pages = clean_document(sample_pdf)

print("=== RAW PAGE 2 (first 320 chars) ===")
print(sample_pdf.pages[1].raw_text[:320])
print("\\n=== CLEANED PAGE 2 (first 320 chars) ===")
print(cleaned_pages[1].raw_text[:320])
""")

    md("""
## 3. Sentence-Aware Overlapping Chunking

We split cleaned pages into overlapping passages (`chunk_size=160` words, `chunk_overlap=35` words) to stay comfortably within the transformer's token window while preserving context across chunk boundaries and keeping exact page numbers.
""")

    code("""
chunks = chunk_documents(docs, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP)
print(f"Generated {len(chunks)} chunks from {len(docs)} documents.")

chunk_df = pd.DataFrame([c.to_dict() for c in chunks])
display(chunk_df[["chunk_id", "filename", "page_number", "word_count", "language_hint"]].head(8))

print("\\nChunk word-count summary:")
print(chunk_df["word_count"].describe().round(1))
""")

    md("""
## 4. Multilingual Embedding Generation (with Caching)

We encode passages with `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions), L2-normalize every vector to unit length, and reuse the disk cache under `data/index/cache/` when the corpus fingerprint has not changed.
""")

    code("""
emb_model = EmbeddingModel(model_name=DEFAULT_MODEL_NAME)
t0 = time.perf_counter()
embeddings, cache_hit = emb_model.encode_chunks_cached(
    chunks=chunks,
    cache_dir=INDEX_DIR / "cache",
    extra_config={"chunk_size": DEFAULT_CHUNK_SIZE, "chunk_overlap": DEFAULT_CHUNK_OVERLAP, "include_demo": True, "include_user": False},
)
elapsed = time.perf_counter() - t0
norms = np.linalg.norm(embeddings, axis=1)
print(f"Embeddings shape: {embeddings.shape} | Cache reused: {cache_hit} | Time: {elapsed:.2f}s")
print(f"L2 norm check -> min: {norms.min():.6f}, max: {norms.max():.6f}")
""")

    md("""
## 5. Building FAISS, BM25 Okapi, and Hybrid Search Engines

With L2-normalized vectors, FAISS `IndexFlatIP` (exact inner product) computes **exact cosine similarity** in `[-1, 1]`. Note that cosine similarity measures geometric vector proximity—not a calibrated probability of relevance.
""")

    code("""
vector_store = FAISSVectorStore(model_name=DEFAULT_MODEL_NAME)
vector_store.build_index(embeddings, chunks)

bm25_engine = BM25SearchEngine(k1=1.5, b=0.75)
bm25_engine.build_index(chunks)

hybrid_engine = HybridSearchEngine(bm25_engine, vector_store, default_alpha=0.5, default_fusion="rrf", rrf_k=60)

print(f"FAISS ntotal: {vector_store.ntotal} | Dim: {vector_store.dimension}")
print(f"BM25 indexed passages: {len(bm25_engine.chunks)}")
""")

    md("""
## 6. Qualitative Side-by-Side Comparison (Cross-Lingual Example)

Let us test a French query seeking universities offering specialized programs in AI and Big Data, where relevant documents exist in **both English and French**.
""")

    code("""
test_query = "Quelles universités proposent des formations spécialisées en intelligence artificielle et Big Data ?"
q_vec = emb_model.encode_query(test_query)

for name, hits in [
    ("BM25 Okapi", bm25_engine.search(test_query, top_k=3)),
    ("Semantic (FAISS)", vector_store.search(q_vec, top_k=3)),
    ("Hybrid (RRF, k=60)", hybrid_engine.search(test_query, q_vec, top_k=3, alpha=0.5, fusion="rrf")),
]:
    print(f"\\n--- {name} ---")
    for h in hits:
        print(f"  #{h.rank} [{h.score_type}={h.score:.4f}] {h.chunk.filename} (p.{h.chunk.page_number}): {h.chunk.text[:140]}...")
""")

    md("""
## 7. Quantitative Evaluation Protocol

We load our 24 balanced queries (6 `lexical`, 6 `semantic`, 6 `cross_lingual`, 6 `hybrid`) and graded relevance judgments (`0/1/2`). Chunk hits are deduplicated to document level (`doc_id` at best rank) so metrics are independent of chunking granularity.
""")

    code("""
queries, qrels = load_evaluation_dataset(EVAL_DIR)
q_embs = {q.text: emb_model.encode_query(q.text) for q in queries}

retrievers = {
    "BM25 Okapi": lambda q, k: bm25_engine.search(q, top_k=k),
    "Semantic (FAISS)": lambda q, k: vector_store.search(q_embs[q], top_k=k),
    "Hybrid (RRF, k=60)": lambda q, k: hybrid_engine.search(q, q_embs[q], top_k=k, alpha=0.5, fusion="rrf"),
    "Hybrid (Linear, α=0.5)": lambda q, k: hybrid_engine.search(q, q_embs[q], top_k=k, alpha=0.5, fusion="linear"),
}

overall_df, by_cat_df, per_query_df = run_benchmark(
    retrievers=retrievers,
    queries=queries,
    qrels=qrels,
    k_values=(1, 3, 5),
    fetch_k=len(chunks),
)

display(overall_df.style.format({c: "{:.4f}" for c in overall_df.columns if c != "Method"}))
""")

    md("""
## 8. Visualization: Overall & By-Category Retrieval Performance
""")

    code("""
metrics = ["MRR", "Precision@1", "Precision@3", "Recall@5", "nDCG@3", "nDCG@5"]
colors = {"BM25 Okapi": "#D97706", "Semantic (FAISS)": "#2563EB", "Hybrid (RRF, k=60)": "#059669", "Hybrid (Linear, α=0.5)": "#0F172A"}

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

# Left: overall metrics
x = np.arange(len(metrics))
w = 0.19
for i, method in enumerate(overall_df["Method"]):
    row = overall_df[overall_df["Method"] == method].iloc[0]
    axes[0].bar(x + (i - 1.5) * w, [row[m] for m in metrics], w, label=method, color=colors[method])
axes[0].set_xticks(x)
axes[0].set_xticklabels(metrics, rotation=15)
axes[0].set_ylim(0, 1.1)
axes[0].set_title("Overall Retrieval Metrics (24 Queries)")
axes[0].set_ylabel("Score")
axes[0].legend(fontsize=8)

# Right: category nDCG@5
cats = ["lexical", "semantic", "cross_lingual", "hybrid"]
x2 = np.arange(len(cats))
for i, method in enumerate(overall_df["Method"]):
    vals = [float(by_cat_df[(by_cat_df["category"] == c) & (by_cat_df["method"] == method)]["ndcg@5"].iloc[0]) for c in cats]
    axes[1].bar(x2 + (i - 1.5) * w, vals, w, label=method, color=colors[method])
axes[1].set_xticks(x2)
axes[1].set_xticklabels(["Lexical", "Semantic", "Cross-Lingual", "Hybrid"])
axes[1].set_ylim(0, 1.1)
axes[1].set_title("Mean nDCG@5 by Query Category")
axes[1].set_ylabel("nDCG@5")

plt.tight_layout()
plt.show()
""")

    md("""
## 9. Hybrid Weight (`α`) Sensitivity Sweep

We evaluate how blending weight `α` (where `0.0` = BM25 only and `1.0` = Semantic only) affects **RRF** and **Linear Min-Max Fusion**.
""")

    code("""
alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
sweep_rrf = run_alpha_sweep(
    alphas,
    lambda a: (lambda q, k, _a=a: hybrid_engine.search(q, q_embs[q], top_k=k, alpha=_a, fusion="rrf")),
    queries, qrels, primary_k=5,
)
sweep_lin = run_alpha_sweep(
    alphas,
    lambda a: (lambda q, k, _a=a: hybrid_engine.search(q, q_embs[q], top_k=k, alpha=_a, fusion="linear")),
    queries, qrels, primary_k=5,
)

plt.figure(figsize=(8.5, 4.2))
plt.plot(sweep_rrf["alpha"], sweep_rrf["nDCG@5"], "-o", color="#059669", label="RRF · nDCG@5")
plt.plot(sweep_rrf["alpha"], sweep_rrf["MRR"], "--s", color="#059669", alpha=0.8, label="RRF · MRR")
plt.plot(sweep_lin["alpha"], sweep_lin["nDCG@5"], "-o", color="#2563EB", label="Linear · nDCG@5")
plt.plot(sweep_lin["alpha"], sweep_lin["MRR"], "--s", color="#2563EB", alpha=0.8, label="Linear · MRR")
plt.xlabel("Semantic Weight α (0.0 = BM25 only, 1.0 = Semantic only)")
plt.ylabel("Score")
plt.title("Hybrid Fusion Sensitivity Sweep")
plt.xticks(alphas)
plt.ylim(0.45, 1.05)
plt.legend()
plt.tight_layout()
plt.show()
""")

    md("""
## 10. Error Analysis & Hardest Queries

Inspecting queries where a method scored below `1.0` highlights practical failure modes such as vocabulary mismatch (for BM25) or diluted exact acronyms (for dense bi-encoders).
""")

    code("""
hard_queries = per_query_df[per_query_df["ndcg@5"] < 0.99].sort_values(["ndcg@5", "query_id"])
print(f"Rows with nDCG@5 < 0.99: {len(hard_queries)} / {len(per_query_df)}")
display(hard_queries[["query_id", "method", "category", "language", "mrr", "ndcg@5", "retrieved_docs"]].head(15))
""")

    md("""
## 11. Summary & Interpretation

- **BM25 Okapi** shines on exact lexical tokens, acronyms, and numerical parameters at sub-millisecond speed, but drops sharply when queries paraphrase concepts or cross languages (FR ↔ EN).
- **Semantic Search (MiniLM-L12-v2 + FAISS)** recovers cross-lingual and paraphrased passages accurately, yet carries higher online encoding latency and does not replace exact token matching for rare codes.
- **Hybrid Fusion** combines both complementary signals. On this small controlled 12-document corpus, small score differences between methods should be interpreted carefully without over-generalizing to larger real-world archives.
- **Next steps:** evaluate on larger public multilingual benchmarks (e.g., MIRACL), add a multilingual cross-encoder reranker on Top-20 candidates, and run paired bootstrap significance tests.
""")

    nb.cells = cells
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(NB_PATH))
    print(f"Wrote notebook: {NB_PATH} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook()
