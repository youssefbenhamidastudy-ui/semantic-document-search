# Contributing

Thank you for your interest in improving **Semantic Document Search Engine**!

## Development Setup

```bash
git clone https://github.com/youssefbenhamidastudy-ui/semantic-document-search.git
cd semantic-document-search
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/build_demo_corpus.py
```

## Running Tests

```bash
pytest -v
```

## Code & Scientific Integrity Guidelines

1. **Modularity:** Keep UI code inside `app.py` / `pages/` and core logic inside `src/`.
2. **Type hints & docstrings:** All public functions and classes should include clear signatures and docstrings.
3. **Privacy:** Never commit user-uploaded files (`data/user_uploads/`), local FAISS indices (`data/index/`), `.env` files, or API credentials.
4. **Honest evaluation:** Never fabricate benchmark metrics, qrels, or synthetic documents disguised as real publications. Document corpus size, query count, and annotation assumptions whenever updating benchmarks.
5. **Pull requests:** Fork the repo, create a focused feature branch, ensure `pytest` passes, and open a pull request with a concise description of the change and rationale.
