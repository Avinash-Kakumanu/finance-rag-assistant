# Portfolio note

This public repository is the hiring-manager / portfolio view of the Finance RAG Assistant.

## What’s included
- Application code (`src/`, `app.py`)
- Docs, tests, Docker packaging
- Chunk metadata / eval artifacts under `data/` (excluding source PDF binaries)

## What’s excluded (by design)
- Source handbook PDFs (`data/pdfs/`) — refer to the project README for local setup; obtain documents from their original publishers
- Large derived indexes (`splade_sparse_index.json`, `tree_relationships.json`, Chroma persistence)
- Secrets (`.env`) and local virtualenvs

A private full archive (including PDFs) is maintained separately for backup and is not public.
