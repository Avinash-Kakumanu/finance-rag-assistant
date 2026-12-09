# Finance RAG Pipeline

An educational Indian personal-finance assistant. It does not provide personalised
investment or tax advice, place trades, file returns, or guarantee outcomes.

## What it does

- Six specialists handle **Q&A**, **Portfolio**, **Goal**, **Tax**, **Market**, and
  **News** questions. An orchestrator routes requests and combines answers when
  appropriate.
- The knowledge base contains chunks from 25 PDFs. Retrieval supports five
  category filters: mutual funds and ETFs, markets and trading, IPOs and rights,
  financial planning, and investor protection. Q&A attributes evidence to its
  source document, pages, and section.
- The Streamlit interface has Assistant Chat and Market Overview tabs, a welcome
  guide, profile settings, CSV/PDF portfolio upload and review, and charts.
  Saved portfolios are held in memory and do not persist across process restarts.
- Retrieval supports dense, sparse, hybrid, parent-child, and tree strategies.

See the [technical design](docs/technical-design.md) for architecture, state
contracts, retrieval, safety gates, measurements and roadmap.

## API and project layout

```python
from src.agents.main import RAGSession

session = RAGSession()
print(session.ask("What is diversification?"))
result = session.ask_with_charts("Explain my portfolio", portfolio_id="verified-id")
session.clear_goal()
```

`ask` returns text; `ask_with_charts` returns an answer and chart/tool data.
Obtain portfolio IDs by reviewing and saving extracted holdings. Calls can use
external services and incur costs.

| Rubric area | Implementation |
| --- | --- |
| Interface | `app.py`, `src/ui/` |
| Agent orchestration and specialists | `src/agents/` |
| Extraction and retrieval | `src/extraction/`, `src/indexing/`, `src/pipeline.py` |
| Contracts and configuration | `src/schemas.py`, `src/config.py` |
| Evaluation | `src/evals/`, `tests/`, `data/eval_results/` |

Innovation highlights include hybrid SPLADE/tree retrieval, numeric code gates,
human-in-the-loop extraction, Docker packaging, and a documented
[partial UI audit](data/eval_results/ui_snapshots/final_e2e/ui_audit_report.md).

## Setup

Use Python 3.11 or newer and install the pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `OPENAI_API_KEY` in your environment or a local `.env` file. PDF statement
extraction also requires `LLAMA_CLOUD_API_KEY`; live market data can use
`ALPHAVANTAGE_API_KEY`. Keep credentials private. Live model calls and index
building can incur charges.

The persistent Chroma index is not included in the repository or Docker build
context. If it is absent, build it from the included chunks with an OpenAI key:

```bash
python -c 'from src.indexing.indexer import build_dense_index; build_dense_index()'
streamlit run app.py
```

## Docker

```bash
docker build -t finance-rag .
docker run --rm --env-file .env -v finance-chroma:/app/data/chroma \
  finance-rag python -c 'from src.indexing.indexer import build_dense_index; build_dense_index()'
docker run --rm --env-file .env -v finance-chroma:/app/data/chroma \
  -p 8501:8501 finance-rag
```

Open `http://localhost:8501`. The first command builds the image; the second
builds the index in a persistent volume and incurs embedding charges.

## Tests and benchmarks

Offline coverage (no live E2E):

```bash
PYTHONDONTWRITEBYTECODE=1 LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false \
  .venv/bin/python -m pytest --cov=src --cov-report=term-missing \
  --ignore=tests/test_hierarchy.py --ignore=tests/eval_agent_e2e.py \
  --ignore=tests/eval_acceptance_e2e.py -m "not e2e" -q
```

Optional live acceptance tests use external services and incur API costs:

```bash
PYTHONDONTWRITEBYTECODE=1 LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false \
  .venv/bin/python -m pytest tests/eval_acceptance_e2e.py -m e2e -s -v
```

The latest offline coverage run measured **90.18%** source coverage: **477 passed,
0 failed**. In the recorded
retrieval benchmark, hybrid retrieval at k=5 achieved recall 0.778 and MRR 0.752
over 21 queries; results are in `data/eval_results/retrieval_metrics.csv`. An
earlier agent benchmark recorded 29/31 core passes; its Q&A and portfolio gates
were not fully green. Live results vary with models and feeds.

## Troubleshooting

- Check the relevant API key and network access if model, PDF, or market calls
  fail. News and market providers may be temporarily unavailable or rate-limited.
- Build the Chroma index if retrieval reports a missing index. The first sparse
  retrieval may also download the configured SPLADE model.
- Review uploaded holdings before saving; unsupported or corrupt files should be
  replaced with a readable CSV or PDF.
