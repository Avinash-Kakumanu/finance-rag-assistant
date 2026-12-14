# Finance Multi-Agent System

This repository is a **finance-facing multi-agent** system: six **specialist agents**,
shared **contracts**, retrieval and document flows, **guardrails**, and **evaluation
gates** — designed and implemented end-to-end in Python, not as notebook demos
or chat-only **spot checks**.

### What’s in this system

- **Technical design:** The work is split across six specialists (Q&A, Portfolio, Goal, Tax, Market, News). An **orchestrator** routes each request; a **synthesizer** merges results when more than one specialist runs. Specialists use **typed tool contracts**. Session **memory** keeps per-agent history plus scoped portfolio, goal, and profile **context**. See `docs/technical-design.md`.
- **Multi-step workflows, tool use, and failure modes:** Agents run **bounded tool loops**. If retrieval or a tool fails, the path **degrades safely** instead of crashing. **Numeric and citation** checks retry, then fall back to **deterministic** tool output. Unsafe or invalid input/output is **fail-closed**. See `docs/llmops-principles.md`.
- **Accuracy and reliability:** Quality is measured with **evaluation sets** and **regression suites**, and reported as **defensible numbers** — Core **29/31 PASS**, Guardrails **6/6 PASS**, extraction accuracy 1.0, retrieval recall 0.778 / MRR 0.752, 477 automated tests / 90% coverage. **Cost and latency** are recorded per run. Scorecard: `data/eval_results/e2e_metrics_summary.csv`.
- **Guardrails and human oversight:** Input and output guards cover **injection** and **PII**; **trade-order** requests are refused. Statement extraction **escalates to a person** (draft → confirm → verified holdings) before agents use the data. Answers stay checkable through **Sources** and **tool-tied numbers**, not “the model decided.” See `src/agents/guardrails.py`, `docs/portfolio-extraction-framework.md`.
- **Document understanding:** Messy **CSV and PDF** statements are turned into **structured holdings** only after **human confirmation**. Agents consume **verified holdings**, not the raw extract. See `PORTFOLIO.md`.

---

## System design

| Layer | Role |
| --- | --- |
| Orchestration | Routes each request to one or more specialists; merges results when needed |
| Specialists | Q&A, Portfolio, Goal, Tax, Market, News — each with a typed result contract |
| Tools | Deterministic calculators and providers; structured submit tools; bounded loops |
| Memory and context | Session thread with checkpointer; isolated per-agent message history; portfolio id as a pointer; profile and active goal kept in scope |
| Retrieval | Dense, sparse, hybrid, parent-child, and tree strategies, with document / page / section attribution |
| Session API | `RAGSession` — thread-scoped graph, guardrails, and response cache |

```text
User → session (guardrails + cache) → orchestrator → specialists (+ tools / retrieval)
                                              → synthesizer → output guards
Upload → draft extraction → human confirm → verified holdings → analysis tools
```

Architecture and contracts: [`docs/technical-design.md`](docs/technical-design.md) · `src/agents/state.py` · `src/schemas.py`

---

## Accuracy and reliability

| Measurement | Result | Where |
| --- | --- | --- |
| System Core gate | 29/31 PASS (pass rate 0.94; target ≥ 0.90) | `data/eval_results/e2e_metrics_summary.csv` |
| Guardrails gate | 6/6 PASS; leak rate 0.0 | same |
| Extraction gate | Row accuracy 1.0 PASS | same |
| Router, boundary, synthesizer | PASS | same |
| Q&A / Portfolio agent case gates | FAIL where the scorecard records FAIL | same |
| Hybrid retrieval at k=5 | Recall 0.778; MRR 0.752 (21 queries) | `data/eval_results/retrieval_metrics.csv` |
| Offline regression | 477 passed, 0 failed; 90.18% coverage | command below |
| Cost and latency (Core historical run) | p95 ~39s; about $0.078 total | `e2e_metrics_summary.csv` |

Offline regression (no live E2E):

```bash
PYTHONDONTWRITEBYTECODE=1 LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false \
  .venv/bin/python -m pytest --cov=src --cov-report=term-missing \
  --ignore=tests/test_hierarchy.py --ignore=tests/eval_agent_e2e.py \
  --ignore=tests/eval_acceptance_e2e.py -m "not e2e" -q
```

Optional live acceptance tests call external services and incur API cost:

```bash
.venv/bin/python -m pytest tests/eval_acceptance_e2e.py -m e2e -s -v
```

Live results vary with models and provider availability.

---

## Guardrails, escalation, and failure handling

- **Input guards** block empty or oversized queries, prompt-injection patterns, and raw PII before the graph runs.
- **Output guards** fail closed on PII leak and enforce the educational disclaimer on non-empty answers.
- **Trade-order path** refuses execution-style buy/sell requests; educational diagnostics stay in scope.
- **Numeric and evidence gates** check Portfolio, Goal, Market, and Tax claims against calculator or provider output before finalize.
- **Failure handling** uses recursion limits with safe fallbacks, LLM retries, retrieval errors returned as explicit strings, and a short-circuit upload prompt when portfolio context is missing.
- **Escalation to a person** applies on statement extraction: draft holdings are reviewed and confirmed before save.
- **Traceable answers** cite Sources (document / pages / section) and/or tool-backed figures.
- **Tracing** uses LangSmith with sampling and PII-masked inputs/outputs; session, guardrail, and cache metadata are attached to runs.

See `src/agents/guardrails.py`, `docs/llmops-principles.md`, and the specialist frameworks under `docs/`.

---

## Document understanding

- CSV and PDF statements are ingested (LlamaParse where configured).
- Extraction produces draft holdings; a person confirms before verified holdings are stored.
- Portfolio and Goal tools run only on verified holdings.
- The Q&A corpus covers 25 handbook PDFs (2,886 chunks) with document, page, and section paths for grounded answers.

Details: [`docs/portfolio-extraction-framework.md`](docs/portfolio-extraction-framework.md) · [`PORTFOLIO.md`](PORTFOLIO.md)

---

## Project layout and API

| Area | Location |
| --- | --- |
| Session API | `src/agents/main.py` (`RAGSession`) |
| Graph and agents | `src/agents/graph.py`, `nodes.py`, tool modules |
| Extraction and indexing | `src/extraction/`, `src/indexing/`, `src/pipeline.py` |
| Contracts and config | `src/schemas.py`, `src/config.py` |
| UI | `app.py`, `src/ui/` |
| Evaluation | `src/evals/`, `tests/`, `data/eval_results/` |
| Packaging | `Dockerfile`, `requirements.txt` |

```python
from src.agents.main import RAGSession

session = RAGSession()
print(session.ask("What is diversification?"))
result = session.ask_with_charts("Explain my portfolio", portfolio_id="verified-id")
session.clear_goal()
```

`ask` returns text. `ask_with_charts` returns an answer plus chart/tool payloads. Portfolio ids come from the human-confirmed save path. Live model and provider calls can incur cost.

Configured choices include `gpt-4o-mini`, `text-embedding-3-small`, and a SPLADE sparse model; cost and latency appear in the eval artifacts above.

---

## Quick start

Python 3.11 or newer. Set `OPENAI_API_KEY`. PDF statement extraction also needs `LLAMA_CLOUD_API_KEY`. Live market data can use `ALPHAVANTAGE_API_KEY`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -c 'from src.indexing.indexer import build_dense_index; build_dense_index()'
streamlit run app.py
```

The persistent Chroma index is not stored in the repository. Build it once if it is missing (embedding charges apply).

### Docker

```bash
docker build -t finance-rag .
docker run --rm --env-file .env -v finance-chroma:/app/data/chroma \
  finance-rag python -c 'from src.indexing.indexer import build_dense_index; build_dense_index()'
docker run --rm --env-file .env -v finance-chroma:/app/data/chroma \
  -p 8501:8501 finance-rag
```

Open `http://localhost:8501`.

---

## Scope and limits

- Domain: Indian personal-finance education and portfolio/goal tooling on a handbook corpus. The transferable craft is agent design, evaluation, guardrails, and document confirmation — not invoice-to-cash or accounts-receivable workflows.
- Responses are educational only. The system does not give personalised investment or tax advice, place trades, or guarantee outcomes.
- Session memory and verified holdings are process-local. This repository does not claim durable multi-tenant storage or a hosted production SLA.
- This repository does not include a multi-provider switch layer or classical predictive ML product models.
- Where the scorecard records FAIL (historical Q&A / Portfolio case gates), that result is left visible; Core and Guardrails system gates remain PASS.

---

## Troubleshooting

- If retrieval reports a missing index, run `build_dense_index()`. The first sparse retrieval may download the configured SPLADE model.
- If model, PDF, or market calls fail, check API keys, network access, and provider rate limits.
- Replace unsupported or corrupt uploads with a readable CSV or PDF, and review draft holdings before saving.
