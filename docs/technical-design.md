# Technical design

## System architecture

```mermaid
flowchart LR
    User[User] --> UI[Streamlit: chat, profile, uploads, charts, market]
    UI --> Session[RAGSession: thread, guardrails, scoped cache]
    Session --> Graph[LangGraph orchestrator and specialists]
    Graph --> RAG[Q&A retrieval]
    RAG --> Dense[Chroma dense index]
    RAG --> Sparse[SPLADE sparse index]
    RAG --> Hierarchy[Parent-child and tree indexes]
    Graph --> KPI[Portfolio and goal calculators]
    Graph --> Feeds[Market and news providers]
    Graph --> Tax[Tax education]
    Graph --> Session
    Session --> UI
    PDFs[25 handbook PDFs] --> Chunks[Canonical chunks and attribution]
    Chunks --> Dense
    Chunks --> Sparse
    Chunks --> Hierarchy
    Upload[CSV or PDF statement] --> Review[Human review and confirmation]
    Review --> Holdings[Process-local verified holdings]
    Holdings --> KPI
```

The assistant is educational and does not execute trades, file taxes, or
guarantee returns. OpenAI and optional LlamaParse, market, and news providers
are external dependencies; local portfolio and checkpoint state is not durable.

## LangGraph workflow

```mermaid
flowchart TD
    Start([START]) --> Router[Orchestrator]
    Router --> QA[Q&A]
    Router --> Portfolio[Portfolio]
    Router --> Goal[Goal]
    Router --> TaxAgent[Tax]
    Router --> Market[Market]
    Router --> News[News]
    QA --> Synth[Synthesizer]
    Portfolio --> Synth
    Goal --> Synth
    TaxAgent --> Synth
    Market --> Synth
    News --> Synth
    Synth --> End([END])
```

The orchestrator emits one or more `AgentTask` objects and a
`requires_synthesis` flag. Specialists return results to the synthesizer;
some use bounded tool-calling subgraphs. `MainState` contains the user query,
tasks, result list, final answer, optional portfolio ID and user profile,
and per-agent message histories. Message reducers maintain histories; the
result reducer combines worker outputs. `RAGSession` uses a thread ID and the
graph's in-memory checkpointer. `clear_goal()` removes goal context without
clearing the portfolio.

Structured contracts are defined in
[`src/agents/state.py`](../src/agents/state.py) and
[`src/schemas.py`](../src/schemas.py):

| Specialist | Responsibility | Main result contract |
| --- | --- | --- |
| Q&A | Ground conceptual answers in retrieved documents. | Text and source attribution. |
| Portfolio | Explain verified holdings using deterministic KPI tools. | Summary and up to 3 `ChartSpec` objects. |
| Goal | Calculate savings projections and retain the Goal Compass. | Summary, up to 2 charts, and optional `active_goal`. |
| Tax | Explain tax concepts and deterministic tax calculations. | Summary and up to 2 charts. |
| Market | Explain verified prices and price history without placing orders. | Summary and up to 1 chart. |
| News | Explain verified news and distinguish facts from noise. | Text summary; no charts. |

`ChartSpec` carries chart type, title, unit, points, caption and optional
threshold. The Market Overview's locally rendered history additionally uses
a neutral numeric display unit for non-INR or unknown currencies.

## Retrieval pipeline and corpus

[`chunking-summary.json`](../data/json_chunks/chunking-summary.json) records
**25 handbooks, 1,012 pages, and 2,886 chunks**, with 453 QA flags. Across
the chunk files there are **1,667 distinct non-empty document-specific section
paths** (1,850 when counting intermediate parent paths); 21 chunks have no
section path. These counts describe the stored chunk metadata, not necessarily
unique printed section headings.

Canonical chunks retain document ID, page range, section path and source PDF.
OpenAI embeddings and Chroma supply dense search; SPLADE supplies sparse
term weights; hybrid retrieval combines rankings with reciprocal-rank fusion.
Parent-child retrieval expands heading context, and tree retrieval follows
persisted variable-depth section relationships. The unified retriever validates
and normalizes results for the application.

The five optional document-category filters are `mutual_funds_etfs`,
`markets_trading`, `ipo_rights`, `financial_planning`, and
`investor_protection`. Q&A can attribute retrieved evidence to document,
pages and section.

## Code gates and guardrails

- Input and output guardrails reject unsafe requests and protect detected PII;
  validated responses use an exact, scoped response cache.
- Direct trade-order requests are routed to an educational refusal.
- Portfolio and Goal submissions check numeric claims and chart values against
  calculator/tool outputs. Retries and tool calls are bounded; deterministic
  fallbacks avoid inventing verified figures.
- Market submissions check claims against provider snapshots. News submissions
  validate feed citations and summary boundaries.
- Portfolio statements are extracted into draft holdings, reviewed by the user,
  and validated before being saved; unsupported or unreadable inputs fail
  explicitly.

## Observed performance

| Measurement | Result | Scope |
| --- | --- | --- |
| Offline unit coverage | 477 passed, 0 failed; 90.18% statements | Local run with the README coverage command; no live E2E. |
| Hybrid retrieval at k=5 | Recall 0.778; MRR 0.752 | 21 queries in [`retrieval_metrics.csv`](../data/eval_results/retrieval_metrics.csv). |
| Historical agent core gate | 29/31 passed; p95 39,079 ms; estimated $0.07846 | [`e2e_metrics_summary.csv`](../data/eval_results/e2e_metrics_summary.csv); historical, not a current full acceptance pass. |
| UI audit | 42/50 queries submitted; 41 logged passes, 2 logged failures; 0 browser errors | [Partial audit report](../data/eval_results/ui_snapshots/final_e2e/ui_audit_report.md); Session 2 did not seed the isolation check. |

Results depend on the corpus, provider availability, model responses and
environment; they are not guarantees.

## Future outlook

- Complete the interrupted UI and cross-user isolation audit with robust
  readiness checks, then reassess external market/news availability.
- Improve observability of failed tool submissions and track latency and
  expense across longer conversations.
- Evaluate corpus attribution and retrieval quality as source documents change.
- Consider durable, access-controlled storage and deployment hardening before
  production use.
