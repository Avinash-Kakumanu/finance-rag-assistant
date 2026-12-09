# Revised Statement Extraction Frameworks (Cleanly Spaced & Codebase-Aligned)

## End-to-End Statement Extraction Framework (`portfolio_extraction.py`)

```text
                  [ STATEMENT UPLOAD (CSV or PDF — Pre-Graph) ]
                                          │
                                          ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│ 1. PARSER HYGIENE & CANONICAL FAST-PATH (`ingest_portfolio_csv` / `extract_*`)  │
│                                                                                 │
│  • Fail-Closed Pre-Checks (₹0): Rejects unsupported extensions, empty files,    │
│    total-only CSVs, & missing `LLAMA_CLOUD_API_KEY` via `PortfolioExtractionError`│
│                                                                                 │
│  • Canonical 7-Column CSV Fast-Path (`REQUIRED_COLUMNS`, ₹0, 0 LLM Calls):      │
│    Validates directly into `HoldingItem` rows; strips `Total` / `Subtotal` rows │
│    in non-canonical CSVs (`_csv_intermediate_json`) to prevent double-counting  │
└─────────────────────────────────────────┬───────────────────────────────────────┘
                                          │
                                          ▼  (Sanitized Intermediate JSON Rows)
┌─────────────────────────────────────────────────────────────────────────────────┐
│ ★ 2. BOUNDED LLM MAPPING, RECONCILIATION & HITL REVIEW (`_map_rows_with_llm`)   │
│                                                                                 │
│  • Bounded 2-Attempt Retry Loop: Feeds exact JSON/Pydantic validation errors    │
│    into Attempt 2; sanitizes numeric underscores, converts `total_cost / units`,│
│    and forbids inventing `buy_date` or copying `current_value` into cost        │
│                                                                                 │
│  • Treasury Export Reconciliation (`_map_csv_holdings`): Deterministically      │
│    overrides FD/Govt Security principal, interest rate, & start date from source│
│                                                                                 │
│  • HITL Edit & Confirm Gate (`extract_draft_holdings` -> `save_verified_*`):    │
│    Isolates unverified drafts from `_PORTFOLIOS`; requires `buy_price_or_rate`  │
│    and finite positive values before issuing a UUID `portfolio_id`              │
└────────┬────────────────────────────────┼────────────────────────────────┬──────┘
         │                                │                                │
         ▼ (Traced via LLM/LlamaParse)    ▼ (Gated Before Merge)           ▼
┌──────────────────────────────┐ ┌──────────────────────────────┐ ┌───────────────┐
│ 3. TRACING (LangSmith)       │ │ 4. EVALS (Offline + Live)    │ │ [Full E2E]    │
│                              │ │                              │ │               │
│ • Ingestion Visibility:      │ │ • Deterministic Contract Gate│ │ (All Slices   │
│   Tracks `csv_direct` (0 LLM)│ │   (₹0, 23 existing unit tests│ │  Together)    │
│   vs. `csv_llm` / `pdf`      │ │   + prompt-injection & edge  │ └───────────────┘
│   mapping spans (Attempt 1..2│ │   contract tests)            │
│   tokens & retry errors)     │ │                              │
│                              │ │ • Live Broker Mapping Gate:  │
│ • Failure Isolation:         │ │   Real broker CSV mapping    │
│   Separates LlamaParse/CSV   │ │   (0 invented dates, 0 cost  │
│   parse errors vs. LLM schema│ │   substitutions, 0 injection │
│   validation errors          │ │   leaks)                     │
└──────────────────────────────┘ └──────────────────────────────┘
```

## 1. Statement Extraction (CSV / PDF): Guardrails Framework (One-Glance)

```text
                       [ STATEMENT UPLOAD (CSV or PDF — Pre-Graph) ]
                                            │
                                            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: PRE-PARSING INPUT & FAST-PATH GATES (Cheapest ──► Most Expensive)   │
│                                                                              │
│  [1] File Hygiene & Credential Gate (₹0, Fail-Closed)                        │
│       └─ Blocks unsupported file extensions, empty CSVs/PDFs, total-only     │
│          rows, & missing `LLAMA_CLOUD_API_KEY` via `PortfolioExtractionError`│
│                                                                              │
│  [2] Canonical 7-Column CSV Fast-Path (`REQUIRED_COLUMNS`, ₹0, 0 LLM Calls)  │
│       └─ Validates directly into `HoldingItem` rows; strips `Total` /        │
│          `Subtotal` rows (`_csv_intermediate_json`) to prevent double-counts │
│                                                                              │
│  [3] Untrusted Document Boundary                                             │
│       └─ Wraps raw CSV/PDF rows strictly as JSON data payload inside the     │
│          schema-mapping prompt so cell text cannot override output schema    │
└───────────────────────────────────────────┬──────────────────────────────────┘
                                            │
                                            ▼  (Intermediate JSON Rows)
┌──────────────────────────────────────────────────────────────────────────────┐
│ ★ STAGE 2: BOUNDED LLM SCHEMA MAPPING & DETERMINISTIC RECONCILIATION         │
│                                                                              │
│  • Bounded 2-Attempt Retry Loop (`_map_rows_with_llm`): Hard cap of 2 tries  │
│    with exact validation error feedback; sanitizes numeric underscores,      │
│    computes `round(total_cost / units, 4)`, & forbids guessing dates/prices  │
│                                                                              │
│  • Treasury Export Reconciliation (`_map_csv_holdings`): Deterministically   │
│    overrides FD & Govt Security principal, rate, & start date from source CSV│
└───────────────────────────────────────────┬──────────────────────────────────┘
                                            │
                                            ▼  (DraftHoldingItem / HoldingItem)
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: SCHEMA & HUMAN-IN-THE-LOOP (HITL) OUTPUT GATES (Fail-Closed)        │
│                                                                              │
│  [1] Strict Pydantic Schema Validation (`DraftHoldingItem` / `HoldingItem`)  │
│       └─ Rejects non-finite/negative units or prices, blank identifiers, &   │
│          invalid date formats (raises domain `PortfolioExtractionError`)       │
│                                                                              │
│  [2] HITL Edit & Confirm Gate (`extract_draft_holdings` -> `save_verified_*`)│
│       └─ Applies safe defaults (`Unclassified`, `1.0`), blocks persistence   │
│          until `buy_price_or_rate` is confirmed, & returns UUID `portfolio_id`│
└──────────────────────────────────────────────────────────────────────────────┘
```

## 2. Statement Extraction (CSV / PDF): Tracing Framework (One-Glance)

```text
                     [ EXTRACTION EXECUTION IN LANGSMITH ]
                                       │
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: INGESTION PATH & SOURCE ATTRIBUTION                                 │
│                                                                              │
│  [1] Ingestion Mode Visibility                                               │
│       └─ Distinguishes 3 paths: `csv_direct_fastpath` (0 LLM tokens),        │
│          `csv_llm_mapping` (1–2 LLM calls), and `pdf_llamaparse_mapping`     │
│                                                                              │
│  [2] Sampling Policy                                                         │
│       └─ Dev / CI: 100% traced | Production: 100% on errors + sampled runs   │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ★ STAGE 2: INGESTION CALL TREE ("The New Stack Trace")                       │
│                                                                              │
│  PRE-GRAPH INGESTION PIPELINE (`src/agents/portfolio_extraction.py`)         │
│                                                                              │
│   ├── [Fast-Path Branch] 0 LLM tokens, ~2ms (`REQUIRED_COLUMNS` direct hit)  │
│                                                                              │
│   ├── [Parser Step] `_read_portfolio_csv` or `_pdf_intermediate_json`        │
│   │    └─ Logs: Page count, raw row count, stripped `Total` rows, & parse ms │
│   │                                                                          │
│   ├── [LLM Mapping Spans] `_map_rows_with_llm` (Attempt 1..2)                │
│   │    └─ Logs: Prompt/completion tokens & exact validation error on retry   │
│   │                                                                          │
│   ├── [Reconciliation Step] `_map_csv_holdings` (FD/G-Sec field overrides)   │
│   │                                                                          │
│   └── [Store / HITL Step] `save_verified_holdings` -> UUID `portfolio_id`    │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: EXTRACTION RELIABILITY & FAILURE ISOLATION (Post-Run)               │
│                                                                              │
│  [1] 3-Way Extraction Bug Isolation                                          │
│       └─ Corrupt/empty file -> CSV/LlamaParse parser (`_pdf_intermediate`) | │
│          Wrong column/cost mapping -> `_map_rows_with_llm` prompt |          │
│          Rejected user edit -> `save_verified_holdings` / `HoldingItem`      │
│                                                                              │
│  [2] Failure-to-Fixture Curation                                             │
│       └─ Adds +1 regression fixture whenever a new broker layout fails       │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 3. Statement Extraction (CSV / PDF): Evals Framework (One-Glance)

```text
                      [ EXTRACTION EVALUATION PIPELINE ]
                                       │
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: DATASET COVERAGE & VARIANCE CONTROL                                 │
│                                                                              │
│  [1] Golden Fixture Coverage (`test_portfolio_extraction.py` + `golden_eval`)│
│       └─ Canonical 7-col CSV | Non-standard broker CSVs | Multi-page PDFs |  │
│          FD/Treasury exports | `Total`/`Subtotal` trap rows | Missing dates/ │
│          prices | Indirect prompt-injection text inside statement cells      │
│                                                                              │
│  [2] Non-Determinism Smoothing                                               │
│       └─ Configurable repetitions (1 in fast CI, 3 for release calibration)  │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ★ STAGE 2: TWO-TIER EXTRACTION SCORERS                                       │
│                                                                              │
│  [1] Deterministic Parser & Contract Gate (₹0, Existing 23 Unit Tests +      │
│      `tests/test_portfolio_extraction_eval.py`)                              │
│       └─ Verifies canonical fast-path (0 LLM calls), `Total` row stripping, │
│          numeric underscore cleanup, `total_cost / units` math, treasury     │
│          reconciliation, HITL defaults, & `PortfolioExtractionError` raises  │
│                                                                              │
│  [2] Live Broker CSV Mapping E2E Gate (`tests/eval_agent_e2e.py`, `@e2e`)    │
│       └─ 100% Row & Field Accuracy on realistic messy broker CSVs: 0 invented│
│          purchase dates, 0 current-value-as-cost substitutions, & 0 prompt-  │
│          injection leaks from statement cells                                │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: HILL-CLIMBING & CI/CD RELEASE GATE (pytest)                         │
│                                                                              │
│  [1] One-Variable Prompt & Parser Tuning                                     │
│       └─ Tunes mapping prompt or PDF parsing one variable at a time; adds    │
│          +1 fixture every time a new broker format fails                     │
│                                                                              │
│  [2] Hard PR Merge Gate                                                      │
│       └─ Blocks merge on any schema break, invented date/cost, or unit fail  │
└──────────────────────────────────────────────────────────────────────────────┘
```

## One-Glance Summary Across All Three Pillars

- **Guardrails:** Three-stage boundary—`₹0` file-hygiene/API-key/canonical fast-path + untrusted-data wrapping upfront, a hard 2-attempt retry cap + deterministic FD/treasury reconciliation in the middle, and strict Pydantic + Human-in-the-Loop (`extract_draft_holdings` $\rightarrow$ `save_verified_holdings`) validation before persisting to `_PORTFOLIOS`.
- **Tracing:** Ingestion call tree (`_pdf_intermediate_json` / `_read_portfolio_csv` $\rightarrow$ `_map_rows_with_llm` Attempt 1..2 $\rightarrow$ `_map_csv_holdings` $\rightarrow$ `save_verified_holdings`) isolating fast-path savings, retry errors, and exact `PortfolioExtractionError` diagnostics.
- **Evals:** Two-tier gate combining `₹0` deterministic parser/reconciliation/HITL tests (`test_portfolio_extraction.py` + contract edge cases) with live broker CSV E2E accuracy checks (`0` invented dates, `0` current-value-as-cost substitutions, `0` injection leaks) wired into `pytest`.
