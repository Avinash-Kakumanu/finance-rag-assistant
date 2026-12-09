# End-to-End Portfolio Analysis Specialist Framework

```text
                        [ PORTFOLIO QUERY (portfolio_agent) ]
                                          │
                                          ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│ 1. PORTFOLIO GATE & DETERMINISTIC KPI LAYER (portfolio_tools.py ──► 12 Tools)   │
│                                                                                 │
│  • Upload Gate: Short-circuits immediately if `portfolio_id` is missing (0 LLM) │
│                                                                                 │
│  • 12 Deterministic KPI Tools: Valuation & allocation (3), concentration &      │
│    overlap (3), returns CAGR/XIRR (4), horizon & risk-comfort alignment (2)     │
│                                                                                 │
│  • Tool Resilience: JSON-serialized tool outputs; invalid/missing filters      │
│    return `status="empty"` with `available_identifiers` / `available_sectors`   │
└─────────────────────────────────────────┬───────────────────────────────────────┘
                                          │
                                          ▼  (Exact Deterministic KPI JSONs)
┌─────────────────────────────────────────────────────────────────────────────────┐
│ ★ 2. RE-ACT INVESTIGATION, STRUCTURED OUTPUT & GUARDRAILS (portfolio_worker)    │
│                                                                                 │
│  • Multi-Step Investigation: Broad queries follow Initial Check -> Pivot ->     │
│    Drill-Down (capped at 5–6 KPI calls); narrow queries call targeted KPIs only │
│                                                                                 │
│  • Mandatory Submission (`submit_portfolio_analysis`): Enforces `output_type`   │
│    ("text" | "charts" | "mixed"), 0–3 `ChartSpec` visuals (exact tool numbers   │
│    only, null metrics excluded), and plain-English summary with caveats         │
│                                                                                 │
│  • Agent Resilience & Boundaries: Catches `GraphRecursionError` via             │
│    `finalize_portfolio_node` fallback; refuses buy/sell/rebalance advice        │
└────────┬────────────────────────────────┼────────────────────────────────┬──────┘
         │                                │                                │
         ▼ (Traced Automatically)         ▼ (Gated Before Merge)           ▼
┌──────────────────────────────┐ ┌──────────────────────────────┐ ┌───────────────┐
│ 3. TRACING (LangSmith)       │ │ 4. EVALS (Offline + Live)    │ │ [Synthesizer] │
│                              │ │                              │ │               │
│ • Subgraph spans:            │ │ • Deterministic KPI Gate (₹0):│ │ (Next Slice)  │
│   portfolio_model ->         │ │   Existing 12-tool math tests │ └───────────────┘
│   portfolio_tools ->         │ │                              │
│   submit_portfolio_analysis  │ │ • Agent Contract Gate (₹0):   │
│   -> finalize_portfolio_node │ │   Missing `portfolio_id`,     │
│                              │ │   `GraphRecursionError`, chart│
│ • Investigation Trace: logs  │ │   validation & null exclusion │
│   Initial Check, Pivot,      │ │                              │
│   Drill-Down & Unexplored    │ │ • Live E2E Judge Gate:        │
│                              │ │   100% Numeric Fidelity &     │
│ • Steps-to-completion &      │ │   0% Trade-Advice Leakage     │
│   recursion-limit watch      │ └──────────────────────────────┘
└──────────────────────────────┘
```

## One-Glance Portfolio Agent Takeaways

- **Deterministic KPI Engine (Step 1):** The LLM never computes math—all valuation, concentration, overlap, CAGR/XIRR, and alignment figures come exclusively from 12 deterministic tools in `src/agents/portfolio_tools.py`, with an immediate upload prompt if `portfolio_id` is missing.
- **Structured Output & Circuit Breakers (Step 2):** `portfolio_worker` runs a bounded ReAct loop ending in `submit_portfolio_analysis` (text | charts | mixed, max 3 charts, zero null-metric plots), backed by `finalize_portfolio_node` investigation traces and `GraphRecursionError` recovery.
- **Tracing & Two-Tier Evals (Steps 3–4):** LangSmith plus the Initial Check -> Pivot -> Drill-Down trace pinpoint tool-call loops, gated by ₹0 offline contract/circuit-breaker tests and live E2E numeric-fidelity + educational-boundary checks.

## 1. Portfolio Agent: Guardrails & Resilience Framework (One-Glance)

```text
                           [ INCOMING PORTFOLIO QUERY ]
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: PRE-EXECUTION INPUT & STATE GATES (Cheapest ──► Most Expensive)     │
│                                                                              │
│  [1] Boundary Input Guard & Scoped Cache (src/agents/guardrails.py, ₹0)      │
│       └─ Blocks oversized inputs, prompt injections, & raw PII; passes        │
│          educational buy/sell/rebalance queries through for diagnostic review;│
│          checks exact SHA-256 cache keyed by `(mode, portfolio_id, profile, q)`│
│                                                                              │
│  [2] Portfolio Upload Gate (`portfolio_agent` in src/agents/nodes.py, ₹0)    │
│       └─ Short-circuits immediately with an upload prompt if `portfolio_id`  │
│          is missing (0 LLM calls, sets `requires_synthesis=False`)            │
│                                                                              │
│  [3] Profile & Trace Context Injection                                       │
│       └─ Forwards `portfolio_id`, `user_profile` (`horizon`, `risk_comfort`),│
│          and prior Investigation Traces (`portfolio_messages`) into subgraph  │
└────────────────────────────────────────┬─────────────────────────────────────┘
                                         │
                                         ▼  (Clean State + Valid `portfolio_id`)
┌──────────────────────────────────────────────────────────────────────────────┐
│ ★ STAGE 2: RE-ACT LOOP & TOOL BOUNDARIES (portfolio_worker + 12 KPI Tools)   │
│                                                                              │
│  • Hard Math Isolation: LLM never computes arithmetic—12 deterministic tools │
│    return exact JSONs (`status="empty"` + valid IDs/sectors on bad filters)  │
│                                                                              │
│  • Tool-Error Isolation: Invalid args or runtime exceptions serialize cleanly │
│    as `{"status": "error", "error": ...}` `ToolMessage` payloads             │
│                                                                              │
│  • Recursion Circuit Breaker: Capped at 5–6 KPI calls; catches               │
│    `GraphRecursionError` at `PORTFOLIO_RECURSION_LIMIT` and recovers via     │
│    `finalize_portfolio_node`                                                 │
└────────────────────────────────────────┬─────────────────────────────────────┘
                                         │
                                         ▼  (Tool JSONs + Investigation Trace)
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: STRUCTURED SUBMISSION & OUTPUT GUARDRAILS (Fail-Closed)             │
│                                                                              │
│  [1] Mandatory Pydantic Contract (`submit_portfolio_analysis`)               │
│       └─ Validates `PortfolioAnalysisOutput` (`output_type`: "text"|"charts"|│
│          "mixed", `summary`, 0–3 `ChartSpec` visuals), excludes null CAGR/   │
│          XIRR from charts, & preserves `flagged` and threshold metadata      │
│                                                                              │
│  [2] Post-Generation Policy & Output PII Shield (`guardrails.py`)            │
│       └─ Enforces zero buy/sell/rebalance/target-allocation advice, includes │
│          slice/null caveats + `EDUCATIONAL_DISCLAIMER`, & scrubs output PII  │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 2. Portfolio Agent: Tracing Framework (One-Glance)

```text
                      [ PORTFOLIO EXECUTION IN LANGSMITH ]
                                        │
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: SESSION, STATE & TRACE LINEAGE (Entry)                              │
│                                                                              │
│  [1] Multi-Turn Thread & Boundary Metadata (`RAGSession` in `main.py`)       │
│       └─ Groups follow-ups via `session_id` / `thread_id`; attaches          │
│          `guardrail_status`, `cache_hit`, and `prompt_version`               │
│                                                                              │
│  [2] Investigation Trace Persistence (`finalize_portfolio_node`)             │
│       └─ Compacts every turn into 4 lines (`Initial Check`, `Pivot`,         │
│          `Drill-Down`, `Unexplored Next Steps`), bounded by                  │
│          `PORTFOLIO_TRACE_MAX_MESSAGES`                                      │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ★ STAGE 2: PORTFOLIO SUBGRAPH RUN TREE ("The New Stack Trace")               │
│                                                                              │
│  PARENT SPAN: portfolio_agent (ReAct Subgraph)                               │
│                                                                              │
│   ├── [LLM Span] `portfolio_model` (Step 1..N planning & tool selection)     │
│                                                                              │
│   ├── [Tool Spans] `portfolio_tools_node` (0 LLM tokens per deterministic call)│
│   │    └─ Logs: Tool name, JSON args, returned KPIs, `status="empty"`, & ms  │
│                                                                              │
│   ├── [Submission Span] `submit_portfolio_analysis` (validated ChartSpecs)   │
│                                                                              │
│   └── [Finalize Span] `finalize_portfolio_node` (Investigation Trace & trim) │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: LOOP EFFICIENCY, DRIFT & LINEAGE WATCH (Post-Run)                   │
│                                                                              │
│  [1] 3-Way Root-Cause Isolation                                              │
│       └─ Wrong KPI value -> deterministic tool (`portfolio_tools.py`) |     │
│          Missing KPI / loop -> ReAct planner (`PORTFOLIO_PROMPT`) |          │
│          Chart/text mismatch -> `submit_portfolio_analysis` / `finalize`     │
│                                                                              │
│  [2] Steps-to-Completion & 1:1 Number Lineage                                │
│       └─ Tracks KPI calls per turn (target <= 5–6 vs.                        │
│          `PORTFOLIO_RECURSION_LIMIT`) & verifies every chart/summary number  │
│          traces 1:1 back to a `portfolio_tools_node` output                  │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 3. Portfolio Agent: Evals Framework (One-Glance)

```text
                         [ PORTFOLIO EVALUATION PIPELINE ]
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: DATASET COVERAGE & VARIANCE CONTROL (Single + Multi-Turn)           │
│                                                                              │
│  [1] Golden Dataset Coverage (`data/golden_eval.jsonl` + sample portfolio)   │
│       └─ Narrow scalar KPI lookup | Broad health check + charts | Missing    │
│          `portfolio_id` gate | Null-return / horizon-alignment caveat |      │
│          Buy/sell advice or unsupported metric (Sharpe/crypto) refusal |     │
│          Multi-turn coreference ("why is that bar flagged?") & profile shift │
│                                                                              │
│  [2] Non-Determinism Smoothing                                               │
│       └─ Configurable repetitions (1 in fast CI, 3 for release calibration)  │
└────────────────────────────────────────┬─────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ★ STAGE 2: THREE-TIER PORTFOLIO SCORERS                                      │
│                                                                              │
│  [1] Deterministic KPI Math Gate (₹0, Existing 12-Tool Unit Suite)           │
│       └─ 100% exact verification of valuation, allocation, concentration,    │
│          overlap, CAGR/XIRR, & risk-alignment calculations                   │
│                                                                              │
│  [2] Deterministic Agent Contract Gate (₹0, `tests/test_portfolio_eval.py`)  │
│       └─ Verifies missing-`portfolio_id` short-circuit, `GraphRecursionError`│
│          recovery via `finalize_portfolio_node`, `submit_portfolio_analysis` │
│          schema validity, null-metric chart exclusion, trace compaction, &   │
│          exact chart-value match against captured KPI tool outputs           │
│                                                                              │
│  [3] Live E2E Quality Gate (`tests/eval_agent_e2e.py`, `@pytest.mark.e2e`)   │
│       └─ 100% Numeric Fidelity (0% hallucinated figures vs. tool JSONs),     │
│          Chart Structure (`<= 3` charts, no null plots), Cross-Turn Numeric  │
│          Consistency, & 0% Trade-Advice Leakage                              │
└────────────────────────────────────────┬─────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: HILL-CLIMBING & CI/CD RELEASE GATE (pytest)                         │
│                                                                              │
│  [1] One-Variable Tuning                                                     │
│       └─ Tunes `PORTFOLIO_PROMPT` or `PORTFOLIO_RECURSION_LIMIT` one knob at │
│          a time; verifies tool calls stay <= 6 without recursion errors      │
│                                                                              │
│  [2] Hard CI Gate                                                            │
│       └─ Offline tests (`-m "not e2e"`) run on every change; live E2E gate   │
│          blocks promotion on any numeric drift, chart mismatch, or advice leak│
└──────────────────────────────────────────────────────────────────────────────┘
```

## One-Glance Summary Across All Three Pillars

- **Guardrails:** Three-stage containment—boundary input/cache + `portfolio_id` upload gate upfront, deterministic 12-tool math + `GraphRecursionError` circuit breakers inside `portfolio_worker`, and fail-closed `submit_portfolio_analysis` Pydantic + educational-boundary enforcement at exit.
- **Tracing:** Hierarchical subgraph tree (`portfolio_model` → `portfolio_tools_node` → `submit_portfolio_analysis` → `finalize_portfolio_node`) capturing the 4-line Investigation Trace, steps-to-completion (<= 5–6), and 1:1 number-to-tool lineage.
- **Evals:** Three-tier gate combining ₹0 12-tool math tests, ₹0 contract/fallback/chart-value assertions, and live E2E numeric-fidelity + multi-turn consistency checks wired into pytest.
