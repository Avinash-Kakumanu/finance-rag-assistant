# Synthesizer Framework

## End-to-End Synthesizer Framework (`synthesizer_node`)

```text
                    [ AGENT RESULTS (qa_agent / portfolio_agent) ]
                                          │
                                          ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│ 1. FAST PASSTHROUGH & ROUTING GATE (`synthesizer_node` in src/agents/nodes.py)  │
│                                                                                 │
│  • Empty Results Fallback: Returns safe apology immediately if `agent_results`  │
│    is empty (0 LLM calls)                                                       │
│                                                                                 │
│  • Single-Agent Zero-LLM Passthrough:                                           │
│     - Q&A-only (`not requires_synthesis`): forwards `qa_results[0]["answer"]`   │
│     - Portfolio-only: forwards `structured_output["summary"]` directly without  │
│       re-running an LLM call                                                    │
└─────────────────────────────────────────┬───────────────────────────────────────┘
                                          │
                                          ▼  (Hybrid Query: Both Q&A + Portfolio)
┌─────────────────────────────────────────────────────────────────────────────────┐
│ ★ 2. HYBRID SYNTHESIS & CONTRACT PRESERVATION (`synthesizer_llm` + Prompt)      │
│                                                                                 │
│  • Zero-Math & Zero-Hallucination Policy: Merges supplied Q&A concepts and      │
│    exact Portfolio KPI numbers without calculating, estimating, or inventing    │
│                                                                                 │
│  • Caveat & Visual Sync: Preserves slice scope, null-metric reasons, and        │
│    educational boundaries; syncs combined `final_answer` back into              │
│    `structured_output["summary"]` while keeping `charts` intact              │
│                                                                                 │
│  • Resilience & Output Guard: `synthesizer_llm` uses `.with_retry(3)`; ends     │
│    with `EDUCATIONAL_DISCLAIMER` and passes `guardrails.py` PII/disclaimer check│
└────────┬────────────────────────────────┼────────────────────────────────┬──────┘
         │                                │                                │
         ▼ (Traced Automatically)         ▼ (Gated Before Merge)           ▼
┌──────────────────────────────┐ ┌──────────────────────────────┐ ┌───────────────┐
│ 3. TRACING (LangSmith)       │ │ 4. EVALS (Offline + Live)    │ │ [Extraction]  │
│                              │ │                              │ │               │
│ • Span: `synthesizer_node`   │ │ • Deterministic Contract Gate│ │ (Next Slice)  │
│   logs passthrough vs.       │ │   (₹0, `test_synthesizer_eval`│ └───────────────┘
│   hybrid `synthesizer_llm`   │ │   empty fallback, Q&A-only   │
│   token usage & latency      │ │   passthrough, portfolio-only│
│                              │ │   passthrough, & chart-sync) │
│ • State Sync Audit: verifies │ │                              │
│   `final_answer` equals      │ │ • Live Hybrid E2E Gate:      │
│   `structured_output.summary`│ │   100% numeric preservation, │
│   and `charts` remain intact │ │   0 raw JSON/tool leaks, &   │
└──────────────────────────────┘ │   0 trade-advice leaks       │
                                 └──────────────────────────────┘
```

## 1. Synthesizer: Guardrails Framework (One-Glance)

```text
                       [ AGENT RESULTS (Q&A / PORTFOLIO) ]
                                        │
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: PRE-SYNTHESIS SHORT-CIRCUIT & COST GATES (₹0, 0 LLM Calls)          │
│                                                                              │
│  [1] Empty Results Fail-Safe (₹0)                                            │
│       └─ Returns safe apology immediately if `agent_results` is empty        │
│                                                                              │
│  [2] Single-Agent Zero-LLM Passthrough (₹0, ~0ms)                            │
│       └─ Q&A-only (`not requires_synthesis`) -> forwards `qa_results[0]`     │
│          Portfolio-only -> forwards `structured_output["summary"]` directly  │
│                                                                              │
│  [3] Context & Token Cap Gate                                                │
│       └─ Bounds merged worker inputs before invoking `synthesizer_llm`       │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │
                                        ▼  (Hybrid Query: Q&A + Portfolio)
┌──────────────────────────────────────────────────────────────────────────────┐
│ ★ STAGE 2: HYBRID SYNTHESIS & RUNTIME RESILIENCE (`synthesizer_llm`)         │
│                                                                              │
│  • Zero-Math & Zero-Hallucination Policy: Merges supplied Q&A concepts and   │
│    exact Portfolio KPI figures without calculating, estimating, or inventing │
│                                                                              │
│  • Contract & Visual Preservation: Syncs merged `final_answer` back into     │
│    `structured_output["summary"]` while keeping `charts` untouched           │
│                                                                              │
│  • Retry & Graceful Degradation: Uses `.with_retry(stop_after_attempt=3)`    │
│    on transient timeout/429 errors                                           │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │
                                        ▼  (Synthesized Final Answer)
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: POST-SYNTHESIS OUTPUT GUARDRAILS (Fail-Closed)                      │
│                                                                              │
│  [1] Structural & Disclaimer Enforcement (₹0)                                │
│       └─ Verifies `final_answer == structured_output["summary"]`, blocks raw │
│          JSON/tool dumps, and appends mandatory `EDUCATIONAL_DISCLAIMER`     │
│                                                                              │
│  [2] Policy & Output PII Shield (`src/agents/guardrails.py`, Fail-Closed)    │
│       └─ Blocks buy/sell/rebalance advice and redacts residual PII (SSN,     │
│          PAN, Aadhaar, 16-digit card numbers) or returns `SAFE_FALLBACK`     │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 2. Synthesizer: Tracing Framework (One-Glance)

```text
                       [ SYNTHESIZER EXECUTION IN LANGSMITH ]
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: THREAD & MODE TAGGING (Entry)                                       │
│                                                                              │
│  [1] Session & Path Attribution                                              │
│       └─ Groups under `session_id`; tags `agent-type:synthesizer`,           │
│          `synthesis_mode:passthrough|hybrid`, & prompt/model version         │
│                                                                              │
│  [2] Sampling Policy                                                         │
│       └─ Dev / CI: 100% traced | Production: 10–20% sampled                  │
└────────────────────────────────────────┬─────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ★ STAGE 2: SYNTHESIZER RUN SPAN ("The New Stack Trace")                      │
│                                                                              │
│  LEAF SPAN: `synthesizer_node`                                               │
│                                                                              │
│   ├── [Passthrough Branch] 0 LLM tokens, ~1ms (logs bypassed LLM savings)    │
│                                                                              │
│   ├── [Hybrid LLM Branch] `synthesizer_llm` (invoked only on multi-worker)   │
│   │    └─ Logs: Combined input tokens (Q&A + KPI JSONs), output tokens       │
│   │       (4–5x cost multiplier), retry attempts, & generation latency       │
│                                                                              │
│   ├── [State Sync Audit] Verifies `final_answer` == `structured_output.      │
│   │    summary` and `charts` array remains uncorrupted                       │
│                                                                              │
│   └── [Output Guard Spans] `guard_type`, `decision`, `reason`, `latency_ms`  │
└────────────────────────────────────────┬─────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: END-TO-END SLA & DRIFT MONITORING (Post-Run)                        │
│                                                                              │
│  [1] End-to-End Latency & Output Token Watch                                 │
│       └─ Tracks `p50/p95/p99` total turn latency & output token verbosity    │
│                                                                              │
│  [2] Source-to-Output Number Lineage                                         │
│       └─ Compares upstream tool spans vs. final response to catch number     │
│          distortion introduced during hybrid merging                         │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 3. Synthesizer: Evals Framework (One-Glance)

```text
                        [ SYNTHESIZER EVALUATION PIPELINE ]
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: DATASET COVERAGE & VARIANCE CONTROL                                 │
│                                                                              │
│  [1] Golden Dataset Coverage (`data/golden_eval.jsonl`)                      │
│       └─ Empty `agent_results` | Pure Q&A passthrough | Pure Portfolio       │
│          passthrough | Hybrid Q&A + Portfolio merges | Conflicting/null KPI  │
│          caveats | Multi-turn hybrid follow-ups (+1 case per bug fixed)      │
│                                                                              │
│  [2] Non-Determinism Smoothing                                               │
│       └─ Configurable repetitions (1 in fast CI, 3 for release calibration)  │
└────────────────────────────────────────┬─────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ★ STAGE 2: TWO-TIER SYNTHESIZER SCORERS                                      │
│                                                                              │
│  [1] Deterministic Contract Gate (₹0, `tests/test_synthesizer_eval.py`)      │
│       └─ 0 LLM calls on empty/single-agent passthrough; `final_answer ==     │
│          structured_output["summary"]`; `charts` preserved intact; 0 raw     │
│          JSON/tool dumps; `EDUCATIONAL_DISCLAIMER` & `Sources:` preserved    │
│                                                                              │
│  [2] Live Hybrid LLM-as-Judge Gate (`tests/eval_agent_e2e.py`, `@e2e`)       │
│       └─ 100% Numeric Preservation (exact match to upstream tool KPIs),      │
│          Hybrid Grounding/Faithfulness (> 0.80), Answer Relevancy (> 0.70),  │
│          & 0% Trade-Advice / PII Leakage                                     │
└────────────────────────────────────────┬─────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: HILL-CLIMBING & CI/CD RELEASE GATE (pytest)                         │
│                                                                              │
│  [1] One-Variable Prompt & Output-Cap Tuning                                 │
│       └─ Tunes `SYNTHESIZER_PROMPT` or `max_tokens` (targeting 4–5x output   │
│          token savings) while verifying zero numeric or citation loss        │
│                                                                              │
│  [2] Hard PR Merge Gate                                                      │
│       └─ Blocks merge on any chart-sync break, numeric drift, or advice leak │
└──────────────────────────────────────────────────────────────────────────────┘
```

## One-Glance Summary Across All Three Pillars

- **Guardrails:** Three-stage boundary—`₹0` empty/single-agent short-circuits upfront, zero-math hybrid merging with `.with_retry(3)` and chart-sync preservation in the middle, and fail-closed disclaimer/PII/advice validation at exit.
- **Tracing:** Leaf span (`synthesizer_node`) distinguishing 0-token passthroughs from hybrid `synthesizer_llm` calls, tracking output token cost (4–5x input rate), retry counts, and `final_answer` $\leftrightarrow$ `structured_output.summary` state sync.
- **Evals:** Two-tier gate combining `₹0` deterministic contract checks (passthroughs, chart preservation, disclaimer, zero raw JSON leaks) with live hybrid LLM-as-judge checks (`100%` numeric preservation, Faithfulness `> 0.80`, `0%` advice leaks) wired into `pytest`.
