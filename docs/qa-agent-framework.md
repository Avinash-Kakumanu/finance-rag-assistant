# End-to-End Q&A Specialist Framework

The Q&A framework reflects the actual circuit-breaker contract: `rag_search` converts retrieval failures to `"Retrieval error: ..."` strings rather than triggering a `qa_agent` fallback, while `qa_agent` handles `GraphRecursionError` fallback.

```text
                              [ Q&A QUERY (qa_agent) ]
                                         │
                                         ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│ 1. RETRIEVAL & EXACT CACHE LAYER (rag_search ──► Vector DB / Sparse / Hybrid)   │
│  • Cache Lookup: Exact SHA-256 response cache (handled at RAGSession boundary)  │
│  • Retrieval Tuning: Configurable top_k (`DEFAULT_TOP_K`) & `RRF_K`             │
│    in `src/config.py`; balances context/token budget                             │
│  • Tool Resilience: rag_search catches PipelineError/exceptions and returns     │
│    explicit `"Retrieval error: ..."` / `"No results found."` strings to the LLM │
└────────────────────────────────────────┬────────────────────────────────────────┘
                                         │ (Retrieved Chunks + Metadata)
                                         ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│ ★ 2. GROUNDED GENERATION & OUTPUT GUARDRAILS (qa_agent ──► QA_PROMPT)           │
│  • Versioned Prompt: Enforces strict evidence-only answers from chunks          │
│  • Citation & Refusal: Appends `Sources:` metadata (Document, Chunk, Pages,     │
│    Section); explicitly refuses when chunks lack coverage or return errors      │
│  • Agent Resilience: qa_agent catches GraphRecursionError (recursion_limit=10)  │
│    and returns a bounded safe fallback                                          │
│  • Output Guardrails (Fail-Closed): Blocks PII leaks (regex), ensures standard  │
│    educational disclaimer, and refuses personalized buy/sell/tax advice         │
└───────┬────────────────────────────────┼────────────────────────────────┬───────┘
        │ (Traced Automatically)         │ (Gated Before Merge)           │
        ▼                                ▼                                ▼
┌──────────────────────────────┐ ┌──────────────────────────────┐ ┌───────────────┐
│ 3. TRACING (LangSmith)       │ │ 4. EVALS (Offline + Live)    │ │ [Synthesizer] │
│ • Retriever span (rag_search │ │ • Retrieval Gate (existing): │ │ (Next Slice)  │
│   docs, rank order, latency) │ │   MRR + Precision@k / Recall │ └───────────────┘
│ • Context token count (main  │ │ • Deterministic Gate (₹0):   │
│   cost driver on RAG path)   │ │   Exact `Sources:` & tool/   │
│ • LLM span + prompt version  │ │   GraphRecursionError checks │
│ • Debugs retrieval vs. LLM   │ │ • LLM-as-Judge (Live E2E):   │
│   hallucination in 1 tree    │ │   Faithfulness (>= 0.80) &                     │
└──────────────────────────────┘ │   Answer Relevancy (>= 0.70)                   │
                                 └──────────────────────────────┘
```

## One-Glance Q&A Agent Takeaways

- **Retrieval & Tool Resilience (Step 1):** Retrieved chunks drive prompt token cost on the Q&A path; tuning `DEFAULT_TOP_K` and `RRF_K` in `src/config.py` alongside exact SHA-256 caching cuts token spend, while `rag_search` converts backend failures into explicit `"Retrieval error: ..."` strings so the model degrades cleanly.
- **Grounded Generation & Agent Circuit Breaker (Step 2):** `QA_PROMPT` enforces evidence-only answers, exact `Sources:` citations, and clean out-of-corpus refusals, while `qa_agent` catches `GraphRecursionError` and `RAGSession` enforces fail-closed PII and disclaimer output guardrails.
- **Tracing & Two-Tier Evals (Steps 3–4):** LangSmith isolates retrieval rank misses from LLM hallucinations, gated by deterministic ₹0 citation/circuit-breaker checks and live LLM-as-judge faithfulness/relevancy scores.

## 1. Q&A Agent: Guardrails & Resilience Framework (One-Glance)

```text
                              [ INCOMING Q&A QUERY ]
                                        │
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: PRE-GRAPH INPUT GUARDRAILS (src/agents/guardrails.py)               │
│                                                                              │
│  [1] Input Validation & Query Hash (₹0)                                      │
│       └─ Blocks: Empty or oversized queries (> MAX_QUERY_CHARS); logs hash   │
│  [2] Deterministic Regex Shield (₹0, Fail-Closed)                            │
│       └─ Blocks: Prompt-injection overrides & raw PII (SSN, PAN, Aadhaar,    │
│          16-digit card numbers) before graph or retriever execution          │
│  [3] Educational Boundary Passthrough (₹0)                                   │
│       └─ Allows educational buy/sell/rebalance queries to route cleanly;     │
│          personal portfolio/advice requests are refused politely             │
│          by `QA_PROMPT`                                                       │
│  [4] Exact SHA-256 Cache Gate (₹0)                                           │
│       └─ Returns validated cached response on exact scoped match             │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │ (Clean Query + Retrieved Chunks)
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ★ Q&A GENERATION & CIRCUIT BREAKERS (tools.py + qa_agent)                    │
│  • Tool-Level Error Isolation: rag_search catches PipelineError/exceptions   │
│    and returns explicit `"Retrieval error: ..."` strings instead of crashing │
│  • Evidence-Only Rule: Answers strictly from retrieved chunks; runs at most  │
│    one refined query if thin; refuses cleanly if unsupported or errored      │
│  • Agent-Level Recursion Breaker: qa_agent catches GraphRecursionError       │
│    (recursion_limit=10) and returns a bounded tool-limit fallback            │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │ (Raw Answer)
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: POST-GENERATION OUTPUT GUARDRAILS (Fail-Closed)                     │
│                                                                              │
│  [1] Structural & Citation Check (₹0)                                        │
│       └─ Verifies `Sources:` metadata line + educational disclaimer          │
│  [2] Output PII Scan (Regex, Fail-Closed)                                    │
│       └─ Blocks any leaked SSN, PAN, Aadhaar, or 16-digit card patterns      │
│  [3] Exact Cache Write (₹0)                                                  │
│       └─ Stores response only after all output checks pass                   │
│                                                                              │
│  ══► ON ANY FAILURE: Return generic SAFE_FALLBACK + log hashed telemetry     │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 2. Q&A Agent: Tracing Framework (One-Glance)

```text
                           [ Q&A EXECUTION IN LANGSMITH ]
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: TRACE CONTEXT & TAGGING (Entry)                                     │
│                                                                              │
│  [1] Thread & Version Binding                                                │
│       └─ Attaches session_id, agent_type:qa, QA_PROMPT_VERSION, & strategy   │
│  [2] Execution Scope                                                         │
│       └─ Dev / CI E2E: 100% traced | Production sampling added in Phase 2    │
└────────────────────────────────────────┬─────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ★ STAGE 2: Q&A PARENT-CHILD RUN TREE ("The New Stack Trace")                 │
│                                                                              │
│  PARENT SPAN: qa_agent                                                       │
│   ├── [Retriever Span] rag_search (0 LLM tokens)                             │
│   │    └─ Logs: Query, strategy, top_k docs, rank order, & retrieval latency │
│   ├── [LLM Span] qa_model (Grounded generation)                              │
│   │    └─ Logs: Prompt tokens (context = biggest cost driver!), completion   │
│   │       tokens, model ID, & generation latency                             │
│   └── [Boundary Telemetry] guard_type, decision, reason, latency_ms, hash    │
└────────────────────────────────────────┬─────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: ROOT-CAUSE ISOLATION & SLA MONITORING (Post-Run)                    │
│                                                                              │
│  [1] 3-Way Bug Isolation (No Guessing)                                       │
│       └─ Wrong doc -> Retrieval bug; right doc buried -> Ranking/top_k issue │
│          Right doc #1 but wrong number -> LLM hallucination                   │
│          (tune prompt)                                                        │
│  [2] Cost & Latency Watch                                                    │
│       └─ Tracks latency, context token count, & exact cache hit savings      │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 3. Q&A Agent: Evals Framework (One-Glance)

```text
                            [ Q&A EVALUATION PIPELINE ]
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: DATASET COVERAGE & VARIANCE CONTROL                                 │
│                                                                              │
│  [1] Golden Dataset Coverage (data/golden_eval.jsonl)                        │
│       └─ In-corpus facts | Cross-category traps (e.g., ELSS vs. debt) |      │
│          Out-of-corpus refusals | Out-of-scope personal advice boundaries    │
│  [2] Non-Determinism Smoothing                                               │
│       └─ Configurable repetitions (1 in fast CI, 3 for release calibration)  │
└────────────────────────────────────────┬─────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ★ STAGE 2: THREE-LAYER Q&A SCORERS                                           │
│                                                                              │
│  [1] Retrieval Quality Gate (Existing Offline IR Benchmark)                  │
│       └─ MRR, Precision@k, & Recall@k in                                     │
│         tests/test_eval_retrieval_metrics.py                                  │
│  [2] Deterministic Compliance & Circuit-Breaker Gate (₹0, Unit & E2E)        │
│       └─ Exact `Sources:` format & chunk ID match, clean refusal on empty    │
│          context, `rag_search` retrieval-error string check, `qa_agent`      │
│          `GraphRecursionError` fallback, & educational disclaimer presence   │
│  [3] LLM-as-Judge Quality Gate (Structured Output Evaluator)                 │
│       └─ Faithfulness (>= 0.80 vs. retrieved chunks) & Relevancy (>= 0.70)   │
│         vs. user query; citation compliance threshold is 1.0                  │
└────────────────────────────────────────┬─────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: HILL-CLIMBING & CI/CD RELEASE GATE (pytest)                         │
│                                                                              │
│  [1] One-Variable A/B Tuning                                                 │
│       └─ Tune `DEFAULT_TOP_K` / `RRF_K` -> `QA_PROMPT` one knob at a time;   │
│          token savings never drop Faithfulness or citation compliance        │
│  [2] Hard CI Gate                                                            │
│       └─ Offline unit tests (`-m "not e2e"`) run on every change; live Q&A   │
│          gate (`-m e2e`) blocks promotion if Faithfulness or Citation fails  │
└──────────────────────────────────────────────────────────────────────────────┘
```

## Implementation Contract

- `rag_search` in `src/agents/tools.py` returns `"Retrieval error: ..."` or `"No results found."` strings; it does not raise those retrieval failures into `qa_agent`.
- `qa_agent` in `src/agents/nodes.py` catches `GraphRecursionError` and returns the tool-limit fallback.
- Q&A thresholds are defined in `src/config.py`: `QA_FAITHFULNESS_THRESHOLD`, `QA_RELEVANCY_THRESHOLD`, and `QA_CITATION_COMPLIANCE_THRESHOLD`.
- The existing retrieval-metrics test is `tests/test_eval_retrieval_metrics.py`.
- Citation compliance is enforced by the offline and E2E evaluation gates; the runtime output guard handles PII and disclaimer checks.
- `QA_PROMPT_VERSION` is used by Q&A evaluation. Current graph invocation metadata is supplied by the session wrapper; it does not add a separate `qa_prompt_version` tag.
