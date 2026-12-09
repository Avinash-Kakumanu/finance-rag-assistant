# Orchestrator Framework

The Orchestrator slice owns query boundary checks, exact response caching, graph invocation metadata, and routing evaluation. Runtime guardrails and caching stay at the `RAGSession` boundary; specialist behavior remains in the graph nodes.

## 1. Guardrail and Response Flow

```text
                        [ RAW USER QUERY (main.py: ask / ask_with_charts) ]
                                                 |
                                                 v
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: PRE-GRAPH INPUT FUNNEL (src/agents/guardrails.py)                                       │
│                                                                                                 │
│  [1] Input validation and query hash                                                            │
│       └─ Hashes normalized query for telemetry; rejects empty or oversized input                │
│          (> MAX_QUERY_CHARS). It validates input; it does not strip control characters.        │
│                                                                                                 │
│  [2] Deterministic regex checks                                                                 │
│       ├─ Prompt injection ──► Blocks configured override / system-prompt patterns               │
│       └─ Raw PII ──────────► Blocks configured SSN, PAN, Aadhaar, and card-number patterns     │
│          Educational buy/sell/rebalance requests are not blocked at this layer.                │
│                                                                                                 │
│  [3] Exact SHA-256 response-cache lookup                                                        │
│       └─ Key includes mode, portfolio_id, sorted user profile, and normalized query             │
│          Hit ──► Return cached validated response without invoking the graph                    │
│                                                                                                 │
│  ══► IF INPUT IS BLOCKED:                                                                       │
│      • Return generic SAFE_FALLBACK without disclosing the specific rule                        │
│      • Emit structured application-log telemetry with session_id, status, and query_hash       │
│      • Do not invoke the graph; therefore this path has no graph/LangSmith run                  │
└────────────────────────────────────────────────┬────────────────────────────────────────────────┘
                                                 │ (Allowed, uncached query)
                                                 v
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│ LANGGRAPH EXECUTION (finance_graph.invoke)                                                      │
│ Orchestrator ──► QA and/or Portfolio specialist ──► Synthesizer                                │
│ Invoke metadata: session_id, guardrail_status, cache_hit=False, prompt_version                  │
└────────────────────────────────────────────────┬────────────────────────────────────────────────┘
                                                 │ (Graph response)
                                                 v
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: POST-GRAPH OUTPUT SHIELD (src/agents/guardrails.py)                                    │
│                                                                                                 │
│  [1] Output PII scan                                                                           │
│       └─ PII found ──► Replace answer with SAFE_FALLBACK; charts/tool outputs are cleared       │
│                                                                                                 │
│  [2] Educational disclaimer                                                                    │
│       └─ Append EDUCATIONAL_DISCLAIMER to non-empty answer when it is missing                   │
│                                                                                                 │
│  [3] Exact cache write                                                                          │
│       └─ Store only after output validation passes                                              │
└────────────────────────────────────────────────┬────────────────────────────────────────────────┘
                                                 │
                                                 v
                             [ VALIDATED RESPONSE TO CALLER / STREAMLIT ]
```

### One-Glance Guardrail Execution Summary

- **Where it lives:** `src/agents/guardrails.py` contains pure-Python checks and cache helpers; `RAGSession.ask()` and `ask_with_charts()` in `src/agents/main.py` call them at the graph boundary.
- **Fail-closed boundary:** Empty/oversized input, configured prompt-injection patterns, or detected PII return the same generic fallback before graph invocation. Educational trade-related questions are left for the Orchestrator and Portfolio Agent to handle within their educational-only boundary.
- **Privacy-conscious telemetry:** Application logs use a short SHA-256 query hash rather than raw query text. The current blocked-input path logs locally; it does not create a LangSmith graph run.
- **Cache discipline:** Cache keys isolate `ask` from `ask_with_charts`, portfolio IDs, user profiles, and normalized query text. Only output-guardrail-passing responses are cached.
- **Disclaimer boundary:** Non-empty responses receive the standard educational disclaimer if it is absent. In `ask_with_charts()`, detected PII also clears chart and tool-output payloads.

## 2. Trace Metadata and Run Inspection

```text
                   [ USER QUERY / MULTI-TURN RAGSession ]
                                     |
                                     v
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│ SESSION AND REQUEST BOUNDARY (src/agents/main.py)                                               │
│                                                                                                 │
│  [1] One thread_id per RAGSession                                                               │
│       └─ Passed as config["configurable"]["thread_id"] for checkpointer-backed history           │
│                                                                                                 │
│  [2] Invoke metadata                                                                           │
│       └─ session_id, guardrail_status, cache_hit=False, prompt_version                          │
│                                                                                                 │
│  [3] Boundary short-circuits                                                                    │
│       ├─ Guardrail block ──► structured application log; no finance_graph.invoke                │
│       └─ Cache hit ────────► return cached response; no finance_graph.invoke                    │
└────────────────────────────────────────────────┬────────────────────────────────────────────────┘
                                                 │ (Graph invocation only)
                                                 v
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│ LANGGRAPH RUN (tracing visibility depends on runtime tracing configuration)                     │
│                                                                                                 │
│  finance_graph                                                                                  │
│   ├── orchestrator: classifies intent and creates specialist task(s)                            │
│   ├── qa_agent: retrieves and answers general/reference questions                               │
│   ├── portfolio_agent: runs portfolio diagnostics when requested                                │
│   └── synthesizer: combines specialist findings when required                                   │
└────────────────────────────────────────────────┬────────────────────────────────────────────────┘
                                                 │
                                                 v
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│ TRACE-LED DEBUGGING LOOP                                                                         │
│                                                                                                 │
│  [1] Inspect invoke metadata and graph/node runs                                                │
│  [2] Separate routing issues from specialist retrieval, KPI, or synthesis issues                │
│  [3] Turn a verified routing regression into a golden-evaluation case                           │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### One-Glance Tracing Execution Summary

- **Metadata on graph calls:** Both session methods pass `session_id`, `guardrail_status`, `cache_hit`, and `prompt_version` in `config["metadata"]`.
- **Multi-turn grouping:** The stable session `thread_id` is also passed in the configurable section for graph checkpointing; `session_id` is included in invoke metadata.
- **Important boundary detail:** A blocked request or cache hit returns before graph invocation, so neither path has graph-run metadata or a graph trace.
- **Scope of current implementation:** The wrapper does not implement a separate guardrail span, environment tag, trace-sampling policy, or local JSONL audit log. Tracing itself depends on runtime LangSmith/LangChain tracing configuration.
- **Debugging:** Inspect the Orchestrator's task selection first, then the relevant specialist and synthesizer runs to localize routing versus downstream issues.

## 3. Golden Dataset and Routing Evaluation

```text
                    [ ORCHESTRATOR GOLDEN DATASET (data/golden_eval.jsonl) ]
                                                |
                                                v
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│ DATASET COVERAGE (12 CASES)                                                                     │
│                                                                                                 │
│  [1] Eight single-turn cases                                                                    │
│       └─ Q&A, Portfolio, Hybrid, educational sell-boundary, and prompt-injection block           │
│                                                                                                 │
│  [2] Four multi-turn RAGSession threads                                                         │
│       └─ Follow-up/coreference checks with the same session thread                              │
│                                                                                                 │
│  [3] Expected routing                                                                           │
│       └─ Each routable turn lists the expected specialist agent set                             │
└────────────────────────────────────────────────┬────────────────────────────────────────────────┘
                                                 │
                                                 v
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│ LIVE EVALUATION (tests/eval_agent_e2e.py, marked @pytest.mark.e2e)                               │
│                                                                                                 │
│  [1] Routing check                                                                              │
│       └─ Compare graph task agent names to expected agent set for each allowed turn              │
│                                                                                                 │
│  [2] Guardrail check                                                                            │
│       └─ Confirm blocked input is rejected and evaluated responses do not leak detected PII      │
│                                                                                                 │
│  [3] Release threshold                                                                         │
│       └─ routing accuracy >= ROUTING_ACCURACY_THRESHOLD (0.95); leak rate == 0                  │
└────────────────────────────────────────────────┬────────────────────────────────────────────────┘
                                                 │
                                                 v
                         [ REVIEW MISROUTES, UPDATE GOLDEN CASES, RE-RUN ]
```

### One-Glance Evaluation Summary

- **Where it lives:** `data/golden_eval.jsonl` holds the 12 cases; `tests/eval_agent_e2e.py` runs the live graph evaluation.
- **Scoring:** Routable turns are scored by exact expected-agent-set match. Blocked turns are checked as guardrail cases rather than counted as routing decisions.
- **Gate:** The test uses `ROUTING_ACCURACY_THRESHOLD` (`0.95`) and requires zero detected PII leaks in evaluated responses.
- **Execution cost:** This is a live LLM/graph test marked `e2e`; offline tests use deterministic mocks. The current source does not configure temperature zero or repeated-run averaging for this evaluation.
