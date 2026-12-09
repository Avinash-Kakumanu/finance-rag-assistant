# LLMOps & AgentOps Principles

Standing rules for runtime guardrails, caching, observability, and evaluation gates.

1. Boundary-only runtime wrappers  
   Keep guardrails and caching in `src/agents/guardrails.py` and invoke them from `src/agents/main.py`. Never embed guardrail or cache logic inside `nodes.py`, `graph.py`, `state.py`, `tools.py`, or `portfolio_tools.py`.

2. Pre-graph input guard  
   Block empty/oversized inputs, prompt-injection overrides, and raw PII before calling `finance_graph`. Allow educational buy/sell/rebalance queries through so `ORCHESTRATOR_PROMPT` routes them to `portfolio_agent` for educational-only diagnostics. Return a generic safe fallback without revealing which rule fired, and log only hashed query identifiers (never raw PII).

3. Post-graph output guard  
   Fail-closed if raw PII leaks in model output, and ensure the standard educational disclaimer is present on non-empty responses.

4. Response caching & trace metadata  
   Cache validated responses to avoid redundant LLM calls on identical scoped queries, and attach session, guardrail, cache, and version metadata to LangSmith traces.

5. Two-tier evaluation gate  
   Maintain single-turn and multi-turn golden test cases in `data/golden_eval.jsonl`, keep offline unit and circuit-breaker tests fast (`-m "not e2e"`), and gate live E2E evaluations (`tests/eval_agent_e2e.py`, marked `@pytest.mark.e2e`) with zero guardrail leaks.

6. Q&A specialist grounding & evaluation gate  
   Keep `qa_agent` free of duplicate input-guardrail or cache wrappers. Validate Q&A outputs deterministically for a valid `Sources:` line (matching `rag_search` chunk metadata or `Sources: None (not covered in local knowledge base)` when empty), explicit `rag_search` retrieval-error strings, `qa_agent` `GraphRecursionError` fallback handling, and educational disclaimer compliance, and gate live Q&A evaluation cases on faithfulness and answer relevancy without hallucinated citations.

7. Portfolio specialist contract & numeric fidelity gate  
   Keep `portfolio_agent` free of duplicate input-guardrail or cache wrappers. Verify deterministically that missing `portfolio_id` requests short-circuit with an upload prompt (`requires_synthesis=False`), `GraphRecursionError` recovers via `finalize_portfolio_node` with an error status payload, `submit_portfolio_analysis` enforces `PortfolioAnalysisOutput` (`max_length=3` charts, valid `chart_type` and `unit`), and live E2E portfolio responses maintain 100% numeric fidelity to `portfolio_tools` outputs with zero buy/sell/rebalance advice.

8. Synthesizer contract, chart-sync & hybrid fidelity gate  
   Keep `synthesizer_node` free of duplicate guardrail wrappers. Verify deterministically that empty `agent_results` return the safe apology with 0 LLM calls, single-agent Q&A (`requires_synthesis=False`) and Portfolio (`structured_output["summary"]`) branches pass through with 0 LLM calls, hybrid runs synchronize `final_answer` into `structured_output["summary"]` while preserving `charts` intact, and live hybrid E2E runs preserve 100% of specialist numbers without leaking raw JSON keys, internal tool names, or trade advice.

<a id="rule-9-statement-extraction"></a>
9. Statement extraction contract, HITL & anti-hallucination gate  
   Keep `portfolio_extraction.py` free of duplicate orchestration or guardrail wrappers. Verify deterministically without duplicating `tests/test_portfolio_extraction.py` that canonical 7-column CSVs take the zero-LLM fast path, non-canonical CSVs strip `Total`/`Subtotal` rows and treat untrusted cell text safely without mutating `_PORTFOLIOS` during draft review, `save_verified_holdings` rejects missing `buy_price_or_rate` or non-finite values, and live broker CSV E2E mapping achieves 100% row extraction with 0 invented purchase dates and 0 `current_value` substitutions as cost.

## Related operational frameworks

- [Orchestrator framework](orchestrator-framework.md)
- [Q&A Specialist framework](qa-agent-framework.md)
- [Portfolio Specialist framework](portfolio-agent-framework.md)
- [Synthesizer framework](synthesizer-framework.md)
- [Statement Extraction framework](portfolio-extraction-framework.md)