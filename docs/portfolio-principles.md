# Portfolio Principles

Standing rules for the portfolio data, tools, agent state, investigation trace, and user-facing output.

0. Purpose & Pain Points
   Target audience: first-time DIY retail investors in India (1–3 years) holding 3–10 products across apps, without a consolidated risk view.

   Three pain points the agent must surface:
   1. Hidden concentration & same-category overlap (illusion of diversification)
   2. Misleading absolute returns (especially for SIPs) vs true annualised returns
   3. Mismatch between equity exposure and stated horizon / risk comfort

   KPI → pain point mapping (high level):
   - Concentration / overlap: get_single_holding_weight, get_sector_concentration, get_mf_category_overlap, get_asset_allocation
   - Return clarity: get_absolute_gain_loss, get_absolute_return_pct, get_cagr, get_xirr
   - Alignment: get_horizon_alignment, get_risk_comfort_alignment
   - Foundation: get_total_invested, get_current_value

   The explainer must translate tool results into plain-English observations that address these pains. Educational only.

1. Data contract  
   `HoldingItem` has exactly seven required columns: `asset_type`, `identifier`, `category_or_sector`, `units`, `buy_price_or_rate`, `buy_date`, and `current_value`.  
   Tool inputs use typed schemas: `BaseSliceInput`, `GroupableSliceInput`, `HoldingConcentrationInput`, `SectorConcentrationInput`, and `AlignmentInput`.  
   `UserProfile` contains `horizon_years`, `risk_profile`, and `audience_level`. `PortfolioReport` contains `kpi_outputs` and `chart_payloads`.

2. Extraction boundary  
   CSV/PDF input is extracted and validated into seven-column `HoldingItem` JSON before portfolio analysis.  
   Store holdings in runtime memory keyed by `portfolio_id`. State carries only the 36-byte `portfolio_id` pointer; never copy raw holding rows into graph state.  
   File-relevance checks and Pydantic schema validation are mandatory upload gates.

3. Deterministic tools  
   Provide exactly 12 independent deterministic LangChain `@tool` functions: one KPI per tool. Tools use pure Python and make no LLM calls.  
   Every KPI defines whether its denominator is the requested slice or the full portfolio; never silently mix these scopes.  
   Derive `asset_class` consistently as `Equity`, `Debt`, or `Hybrid`.  
   Preserve deterministic edge guards: empty slice → documented empty-slice fallback; holding age under 30 days → XIRR is null; age under 365 days → CAGR is null; concentration thresholds are 20% and 30%; alignment ceilings are 40%, 70%, and 90%.

4. Investigation Trace  
   At subgraph exit, append a pure-Python four-part Investigation Trace to `portfolio_messages`, retaining at most the last 3 runs / 6 messages.  
   Discard raw `AIMessage(tool_calls)` and bulky `ToolMessage` JSON at subgraph exit; do not persist tool transcripts in the trace.  
   Traces are navigation-only: use prior traces to guide which tools to call next, but recompute every reported number from fresh tool results on every run.

5. State impact  
   Make additive changes only to `MainState` and `WorkerInput`: `portfolio_id`, `portfolio_messages`, and `user_profile`.  
   Reuse `AgentState` for the ephemeral ReAct subgraph and set `recursion_limit=6`.  
   Leave existing Orchestrator and Q&A Agent paths unchanged.

6. Guardrails  
   Provide educational, fact-grounded observations only. Never recommend buying, selling, or rebalancing holdings.  
   The orchestrator prompts for an upload when `portfolio_id` is missing, rejects pure buy/sell requests, and passes through hybrid questions that include a valid holding-analysis request.  
   Every final portfolio response includes the mandatory educational disclaimer.
