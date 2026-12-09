# Prompt Library

| File | Constant | Target Node / Agent | Required Variables |
|---|---|---|---|
| [orchestrator-system.md](./orchestrator-system.md) | `ORCHESTRATOR_SYSTEM_PROMPT` | `orchestrator_node` | None |
| [finance-qa-system.md](./finance-qa-system.md) | `QA_PROMPT` | `qa_agent` (planned name: `finance_qa_agent`) | None |
| [portfolio-analysis-system.md](./portfolio-analysis-system.md) | `PORTFOLIO_PROMPT` | `portfolio_analysis_agent` | None |
| [market-analysis-system.md](./market-analysis-system.md) | `MARKET_PROMPT` | `market_analysis_agent` | None |
| [goal-planning-system.md](./goal-planning-system.md) | `GOAL_PLANNING_PROMPT` | `goal_planning_agent` | None |
| [news-synthesizer-system.md](./news-synthesizer-system.md) | `NEWS_PROMPT` | `news_synthesizer_agent` | None |
| [tax-education-system.md](./tax-education-system.md) | `TAX_PROMPT` | `tax_education_agent` | None |
| [specialist-user-template.md](./specialist-user-template.md) | `SPECIALIST_USER_TEMPLATE` | All specialist agents | `{task_description}`, `{knowledge_level}`, `{risk_tolerance}`, `{user_goals}`, `{user_query}` |
| [synthesizer-prompts.md](./synthesizer-prompts.md) | `SYNTHESIZER_SYSTEM_PROMPT` | `synthesizer_node` | None |
| [synthesizer-prompts.md](./synthesizer-prompts.md) | `SYNTHESIZER_USER_PROMPT` | `synthesizer_node` | `{user_query}`, `{knowledge_level}`, `{risk_tolerance}`, `{results}` |

`AgentName` currently uses `qa_agent`; keep the orchestrator's specialist name aligned with it until the state type is renamed or aliased to `finance_qa_agent`.
