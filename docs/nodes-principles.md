# Nodes Principles

Standing rules for nodes.py (orchestrator, qa_agent, synthesizer).

## Architecture
- Three nodes only for this slice: orchestrator_node, qa_agent, synthesizer_node.
- Each specialist worker is a compiled StateGraph(AgentState) with a model node and a tools node controlled by LangGraph conditional edges (should_continue → "tools" or END).
- Tools are bound once at module level (llm.bind_tools) with a tools_by_name lookup dict.
- LLM calls use .with_retry(stop_after_attempt=3). Import the LLM client from the existing project config; do not create a second client.
- Prompt constants (QA_PROMPT) live at module level.

## orchestrator_node(state: MainState) -> Command
- Reads user_query and trimmed orchestrator_messages (trim_messages, max_tokens=4000, strategy="last", include_system=True, start_on="human").
- Calls llm.with_retry(...).with_structured_output(OrchestratorDecision).
- Fallback: on exception or empty tasks, default to a single qa_agent task with requires_synthesis=False.
- Command update: orchestrator_messages=[HumanMessage(content=user_query)], tasks, requires_synthesis, agent_results=[] (reset).
- goto: Send() list that includes user_query, task_description, and trimmed qa_messages inside the payload.

## qa_agent subgraph and node
- qa_model invokes llm.bind_tools([rag_search]).with_retry(...).
- Router checks invalid_tool_calls first (returns error ToolMessage and loops back), then tool_calls → "tools", else END.
- qa_tools wraps tool.invoke in try/except and returns ToolMessage.
- Subgraph is invoked with recursion_limit=10 inside try/except GraphRecursionError (fallback message on limit).
- qa_agent builds input as [SystemMessage(QA_PROMPT), *qa_messages, HumanMessage(...)].
- Returns Command that updates qa_messages with Human+AI pair and agent_results with one dict, then goto="synthesizer".

## synthesizer_node(state: MainState) -> dict
- If no agent_results: return fallback apology.
- If not requires_synthesis and exactly one result: pass-through (no LLM call).
- Otherwise: LLM merge of all results.
- Always writes both final_answer and orchestrator_messages=[AIMessage(content=final_text)].

## General
- Log at the start of each node.
- Use only fields already defined in MainState / WorkerInput / AgentState.
- No other nodes or helpers beyond what is listed above.

Finish when the file exists with exactly this content.
