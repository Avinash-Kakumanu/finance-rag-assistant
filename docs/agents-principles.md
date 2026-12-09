# Agents Layer Principles

Standing rules for all agent components (state, tools, nodes, graph, main).

1. Isolated message histories  
   `orchestrator_messages` and one `*_messages` field per specialist agent.  
   Never mix tool logs into the orchestrator history.

2. Always use `add_messages`  
   Every message list must use `Annotated[list[AnyMessage], add_messages]`.  
   Never plain `operator.add`.

3. Safe agent_results_reducer  
   Empty or None update → return [].  
   Non-empty → (current or []) + update.

4. Flat WorkerInput  
   Only primitive types and lists. No nested Pydantic models.

5. Overwrite fields have no reducer  
   user_query, tasks, requires_synthesis, final_answer simply overwrite each turn.

6. Structured routing  
   AgentTask + OrchestratorDecision with a Literal of agent names.  
   Expand the Literal when adding agents; do not change the model shape.

7. Minimal first slice  
   Only implement agents that exist now. Future agents are added by extending the Literal and adding a new *_messages field.

8. One active component  
   Only the active file + its test may be touched. Everything else stays locked.
