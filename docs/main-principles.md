# Main Principles

Standing rules for main.py.

1. Single entry point  
   main.py only invokes finance_graph. No agent logic.

2. Thread ID per session  
   Generate one thread_id and pass config={"configurable": {"thread_id": ...}} so the checkpointer keeps history across turns.

3. Invoke shape (no duplicate messages)  
   finance_graph.invoke({"user_query": text}, config).  
   Do not pass orchestrator_messages here. orchestrator_node already appends the HumanMessage.

4. Return final_answer  
   Read result["final_answer"]. Provide a short fallback if missing.

5. No HITL in this slice  
   Do not implement interrupt/resume. It can be added later.

6. CLI supports both modes  
   python main.py → continuous text loop (same thread_id until quit/exit).  
   python main.py --query "..." → single turn and exit.

7. Logging  
   Log session start and each query.

8. Guardrails, cache, and trace metadata  
   Wrap `finance_graph.invoke` with `check_input_guardrails`, exact SHA-256 cache lookup/write, and `validate_output_guardrails` from `src/agents/guardrails.py` (following `docs/llmops-principles.md`), passing `session_id`, `guardrail_status`, `cache_hit`, and `prompt_version` in `config["metadata"]`.

Finish when the file exists with exactly this content.