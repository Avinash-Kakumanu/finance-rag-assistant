# Graph Principles

Standing rules for graph.py.

1. Wire only the three nodes  
   orchestrator, qa_agent, synthesizer. Nothing else.

2. Edges  
   START → orchestrator  
   synthesizer → END  
   Workers reach the synthesizer via the Command(goto="synthesizer") they already return. No extra static edges required.

3. Explicit destinations for Command nodes  
   Because routing is dynamic via Command/Send, register destinations so validation and visualization see the edges:  
   builder.add_node("orchestrator", orchestrator_node, destinations=("qa_agent",))  
   builder.add_node("qa_agent", qa_agent, destinations=("synthesizer",))

4. Compile with checkpointer  
   Use MemorySaver by default so multi-turn works. Pass thread_id at invoke time.

5. build_graph(checkpointer=None)  
   Defaults to MemorySaver() when checkpointer is None. This lets tests inject a fresh checkpointer without touching the global singleton.

6. Module-level singleton  
   finance_graph = build_graph() at import time. Do not rebuild on every call.

7. Logging  
   Log once after successful compile.

8. No new logic  
   graph.py only wires and compiles. All behavior stays in the nodes.

Finish when the file exists with exactly this content.
