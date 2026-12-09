# Tools Principles

Standing rules for all tools (starting with the RAG tool).

1. Thin wrapper only  
   The tool calls pipeline.run and returns the result. No new retrieval, ranking, or filtering logic.

2. LLM-facing docstring is required  
   Clear multi-line docstring with purpose, when to use it, and Args section. This is what the model sees on bind_tools.

3. LangChain @tool  
   Must be decorated so it can be bound to the LLM.

4. Always return str  
   Convert RetrievalResult list into readable text inside the tool. Never return raw objects.

5. Log the call  
   logger.info at the start with query, strategy, and top_k.

6. Catch and return error text  
   Catch PipelineError and unexpected exceptions and return a short error string. Do not let exceptions escape the tool.

7. Minimal signature  
   query required; strategy and top_k optional and passed through. No extra parameters.

8. No new dependencies or config  
   Import only from src.pipeline (and RetrievalResult if needed for typing). All defaults stay in config.py.

9. One tool for this slice  
   Only the RAG tool. Nothing else until the next agent is explicitly added.
