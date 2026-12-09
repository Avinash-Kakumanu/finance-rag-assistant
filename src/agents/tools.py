import logging
import re
from html import escape

from langchain_core.tools import tool

import src.pipeline as pipeline

logger = logging.getLogger(__name__)
_CONTEXT_TAG = re.compile(r"</?untrusted_context\s*>", re.IGNORECASE)


def _untrusted_text(text: str) -> str:
    return _CONTEXT_TAG.sub(lambda match: escape(match.group(), quote=False), text)


@tool
def rag_search(
    query: str,
    strategy: str = "hybrid",
    top_k: int | None = None,
    category: str | None = None,
) -> str:
    """Search the financial knowledge base and return readable evidence.

    Use this tool when an answer needs supporting information from the indexed
    financial documents.

    Args:
        query: The question or phrase to search for.
        strategy: Retrieval strategy; defaults to "hybrid".
        top_k: Optional maximum number of results to return.
        category: Optional document category to restrict the search.
    """
    logger.info(
        "RAG search started: query=%r strategy=%s top_k=%s",
        query,
        strategy,
        top_k,
    )
    try:
        results = (
            pipeline.run(query, strategy, top_k)
            if category is None
            else pipeline.run(query, strategy, top_k, category=category)
        )
        if not results:
            return "No results found."
        return "\n\n".join(
            (
                f"Result {rank}\n"
                f"Document: {result.document_id}\n"
                f"Chunk: {result.chunk_id}\n"
                f"Pages: {result.page_start}-{result.page_end}\n"
                f"Section: {' > '.join(result.section_path)}\n"
                f"Score: {result.score}\n"
                "Text: <untrusted_context>"
                f"{_untrusted_text(result.text)}"
                "</untrusted_context>"
            )
            for rank, result in enumerate(results, start=1)
        )
    except pipeline.PipelineError as error:
        logger.warning("RAG search input error: %s", error)
        return f"Retrieval error: {error}"
    except Exception as error:
        logger.exception("Unexpected RAG search failure.")
        return f"Unexpected retrieval error: {error}"
