import logging

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.base import BaseCheckpointSaver

from src.agents.nodes import (
    goal_agent,
    market_agent,
    news_agent,
    orchestrator_node,
    portfolio_agent,
    qa_agent,
    synthesizer_node,
    tax_agent,
)
from src.agents.state import MainState

logger = logging.getLogger(__name__)


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    builder = StateGraph(MainState)
    builder.add_node(
        "orchestrator",
        orchestrator_node,
        destinations=("qa_agent", "portfolio_agent", "goal_agent", "tax_agent", "market_agent", "news_agent"),
    )
    builder.add_node(
        "qa_agent",
        qa_agent,
        destinations=("synthesizer",),
    )
    builder.add_node(
        "portfolio_agent",
        portfolio_agent,
        destinations=("synthesizer",),
    )
    builder.add_node("goal_agent", goal_agent, destinations=("synthesizer",))
    builder.add_node("tax_agent", tax_agent, destinations=("synthesizer",))
    builder.add_node("market_agent", market_agent, destinations=("synthesizer",))
    builder.add_node("news_agent", news_agent, destinations=("synthesizer",))
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_edge(START, "orchestrator")
    builder.add_edge("synthesizer", END)

    compiled_graph = builder.compile(
        checkpointer=checkpointer if checkpointer is not None else MemorySaver()
    )
    logger.info("Compiled finance retrieval graph.")
    return compiled_graph


finance_graph = build_graph()
