import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from langgraph.checkpoint.memory import MemorySaver

from src.agents import graph as graph_module


def test_build_graph_compiles_with_expected_nodes_destinations_and_edges():
    checkpointer = MemorySaver()
    compiled_graph = graph_module.build_graph(checkpointer=checkpointer)
    visualization = compiled_graph.get_graph()
    node_names = set(visualization.nodes)
    edge_pairs = {(edge.source, edge.target) for edge in visualization.edges}

    assert {"orchestrator", "qa_agent", "synthesizer"} <= node_names
    assert ("__start__", "orchestrator") in edge_pairs
    assert ("orchestrator", "qa_agent") in edge_pairs
    assert ("qa_agent", "synthesizer") in edge_pairs
    assert ("synthesizer", "__end__") in edge_pairs
    assert compiled_graph is not graph_module.finance_graph
