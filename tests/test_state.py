from src.agents.state import (
    AgentTask,
    OrchestratorDecision,
    agent_results_reducer,
)


def test_agent_results_reducer_clears_on_empty_update():
    assert agent_results_reducer([{"answer": "old"}], []) == []
    assert agent_results_reducer([{"answer": "old"}], None) == []
    assert agent_results_reducer(None, None) == []


def test_agent_results_reducer_appends_nonempty_update():
    current = [{"answer": "first"}]
    update = [{"answer": "second"}]

    assert agent_results_reducer(current, update) == [
        {"answer": "first"},
        {"answer": "second"},
    ]


def test_agent_task_and_orchestrator_decision_accept_valid_data():
    task = AgentTask(
        agent_name="qa_agent",
        query="What is a bond?",
        task_description="Find information about bonds.",
    )
    decision = OrchestratorDecision(tasks=[task], requires_synthesis=True)

    assert decision.tasks == [task]
    assert decision.requires_synthesis is True
