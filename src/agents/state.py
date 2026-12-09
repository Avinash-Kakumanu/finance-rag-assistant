from __future__ import annotations

from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.messages import AnyMessage, BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from src.schemas import GoalCompass


def agent_results_reducer(
    current: list[dict] | None,
    update: list[dict] | None,
) -> list[dict]:
    if not update:
        return []
    return (current or []) + update


AgentName = Literal["qa_agent", "portfolio_agent", "goal_agent", "tax_agent", "market_agent", "news_agent"]


class AgentTask(BaseModel):
    agent_name: AgentName
    query: str
    task_description: str


class OrchestratorDecision(BaseModel):
    tasks: list[AgentTask]
    requires_synthesis: bool


class MainState(TypedDict):
    user_query: str
    orchestrator_messages: Annotated[list[AnyMessage], add_messages]
    qa_messages: Annotated[list[AnyMessage], add_messages]
    tasks: list[AgentTask]
    requires_synthesis: bool
    agent_results: Annotated[list[dict], agent_results_reducer]
    final_answer: str
    portfolio_id: NotRequired[str | None]
    portfolio_messages: NotRequired[Annotated[list[BaseMessage], add_messages]]
    user_profile: NotRequired[dict[str, Any] | None]
    goal_messages: NotRequired[Annotated[list[BaseMessage], add_messages]]
    tax_messages: NotRequired[Annotated[list[BaseMessage], add_messages]]
    market_messages: NotRequired[Annotated[list[BaseMessage], add_messages]]
    news_messages: NotRequired[Annotated[list[BaseMessage], add_messages]]


class WorkerInput(TypedDict):
    user_query: str
    task_description: str
    qa_messages: list[AnyMessage]
    portfolio_id: NotRequired[str | None]
    portfolio_messages: NotRequired[list[BaseMessage]]
    user_profile: NotRequired[dict[str, Any] | None]
    goal_messages: NotRequired[list[BaseMessage]]
    tax_messages: NotRequired[list[BaseMessage]]
    market_messages: NotRequired[list[BaseMessage]]
    news_messages: NotRequired[list[BaseMessage]]


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


class ChartPoint(BaseModel):
    label: str
    value: float
    series: str | None = None
    flagged: bool | None = None


class ChartSpec(BaseModel):
    chart_type: Literal["bar", "horizontal_bar", "grouped_bar", "donut", "line"]
    title: str
    unit: Literal["pct", "inr", "count"]
    threshold_value: float | None = None
    threshold_label: str | None = None
    data: list[ChartPoint]
    caption: str


class PortfolioAnalysisOutput(BaseModel):
    output_type: Literal["text", "charts", "mixed"]
    summary: str
    charts: list[ChartSpec] = Field(default_factory=list, max_length=3)


class GoalAnalysisOutput(BaseModel):
    output_type: Literal["text", "charts", "mixed"]
    summary: str
    charts: list[ChartSpec] = Field(default_factory=list, max_length=2)
    active_goal: GoalCompass | None = None


class TaxAnalysisOutput(BaseModel):
    output_type: Literal["text", "charts", "mixed"] = "text"
    summary: str
    charts: list[ChartSpec] = Field(default_factory=list, max_length=2)


class MarketAnalysisOutput(BaseModel):
    output_type: Literal["text", "charts", "mixed"] = "text"
    summary: str
    charts: list[ChartSpec] = Field(default_factory=list, max_length=1)


class NewsAnalysisOutput(BaseModel):
    output_type: Literal["text"] = "text"
    summary: str
    charts: list[ChartSpec] = Field(default_factory=list, max_length=0)
