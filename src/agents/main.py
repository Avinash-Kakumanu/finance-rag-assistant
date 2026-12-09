import argparse
import functools
import logging
import os
from typing import Any
from uuid import uuid4

from langchain_core.messages import RemoveMessage
from langsmith import trace, traceable, tracing_context

from src import config as app_config
from src.agents.guardrails import (
    cache_response,
    check_input_guardrails,
    contains_raw_pii,
    get_cached_response,
    mask_pii,
    query_hash,
    response_cache_key,
    validate_output_guardrails,
)
from src.agents.graph import finance_graph

logger = logging.getLogger(__name__)
FALLBACK_ANSWER = "I couldn't produce an answer."


def _tracing_environment_enabled() -> bool:
    values = (
        os.environ.get("LANGCHAIN_TRACING_V2"),
        os.environ.get("LANGSMITH_TRACING"),
    )
    if any(
        value is not None and value.strip().casefold() in {"false", "0", "no"}
        for value in values
    ):
        return False
    return any(
        value is not None and value.strip().casefold() in {"true", "1", "yes"}
        for value in values
    )


def _is_eval_project() -> bool:
    project = os.environ.get("LANGCHAIN_PROJECT") or os.environ.get("LANGSMITH_PROJECT") or ""
    return project.endswith(app_config.LANGSMITH_EVAL_PROJECT_SUFFIX)


def _should_trace_request(query_hash: str, is_blocked_or_error: bool) -> bool:
    if not _tracing_environment_enabled():
        return False
    if _is_eval_project() or is_blocked_or_error:
        return True
    digest_prefix = int(query_hash[:8], 16)
    return digest_prefix < int(app_config.LANGSMITH_PROD_SAMPLE_RATE * (16**8))


def _trace_sample_rate(is_blocked_or_error: bool) -> float:
    if is_blocked_or_error or _is_eval_project():
        return 1.0
    return app_config.LANGSMITH_PROD_SAMPLE_RATE


def _sampled_traceable(func):
    @functools.wraps(func)
    def wrapper(self, text, *args, **kwargs):
        request_hash = query_hash(text)
        guardrail = check_input_guardrails(text)
        force_trace = not guardrail.allowed
        sampled = _should_trace_request(request_hash, force_trace)
        sample_rate = _trace_sample_rate(force_trace)
        metadata = {
            "query_hash": request_hash,
            "sample_rate": sample_rate,
            "guardrail_status": guardrail.status,
        }
        traced_func = traceable(
            run_type="chain",
            process_inputs=mask_pii,
            process_outputs=mask_pii,
            enabled=sampled,
        )(func)
        try:
            return traced_func(
                self,
                text,
                *args,
                langsmith_extra={"metadata": metadata},
                **kwargs,
            )
        except Exception as error:
            if not sampled and _should_trace_request(request_hash, True):
                error_metadata = {**metadata, "sample_rate": 1.0}
                try:
                    with tracing_context(enabled=True, metadata=error_metadata):
                        with trace(
                            func.__qualname__,
                            run_type="chain",
                            inputs=mask_pii({"text": text, "args": args, "kwargs": kwargs}),
                            metadata=error_metadata,
                        ):
                            raise error
                except Exception as trace_error:
                    if trace_error is not error:
                        raise
            raise

    return wrapper


def _log_guardrail_event(
    event: str,
    session_id: str,
    guardrail_status: str,
    hashed_query: str,
) -> None:
    logger.warning(
        "Guardrail event",
        extra={
            "guardrail_event": {
                "event": event,
                "session_id": session_id,
                "guardrail_status": guardrail_status,
                "query_hash": hashed_query,
            }
        },
    )


class RAGSession:
    def __init__(self) -> None:
        self.thread_id = str(uuid4())

    def clear_goal(self) -> None:
        graph_config = {"configurable": {"thread_id": self.thread_id}}
        snapshot = finance_graph.get_state(graph_config)
        if not snapshot.values:
            return
        profile = dict(snapshot.values.get("user_profile") or {})
        profile.pop("active_goal", None)
        removals = [
            RemoveMessage(id=message.id)
            for message in snapshot.values.get("goal_messages", [])
            if message.id
        ]
        finance_graph.update_state(
            graph_config, {"goal_messages": removals, "user_profile": profile}
        )

    def _save_goal(self, profile: dict | None, goal: dict) -> None:
        finance_graph.update_state(
            {"configurable": {"thread_id": self.thread_id}},
            {"user_profile": {**(profile or {}), "active_goal": goal}},
        )

    @_sampled_traceable
    def ask(
        self,
        text: str,
        portfolio_id: str | None = None,
        user_profile: dict | None = None,
    ) -> str:
        guardrail = check_input_guardrails(text)
        if not guardrail.allowed:
            _log_guardrail_event(
                "input_blocked", self.thread_id, guardrail.status, guardrail.query_hash
            )
            return app_config.SAFE_FALLBACK

        cache_key = response_cache_key("ask", portfolio_id, user_profile, text)
        cached_answer = get_cached_response(cache_key)
        if cached_answer is not None:
            _log_guardrail_event(
                "cache_hit", self.thread_id, "cache_hit", guardrail.query_hash
            )
            return cached_answer

        config = {
            "configurable": {"thread_id": self.thread_id},
            "metadata": {
                "session_id": self.thread_id,
                "guardrail_status": guardrail.status,
                "cache_hit": False,
                "prompt_version": app_config.ORCHESTRATOR_PROMPT_VERSION,
                "qa_prompt_version": app_config.QA_PROMPT_VERSION,
                "portfolio_prompt_version": app_config.PORTFOLIO_PROMPT_VERSION,
                "tax_prompt_version": app_config.TAX_PROMPT_VERSION,
                "market_prompt_version": app_config.MARKET_PROMPT_VERSION,
                "news_prompt_version": app_config.NEWS_PROMPT_VERSION,
                "synthesizer_prompt_version": app_config.SYNTHESIZER_PROMPT_VERSION,
                "extraction_prompt_version": app_config.EXTRACTION_PROMPT_VERSION,
                "query_hash": guardrail.query_hash,
                "sample_rate": _trace_sample_rate(False),
            },
        }
        initial_state: dict[str, Any] = {"user_query": text}
        if portfolio_id is not None:
            initial_state["portfolio_id"] = portfolio_id
        if user_profile is not None:
            initial_state["user_profile"] = user_profile
        try:
            result = finance_graph.invoke(initial_state, config)
        except Exception:
            logger.exception("Finance graph invocation failed.")
            return (
                "I am temporarily unable to reach the AI assistant service. "
                "Please try again in a moment.\n\n" + app_config.EDUCATIONAL_DISCLAIMER
            )
        answer = result.get("final_answer") or FALLBACK_ANSWER
        validated = validate_output_guardrails(answer)
        if validated.status != "passed":
            _log_guardrail_event(
                "output_blocked",
                self.thread_id,
                validated.status,
                guardrail.query_hash,
            )
            return validated.text
        goal_result = next(
            (item for item in reversed(result.get("agent_results", []))
             if isinstance(item, dict) and item.get("agent") == "goal_agent"
             and isinstance(item.get("structured_output"), dict)),
            None,
        )
        if goal_result is not None:
            active_goal = goal_result["structured_output"].get("active_goal")
            if active_goal is not None:
                self._save_goal(result.get("user_profile"), active_goal)
        elif not any(item.get("agent") in {"tax_agent", "market_agent", "news_agent"} for item in result.get("agent_results", [])):
            cache_response(cache_key, validated.text)
        return validated.text

    @_sampled_traceable
    def ask_with_charts(
        self,
        text: str,
        portfolio_id: str | None = None,
        user_profile: dict | None = None,
    ) -> dict[str, Any]:
        guardrail = check_input_guardrails(text)
        if not guardrail.allowed:
            _log_guardrail_event(
                "input_blocked", self.thread_id, guardrail.status, guardrail.query_hash
            )
            return {
                "final_answer": app_config.SAFE_FALLBACK,
                "output_type": "text",
                "charts": [],
                "tool_outputs": [],
            }

        cache_key = response_cache_key("ask_with_charts", portfolio_id, user_profile, text)
        cached_result = get_cached_response(cache_key)
        if cached_result is not None:
            _log_guardrail_event(
                "cache_hit", self.thread_id, "cache_hit", guardrail.query_hash
            )
            return cached_result

        config = {
            "configurable": {"thread_id": self.thread_id},
            "metadata": {
                "session_id": self.thread_id,
                "guardrail_status": guardrail.status,
                "cache_hit": False,
                "prompt_version": app_config.ORCHESTRATOR_PROMPT_VERSION,
                "qa_prompt_version": app_config.QA_PROMPT_VERSION,
                "portfolio_prompt_version": app_config.PORTFOLIO_PROMPT_VERSION,
                "tax_prompt_version": app_config.TAX_PROMPT_VERSION,
                "market_prompt_version": app_config.MARKET_PROMPT_VERSION,
                "news_prompt_version": app_config.NEWS_PROMPT_VERSION,
                "synthesizer_prompt_version": app_config.SYNTHESIZER_PROMPT_VERSION,
                "extraction_prompt_version": app_config.EXTRACTION_PROMPT_VERSION,
                "query_hash": guardrail.query_hash,
                "sample_rate": _trace_sample_rate(False),
            },
        }
        initial_state: dict[str, Any] = {"user_query": text}
        if portfolio_id is not None:
            initial_state["portfolio_id"] = portfolio_id
        if user_profile is not None:
            initial_state["user_profile"] = user_profile
        try:
            result = finance_graph.invoke(initial_state, config)
        except Exception:
            logger.exception("Finance graph invocation failed.")
            return {
                "final_answer": (
                    "I am temporarily unable to reach the AI assistant service. "
                    "Please try again in a moment.\n\n" + app_config.EDUCATIONAL_DISCLAIMER
                ),
                "output_type": "text",
                "charts": [],
                "tool_outputs": [],
            }

        final_answer = result.get("final_answer", "")
        agent_results = result.get("agent_results", [])
        merged_structured_output: dict[str, Any] = {}
        goal_result = next(
            (
                item for item in reversed(agent_results)
                if isinstance(item, dict) and item.get("agent") == "goal_agent"
                and isinstance(item.get("structured_output"), dict)
            ),
            None,
        )
        if goal_result is not None:
            merged_structured_output.update(goal_result["structured_output"])
        for item in reversed(agent_results):
            candidate = item.get("structured_output") if isinstance(item, dict) else None
            if isinstance(candidate, dict):
                for key, value in candidate.items():
                    merged_structured_output.setdefault(key, value)
        structured_output = merged_structured_output or None
        output_type = (
            structured_output.get("output_type", "text")
            if structured_output is not None
            else "text"
        )
        charts = (
            structured_output.get("charts", [])
            if structured_output is not None
            else []
        )
        tool_outputs = [item for item in agent_results if "tool_name" in item]
        output_material = {
            "final_answer": final_answer,
            "output_type": output_type,
            "charts": charts,
            "tool_outputs": tool_outputs,
        }
        active_goal = goal_result["structured_output"].get("active_goal") if goal_result else None
        if active_goal is not None:
            output_material["active_goal"] = active_goal
        if contains_raw_pii(output_material):
            validated = validate_output_guardrails(app_config.SAFE_FALLBACK)
            _log_guardrail_event(
                "output_blocked",
                self.thread_id,
                "blocked_pii",
                guardrail.query_hash,
            )
            return {
                **output_material,
                "final_answer": validated.text,
                "output_type": "text",
                "charts": [],
                "tool_outputs": [],
                **({"active_goal": None} if active_goal is not None else {}),
            }

        validated = validate_output_guardrails(final_answer)
        if validated.status != "passed":
            _log_guardrail_event(
                "output_blocked",
                self.thread_id,
                validated.status,
                guardrail.query_hash,
            )
            return {
                "final_answer": validated.text,
                "output_type": "text",
                "charts": [],
                "tool_outputs": [],
            }
        response = {**output_material, "final_answer": validated.text}
        if active_goal is not None:
            self._save_goal(result.get("user_profile"), active_goal)
        if goal_result is None and not any(
            item.get("agent") in {"tax_agent", "market_agent", "news_agent"} for item in agent_results
        ):
            cache_response(cache_key, response)
        return response


def main(argv: list[str] | None = None) -> str | None:
    parser = argparse.ArgumentParser(description="Finance RAG assistant")
    parser.add_argument("--query", help="Run one query and exit.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    session = RAGSession()
    logger.info("Started finance RAG session thread_id=%s.", session.thread_id)

    if args.query is not None:
        logger.info("Processing query_hash=%s", query_hash(args.query))
        answer = session.ask(args.query)
        print(answer)
        return answer

    while True:
        try:
            text = input("You: ")
        except EOFError:
            break
        if text.strip().lower() in {"quit", "exit"}:
            break
        if not text.strip():
            continue

        logger.info("Processing query_hash=%s", query_hash(text))
        print(f"Assistant: {session.ask(text)}")
    return None


if __name__ == "__main__":
    main()
