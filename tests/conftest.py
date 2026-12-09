import os

import pytest

from src import config as app_config


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "e2e: live end-to-end evaluation that may use external APIs",
    )
    if (config.option.markexpr or "").strip() == "e2e":
        base_project = (
            os.environ.get("LANGCHAIN_PROJECT")
            or os.environ.get("LANGSMITH_PROJECT")
            or "default"
        )
        suffix = app_config.LANGSMITH_EVAL_PROJECT_SUFFIX
        eval_project = (
            base_project
            if base_project.endswith(suffix)
            else f"{base_project}{suffix}"
        )
        os.environ["LANGCHAIN_PROJECT"] = eval_project
        os.environ["LANGSMITH_PROJECT"] = eval_project
    else:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        os.environ["LANGSMITH_TRACING"] = "false"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    setattr(item, f"rep_{call.when}", outcome.get_result())
