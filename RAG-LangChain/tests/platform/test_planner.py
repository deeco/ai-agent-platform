import pytest
from unittest.mock import MagicMock
from src.platform.agent.planner import Planner, ToolCallPlan


def test_planner_produces_structured_plan():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(
        content='[{"tool": "sql_query", "inputs": {"query": "SELECT COUNT(*) FROM events"}}]'
    )
    planner = Planner(llm=mock_llm, available_tools=["sql_query", "github_issues"])
    plan = planner.plan("How many events are there?")
    assert len(plan) == 1
    assert plan[0].tool == "sql_query"
    assert "SELECT" in plan[0].inputs["query"]


def test_planner_returns_empty_on_invalid_json():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="I don't know how to help with that.")
    planner = Planner(llm=mock_llm, available_tools=["sql_query"])
    plan = planner.plan("something unparseable")
    assert plan == []


def test_planner_ignores_items_without_tool_key():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(
        content='[{"name": "sql_query", "args": {}}, {"tool": "github_issues", "inputs": {}}]'
    )
    planner = Planner(llm=mock_llm, available_tools=["sql_query", "github_issues"])
    plan = planner.plan("test")
    assert len(plan) == 1
    assert plan[0].tool == "github_issues"
