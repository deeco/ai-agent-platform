import json
import pytest
from src.platform.observability.tracer import AgentTracer


def test_tracer_records_tool_call():
    tracer = AgentTracer(agent_id="test-agent", run_id="run-001")
    tracer.record_tool_call(
        tool_name="sql_query",
        inputs={"query": "SELECT 1"},
        output="1",
    )
    events = tracer.get_events()
    assert len(events) == 1
    assert events[0]["tool_name"] == "sql_query"
    assert events[0]["output"] == "1"


def test_tracer_records_error():
    tracer = AgentTracer(agent_id="test-agent", run_id="run-002")
    tracer.record_tool_call(
        tool_name="sql_query",
        inputs={"query": "DROP TABLE"},
        error="permission denied",
    )
    events = tracer.get_events()
    assert events[0]["error"] == "permission denied"


def test_tracer_exports_json():
    tracer = AgentTracer(agent_id="test-agent", run_id="run-003")
    tracer.record_tool_call(tool_name="github_issues", inputs={}, output="#1: fix bug")
    export = json.loads(tracer.to_json())
    assert export["agent_id"] == "test-agent"
    assert len(export["events"]) == 1
    assert export["run_id"] == "run-003"
