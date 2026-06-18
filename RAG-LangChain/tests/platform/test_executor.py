import pytest
from unittest.mock import MagicMock
from src.platform.executor import ToolExecutor
from src.platform.registry.registry import ToolRegistry
from src.platform.registry.schema import ToolDefinition, PermissionLevel
from src.platform.policy.engine import PolicyEngine
from src.platform.policy.rules import RULES_DEFAULT
from src.platform.observability.tracer import AgentTracer


def _build_executor(extra_tools=None):
    reg = ToolRegistry()
    reg.register(ToolDefinition(
        name="echo", description="echo", permission=PermissionLevel.READ
    ))
    if extra_tools:
        for t in extra_tools:
            reg.register(t)
    policy = PolicyEngine(rules=RULES_DEFAULT)
    tracer = AgentTracer(agent_id="test", run_id="r1")
    impl_map = {"echo": lambda inputs: f"echo: {inputs.get('text', '')}"}
    return ToolExecutor(registry=reg, policy=policy, tracer=tracer, impl_map=impl_map)


def test_allowed_tool_executes():
    ex = _build_executor()
    result = ex.call("echo", caller="any-agent", inputs={"text": "hello"})
    assert result == "echo: hello"


def test_blocked_tool_raises():
    ex = _build_executor(extra_tools=[
        ToolDefinition(name="drop", description="drop", permission=PermissionLevel.DESTRUCTIVE)
    ])
    with pytest.raises(PermissionError, match="approval"):
        ex.call("drop", caller="agent", inputs={})


def test_unknown_tool_raises():
    ex = _build_executor()
    with pytest.raises(KeyError):
        ex.call("nonexistent", caller="agent", inputs={})


def test_call_is_traced():
    ex = _build_executor()
    ex.call("echo", caller="any-agent", inputs={"text": "trace me"})
    events = ex.tracer.get_events()
    assert len(events) == 1
    assert events[0]["tool_name"] == "echo"
    assert events[0]["error"] is None


def test_missing_impl_is_traced():
    reg = ToolRegistry()
    reg.register(ToolDefinition(name="unimplemented", description="x", permission=PermissionLevel.READ))
    policy = PolicyEngine(rules=RULES_DEFAULT)
    tracer = AgentTracer(agent_id="test", run_id="r2")
    ex = ToolExecutor(registry=reg, policy=policy, tracer=tracer, impl_map={})
    with pytest.raises(NotImplementedError):
        ex.call("unimplemented", caller="agent", inputs={})
    events = tracer.get_events()
    assert len(events) == 1
    assert events[0]["error"] is not None


def test_approval_required_tool_is_blocked():
    reg = ToolRegistry()
    reg.register(ToolDefinition(
        name="databricks_run_job",
        description="Trigger a Databricks job",
        permission=PermissionLevel.WRITE,
        requires_approval=True,
    ))
    policy = PolicyEngine(rules=RULES_DEFAULT)
    tracer = AgentTracer(agent_id="test", run_id="r3")
    impl_map = {"databricks_run_job": lambda inp: "job started"}
    ex = ToolExecutor(registry=reg, policy=policy, tracer=tracer, impl_map=impl_map)
    with pytest.raises(PermissionError, match="approval"):
        ex.call("databricks_run_job", caller="any-agent", inputs={})
