import pytest
from unittest.mock import MagicMock
from src.platform.agent.runner import AgentRunner
from src.platform.agent.planner import Planner, ToolCallPlan
from src.platform.executor import ToolExecutor
from src.platform.registry.registry import ToolRegistry
from src.platform.registry.schema import ToolDefinition, PermissionLevel
from src.platform.policy.engine import PolicyEngine
from src.platform.policy.rules import RULES_DEFAULT
from src.platform.observability.tracer import AgentTracer


def _build_runner(plan_steps, tool_impl):
    planner = MagicMock(spec=Planner)
    planner.plan.return_value = plan_steps

    reg = ToolRegistry()
    reg.register(ToolDefinition(name="echo", description="echo", permission=PermissionLevel.READ))
    policy = PolicyEngine(rules=RULES_DEFAULT)
    tracer = AgentTracer(agent_id="runner-test", run_id="r1")
    executor = ToolExecutor(registry=reg, policy=policy, tracer=tracer, impl_map={"echo": tool_impl})

    return AgentRunner(planner=planner, executor=executor, tracer=tracer, agent_id="runner-test")


def test_runner_executes_plan_steps():
    plan = [ToolCallPlan(tool="echo", inputs={"text": "hello"})]
    runner = _build_runner(plan, lambda inp: f"echo: {inp['text']}")
    result = runner.run("say hello")
    assert result["steps"][0]["output"] == "echo: hello"
    assert result["steps"][0]["tool"] == "echo"


def test_runner_records_error_without_raising():
    plan = [ToolCallPlan(tool="echo", inputs={})]

    def failing_impl(inp):
        raise ValueError("tool failure")

    runner = _build_runner(plan, failing_impl)
    result = runner.run("trigger failure")
    assert result["steps"][0]["error"] is not None
    assert "failure" in result["steps"][0]["error"]


def test_runner_returns_complete_structure():
    plan = [ToolCallPlan(tool="echo", inputs={"text": "hi"})]
    runner = _build_runner(plan, lambda inp: "hi")
    result = runner.run("test goal")
    assert "goal" in result
    assert "agent_id" in result
    assert "steps" in result
    assert "trace" in result
    assert result["goal"] == "test goal"
    assert result["agent_id"] == "runner-test"
