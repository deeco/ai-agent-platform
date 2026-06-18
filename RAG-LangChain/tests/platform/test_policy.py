import pytest
from src.platform.policy.engine import PolicyEngine
from src.platform.policy.rules import RULES_DEFAULT
from src.platform.registry.schema import PermissionLevel


def test_read_tool_always_allowed():
    engine = PolicyEngine(rules=RULES_DEFAULT)
    decision = engine.evaluate(
        tool_name="sql_query",
        permission=PermissionLevel.READ,
        caller="any-agent",
        inputs={"query": "SELECT id FROM users"},
    )
    assert decision.allowed is True


def test_destructive_requires_approval():
    engine = PolicyEngine(rules=RULES_DEFAULT)
    decision = engine.evaluate(
        tool_name="delete_table",
        permission=PermissionLevel.DESTRUCTIVE,
        caller="data-agent",
        inputs={},
    )
    assert decision.allowed is False
    assert "approval" in decision.reason.lower()


def test_write_tool_blocked_for_readonly_agents():
    engine = PolicyEngine(rules=RULES_DEFAULT)
    decision = engine.evaluate(
        tool_name="databricks_run_job",
        permission=PermissionLevel.WRITE,
        caller="readonly-agent",
        inputs={},
    )
    assert decision.allowed is False
