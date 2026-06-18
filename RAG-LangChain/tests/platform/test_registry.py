import pytest
from src.platform.registry.schema import ToolDefinition, PermissionLevel
from src.platform.registry.registry import ToolRegistry


def test_tool_definition_requires_name():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        ToolDefinition(name="", description="x", permission=PermissionLevel.READ)


def test_tool_definition_valid():
    t = ToolDefinition(
        name="sql_query",
        version="1.0.0",
        description="Execute a read-only SQL query",
        permission=PermissionLevel.READ,
        allowed_callers=["data-agent"],
    )
    assert t.name == "sql_query"
    assert t.permission == PermissionLevel.READ
    assert t.allowed_callers == ["data-agent"]


def test_register_and_lookup():
    reg = ToolRegistry()
    t = ToolDefinition(name="sql_query", description="SQL", permission=PermissionLevel.READ)
    reg.register(t)
    result = reg.get("sql_query")
    assert result.name == "sql_query"


def test_unknown_tool_raises():
    reg = ToolRegistry()
    with pytest.raises(KeyError):
        reg.get("nonexistent_tool")


def test_is_allowed_for_caller():
    reg = ToolRegistry()
    t = ToolDefinition(
        name="delete_table",
        description="DROP TABLE",
        permission=PermissionLevel.DESTRUCTIVE,
        allowed_callers=["admin-agent"],
    )
    reg.register(t)
    assert reg.is_allowed("delete_table", caller="admin-agent") is True
    assert reg.is_allowed("delete_table", caller="data-agent") is False


from src.platform.tools.catalog import build_default_registry


def test_catalog_registers_core_tools():
    reg = build_default_registry()
    tools = {t.name for t in reg.list_tools()}
    assert "sql_query" in tools
    assert "github_issues" in tools
