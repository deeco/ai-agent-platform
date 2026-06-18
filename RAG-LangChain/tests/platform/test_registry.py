import pytest
from src.platform.registry.schema import ToolDefinition, PermissionLevel


def test_tool_definition_requires_name():
    with pytest.raises(Exception):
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
