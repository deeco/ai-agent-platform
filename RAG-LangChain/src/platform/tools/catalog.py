from src.platform.registry.registry import ToolRegistry
from src.platform.registry.schema import ToolDefinition, PermissionLevel


def build_default_registry() -> ToolRegistry:
    reg = ToolRegistry()

    tools = [
        ToolDefinition(
            name="sql_query",
            description="Execute a read-only SQL query against a configured database",
            permission=PermissionLevel.READ,
        ),
        ToolDefinition(
            name="github_issues",
            description="List GitHub issues for a repository",
            permission=PermissionLevel.READ,
        ),
        ToolDefinition(
            name="jira_issues",
            description="List Jira issues for a project",
            permission=PermissionLevel.READ,
        ),
        ToolDefinition(
            name="databricks_run_job",
            description="Trigger a Databricks job run",
            permission=PermissionLevel.WRITE,
            requires_approval=True,
        ),
        ToolDefinition(
            name="aws_describe_instances",
            description="Describe EC2 instances",
            permission=PermissionLevel.READ,
        ),
    ]

    for t in tools:
        reg.register(t)

    return reg
