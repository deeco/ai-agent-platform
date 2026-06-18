from langchain_core.tools import tool
from databricks.sdk import WorkspaceClient


@tool
def databricks_sql(statement: str, warehouse_id: str) -> str:
    """Run a SQL statement on Databricks."""
    w = WorkspaceClient()
    result = w.statement_execution.execute_statement(
        statement=statement, warehouse_id=warehouse_id
    )
    rows = result.result.data_array or []
    return "\n".join(str(r) for r in rows)
