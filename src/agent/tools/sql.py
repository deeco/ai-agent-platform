from langchain_core.tools import tool
from sqlalchemy import create_engine, text


@tool
def sql_query(query: str, connection_string: str) -> str:
    """Execute a SQL query and return results as a string."""
    engine = create_engine(connection_string)
    with engine.connect() as conn:
        rows = conn.execute(text(query)).fetchall()
    return "\n".join(str(r) for r in rows)
