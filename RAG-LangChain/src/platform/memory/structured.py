from dataclasses import dataclass
from typing import Any


@dataclass
class FactRecord:
    agent_id: str
    key: str
    value: Any
    source_tool: str = ""


class StructuredMemory:
    """In-memory implementation; swap backing store for Postgres in production."""

    def __init__(self):
        self._facts: dict[tuple[str, str], FactRecord] = {}

    def store(self, agent_id: str, key: str, value: Any, source_tool: str = "") -> None:
        self._facts[(agent_id, key)] = FactRecord(
            agent_id=agent_id, key=key, value=value, source_tool=source_tool
        )

    def recall(self, agent_id: str, key: str) -> Any | None:
        record = self._facts.get((agent_id, key))
        return record.value if record else None

    def all_facts(self, agent_id: str) -> list[FactRecord]:
        return [v for k, v in self._facts.items() if k[0] == agent_id]
