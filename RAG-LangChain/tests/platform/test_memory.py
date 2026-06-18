import pytest
from unittest.mock import MagicMock


def test_session_memory_set_get():
    from src.platform.memory.session import SessionMemory
    mock_redis = MagicMock()
    mock_redis.get.return_value = b'{"key": "value"}'
    mem = SessionMemory(session_id="sess-001", client=mock_redis)
    mem.set("key", "value")
    result = mem.get("key")
    assert result == {"key": "value"}


def test_session_memory_missing_key_returns_none():
    from src.platform.memory.session import SessionMemory
    mock_redis = MagicMock()
    mock_redis.get.return_value = None
    mem = SessionMemory(session_id="sess-002", client=mock_redis)
    assert mem.get("missing") is None


def test_structured_memory_store_and_recall():
    from src.platform.memory.structured import StructuredMemory
    mem = StructuredMemory()
    mem.store("agent-1", "last_query", "SELECT COUNT(*)", source_tool="sql_query")
    assert mem.recall("agent-1", "last_query") == "SELECT COUNT(*)"


def test_structured_memory_missing_key_returns_none():
    from src.platform.memory.structured import StructuredMemory
    mem = StructuredMemory()
    assert mem.recall("agent-1", "nonexistent") is None


def test_structured_memory_all_facts():
    from src.platform.memory.structured import StructuredMemory
    mem = StructuredMemory()
    mem.store("agent-1", "k1", "v1")
    mem.store("agent-1", "k2", "v2")
    mem.store("agent-2", "k1", "other")
    facts = mem.all_facts("agent-1")
    assert len(facts) == 2
