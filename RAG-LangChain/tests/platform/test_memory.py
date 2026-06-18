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
