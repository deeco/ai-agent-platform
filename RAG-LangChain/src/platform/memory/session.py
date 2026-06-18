import json
from typing import Any


class SessionMemory:
    def __init__(self, session_id: str, client):
        self.session_id = session_id
        self._client = client

    def _key(self, field: str) -> str:
        return f"session:{self.session_id}:{field}"

    def set(self, field: str, value: Any, ttl: int = 3600) -> None:
        self._client.setex(self._key(field), ttl, json.dumps(value))

    def get(self, field: str) -> Any | None:
        raw = self._client.get(self._key(field))
        if raw is None:
            return None
        return json.loads(raw)

    def clear(self) -> None:
        pattern = f"session:{self.session_id}:*"
        keys = self._client.keys(pattern)
        if keys:
            self._client.delete(*keys)
