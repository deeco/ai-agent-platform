import json
import time
import uuid


class AgentTracer:
    def __init__(self, agent_id: str, run_id: str):
        self.agent_id = agent_id
        self.run_id = run_id
        self._events: list[dict] = []

    def record_tool_call(
        self,
        tool_name: str,
        inputs: dict,
        output: str | None = None,
        error: str | None = None,
    ) -> None:
        self._events.append(
            {
                "event_id": str(uuid.uuid4()),
                "tool_name": tool_name,
                "inputs": inputs,
                "output": output,
                "error": error,
                "timestamp": time.time(),
            }
        )

    def get_events(self) -> list[dict]:
        return list(self._events)

    def to_json(self) -> str:
        return json.dumps(
            {
                "agent_id": self.agent_id,
                "run_id": self.run_id,
                "events": self._events,
            }
        )
