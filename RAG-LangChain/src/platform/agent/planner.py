import json
import re
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, SystemMessage


SYSTEM_PROMPT = """You are a planning agent. Given a user request and a list of available tools,
respond ONLY with a valid JSON array of tool calls. Each element must have:
  - "tool": tool name (must be one of the available tools)
  - "inputs": dict of input arguments

If you cannot help, return an empty array: []

Available tools: {tools}
"""


class ToolCallPlan(BaseModel):
    tool: str
    inputs: dict


class Planner:
    def __init__(self, llm, available_tools: list[str]):
        self._llm = llm
        self._tools = available_tools

    def plan(self, goal: str) -> list[ToolCallPlan]:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT.format(tools=", ".join(self._tools))),
            HumanMessage(content=goal),
        ]
        response = self._llm.invoke(messages)
        raw = response.content.strip()

        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            return []

        try:
            data = json.loads(match.group(0))
            return [ToolCallPlan(**item) for item in data if "tool" in item]
        except (json.JSONDecodeError, TypeError):
            return []
