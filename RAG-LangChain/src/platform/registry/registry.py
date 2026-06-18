from src.platform.registry.schema import ToolDefinition


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition:
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' not registered")
        return self._tools[name]

    def list_tools(self) -> list[ToolDefinition]:
        return list(self._tools.values())

    def is_allowed(self, tool_name: str, caller: str) -> bool:
        tool = self.get(tool_name)
        if not tool.allowed_callers:
            return True
        return caller in tool.allowed_callers
