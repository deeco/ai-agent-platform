from typing import Callable, Any
from src.platform.registry.registry import ToolRegistry
from src.platform.policy.engine import PolicyEngine
from src.platform.observability.tracer import AgentTracer


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        policy: PolicyEngine,
        tracer: AgentTracer,
        impl_map: dict[str, Callable[[dict], Any]],
    ):
        self.registry = registry
        self.policy = policy
        self.tracer = tracer
        self._impl = impl_map

    def call(self, tool_name: str, caller: str, inputs: dict) -> Any:
        tool_def = self.registry.get(tool_name)  # raises KeyError if missing

        decision = self.policy.evaluate(
            tool_name=tool_name,
            permission=tool_def.permission,
            caller=caller,
            inputs=inputs,
        )

        if not decision.allowed:
            self.tracer.record_tool_call(
                tool_name=tool_name, inputs=inputs, error=f"blocked: {decision.reason}"
            )
            raise PermissionError(decision.reason)

        if tool_def.requires_approval:
            self.tracer.record_tool_call(
                tool_name=tool_name,
                inputs=inputs,
                error="requires_approval: human approval required before execution",
            )
            raise PermissionError(f"Tool '{tool_name}' requires human approval before execution")

        impl = self._impl.get(tool_name)
        if impl is None:
            self.tracer.record_tool_call(
                tool_name=tool_name,
                inputs=inputs,
                error=f"no implementation registered for '{tool_name}'",
            )
            raise NotImplementedError(f"No implementation registered for tool '{tool_name}'")

        try:
            output = impl(inputs)
            self.tracer.record_tool_call(tool_name=tool_name, inputs=inputs, output=str(output))
            return output
        except Exception as exc:
            self.tracer.record_tool_call(tool_name=tool_name, inputs=inputs, error=str(exc))
            raise
