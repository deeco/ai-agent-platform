from src.platform.agent.planner import Planner
from src.platform.executor import ToolExecutor
from src.platform.observability.tracer import AgentTracer


class AgentRunner:
    def __init__(
        self,
        planner: Planner,
        executor: ToolExecutor,
        tracer: AgentTracer,
        agent_id: str,
    ):
        self.planner = planner
        self.executor = executor
        self.tracer = tracer
        self.agent_id = agent_id

    def run(self, goal: str) -> dict:
        plan = self.planner.plan(goal)
        steps = []

        for step in plan:
            step_result = {"tool": step.tool, "inputs": step.inputs, "output": None, "error": None}
            try:
                output = self.executor.call(
                    tool_name=step.tool,
                    caller=self.agent_id,
                    inputs=step.inputs,
                )
                step_result["output"] = str(output)
            except Exception as exc:
                step_result["error"] = str(exc)
            steps.append(step_result)

        return {
            "goal": goal,
            "agent_id": self.agent_id,
            "steps": steps,
            "trace": self.tracer.get_events(),
        }
