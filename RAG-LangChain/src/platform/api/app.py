import os
import uuid
from fastapi import FastAPI
from pydantic import BaseModel
from src.platform.tools.catalog import build_default_registry
from src.platform.policy.engine import PolicyEngine
from src.platform.policy.rules import RULES_DEFAULT
from src.platform.observability.tracer import AgentTracer
from src.platform.executor import ToolExecutor
from src.platform.agent.planner import Planner
from src.platform.agent.runner import AgentRunner
from langchain_ollama import ChatOllama


class RunRequest(BaseModel):
    goal: str
    agent_id: str = "default-agent"


def build_agent_runner(agent_id: str = "default-agent") -> AgentRunner:
    registry = build_default_registry()
    policy = PolicyEngine(rules=RULES_DEFAULT)
    tracer = AgentTracer(agent_id=agent_id, run_id=str(uuid.uuid4()))
    impl_map = {}
    executor = ToolExecutor(registry=registry, policy=policy, tracer=tracer, impl_map=impl_map)
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3"),
        base_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
    )
    planner = Planner(llm=llm, available_tools=[t.name for t in registry.list_tools()])
    return AgentRunner(planner=planner, executor=executor, tracer=tracer, agent_id=agent_id)


def create_app() -> FastAPI:
    app = FastAPI(title="AI Agent Platform")
    registry = build_default_registry()

    @app.get("/tools")
    def list_tools():
        return [t.model_dump() for t in registry.list_tools()]

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/run")
    def run_agent(req: RunRequest):
        runner = build_agent_runner(agent_id=req.agent_id)
        return runner.run(req.goal)

    return app


app = create_app()
