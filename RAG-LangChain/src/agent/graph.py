import os
from typing import TypedDict
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

from src.agent.search import search_web
from src.agent.crawler import crawl_urls
from src.agent.store import VectorStore
from src.agent.llm import summarise

load_dotenv()


class AgentState(TypedDict):
    query: str
    urls: list[str]
    pages: list[dict]
    chunks: list[dict]
    answer: str
    tool_steps: list[dict]


def build_graph():
    store = VectorStore(
        url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        collection=os.getenv("COLLECTION_NAME", "rag_chunks"),
    )

    async def node_search(state: AgentState) -> AgentState:
        urls = await search_web(
            state["query"],
            base_url=os.getenv("SEARXNG_URL", "http://localhost:8080"),
        )
        return {**state, "urls": urls}

    async def node_crawl(state: AgentState) -> AgentState:
        pages = await crawl_urls(state["urls"])
        return {**state, "pages": pages}

    def node_store(state: AgentState) -> AgentState:
        store.upsert(state["pages"])
        chunks = store.search(state["query"])
        return {**state, "chunks": chunks}

    def node_answer(state: AgentState) -> AgentState:
        answer = summarise(
            query=state["query"],
            context_chunks=state["chunks"],
            model=os.getenv("OLLAMA_MODEL", "llama3"),
            base_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
        )
        return {**state, "answer": answer}

    def node_execute(state: AgentState) -> AgentState:
        import json
        import re
        import uuid
        from src.platform.agent.planner import ToolCallPlan
        from src.platform.tools.catalog import build_default_registry
        from src.platform.policy.engine import PolicyEngine
        from src.platform.policy.rules import RULES_DEFAULT
        from src.platform.observability.tracer import AgentTracer
        from src.platform.executor import ToolExecutor

        raw = state.get("answer", "")
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            return {**state, "tool_steps": []}

        try:
            plan = [ToolCallPlan(**item) for item in json.loads(match.group(0))]
        except Exception:
            return {**state, "tool_steps": []}

        registry = build_default_registry()
        policy = PolicyEngine(rules=RULES_DEFAULT)
        tracer = AgentTracer(agent_id="graph-agent", run_id=str(uuid.uuid4()))
        executor = ToolExecutor(registry=registry, policy=policy, tracer=tracer, impl_map={})

        steps = []
        for step in plan:
            try:
                output = executor.call(step.tool, caller="graph-agent", inputs=step.inputs)
                steps.append({"tool": step.tool, "output": str(output), "error": None})
            except Exception as exc:
                steps.append({"tool": step.tool, "output": None, "error": str(exc)})

        return {**state, "tool_steps": steps}

    g = StateGraph(AgentState)
    g.add_node("search", node_search)
    g.add_node("crawl", node_crawl)
    g.add_node("store", node_store)
    g.add_node("answer", node_answer)
    g.add_node("execute", node_execute)

    g.set_entry_point("search")
    g.add_edge("search", "crawl")
    g.add_edge("crawl", "store")
    g.add_edge("store", "answer")
    g.add_edge("answer", "execute")
    g.add_edge("execute", END)

    return g.compile()
