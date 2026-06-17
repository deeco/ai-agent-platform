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

    g = StateGraph(AgentState)
    g.add_node("search", node_search)
    g.add_node("crawl", node_crawl)
    g.add_node("store", node_store)
    g.add_node("answer", node_answer)

    g.set_entry_point("search")
    g.add_edge("search", "crawl")
    g.add_edge("crawl", "store")
    g.add_edge("store", "answer")
    g.add_edge("answer", END)

    return g.compile()
