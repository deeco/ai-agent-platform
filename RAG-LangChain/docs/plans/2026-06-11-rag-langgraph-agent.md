# RAG LangGraph Agent Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a local-first RAG agent using LangGraph that searches the web via SearXNG, crawls pages with Crawl4AI, embeds content into Qdrant, and answers queries using Ollama — with optional tool integrations (SQL, APIs, GitHub, Jira, Databricks, AWS).

**Architecture:** A LangGraph state machine drives the agent loop: on each user query it searches via SearXNG, crawls top URLs with Crawl4AI, embeds the resulting markdown into Qdrant using SentenceTransformers, retrieves relevant chunks, then passes context to Ollama for local LLM summarisation. Tool nodes (SQL, GitHub, Jira, etc.) are registered as LangChain tools and selectively invoked by the agent based on query type.

**Tech Stack:** Python 3.11+, LangGraph, LangChain, SearXNG (Docker), Crawl4AI, SentenceTransformers (`all-MiniLM-L6-v2`), Qdrant (Docker), Ollama (local), Docker Compose for infrastructure.

---

## Infrastructure Overview

```
docker-compose.yml
  ├── searxng      (port 8080)
  ├── qdrant       (port 6333)
  └── ollama       (port 11434)   ← or run natively
```

---

### Task 1: Project Scaffold & Dependencies

**Files:**
- Create: `pyproject.toml`
- Create: `src/__init__.py`
- Create: `src/agent/__init__.py`
- Create: `tests/__init__.py`
- Create: `.env.example`

**Step 1: Create `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.backends.legacy:build"

[project]
name = "rag-langgraph-agent"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "langchain>=0.3",
    "langchain-community>=0.3",
    "langgraph>=0.2",
    "langchain-ollama>=0.2",
    "crawl4ai>=0.4",
    "qdrant-client>=1.9",
    "sentence-transformers>=3.0",
    "httpx>=0.27",
    "python-dotenv>=1.0",
    "pydantic>=2.7",
]

[project.optional-dependencies]
tools = [
    "PyGithub>=2.3",
    "atlassian-python-api>=3.41",
    "boto3>=1.34",
    "databricks-sdk>=0.28",
    "sqlalchemy>=2.0",
]
dev = [
    "pytest>=8",
    "pytest-asyncio>=0.23",
    "pytest-mock>=3.14",
    "respx>=0.21",
]
```

**Step 2: Create placeholder source files**

```bash
mkdir -p src/agent tests
touch src/__init__.py src/agent/__init__.py tests/__init__.py
```

**Step 3: Create `.env.example`**

```dotenv
SEARXNG_URL=http://localhost:8080
QDRANT_URL=http://localhost:6333
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=llama3
EMBED_MODEL=all-MiniLM-L6-v2
COLLECTION_NAME=rag_chunks
```

**Step 4: Install dependencies**

```bash
pip install -e ".[dev]"
```

Expected: no errors, `python -c "import langchain; import langgraph"` succeeds.

**Step 5: Commit**

```bash
git add pyproject.toml src/ tests/ .env.example
git commit -m "chore: project scaffold and dependencies"
```

---

### Task 2: Docker Compose Infrastructure

**Files:**
- Create: `docker-compose.yml`
- Create: `searxng/settings.yml`

**Step 1: Create `docker-compose.yml`**

```yaml
version: "3.9"
services:
  searxng:
    image: searxng/searxng:latest
    ports: ["8080:8080"]
    volumes: ["./searxng:/etc/searxng"]
    environment:
      - SEARXNG_SECRET=changeme

  qdrant:
    image: qdrant/qdrant:latest
    ports: ["6333:6333", "6334:6334"]
    volumes: ["qdrant_data:/qdrant/storage"]

  ollama:
    image: ollama/ollama:latest
    ports: ["11434:11434"]
    volumes: ["ollama_data:/root/.ollama"]

volumes:
  qdrant_data:
  ollama_data:
```

**Step 2: Create minimal SearXNG settings**

```yaml
# searxng/settings.yml
use_default_settings: true
server:
  secret_key: "changeme"
search:
  formats:
    - html
    - json
```

**Step 3: Start infrastructure**

```bash
docker compose up -d
docker compose ps   # all services should be healthy
curl http://localhost:8080/search?q=test&format=json | head -c 200
curl http://localhost:6333/health
```

**Step 4: Pull Ollama model**

```bash
docker compose exec ollama ollama pull llama3
```

**Step 5: Commit**

```bash
git add docker-compose.yml searxng/
git commit -m "chore: add docker compose for searxng, qdrant, ollama"
```

---

### Task 3: SearXNG Search Client

**Files:**
- Create: `src/agent/search.py`
- Create: `tests/test_search.py`

**Step 1: Write the failing test**

```python
# tests/test_search.py
import pytest, respx, httpx
from src.agent.search import search_web

@respx.mock
@pytest.mark.asyncio
async def test_search_returns_urls():
    respx.get("http://localhost:8080/search").mock(
        return_value=httpx.Response(200, json={
            "results": [
                {"url": "https://example.com/a", "title": "A"},
                {"url": "https://example.com/b", "title": "B"},
            ]
        })
    )
    urls = await search_web("test query", base_url="http://localhost:8080")
    assert urls == ["https://example.com/a", "https://example.com/b"]

@respx.mock
@pytest.mark.asyncio
async def test_search_empty_results():
    respx.get("http://localhost:8080/search").mock(
        return_value=httpx.Response(200, json={"results": []})
    )
    urls = await search_web("nothing", base_url="http://localhost:8080")
    assert urls == []
```

**Step 2: Run to confirm failure**

```bash
pytest tests/test_search.py -v
```
Expected: `ImportError` or `ModuleNotFoundError`

**Step 3: Implement `src/agent/search.py`**

```python
import httpx

async def search_web(query: str, *, base_url: str, max_results: int = 5) -> list[str]:
    params = {"q": query, "format": "json", "pageno": 1}
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.get(f"{base_url}/search", params=params)
        r.raise_for_status()
    results = r.json().get("results", [])
    return [item["url"] for item in results[:max_results]]
```

**Step 4: Run tests**

```bash
pytest tests/test_search.py -v
```
Expected: 2 PASSED

**Step 5: Commit**

```bash
git add src/agent/search.py tests/test_search.py
git commit -m "feat: searxng search client"
```

---

### Task 4: Crawl4AI Web Crawler

**Files:**
- Create: `src/agent/crawler.py`
- Create: `tests/test_crawler.py`

**Step 1: Write the failing test**

```python
# tests/test_crawler.py
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from src.agent.crawler import crawl_urls

@pytest.mark.asyncio
async def test_crawl_returns_markdown():
    mock_result = MagicMock()
    mock_result.success = True
    mock_result.markdown = "# Page\nSome content"

    mock_crawler = AsyncMock()
    mock_crawler.__aenter__ = AsyncMock(return_value=mock_crawler)
    mock_crawler.__aexit__ = AsyncMock(return_value=None)
    mock_crawler.arun = AsyncMock(return_value=mock_result)

    with patch("src.agent.crawler.AsyncWebCrawler", return_value=mock_crawler):
        pages = await crawl_urls(["https://example.com"])

    assert len(pages) == 1
    assert pages[0]["url"] == "https://example.com"
    assert "Some content" in pages[0]["text"]

@pytest.mark.asyncio
async def test_crawl_skips_failed_pages():
    mock_result = MagicMock()
    mock_result.success = False

    mock_crawler = AsyncMock()
    mock_crawler.__aenter__ = AsyncMock(return_value=mock_crawler)
    mock_crawler.__aexit__ = AsyncMock(return_value=None)
    mock_crawler.arun = AsyncMock(return_value=mock_result)

    with patch("src.agent.crawler.AsyncWebCrawler", return_value=mock_crawler):
        pages = await crawl_urls(["https://broken.com"])

    assert pages == []
```

**Step 2: Run to confirm failure**

```bash
pytest tests/test_crawler.py -v
```

**Step 3: Implement `src/agent/crawler.py`**

```python
from crawl4ai import AsyncWebCrawler

async def crawl_urls(urls: list[str]) -> list[dict]:
    pages = []
    async with AsyncWebCrawler(verbose=False) as crawler:
        for url in urls:
            result = await crawler.arun(url=url)
            if result.success:
                pages.append({"url": url, "text": result.markdown})
    return pages
```

**Step 4: Run tests**

```bash
pytest tests/test_crawler.py -v
```
Expected: 2 PASSED

**Step 5: Commit**

```bash
git add src/agent/crawler.py tests/test_crawler.py
git commit -m "feat: crawl4ai web crawler"
```

---

### Task 5: SentenceTransformers Embedder + Qdrant Store

**Files:**
- Create: `src/agent/store.py`
- Create: `tests/test_store.py`

**Step 1: Write the failing test**

```python
# tests/test_store.py
import pytest
from unittest.mock import MagicMock, patch

@pytest.fixture
def mock_qdrant(mocker):
    return mocker.patch("src.agent.store.QdrantClient")

@pytest.fixture
def mock_model(mocker):
    m = MagicMock()
    m.encode.return_value = [[0.1] * 384]
    mocker.patch("src.agent.store.SentenceTransformer", return_value=m)
    return m

def test_upsert_creates_points(mock_qdrant, mock_model):
    from src.agent.store import VectorStore
    vs = VectorStore(url="http://localhost:6333", collection="test")
    vs.upsert([{"url": "https://example.com", "text": "hello world"}])
    mock_qdrant.return_value.upsert.assert_called_once()

def test_search_returns_texts(mock_qdrant, mock_model):
    from src.agent.store import VectorStore
    hit = MagicMock()
    hit.payload = {"text": "relevant chunk", "url": "https://example.com"}
    mock_qdrant.return_value.search.return_value = [hit]

    vs = VectorStore(url="http://localhost:6333", collection="test")
    results = vs.search("query", top_k=1)
    assert results[0]["text"] == "relevant chunk"
```

**Step 2: Run to confirm failure**

```bash
pytest tests/test_store.py -v
```

**Step 3: Implement `src/agent/store.py`**

```python
import uuid
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

VECTOR_SIZE = 384

class VectorStore:
    def __init__(self, url: str, collection: str, model_name: str = "all-MiniLM-L6-v2"):
        self.client = QdrantClient(url=url)
        self.collection = collection
        self.model = SentenceTransformer(model_name)
        self._ensure_collection()

    def _ensure_collection(self):
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection not in existing:
            self.client.create_collection(
                self.collection,
                vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            )

    def upsert(self, pages: list[dict]):
        texts = [p["text"] for p in pages]
        vectors = self.model.encode(texts).tolist()
        points = [
            PointStruct(id=str(uuid.uuid4()), vector=v, payload={"text": t, "url": p["url"]})
            for v, t, p in zip(vectors, texts, pages)
        ]
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        vector = self.model.encode([query])[0].tolist()
        hits = self.client.search(collection_name=self.collection, query_vector=vector, limit=top_k)
        return [h.payload for h in hits]
```

**Step 4: Run tests**

```bash
pytest tests/test_store.py -v
```
Expected: 2 PASSED

**Step 5: Commit**

```bash
git add src/agent/store.py tests/test_store.py
git commit -m "feat: sentence-transformers embedder + qdrant vector store"
```

---

### Task 6: Ollama LLM Summariser

**Files:**
- Create: `src/agent/llm.py`
- Create: `tests/test_llm.py`

**Step 1: Write the failing test**

```python
# tests/test_llm.py
import pytest
from unittest.mock import patch, MagicMock
from src.agent.llm import summarise

def test_summarise_calls_ollama():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "Here is the summary."

    with patch("src.agent.llm.ChatOllama", return_value=mock_llm):
        result = summarise(
            query="What is RAG?",
            context_chunks=[{"text": "RAG stands for Retrieval Augmented Generation.", "url": "https://example.com"}],
            model="llama3",
            base_url="http://localhost:11434",
        )

    assert "summary" in result.lower() or len(result) > 0
    mock_llm.invoke.assert_called_once()
```

**Step 2: Run to confirm failure**

```bash
pytest tests/test_llm.py -v
```

**Step 3: Implement `src/agent/llm.py`**

```python
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

PROMPT_TEMPLATE = """Answer the question using only the context below.
If the context is insufficient, say so.

Context:
{context}

Question: {query}

Answer:"""

def summarise(query: str, context_chunks: list[dict], model: str, base_url: str) -> str:
    context = "\n\n".join(
        f"[{c['url']}]\n{c['text'][:1000]}" for c in context_chunks
    )
    prompt = PROMPT_TEMPLATE.format(context=context, query=query)
    llm = ChatOllama(model=model, base_url=base_url)
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content
```

**Step 4: Run tests**

```bash
pytest tests/test_llm.py -v
```
Expected: 1 PASSED

**Step 5: Commit**

```bash
git add src/agent/llm.py tests/test_llm.py
git commit -m "feat: ollama llm summariser"
```

---

### Task 7: LangGraph Agent State Machine

**Files:**
- Create: `src/agent/graph.py`
- Create: `tests/test_graph.py`

**Step 1: Write the failing test**

```python
# tests/test_graph.py
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

@pytest.mark.asyncio
async def test_graph_full_pipeline():
    with (
        patch("src.agent.graph.search_web", new=AsyncMock(return_value=["https://example.com"])),
        patch("src.agent.graph.crawl_urls", new=AsyncMock(return_value=[{"url": "https://example.com", "text": "RAG info"}])),
        patch("src.agent.graph.VectorStore") as MockStore,
        patch("src.agent.graph.summarise", return_value="RAG is retrieval augmented generation."),
    ):
        mock_store_instance = MagicMock()
        mock_store_instance.search.return_value = [{"text": "RAG info", "url": "https://example.com"}]
        MockStore.return_value = mock_store_instance

        from src.agent.graph import build_graph
        graph = build_graph()
        result = await graph.ainvoke({"query": "What is RAG?"})

    assert "retrieval" in result["answer"].lower()
```

**Step 2: Run to confirm failure**

```bash
pytest tests/test_graph.py -v
```

**Step 3: Implement `src/agent/graph.py`**

```python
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

def build_graph() -> StateGraph:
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
```

**Step 4: Run tests**

```bash
pytest tests/test_graph.py -v
```
Expected: 1 PASSED

**Step 5: Commit**

```bash
git add src/agent/graph.py tests/test_graph.py
git commit -m "feat: langgraph agent state machine"
```

---

### Task 8: Tool Nodes (SQL, GitHub, Jira, Databricks, AWS)

**Files:**
- Create: `src/agent/tools/__init__.py`
- Create: `src/agent/tools/sql.py`
- Create: `src/agent/tools/github.py`
- Create: `src/agent/tools/jira.py`
- Create: `src/agent/tools/databricks.py`
- Create: `src/agent/tools/aws.py`
- Create: `tests/test_tools.py`

**Step 1: Write the failing tests**

```python
# tests/test_tools.py
from unittest.mock import MagicMock, patch

def test_sql_tool_executes_query():
    with patch("src.agent.tools.sql.create_engine") as mock_engine:
        mock_conn = MagicMock()
        mock_conn.__enter__ = MagicMock(return_value=mock_conn)
        mock_conn.__exit__ = MagicMock(return_value=False)
        mock_conn.execute.return_value.fetchall.return_value = [("row1",)]
        mock_engine.return_value.connect.return_value = mock_conn

        from src.agent.tools.sql import sql_query
        result = sql_query.invoke({"query": "SELECT 1", "connection_string": "sqlite://"})
    assert "row1" in result

def test_github_tool_lists_issues():
    with patch("src.agent.tools.github.Github") as MockGH:
        mock_repo = MagicMock()
        mock_issue = MagicMock()
        mock_issue.title = "Test issue"
        mock_issue.number = 1
        mock_repo.get_issues.return_value = [mock_issue]
        MockGH.return_value.get_repo.return_value = mock_repo

        from src.agent.tools.github import github_issues
        result = github_issues.invoke({"repo": "owner/repo", "token": "fake"})
    assert "Test issue" in result
```

**Step 2: Run to confirm failure**

```bash
pytest tests/test_tools.py -v
```

**Step 3: Implement tools**

```python
# src/agent/tools/sql.py
from langchain_core.tools import tool
from sqlalchemy import create_engine, text

@tool
def sql_query(query: str, connection_string: str) -> str:
    """Execute a SQL query and return results as a string."""
    engine = create_engine(connection_string)
    with engine.connect() as conn:
        rows = conn.execute(text(query)).fetchall()
    return "\n".join(str(r) for r in rows)
```

```python
# src/agent/tools/github.py
from langchain_core.tools import tool
from github import Github

@tool
def github_issues(repo: str, token: str, state: str = "open") -> str:
    """List GitHub issues for a repository."""
    gh = Github(token)
    issues = gh.get_repo(repo).get_issues(state=state)
    return "\n".join(f"#{i.number}: {i.title}" for i in issues)
```

```python
# src/agent/tools/jira.py
from langchain_core.tools import tool
from atlassian import Jira

@tool
def jira_search(jql: str, url: str, username: str, token: str) -> str:
    """Search Jira issues using JQL."""
    jira = Jira(url=url, username=username, password=token)
    issues = jira.jql(jql)["issues"]
    return "\n".join(f"{i['key']}: {i['fields']['summary']}" for i in issues)
```

```python
# src/agent/tools/databricks.py
from langchain_core.tools import tool
from databricks.sdk import WorkspaceClient

@tool
def databricks_sql(statement: str, warehouse_id: str) -> str:
    """Run a SQL statement on Databricks."""
    w = WorkspaceClient()
    result = w.statement_execution.execute_statement(
        statement=statement, warehouse_id=warehouse_id
    )
    rows = result.result.data_array or []
    return "\n".join(str(r) for r in rows)
```

```python
# src/agent/tools/aws.py
from langchain_core.tools import tool
import boto3

@tool
def aws_s3_list(bucket: str, prefix: str = "") -> str:
    """List objects in an S3 bucket."""
    s3 = boto3.client("s3")
    resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
    keys = [o["Key"] for o in resp.get("Contents", [])]
    return "\n".join(keys) if keys else "No objects found."
```

```python
# src/agent/tools/__init__.py
from .sql import sql_query
from .github import github_issues
from .jira import jira_search
from .databricks import databricks_sql
from .aws import aws_s3_list

ALL_TOOLS = [sql_query, github_issues, jira_search, databricks_sql, aws_s3_list]
```

**Step 4: Run tests**

```bash
pytest tests/test_tools.py -v
```
Expected: 2 PASSED

**Step 5: Commit**

```bash
git add src/agent/tools/ tests/test_tools.py
git commit -m "feat: tool nodes for sql, github, jira, databricks, aws"
```

---

### Task 9: CLI Entry Point

**Files:**
- Create: `src/main.py`

**Step 1: Implement `src/main.py`**

```python
import asyncio
import os
from dotenv import load_dotenv
from src.agent.graph import build_graph

load_dotenv()

async def main():
    graph = build_graph()
    print("RAG Agent ready. Type 'quit' to exit.\n")
    while True:
        query = input("Query: ").strip()
        if query.lower() in ("quit", "exit"):
            break
        if not query:
            continue
        result = await graph.ainvoke({"query": query})
        print(f"\nAnswer:\n{result['answer']}\n")

if __name__ == "__main__":
    asyncio.run(main())
```

**Step 2: Smoke test**

```bash
python -c "from src.agent.graph import build_graph; print('import ok')"
```
Expected: `import ok`

**Step 3: Commit**

```bash
git add src/main.py
git commit -m "feat: cli entry point"
```

---

### Task 10: Run Full Test Suite & Integration Check

**Step 1: Run all tests**

```bash
pytest tests/ -v --tb=short
```
Expected: all PASSED

**Step 2: Start infrastructure and run a live query**

```bash
docker compose up -d
python src/main.py
# Query: What is retrieval augmented generation?
```

**Step 3: Final commit**

```bash
git add .
git commit -m "chore: final cleanup and verified integration"
git push origin main
```

---

## Directory Structure (final)

```
deec/
├── docker-compose.yml
├── searxng/settings.yml
├── pyproject.toml
├── .env.example
├── src/
│   ├── __init__.py
│   ├── main.py
│   └── agent/
│       ├── __init__.py
│       ├── search.py
│       ├── crawler.py
│       ├── store.py
│       ├── llm.py
│       ├── graph.py
│       └── tools/
│           ├── __init__.py
│           ├── sql.py
│           ├── github.py
│           ├── jira.py
│           ├── databricks.py
│           └── aws.py
├── tests/
│   ├── __init__.py
│   ├── test_search.py
│   ├── test_crawler.py
│   ├── test_store.py
│   ├── test_llm.py
│   ├── test_graph.py
│   └── test_tools.py
└── docs/
    └── plans/
        └── 2026-06-11-rag-langgraph-agent.md
```
