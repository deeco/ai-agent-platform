# RAG-LangGraph Agent — Claude Code Instructions

## Project Overview

Local-first RAG agent: SearXNG → Crawl4AI → Qdrant (SentenceTransformers) → Ollama.
LangGraph drives the pipeline as a state machine. Optional LangChain tools for SQL, GitHub, Jira, Databricks, AWS.

## Python Environment

**Always use the project venv:**
```bash
source .venv/bin/activate
# or prefix commands:
.venv/bin/python ...
.venv/bin/pytest ...
```

Python version: **3.11** (not system Python, not 3.14).
Created with: `python3.11 -m venv .venv`

Install: `pip install -e ".[dev]"` — core + dev deps.
Install tools: `pip install -e ".[tools]"` — optional integrations.

## Running Tests

```bash
.venv/bin/pytest tests/ -v
```

All 10 tests should pass. Tests use mocks — no live services required.

## Infrastructure

```bash
docker compose up -d          # start SearXNG, Qdrant, Ollama
docker compose down           # stop (data preserved)
docker compose down -v        # stop + wipe volumes
```

First-time model pull:
```bash
docker compose exec ollama ollama pull llama3
```

## Key Files

| File | Purpose |
|------|---------|
| `src/agent/graph.py` | LangGraph state machine — main pipeline |
| `src/agent/search.py` | SearXNG async HTTP client |
| `src/agent/crawler.py` | Crawl4AI page extraction |
| `src/agent/store.py` | Qdrant vector store + SentenceTransformers |
| `src/agent/llm.py` | Ollama ChatOllama summariser |
| `src/agent/tools/` | Optional LangChain @tool integrations |
| `src/main.py` | Interactive CLI entry point |
| `docker-compose.yml` | Infrastructure definition |
| `.env.example` | All configurable env vars |

## Architecture Pattern

The LangGraph graph in `graph.py` wires four nodes:
1. `search` — calls `search_web()`, returns list of URLs
2. `crawl` — calls `crawl_urls()`, returns list of `{url, text}` dicts
3. `store` — upserts pages into Qdrant, retrieves top-k similar chunks
4. `answer` — passes chunks + query to Ollama, returns answer string

State type: `AgentState` (TypedDict) with keys: `query`, `urls`, `pages`, `chunks`, `answer`.

## Adding New Tools

Create `src/agent/tools/mytool.py`:
```python
from langchain_core.tools import tool

@tool
def my_tool(param: str) -> str:
    """One-line description used by the agent for routing."""
    ...
```

Register it in `src/agent/tools/__init__.py` inside `get_all_tools()` with a try/except import block (tools have optional deps).

## Known Issues / Gotchas

- `VectorStore._to_list()` exists because `model.encode()` returns numpy arrays in production but plain lists in mocks — both are handled.
- The `tools/__init__.py` uses lazy imports with try/except because tool deps (`atlassian`, `databricks-sdk`, `boto3`) are optional and not installed in the dev venv by default.
- `pyproject.toml` uses `setuptools.build_meta` (not `setuptools.backends.legacy:build`) for Python 3.11 compatibility.
- pytest asyncio mode is set to `STRICT` in `pyproject.toml` — async tests need `@pytest.mark.asyncio`.

## Commit Convention

```
feat: short description       # new functionality
fix: short description        # bug fix
chore: short description      # config, deps, tooling
test: short description       # test-only changes
```
