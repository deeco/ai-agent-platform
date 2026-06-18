# Running the RAG Agent

## Prerequisites

| Requirement | Version | Check |
|-------------|---------|-------|
| Python | 3.11+ | `python3.11 --version` |
| Docker | 20+ | `docker --version` |
| Docker Compose | v2+ | `docker compose version` |
| Disk space | ~5 GB | For Ollama model + Qdrant data |

---

## First-Time Setup

### 1. Create Python environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows
pip install -e ".[dev]"
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` if needed (defaults work for local Docker setup):

```dotenv
SEARXNG_URL=http://localhost:8080
QDRANT_URL=http://localhost:6333
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=llama3
EMBED_MODEL=all-MiniLM-L6-v2
COLLECTION_NAME=rag_chunks
```

### 3. Start infrastructure

```bash
docker compose up -d
```

Verify all services are healthy:

```bash
docker compose ps
curl -s http://localhost:6333/health          # Qdrant → {"title":"qdrant"}
curl -s "http://localhost:8080/search?q=test&format=json" | head -c 100
```

### 4. Pull the LLM model (once)

```bash
docker compose exec ollama ollama pull llama3
```

> To use a different model, change `OLLAMA_MODEL` in `.env` and pull that model instead.
> Lighter option: `ollama pull llama3.2:1b` (~1 GB)

---

## Running the Agent

```bash
source .venv/bin/activate
python src/main.py
```

```
RAG Agent ready. Type 'quit' to exit.

Query: What is the latest news about LangGraph?

Answer:
Based on the retrieved context, LangGraph is ...
```

Type `quit` or `exit` to stop.

---

## Running Tests

No running services needed — all tests use mocks.

```bash
# Run all tests
.venv/bin/pytest tests/ -v

# Run a specific test file
.venv/bin/pytest tests/test_graph.py -v

# Run a specific test
.venv/bin/pytest tests/test_search.py::test_search_returns_urls -v
```

Expected: **10 passed**.

---

## Stopping Services

```bash
docker compose down           # stop containers, keep data
docker compose down -v        # stop containers, delete all data
```

---

## Using Optional Tool Integrations

Install extra dependencies:

```bash
pip install -e ".[tools]"
```

Tools are available as LangChain `@tool` functions in `src/agent/tools/`. To use them in the agent, import from `src.agent.tools` and bind to an LLM:

```python
from src.agent.tools import get_all_tools
tools = get_all_tools()
```

### SQL Tool

```python
from src.agent.tools.sql import sql_query
result = sql_query.invoke({
    "query": "SELECT name FROM users LIMIT 5",
    "connection_string": "postgresql://user:pass@localhost/mydb"
})
```

### GitHub Tool

```python
from src.agent.tools.github import github_issues
result = github_issues.invoke({
    "repo": "langchain-ai/langchain",
    "token": "ghp_...",
    "state": "open"
})
```

### AWS S3 Tool

```python
from src.agent.tools.aws import aws_s3_list
result = aws_s3_list.invoke({
    "bucket": "my-bucket",
    "prefix": "data/"
})
```

---

## Switching Ollama Models

1. Pull the model:
   ```bash
   docker compose exec ollama ollama pull mistral
   ```
2. Update `.env`:
   ```dotenv
   OLLAMA_MODEL=mistral
   ```
3. Restart the agent.

Available models: https://ollama.com/library

---

## Troubleshooting

### SearXNG returns no results
- Check it's running: `curl http://localhost:8080`
- SearXNG may rate-limit certain engines. Try a different query.

### Qdrant connection refused
- Ensure Docker is running: `docker compose ps`
- Check port isn't already in use: `lsof -i :6333`

### Ollama model not found
```bash
docker compose exec ollama ollama list   # see pulled models
docker compose exec ollama ollama pull llama3
```

### Import errors after `pip install`
Make sure you're using the venv Python, not system Python:
```bash
which python   # should show .venv/bin/python
source .venv/bin/activate
```

### pytest asyncio warnings
Tests require `@pytest.mark.asyncio`. The `asyncio_mode = "strict"` setting in `pyproject.toml` enforces this — add the decorator to any new async tests.
