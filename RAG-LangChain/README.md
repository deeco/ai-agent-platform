# RAG-LangGraph Agent

A local-first Retrieval-Augmented Generation (RAG) agent built with LangGraph and LangChain. It searches the web via SearXNG, crawls pages with Crawl4AI, embeds content into Qdrant, and answers queries using a local Ollama LLM — all running on your machine with no external API calls.

## Architecture

```
User Query
    │
    ▼
SearXNG (web search aggregator)
    │  list of URLs
    ▼
Crawl4AI (browser + markdown extraction)
    │  clean text
    ▼
SentenceTransformers (all-MiniLM-L6-v2 embeddings)
    │  vectors
    ▼
Qdrant (vector DB — similarity search)
    │  relevant chunks
    ▼
Ollama (local LLM — llama3)
    │
    ▼
Answer
```

Optional tool integrations: SQL, GitHub, Jira, Databricks, AWS S3.

## Requirements

- Python 3.11+
- Docker + Docker Compose
- ~4 GB disk for the llama3 model

## Quick Start

### 1. Clone and set up Python environment

```bash
git clone https://github.com/deeco/RAG-Langchain.git
cd RAG-Langchain

python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env if you need non-default ports or a different Ollama model
```

### 3. Start infrastructure

```bash
docker compose up -d
```

This starts:
- **SearXNG** on http://localhost:8080 — privacy-preserving metasearch engine
- **Qdrant** on http://localhost:6333 — vector database
- **Ollama** on http://localhost:11434 — local LLM runtime

### 4. Pull the LLM model (first time only)

```bash
docker compose exec ollama ollama pull llama3
```

> Takes a few minutes depending on connection speed (~4 GB download).

### 5. Run the agent

```bash
python src/main.py
```

```
RAG Agent ready. Type 'quit' to exit.

Query: What is retrieval augmented generation?
Answer: ...
```

## Running Tests

```bash
pytest tests/ -v
```

Expected output: **10 passed**.

## Optional Tool Integrations

Install extra dependencies for tool support:

```bash
pip install -e ".[tools]"
```

| Tool | Package | Usage |
|------|---------|-------|
| SQL | `sqlalchemy` | Query any SQLAlchemy-compatible database |
| GitHub | `PyGithub` | List issues from a repository |
| Jira | `atlassian-python-api` | Search issues via JQL |
| Databricks | `databricks-sdk` | Run SQL on a warehouse |
| AWS S3 | `boto3` | List objects in a bucket |

## Project Structure

```
.
├── docker-compose.yml          # Infrastructure (SearXNG, Qdrant, Ollama)
├── searxng/settings.yml        # SearXNG configuration
├── pyproject.toml              # Python project + dependencies
├── .env.example                # Environment variable template
├── src/
│   ├── main.py                 # CLI entry point
│   └── agent/
│       ├── search.py           # SearXNG client
│       ├── crawler.py          # Crawl4AI web crawler
│       ├── store.py            # Qdrant vector store
│       ├── llm.py              # Ollama LLM summariser
│       ├── graph.py            # LangGraph state machine
│       └── tools/              # Optional tool integrations
│           ├── sql.py
│           ├── github.py
│           ├── jira.py
│           ├── databricks.py
│           └── aws.py
└── tests/                      # Unit tests (pytest)
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SEARXNG_URL` | `http://localhost:8080` | SearXNG base URL |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant base URL |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama base URL |
| `OLLAMA_MODEL` | `llama3` | Model name to use |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformers model |
| `COLLECTION_NAME` | `rag_chunks` | Qdrant collection name |

## Stopping Infrastructure

```bash
docker compose down          # stop containers (data preserved)
docker compose down -v       # stop and delete all data volumes
```
