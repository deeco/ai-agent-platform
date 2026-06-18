# AI Agent Platform Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Evolve the existing RAG LangGraph agent into a governed, tool-first AI agent platform with a tool registry, policy engine, structured memory, observability, and a multi-step orchestration flow.

**Architecture:** Agents plan via LLM but execute only through a versioned, permission-checked tool registry. Every action produces a structured trace log. State is split across Postgres (structured), pgvector (semantic), and Redis (session). An OPA-based policy layer gates destructive or external tool calls before execution.

**Tech Stack:** Python 3.11, LangGraph 0.2+, FastAPI, Postgres + pgvector, Redis, Qdrant (existing), Ollama / vLLM (LLM), OPA (policy), pytest, Docker Compose

---

## Current State

The repo at `RAG-LangChain/` has:
- `src/agent/graph.py` — 4-node LangGraph: search → crawl → store → answer
- `src/agent/llm.py` — Ollama summariser
- `src/agent/store.py` — Qdrant vector store + sentence-transformers embedder
- `src/agent/tools/{sql,github,jira,aws,databricks}.py` — LangChain `@tool` stubs, not wired to graph
- `src/main.py` — CLI loop
- Tests exist for each component (mocked)

The plan builds on top of this without breaking existing tests.

---

## Phase 1 — Tool Registry + Safe Execution (Foundation)

### Task 1: Add Postgres + Redis to Docker Compose

**Files:**
- Modify: `docker-compose.yml`

**Step 1: Open and edit docker-compose.yml**

Add postgres and redis services alongside the existing searxng/qdrant/ollama entries:

```yaml
  postgres:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_DB: agent_platform
      POSTGRES_USER: agent
      POSTGRES_PASSWORD: agent
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"

volumes:
  pgdata:
```

**Step 2: Start services**

```bash
docker compose up -d postgres redis
docker compose ps
```

Expected: postgres and redis show as `Up`.

**Step 3: Commit**

```bash
git add docker-compose.yml
git commit -m "chore: add postgres+pgvector and redis to compose"
```

---

### Task 2: Tool Registry — Data Model + Schema

**Files:**
- Create: `src/platform/registry/__init__.py`
- Create: `src/platform/registry/schema.py`
- Create: `src/platform/registry/db.py`
- Create: `tests/platform/test_registry.py`

**Step 1: Add platform deps to pyproject.toml**

Append to `[project.dependencies]`:
```toml
    "fastapi>=0.111",
    "uvicorn[standard]>=0.29",
    "asyncpg>=0.29",
    "sqlalchemy[asyncio]>=2.0",
    "redis>=5.0",
    "alembic>=1.13",
    "opentelemetry-api>=1.24",
    "opentelemetry-sdk>=1.24",
    "structlog>=24.1",
```

```bash
pip install -e ".[tools,dev]"
```

**Step 2: Write the failing test**

```python
# tests/platform/test_registry.py
import pytest
from src.platform.registry.schema import ToolDefinition, PermissionLevel


def test_tool_definition_requires_name():
    with pytest.raises(Exception):
        ToolDefinition(name="", description="x", permission=PermissionLevel.READ)


def test_tool_definition_valid():
    t = ToolDefinition(
        name="sql_query",
        version="1.0.0",
        description="Execute a read-only SQL query",
        permission=PermissionLevel.READ,
        allowed_callers=["data-agent"],
    )
    assert t.name == "sql_query"
    assert t.permission == PermissionLevel.READ
```

**Step 3: Run test to verify it fails**

```bash
pytest tests/platform/test_registry.py -v
```
Expected: `ModuleNotFoundError: No module named 'src.platform'`

**Step 4: Create the schema**

```python
# src/platform/registry/__init__.py
# (empty)
```

```python
# src/platform/registry/schema.py
from enum import Enum
from pydantic import BaseModel, field_validator


class PermissionLevel(str, Enum):
    READ = "read"
    WRITE = "write"
    EXTERNAL = "external"
    DESTRUCTIVE = "destructive"


class ToolDefinition(BaseModel):
    name: str
    version: str = "1.0.0"
    description: str
    permission: PermissionLevel
    allowed_callers: list[str] = []
    requires_approval: bool = False

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Tool name cannot be empty")
        return v
```

**Step 5: Run test to verify it passes**

```bash
pytest tests/platform/test_registry.py -v
```
Expected: PASS

**Step 6: Create the DB module**

```python
# src/platform/registry/db.py
import os
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy import String, Boolean, JSON
from sqlalchemy.dialects.postgresql import ARRAY

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+asyncpg://agent:agent@localhost:5432/agent_platform"
)

engine = create_async_engine(DATABASE_URL, echo=False)


class Base(DeclarativeBase):
    pass


class ToolRecord(Base):
    __tablename__ = "tools"
    name: Mapped[str] = mapped_column(String, primary_key=True)
    version: Mapped[str] = mapped_column(String, default="1.0.0")
    description: Mapped[str] = mapped_column(String)
    permission: Mapped[str] = mapped_column(String)
    allowed_callers: Mapped[list] = mapped_column(JSON, default=list)
    requires_approval: Mapped[bool] = mapped_column(Boolean, default=False)


async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
```

**Step 7: Commit**

```bash
git add src/platform/ tests/platform/
git commit -m "feat: tool registry schema and db model"
```

---

### Task 3: Tool Registry — In-Memory Registry with Call Logging

**Files:**
- Create: `src/platform/registry/registry.py`
- Create: `src/platform/registry/call_log.py`
- Modify: `tests/platform/test_registry.py`

**Step 1: Write failing tests**

Add to `tests/platform/test_registry.py`:

```python
import pytest
from src.platform.registry.registry import ToolRegistry
from src.platform.registry.schema import ToolDefinition, PermissionLevel


def test_register_and_lookup():
    reg = ToolRegistry()
    t = ToolDefinition(name="sql_query", description="SQL", permission=PermissionLevel.READ)
    reg.register(t)
    result = reg.get("sql_query")
    assert result.name == "sql_query"


def test_unknown_tool_raises():
    reg = ToolRegistry()
    with pytest.raises(KeyError):
        reg.get("nonexistent_tool")


def test_is_allowed_for_caller():
    reg = ToolRegistry()
    t = ToolDefinition(
        name="delete_table",
        description="DROP TABLE",
        permission=PermissionLevel.DESTRUCTIVE,
        allowed_callers=["admin-agent"],
    )
    reg.register(t)
    assert reg.is_allowed("delete_table", caller="admin-agent") is True
    assert reg.is_allowed("delete_table", caller="data-agent") is False
```

**Step 2: Run to verify failure**

```bash
pytest tests/platform/test_registry.py::test_register_and_lookup -v
```
Expected: `ImportError`

**Step 3: Implement registry**

```python
# src/platform/registry/registry.py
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
```

**Step 4: Run tests to verify pass**

```bash
pytest tests/platform/test_registry.py -v
```
Expected: all PASS

**Step 5: Create call log schema**

```python
# src/platform/registry/call_log.py
import time
import uuid
from pydantic import BaseModel, Field


class ToolCallRecord(BaseModel):
    call_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tool_name: str
    caller: str
    inputs: dict
    output: str | None = None
    error: str | None = None
    started_at: float = Field(default_factory=time.time)
    finished_at: float | None = None
    approved: bool = True

    @property
    def duration_ms(self) -> float | None:
        if self.finished_at is None:
            return None
        return (self.finished_at - self.started_at) * 1000
```

**Step 6: Commit**

```bash
git add src/platform/registry/ tests/platform/
git commit -m "feat: in-memory tool registry with caller ACL and call log schema"
```

---

### Task 4: Wrap Existing Tools in Registry

**Files:**
- Create: `src/platform/tools/__init__.py`
- Create: `src/platform/tools/catalog.py`
- Modify: `tests/platform/test_registry.py`

**Step 1: Write test for catalog**

```python
# add to tests/platform/test_registry.py
from src.platform.tools.catalog import build_default_registry


def test_catalog_registers_core_tools():
    reg = build_default_registry()
    tools = {t.name for t in reg.list_tools()}
    assert "sql_query" in tools
    assert "github_issues" in tools
```

**Step 2: Run to verify failure**

```bash
pytest tests/platform/test_registry.py::test_catalog_registers_core_tools -v
```

**Step 3: Create catalog**

```python
# src/platform/tools/__init__.py
# (empty)
```

```python
# src/platform/tools/catalog.py
from src.platform.registry.registry import ToolRegistry
from src.platform.registry.schema import ToolDefinition, PermissionLevel


def build_default_registry() -> ToolRegistry:
    reg = ToolRegistry()

    tools = [
        ToolDefinition(
            name="sql_query",
            description="Execute a read-only SQL query against a configured database",
            permission=PermissionLevel.READ,
        ),
        ToolDefinition(
            name="github_issues",
            description="List GitHub issues for a repository",
            permission=PermissionLevel.READ,
        ),
        ToolDefinition(
            name="jira_issues",
            description="List Jira issues for a project",
            permission=PermissionLevel.READ,
        ),
        ToolDefinition(
            name="databricks_run_job",
            description="Trigger a Databricks job run",
            permission=PermissionLevel.WRITE,
            requires_approval=True,
        ),
        ToolDefinition(
            name="aws_describe_instances",
            description="Describe EC2 instances",
            permission=PermissionLevel.READ,
        ),
    ]

    for t in tools:
        reg.register(t)

    return reg
```

**Step 4: Run tests**

```bash
pytest tests/platform/test_registry.py -v
```
Expected: all PASS

**Step 5: Commit**

```bash
git add src/platform/tools/ tests/platform/
git commit -m "feat: default tool catalog with permission levels"
```

---

## Phase 2 — Orchestration + Memory

### Task 5: Structured Trace Logger

**Files:**
- Create: `src/platform/observability/__init__.py`
- Create: `src/platform/observability/tracer.py`
- Create: `tests/platform/test_tracer.py`

**Step 1: Write failing test**

```python
# tests/platform/test_tracer.py
import pytest
from src.platform.observability.tracer import AgentTracer


def test_tracer_records_tool_call():
    tracer = AgentTracer(agent_id="test-agent", run_id="run-001")
    tracer.record_tool_call(
        tool_name="sql_query",
        inputs={"query": "SELECT 1"},
        output="1",
    )
    events = tracer.get_events()
    assert len(events) == 1
    assert events[0]["tool_name"] == "sql_query"
    assert events[0]["output"] == "1"


def test_tracer_records_error():
    tracer = AgentTracer(agent_id="test-agent", run_id="run-002")
    tracer.record_tool_call(
        tool_name="sql_query",
        inputs={"query": "DROP TABLE"},
        error="permission denied",
    )
    events = tracer.get_events()
    assert events[0]["error"] == "permission denied"


def test_tracer_exports_json():
    import json
    tracer = AgentTracer(agent_id="test-agent", run_id="run-003")
    tracer.record_tool_call(tool_name="github_issues", inputs={}, output="#1: fix bug")
    export = json.loads(tracer.to_json())
    assert export["agent_id"] == "test-agent"
    assert len(export["events"]) == 1
```

**Step 2: Run to verify failure**

```bash
pytest tests/platform/test_tracer.py -v
```

**Step 3: Implement tracer**

```python
# src/platform/observability/__init__.py
# (empty)
```

```python
# src/platform/observability/tracer.py
import json
import time
import uuid


class AgentTracer:
    def __init__(self, agent_id: str, run_id: str):
        self.agent_id = agent_id
        self.run_id = run_id
        self._events: list[dict] = []

    def record_tool_call(
        self,
        tool_name: str,
        inputs: dict,
        output: str | None = None,
        error: str | None = None,
    ) -> None:
        self._events.append(
            {
                "event_id": str(uuid.uuid4()),
                "tool_name": tool_name,
                "inputs": inputs,
                "output": output,
                "error": error,
                "timestamp": time.time(),
            }
        )

    def get_events(self) -> list[dict]:
        return list(self._events)

    def to_json(self) -> str:
        return json.dumps(
            {
                "agent_id": self.agent_id,
                "run_id": self.run_id,
                "events": self._events,
            }
        )
```

**Step 4: Run tests**

```bash
pytest tests/platform/test_tracer.py -v
```
Expected: all PASS

**Step 5: Commit**

```bash
git add src/platform/observability/ tests/platform/test_tracer.py
git commit -m "feat: agent tracer for structured tool call logging"
```

---

### Task 6: Memory Layer — Session Memory (Redis) + Structured Memory (Postgres)

**Files:**
- Create: `src/platform/memory/__init__.py`
- Create: `src/platform/memory/session.py`
- Create: `src/platform/memory/structured.py`
- Create: `tests/platform/test_memory.py`

**Step 1: Write failing tests**

```python
# tests/platform/test_memory.py
import pytest
from unittest.mock import MagicMock, patch


def test_session_memory_set_get():
    from src.platform.memory.session import SessionMemory
    mock_redis = MagicMock()
    mock_redis.get.return_value = b'{"key": "value"}'
    mem = SessionMemory(session_id="sess-001", client=mock_redis)
    mem.set("key", "value")
    result = mem.get("key")
    assert result == {"key": "value"}


def test_session_memory_missing_key_returns_none():
    from src.platform.memory.session import SessionMemory
    mock_redis = MagicMock()
    mock_redis.get.return_value = None
    mem = SessionMemory(session_id="sess-002", client=mock_redis)
    assert mem.get("missing") is None
```

**Step 2: Run to verify failure**

```bash
pytest tests/platform/test_memory.py -v
```

**Step 3: Implement session memory**

```python
# src/platform/memory/__init__.py
# (empty)
```

```python
# src/platform/memory/session.py
import json
from typing import Any


class SessionMemory:
    def __init__(self, session_id: str, client):
        self.session_id = session_id
        self._client = client

    def _key(self, field: str) -> str:
        return f"session:{self.session_id}:{field}"

    def set(self, field: str, value: Any, ttl: int = 3600) -> None:
        self._client.setex(self._key(field), ttl, json.dumps(value))

    def get(self, field: str) -> Any | None:
        raw = self._client.get(self._key(field))
        if raw is None:
            return None
        return json.loads(raw)

    def clear(self) -> None:
        pattern = f"session:{self.session_id}:*"
        keys = self._client.keys(pattern)
        if keys:
            self._client.delete(*keys)
```

**Step 4: Implement structured memory stub** (Postgres writes deferred to Task 9 when DB is running)

```python
# src/platform/memory/structured.py
from dataclasses import dataclass, field
from typing import Any


@dataclass
class FactRecord:
    agent_id: str
    key: str
    value: Any
    source_tool: str = ""


class StructuredMemory:
    """In-memory implementation; swap backing store for Postgres in production."""

    def __init__(self):
        self._facts: dict[tuple[str, str], FactRecord] = {}

    def store(self, agent_id: str, key: str, value: Any, source_tool: str = "") -> None:
        self._facts[(agent_id, key)] = FactRecord(
            agent_id=agent_id, key=key, value=value, source_tool=source_tool
        )

    def recall(self, agent_id: str, key: str) -> Any | None:
        record = self._facts.get((agent_id, key))
        return record.value if record else None

    def all_facts(self, agent_id: str) -> list[FactRecord]:
        return [v for k, v in self._facts.items() if k[0] == agent_id]
```

**Step 5: Run tests**

```bash
pytest tests/platform/test_memory.py -v
```
Expected: all PASS

**Step 6: Commit**

```bash
git add src/platform/memory/ tests/platform/test_memory.py
git commit -m "feat: session memory (Redis) and structured memory layer"
```

---

### Task 7: Policy Engine

**Files:**
- Create: `src/platform/policy/__init__.py`
- Create: `src/platform/policy/engine.py`
- Create: `src/platform/policy/rules.py`
- Create: `tests/platform/test_policy.py`

**Step 1: Write failing tests**

```python
# tests/platform/test_policy.py
import pytest
from src.platform.policy.engine import PolicyEngine
from src.platform.policy.rules import RULES_DEFAULT
from src.platform.registry.schema import PermissionLevel


def test_read_tool_always_allowed():
    engine = PolicyEngine(rules=RULES_DEFAULT)
    decision = engine.evaluate(
        tool_name="sql_query",
        permission=PermissionLevel.READ,
        caller="any-agent",
        inputs={"query": "SELECT id FROM users"},
    )
    assert decision.allowed is True


def test_destructive_requires_approval():
    engine = PolicyEngine(rules=RULES_DEFAULT)
    decision = engine.evaluate(
        tool_name="delete_table",
        permission=PermissionLevel.DESTRUCTIVE,
        caller="data-agent",
        inputs={},
    )
    assert decision.allowed is False
    assert "approval" in decision.reason.lower()


def test_write_tool_blocked_for_readonly_agents():
    engine = PolicyEngine(rules=RULES_DEFAULT)
    decision = engine.evaluate(
        tool_name="databricks_run_job",
        permission=PermissionLevel.WRITE,
        caller="readonly-agent",
        inputs={},
    )
    assert decision.allowed is False
```

**Step 2: Run to verify failure**

```bash
pytest tests/platform/test_policy.py -v
```

**Step 3: Implement policy engine**

```python
# src/platform/policy/__init__.py
# (empty)
```

```python
# src/platform/policy/rules.py
from src.platform.registry.schema import PermissionLevel
from typing import Callable


PolicyRule = Callable[[str, PermissionLevel, str, dict], tuple[bool, str]]


def _block_destructive(tool_name, permission, caller, inputs):
    if permission == PermissionLevel.DESTRUCTIVE:
        return False, "destructive tools require explicit human approval"
    return True, ""


def _block_write_for_readonly(tool_name, permission, caller, inputs):
    if permission == PermissionLevel.WRITE and "readonly" in caller:
        return False, f"caller '{caller}' does not have write permission"
    return True, ""


RULES_DEFAULT: list[PolicyRule] = [
    _block_destructive,
    _block_write_for_readonly,
]
```

```python
# src/platform/policy/engine.py
from dataclasses import dataclass
from src.platform.registry.schema import PermissionLevel
from src.platform.policy.rules import PolicyRule


@dataclass
class PolicyDecision:
    allowed: bool
    reason: str = ""


class PolicyEngine:
    def __init__(self, rules: list[PolicyRule]):
        self._rules = rules

    def evaluate(
        self,
        tool_name: str,
        permission: PermissionLevel,
        caller: str,
        inputs: dict,
    ) -> PolicyDecision:
        for rule in self._rules:
            allowed, reason = rule(tool_name, permission, caller, inputs)
            if not allowed:
                return PolicyDecision(allowed=False, reason=reason)
        return PolicyDecision(allowed=True)
```

**Step 4: Run tests**

```bash
pytest tests/platform/test_policy.py -v
```
Expected: all PASS

**Step 5: Commit**

```bash
git add src/platform/policy/ tests/platform/test_policy.py
git commit -m "feat: policy engine with pluggable rules"
```

---

### Task 8: Governed Tool Executor

**Files:**
- Create: `src/platform/executor.py`
- Create: `tests/platform/test_executor.py`

This is the critical integration layer: registry + policy + tracer → safe execution.

**Step 1: Write failing tests**

```python
# tests/platform/test_executor.py
import pytest
from unittest.mock import MagicMock
from src.platform.executor import ToolExecutor
from src.platform.registry.registry import ToolRegistry
from src.platform.registry.schema import ToolDefinition, PermissionLevel
from src.platform.policy.engine import PolicyEngine
from src.platform.policy.rules import RULES_DEFAULT
from src.platform.observability.tracer import AgentTracer


def _build_executor(extra_tools=None):
    reg = ToolRegistry()
    reg.register(ToolDefinition(
        name="echo", description="echo", permission=PermissionLevel.READ
    ))
    if extra_tools:
        for t in extra_tools:
            reg.register(t)
    policy = PolicyEngine(rules=RULES_DEFAULT)
    tracer = AgentTracer(agent_id="test", run_id="r1")
    impl_map = {"echo": lambda inputs: f"echo: {inputs.get('text', '')}"}
    return ToolExecutor(registry=reg, policy=policy, tracer=tracer, impl_map=impl_map)


def test_allowed_tool_executes():
    ex = _build_executor()
    result = ex.call("echo", caller="any-agent", inputs={"text": "hello"})
    assert result == "echo: hello"


def test_blocked_tool_raises():
    ex = _build_executor(extra_tools=[
        ToolDefinition(name="drop", description="drop", permission=PermissionLevel.DESTRUCTIVE)
    ])
    with pytest.raises(PermissionError, match="approval"):
        ex.call("drop", caller="agent", inputs={})


def test_unknown_tool_raises():
    ex = _build_executor()
    with pytest.raises(KeyError):
        ex.call("nonexistent", caller="agent", inputs={})


def test_call_is_traced():
    ex = _build_executor()
    ex.call("echo", caller="any-agent", inputs={"text": "trace me"})
    events = ex.tracer.get_events()
    assert len(events) == 1
    assert events[0]["tool_name"] == "echo"
    assert events[0]["error"] is None
```

**Step 2: Run to verify failure**

```bash
pytest tests/platform/test_executor.py -v
```

**Step 3: Implement executor**

```python
# src/platform/executor.py
from typing import Callable, Any
from src.platform.registry.registry import ToolRegistry
from src.platform.policy.engine import PolicyEngine
from src.platform.observability.tracer import AgentTracer
import time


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

        impl = self._impl.get(tool_name)
        if impl is None:
            raise NotImplementedError(f"No implementation registered for tool '{tool_name}'")

        try:
            output = impl(inputs)
            self.tracer.record_tool_call(tool_name=tool_name, inputs=inputs, output=str(output))
            return output
        except Exception as exc:
            self.tracer.record_tool_call(tool_name=tool_name, inputs=inputs, error=str(exc))
            raise
```

**Step 4: Run tests**

```bash
pytest tests/platform/test_executor.py -v
```
Expected: all PASS

**Step 5: Run full suite to confirm no regressions**

```bash
pytest -v
```
Expected: all PASS (existing `tests/` and new `tests/platform/`)

**Step 6: Commit**

```bash
git add src/platform/executor.py tests/platform/test_executor.py
git commit -m "feat: governed tool executor — registry + policy + tracer integration"
```

---

## Phase 3 — Agent Runtime + Orchestration

### Task 9: Planner Agent (LLM → structured action)

The goal is: LLM produces a *structured plan* (list of tool calls), not free text. The executor then runs each step.

**Files:**
- Create: `src/platform/agent/__init__.py`
- Create: `src/platform/agent/planner.py`
- Create: `tests/platform/test_planner.py`

**Step 1: Write failing tests**

```python
# tests/platform/test_planner.py
import pytest
from unittest.mock import MagicMock, patch
from src.platform.agent.planner import Planner, ToolCallPlan


def test_planner_produces_structured_plan():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(
        content='[{"tool": "sql_query", "inputs": {"query": "SELECT COUNT(*) FROM events"}}]'
    )
    planner = Planner(llm=mock_llm, available_tools=["sql_query", "github_issues"])
    plan = planner.plan("How many events are there?")
    assert len(plan) == 1
    assert plan[0].tool == "sql_query"
    assert "SELECT" in plan[0].inputs["query"]


def test_planner_returns_empty_on_invalid_json():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="I don't know how to help with that.")
    planner = Planner(llm=mock_llm, available_tools=["sql_query"])
    plan = planner.plan("something unparseable")
    assert plan == []
```

**Step 2: Run to verify failure**

```bash
pytest tests/platform/test_planner.py -v
```

**Step 3: Implement planner**

```python
# src/platform/agent/__init__.py
# (empty)
```

```python
# src/platform/agent/planner.py
import json
import re
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, SystemMessage


SYSTEM_PROMPT = """You are a planning agent. Given a user request and a list of available tools,
respond ONLY with a valid JSON array of tool calls. Each element must have:
  - "tool": tool name (must be one of the available tools)
  - "inputs": dict of input arguments

If you cannot help, return an empty array: []

Available tools: {tools}
"""


class ToolCallPlan(BaseModel):
    tool: str
    inputs: dict


class Planner:
    def __init__(self, llm, available_tools: list[str]):
        self._llm = llm
        self._tools = available_tools

    def plan(self, goal: str) -> list[ToolCallPlan]:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT.format(tools=", ".join(self._tools))),
            HumanMessage(content=goal),
        ]
        response = self._llm.invoke(messages)
        raw = response.content.strip()

        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            return []

        try:
            data = json.loads(match.group(0))
            return [ToolCallPlan(**item) for item in data if "tool" in item]
        except (json.JSONDecodeError, TypeError):
            return []
```

**Step 4: Run tests**

```bash
pytest tests/platform/test_planner.py -v
```
Expected: all PASS

**Step 5: Commit**

```bash
git add src/platform/agent/ tests/platform/test_planner.py
git commit -m "feat: structured planner agent — LLM produces JSON tool call plan"
```

---

### Task 10: Agent Runner — Plan + Execute + Observe Loop

**Files:**
- Create: `src/platform/agent/runner.py`
- Create: `tests/platform/test_runner.py`

**Step 1: Write failing tests**

```python
# tests/platform/test_runner.py
import pytest
from unittest.mock import MagicMock
from src.platform.agent.runner import AgentRunner
from src.platform.agent.planner import Planner, ToolCallPlan
from src.platform.executor import ToolExecutor
from src.platform.registry.registry import ToolRegistry
from src.platform.registry.schema import ToolDefinition, PermissionLevel
from src.platform.policy.engine import PolicyEngine
from src.platform.policy.rules import RULES_DEFAULT
from src.platform.observability.tracer import AgentTracer


def _build_runner(plan_steps, tool_impl):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="[]")

    planner = MagicMock(spec=Planner)
    planner.plan.return_value = plan_steps

    reg = ToolRegistry()
    reg.register(ToolDefinition(name="echo", description="echo", permission=PermissionLevel.READ))
    policy = PolicyEngine(rules=RULES_DEFAULT)
    tracer = AgentTracer(agent_id="runner-test", run_id="r1")
    executor = ToolExecutor(registry=reg, policy=policy, tracer=tracer, impl_map={"echo": tool_impl})

    return AgentRunner(planner=planner, executor=executor, tracer=tracer, agent_id="runner-test")


def test_runner_executes_plan_steps():
    plan = [ToolCallPlan(tool="echo", inputs={"text": "hello"})]
    runner = _build_runner(plan, lambda inp: f"echo: {inp['text']}")
    result = runner.run("say hello")
    assert result["steps"][0]["output"] == "echo: hello"
    assert result["steps"][0]["tool"] == "echo"


def test_runner_records_error_without_raising():
    plan = [ToolCallPlan(tool="echo", inputs={})]

    def failing_impl(inp):
        raise ValueError("tool failure")

    runner = _build_runner(plan, failing_impl)
    result = runner.run("trigger failure")
    assert result["steps"][0]["error"] is not None
    assert "failure" in result["steps"][0]["error"]
```

**Step 2: Run to verify failure**

```bash
pytest tests/platform/test_runner.py -v
```

**Step 3: Implement runner**

```python
# src/platform/agent/runner.py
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
```

**Step 4: Run all tests**

```bash
pytest -v
```
Expected: all PASS

**Step 5: Commit**

```bash
git add src/platform/agent/runner.py tests/platform/test_runner.py
git commit -m "feat: agent runner — plan/execute/observe loop"
```

---

## Phase 4 — FastAPI Service + Wire to Existing Graph

### Task 11: FastAPI App (tool registry + agent endpoint)

**Files:**
- Create: `src/platform/api/__init__.py`
- Create: `src/platform/api/app.py`
- Create: `tests/platform/test_api.py`

**Step 1: Write failing tests**

```python
# tests/platform/test_api.py
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock


def test_list_tools():
    from src.platform.api.app import create_app
    app = create_app()
    client = TestClient(app)
    resp = client.get("/tools")
    assert resp.status_code == 200
    tools = resp.json()
    assert any(t["name"] == "sql_query" for t in tools)


def test_run_agent_returns_steps():
    from src.platform.api.app import create_app

    mock_runner = MagicMock()
    mock_runner.run.return_value = {
        "goal": "test",
        "agent_id": "api-agent",
        "steps": [{"tool": "echo", "inputs": {}, "output": "hi", "error": None}],
        "trace": [],
    }

    with patch("src.platform.api.app.build_agent_runner", return_value=mock_runner):
        app = create_app()
        client = TestClient(app)
        resp = client.post("/run", json={"goal": "test", "agent_id": "api-agent"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["steps"][0]["tool"] == "echo"
```

**Step 2: Run to verify failure**

```bash
pytest tests/platform/test_api.py -v
```

**Step 3: Implement API**

```python
# src/platform/api/__init__.py
# (empty)
```

```python
# src/platform/api/app.py
import os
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
import uuid


class RunRequest(BaseModel):
    goal: str
    agent_id: str = "default-agent"


def build_agent_runner(agent_id: str = "default-agent") -> AgentRunner:
    registry = build_default_registry()
    policy = PolicyEngine(rules=RULES_DEFAULT)
    tracer = AgentTracer(agent_id=agent_id, run_id=str(uuid.uuid4()))

    impl_map = {}  # wire real tool implementations here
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
```

**Step 4: Run tests**

```bash
pytest tests/platform/test_api.py -v
```
Expected: all PASS

**Step 5: Run full suite**

```bash
pytest -v
```
Expected: all PASS

**Step 6: Commit**

```bash
git add src/platform/api/ tests/platform/test_api.py
git commit -m "feat: FastAPI service — /tools, /health, /run endpoints"
```

---

### Task 12: Wire Platform into Existing Graph (optional node)

The existing `src/agent/graph.py` runs: search → crawl → store → answer.
Add an optional `node_execute` that runs governed tool calls after `answer`, only when the plan contains actionable steps.

**Files:**
- Modify: `src/agent/graph.py`
- Modify: `tests/test_graph.py`

**Step 1: Write failing test**

Add to `tests/test_graph.py`:

```python
@pytest.mark.asyncio
async def test_graph_with_executor_node():
    with (
        patch("src.agent.graph.search_web", new=AsyncMock(return_value=["https://example.com"])),
        patch("src.agent.graph.crawl_urls", new=AsyncMock(return_value=[{"url": "https://example.com", "text": "data"}])),
        patch("src.agent.graph.VectorStore") as MockStore,
        patch("src.agent.graph.summarise", return_value="[]"),  # empty plan → no tool calls
    ):
        mock_store_instance = MagicMock()
        mock_store_instance.search.return_value = [{"text": "data", "url": "https://example.com"}]
        MockStore.return_value = mock_store_instance

        from src.agent.graph import build_graph
        graph = build_graph()
        result = await graph.ainvoke({"query": "count events", "tool_steps": []})

    assert "tool_steps" in result
```

**Step 2: Run to verify failure**

```bash
pytest tests/test_graph.py -v
```

**Step 3: Extend AgentState and add node**

In `src/agent/graph.py`, update `AgentState` and add node:

```python
class AgentState(TypedDict):
    query: str
    urls: list[str]
    pages: list[dict]
    chunks: list[dict]
    answer: str
    tool_steps: list[dict]  # NEW


def node_execute(state: AgentState) -> AgentState:
    """Parse answer as a JSON plan and run governed tool calls."""
    import json, re
    from src.platform.agent.planner import ToolCallPlan
    from src.platform.tools.catalog import build_default_registry
    from src.platform.policy.engine import PolicyEngine
    from src.platform.policy.rules import RULES_DEFAULT
    from src.platform.observability.tracer import AgentTracer
    from src.platform.executor import ToolExecutor
    import uuid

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
```

Wire into graph after `answer`:

```python
g.add_node("execute", node_execute)
g.add_edge("answer", "execute")
g.add_edge("execute", END)
```

Remove old `g.add_edge("answer", END)`.

**Step 4: Run all tests**

```bash
pytest -v
```
Expected: all PASS

**Step 5: Commit**

```bash
git add src/agent/graph.py tests/test_graph.py
git commit -m "feat: wire governed executor node into existing LangGraph pipeline"
```

---

## Final Verification

**Step 1: Run full test suite**

```bash
pytest -v --tb=short
```
Expected: all PASS, zero failures.

**Step 2: Start the API server**

```bash
uvicorn src.platform.api.app:app --reload --port 8100
```

**Step 3: Smoke test**

```bash
curl http://localhost:8100/health
# → {"status":"ok"}

curl http://localhost:8100/tools | python3 -m json.tool | head -20
# → list of registered tools with permissions

curl -X POST http://localhost:8100/run \
  -H "Content-Type: application/json" \
  -d '{"goal": "What issues are open in the repo?", "agent_id": "smoke-test"}'
# → {"goal": ..., "steps": [...], "trace": [...]}
```

**Step 4: Tag the release**

```bash
git tag v0.2.0-platform-foundation
git push origin main --tags
```

---

## What This Plan Delivers

| Component | Location | Status after plan |
|---|---|---|
| Tool Registry | `src/platform/registry/` | Built + tested |
| Policy Engine | `src/platform/policy/` | Built + tested |
| Agent Tracer | `src/platform/observability/` | Built + tested |
| Session Memory | `src/platform/memory/session.py` | Built + tested |
| Structured Memory | `src/platform/memory/structured.py` | In-memory stub |
| Tool Executor | `src/platform/executor.py` | Built + tested |
| Planner Agent | `src/platform/agent/planner.py` | Built + tested |
| Agent Runner | `src/platform/agent/runner.py` | Built + tested |
| FastAPI Service | `src/platform/api/app.py` | Built + tested |
| Graph Integration | `src/agent/graph.py` | Extended + tested |

**Not in scope (Phase 4+):** Kafka event bus, distributed workers, Postgres-backed memory persistence, Temporal workflows, vLLM swap.
