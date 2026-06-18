import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock


def test_health_endpoint():
    from src.platform.api.app import create_app
    app = create_app()
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_list_tools():
    from src.platform.api.app import create_app
    app = create_app()
    client = TestClient(app)
    resp = client.get("/tools")
    assert resp.status_code == 200
    tools = resp.json()
    assert isinstance(tools, list)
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
