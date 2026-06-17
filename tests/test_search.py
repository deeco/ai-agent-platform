import pytest
import respx
import httpx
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
