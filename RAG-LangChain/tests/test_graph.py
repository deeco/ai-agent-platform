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


@pytest.mark.asyncio
async def test_graph_with_executor_node():
    with (
        patch("src.agent.graph.search_web", new=AsyncMock(return_value=["https://example.com"])),
        patch("src.agent.graph.crawl_urls", new=AsyncMock(return_value=[{"url": "https://example.com", "text": "data"}])),
        patch("src.agent.graph.VectorStore") as MockStore,
        patch("src.agent.graph.summarise", return_value="[]"),
    ):
        mock_store_instance = MagicMock()
        mock_store_instance.search.return_value = [{"text": "data", "url": "https://example.com"}]
        MockStore.return_value = mock_store_instance

        from src.agent.graph import build_graph
        graph = build_graph()
        result = await graph.ainvoke({"query": "count events", "tool_steps": []})

    assert "tool_steps" in result
