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
