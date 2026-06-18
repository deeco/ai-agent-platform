from crawl4ai import AsyncWebCrawler


async def crawl_urls(urls: list[str]) -> list[dict]:
    pages = []
    async with AsyncWebCrawler(verbose=False) as crawler:
        for url in urls:
            result = await crawler.arun(url=url)
            if result.success:
                pages.append({"url": url, "text": result.markdown})
    return pages
