import httpx


async def search_web(query: str, *, base_url: str, max_results: int = 5) -> list[str]:
    params = {"q": query, "format": "json", "pageno": 1}
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.get(f"{base_url}/search", params=params)
        r.raise_for_status()
    results = r.json().get("results", [])
    return [item["url"] for item in results[:max_results]]
