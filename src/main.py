import asyncio
import os
from dotenv import load_dotenv
from src.agent.graph import build_graph

load_dotenv()


async def main():
    graph = build_graph()
    print("RAG Agent ready. Type 'quit' to exit.\n")
    while True:
        query = input("Query: ").strip()
        if query.lower() in ("quit", "exit"):
            break
        if not query:
            continue
        result = await graph.ainvoke({"query": query})
        print(f"\nAnswer:\n{result['answer']}\n")


if __name__ == "__main__":
    asyncio.run(main())
