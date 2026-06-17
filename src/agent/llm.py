from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

PROMPT_TEMPLATE = """Answer the question using only the context below.
If the context is insufficient, say so.

Context:
{context}

Question: {query}

Answer:"""


def summarise(query: str, context_chunks: list[dict], model: str, base_url: str) -> str:
    context = "\n\n".join(
        f"[{c['url']}]\n{c['text'][:1000]}" for c in context_chunks
    )
    prompt = PROMPT_TEMPLATE.format(context=context, query=query)
    llm = ChatOllama(model=model, base_url=base_url)
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content
