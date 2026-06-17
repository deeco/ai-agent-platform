from unittest.mock import patch, MagicMock
from src.agent.llm import summarise


def test_summarise_calls_ollama():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "Here is the summary."

    with patch("src.agent.llm.ChatOllama", return_value=mock_llm):
        result = summarise(
            query="What is RAG?",
            context_chunks=[{"text": "RAG stands for Retrieval Augmented Generation.", "url": "https://example.com"}],
            model="llama3",
            base_url="http://localhost:11434",
        )

    assert len(result) > 0
    mock_llm.invoke.assert_called_once()
