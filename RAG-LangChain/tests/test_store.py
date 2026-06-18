import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture
def mock_qdrant(mocker):
    return mocker.patch("src.agent.store.QdrantClient")


@pytest.fixture
def mock_model(mocker):
    m = MagicMock()
    m.encode.return_value = [[0.1] * 384]
    mocker.patch("src.agent.store.SentenceTransformer", return_value=m)
    return m


def test_upsert_creates_points(mock_qdrant, mock_model):
    from src.agent.store import VectorStore
    vs = VectorStore(url="http://localhost:6333", collection="test")
    vs.upsert([{"url": "https://example.com", "text": "hello world"}])
    mock_qdrant.return_value.upsert.assert_called_once()


def test_search_returns_texts(mock_qdrant, mock_model):
    from src.agent.store import VectorStore
    hit = MagicMock()
    hit.payload = {"text": "relevant chunk", "url": "https://example.com"}
    mock_qdrant.return_value.search.return_value = [hit]

    vs = VectorStore(url="http://localhost:6333", collection="test")
    results = vs.search("query", top_k=1)
    assert results[0]["text"] == "relevant chunk"
