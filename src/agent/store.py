import uuid
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

VECTOR_SIZE = 384


class VectorStore:
    def __init__(self, url: str, collection: str, model_name: str = "all-MiniLM-L6-v2"):
        self.client = QdrantClient(url=url)
        self.collection = collection
        self.model = SentenceTransformer(model_name)
        self._ensure_collection()

    def _ensure_collection(self):
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection not in existing:
            self.client.create_collection(
                self.collection,
                vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            )

    @staticmethod
    def _to_list(arr) -> list:
        return arr.tolist() if hasattr(arr, "tolist") else list(arr)

    def upsert(self, pages: list[dict]):
        texts = [p["text"] for p in pages]
        raw = self.model.encode(texts)
        vectors = [self._to_list(v) for v in raw]
        points = [
            PointStruct(id=str(uuid.uuid4()), vector=v, payload={"text": t, "url": p["url"]})
            for v, t, p in zip(vectors, texts, pages)
        ]
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        vector = self._to_list(self.model.encode([query])[0])
        hits = self.client.search(collection_name=self.collection, query_vector=vector, limit=top_k)
        return [h.payload for h in hits]
