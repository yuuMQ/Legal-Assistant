# Vector Store with Qdrant - Qdrant Vector Database - Vibe Coding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from typing import List, Dict, Optional
import uuid

COLLECTION_NAME = 'legal_docs'

class VectorStore:
    def __init__(self, host='localhost', port=6333):
        self.client = QdrantClient(host=host, port=port)
        self._ensure_collection()

    def _ensure_collection(self):
        existing = [c.name for c in self.client.get_collections().collections]
        if COLLECTION_NAME not in existing:
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=1024,
                    distance=Distance.COSINE
                )
            )
            print(f"✅ Created collection: {COLLECTION_NAME}")
        else:
            print(f"✅ Collection '{COLLECTION_NAME}' đã tồn tại")

    def upsert_chunks(self, chunks, embeddings):
        # Lưu chunk và embeddings vào Qdrant
        self._ensure_collection()
        points = []
        for chunk, embedding in zip(chunks, embeddings):
            points.append(PointStruct(
                id = str(uuid.uuid4()),
                vector = embedding,
                payload={
                    'text': chunk['text'],
                    'source': chunk['source'],
                    'page': chunk['page_num'],
                    'chunk_id': chunk['chunk_id'],
                }
            ))

        # Upsert theo batch 100
        batch_size = 100
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=COLLECTION_NAME,
                points=points[i:i+batch_size],
            )

        print('Index {} chunks'.format(len(points)))

    def search(self, query_vector, top_k=5, filter_source=None):
        query_filter = None
        if filter_source:
            query_filter = Filter(
                must=[FieldCondition(
                    key='source',
                    match=MatchValue(value=filter_source),
                )]
            )

        results = self.client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_vector,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True
        )

        return [{
                "text": r.payload["text"],
                "source": r.payload["source"],
                "page": r.payload["page"],
                "score": r.score
            }
            for r in results]

    def list_sources(self) -> List[str]:
        # Kiểm tra collection tồn tại trước khi scroll
        existing = [c.name for c in self.client.get_collections().collections]
        if COLLECTION_NAME not in existing:
            return []

        sources = set()
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=COLLECTION_NAME,
                limit=100,
                offset=offset,
                with_payload=["source"]
            )
            for r in records:
                sources.add(r.payload.get("source", ""))
            if offset is None:
                break
        return list(sources)

if __name__ == '__main__':
    vector = VectorStore()