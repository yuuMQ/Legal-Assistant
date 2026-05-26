from sentence_transformers import SentenceTransformer
from typing import List
import torch

class Embedder:
    def __init__(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Using sentence transformer as embedding model
        self.model = SentenceTransformer(
            "intfloat/multilingual-e5-large",
            device=device
        )
        self.dimension = 1024

    def embed(self, texts: List[str]) -> List[List[float]]:
        # Thêm prefix "passage: " theo yêu cầu của e5 model
        prefixed = [f"passage: {t}" for t in texts]
        embeddings = self.model.encode(
            prefixed,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        # Prefix "query: " cho câu hỏi
        embedding = self.model.encode(
            f"query: {query}",
            normalize_embeddings=True
        )
        return embedding.tolist()