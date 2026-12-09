
from functools import lru_cache

from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL


class EmbeddingModel:

    def __init__(self):
        print(f"Loading embedding model: {EMBEDDING_MODEL}")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        print("Embedding model loaded successfully!")

    def generate_embeddings(self, texts):
        return self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True
        )

    def generate_single_embedding(self, text):
        return self.model.encode(
            text,
            convert_to_numpy=True
        )


@lru_cache(maxsize=1)
def get_embedding_model():
    """Return the shared embedding model instance."""
    return EmbeddingModel()
