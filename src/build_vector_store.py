
import json

from src.config import BASE_DIR
from src.vector_store import VectorStore


def build_vector_store():
    chunks_path = BASE_DIR / "data" / "processed" / "document_chunks.json"

    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    vector_store = VectorStore()

    vector_store.add_documents(chunks)

    print("\nVector database built successfully!")
    print(f"Total chunks indexed: {vector_store.get_collection_count()}")


if __name__ == "__main__":
    build_vector_store()
