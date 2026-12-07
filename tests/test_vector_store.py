
import json
from src.config import BASE_DIR
from src.vector_store import VectorStore


def test_vector_store():
    chunks_path = BASE_DIR / "data" / "processed" / "document_chunks.json"

    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    vector_store = VectorStore()
    vector_store.add_documents(chunks)

    count = vector_store.get_collection_count()

    print("\nChromaDB collection count:", count)

    assert count == len(chunks)

    print("Vector store test passed!")


if __name__ == "__main__":
    test_vector_store()
