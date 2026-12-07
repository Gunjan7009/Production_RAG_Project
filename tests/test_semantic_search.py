from src.vector_store import VectorStore


def test_semantic_search():
    vector_store = VectorStore()

    query = "What is the company's password security policy?"

    results = vector_store.semantic_search(query, top_k=5)

    print("\n========== SEMANTIC SEARCH RESULTS ==========")

    for result in results:
        print("\nChunk ID:", result["chunk_id"])
        print("Title:", result["metadata"]["title"])
        print("Heading:", result["metadata"]["heading_path"])
        print("Distance:", result["distance"])
        print("Content:", result["content"][:300])

    print("\nTotal results:", len(results))


if __name__ == "__main__":
    test_semantic_search()