
from src.hybrid_search import HybridSearch


def test_hybrid_search():

    hybrid_search = HybridSearch()

    query = "What are the password requirements?"

    results = hybrid_search.search(
        query=query,
        user_role="it_admin",
        top_k=5
    )

    print("\n========== HYBRID SEARCH RESULTS ==========")

    for result in results:
        print("\nChunk ID:", result["chunk_id"])
        print("Title:", result["metadata"]["title"])
        print("Heading:", result["metadata"]["heading_path"])
        print("Semantic Rank:", result["semantic_rank"])
        print("Keyword Rank:", result["keyword_rank"])
        print("RRF Score:", result["rrf_score"])

    print("\nTotal results:", len(results))


if __name__ == "__main__":
    test_hybrid_search()
