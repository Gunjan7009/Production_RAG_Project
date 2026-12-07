
from src.vector_store import VectorStore
from src.keyword_search import KeywordSearch
from src.hybrid_search import HybridSearch


def calculate_recall(retrieved_ids, relevant_ids):
    if not relevant_ids:
        return 0.0

    relevant_retrieved = set(retrieved_ids) & set(relevant_ids)

    return len(relevant_retrieved) / len(relevant_ids)


def test_retrieval_comparison():

    # Initialize all three retrieval methods
    vector_store = VectorStore()
    keyword_search = KeywordSearch()
    hybrid_search = HybridSearch()

    # Test question and its known relevant chunk IDs
    query = "What are the password requirements?"

    relevant_ids = {
        "NX-IT-002_password-and-account-security_v2.0_2"
    }

    # Semantic search
    semantic_results = vector_store.semantic_search(query, top_k=5)

    # BM25 keyword search
    keyword_results = keyword_search.search(query, top_k=5)

    # Hybrid search
    hybrid_results = hybrid_search.search(query, top_k=5)

    # Calculate Recall@5
    semantic_recall = calculate_recall(
        [result["chunk_id"] for result in semantic_results],
        relevant_ids
    )

    keyword_recall = calculate_recall(
        [result["chunk_id"] for result in keyword_results],
        relevant_ids
    )

    hybrid_recall = calculate_recall(
        [result["chunk_id"] for result in hybrid_results],
        relevant_ids
    )

    # Display comparison
    print("\n========== RETRIEVAL COMPARISON ==========")

    print(f"Semantic Recall@5: {semantic_recall:.2f}")
    print(f"BM25 Recall@5:     {keyword_recall:.2f}")
    print(f"Hybrid Recall@5:   {hybrid_recall:.2f}")


if __name__ == "__main__":
    test_retrieval_comparison()
