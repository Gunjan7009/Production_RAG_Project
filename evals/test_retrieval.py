
from src.vector_store import VectorStore


def calculate_recall(retrieved_ids, relevant_ids):
    if not relevant_ids:
        return 0.0

    relevant_retrieved = set(retrieved_ids) & set(relevant_ids)

    return len(relevant_retrieved) / len(relevant_ids)


def test_retrieval_comparison():

    # Initialize the shared permission-aware retrieval implementation.
    vector_store = VectorStore()

    # Test question and its known relevant chunk IDs.
    query = "What are the password requirements?"
    user_role = "it_admin"

    relevant_ids = {
        "NX-IT-002_password-and-account-security_v2.0_2"
    }

    # Semantic search
    semantic_results = vector_store.semantic_search(
        query, user_role=user_role, top_k=5
    )

    # BM25 keyword search
    keyword_results = vector_store.keyword_search(
        query, user_role=user_role, top_k=5
    )

    # Hybrid search
    hybrid_results = vector_store.hybrid_search(
        query, user_role=user_role, top_k=5
    )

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
