
from src.vector_store import VectorStore
from src.keyword_search import KeywordSearch


class HybridSearch:

    def __init__(self):
        self.vector_store = VectorStore()
        self.keyword_search = KeywordSearch()

    def search(self, query, user_role, top_k=5, rrf_constant=60):

        # 1. Get semantic search results
        semantic_results = self.vector_store.semantic_search(
            query, user_role, top_k=top_k
        )

        # 2. Get BM25 keyword search results
        keyword_results = self.keyword_search.search(
            query, user_role, top_k=top_k
        )

        # 3. Store combined results
        combined_results = {}

        # 4. Add semantic ranking scores
        for rank, result in enumerate(semantic_results, start=1):
            chunk_id = result["chunk_id"]

            combined_results[chunk_id] = {
                **result,
                "semantic_rank": rank,
                "keyword_rank": None,
                "rrf_score": 1 / (rrf_constant + rank)
            }

        # 5. Add keyword ranking scores
        for rank, result in enumerate(keyword_results, start=1):
            chunk_id = result["chunk_id"]

            if chunk_id in combined_results:
                combined_results[chunk_id]["keyword_rank"] = rank
                combined_results[chunk_id]["rrf_score"] += (
                    1 / (rrf_constant + rank)
                )
            else:
                combined_results[chunk_id] = {
                    **result,
                    "semantic_rank": None,
                    "keyword_rank": rank,
                    "rrf_score": 1 / (rrf_constant + rank)
                }

        # 6. Sort by combined RRF score
        ranked_results = sorted(
            combined_results.values(),
            key=lambda item: item["rrf_score"],
            reverse=True
        )

        return ranked_results[:top_k]
