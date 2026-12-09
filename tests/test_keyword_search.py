
from src.keyword_search import KeywordSearch


def test_keyword_search():
    keyword_search = KeywordSearch()

    query = "What are the password requirements?"

    results = keyword_search.search(
        query=query,
        user_role="it_admin",
        top_k=5
    )

    print("\n========== BM25 SEARCH RESULTS ==========")

    for result in results:
        print("\nChunk ID:", result["chunk_id"])
        print("Title:", result["metadata"]["title"])
        print("Heading:", result["metadata"]["heading_path"])
        print("BM25 Score:", result["score"])

    print("\nTotal results:", len(results))


if __name__ == "__main__":
    test_keyword_search()
