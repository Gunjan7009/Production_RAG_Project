
from src.keyword_search import KeywordSearch


def test_keyword_search():
    keyword_search = KeywordSearch()

    query = "What are the password requirements?"

    results = keyword_search.search(query, top_k=5)

    print("\n========== BM25 SEARCH RESULTS ==========")

    for result in results:
        print("\nChunk ID:", result["chunk_id"])
        print("Title:", result["metadata"]["title"])
        print("Heading:", result["metadata"]["heading_path"])
        print("BM25 Score:", result["score"])
        print("Content:", result["content"][:300])

    print("\nTotal results:", len(results))


if __name__ == "__main__":
    test_keyword_search()
