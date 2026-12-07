
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


class KeywordSearch:

    def __init__(self, chunks_path="data/processed/document_chunks.json"):
        self.chunks_path = Path(chunks_path)

        # Load processed document chunks
        with open(self.chunks_path, "r", encoding="utf-8") as file:
            self.chunks = json.load(file)

        # Prepare documents for BM25
        self.tokenized_corpus = [
            self.tokenize(chunk["content"])
            for chunk in self.chunks
        ]

        # Create BM25 index
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        print(f"BM25 index created with {len(self.chunks)} chunks!")

    def tokenize(self, text):
        return re.findall(r"\b\w+\b", text.lower())

    def search(self, query, top_k=5):
        # Tokenize the user's question
        tokenized_query = self.tokenize(query)

        # Calculate BM25 scores
        scores = self.bm25.get_scores(tokenized_query)

        # Get the highest-scoring chunk indexes
        ranked_indexes = scores.argsort()[::-1][:top_k]

        results = []

        for index in ranked_indexes:
            if scores[index] <= 0:
                continue

            chunk = self.chunks[index]

            results.append({
                "chunk_id": chunk["chunk_id"],
                "content": chunk["content"],
                "metadata": {
                    "doc_id": chunk["doc_id"],
                    "title": chunk["title"],
                    "heading_path": chunk["heading_path"],
                    "version": chunk["metadata"].get("version", ""),
                    "status": chunk["metadata"].get("status", "")
                },
                "score": float(scores[index])
            })

        return results
