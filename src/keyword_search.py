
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

    def search(self, query, user_role, top_k=5):
        # Tokenize the user's question
        tokenized_query = self.tokenize(query)

        if not tokenized_query:
            return []

        authorized_indexes = [
            index
            for index, chunk in enumerate(self.chunks)
            if user_role in chunk["metadata"].get(
                "allowed_roles", ["admin"]
            )
        ]

        if not authorized_indexes:
            return []

        authorized_corpus = [
            self.tokenize(self.chunks[index]["content"])
            for index in authorized_indexes
        ]
        authorized_bm25 = BM25Okapi(authorized_corpus)
        scores = authorized_bm25.get_scores(tokenized_query)

        # Get the highest-scoring chunk indexes
        ranked_indexes = sorted(
            range(len(authorized_indexes)),
            key=lambda index: scores[index],
            reverse=True
        )[:top_k]

        results = []

        for authorized_index in ranked_indexes:
            score = scores[authorized_index]
            if score <= 0:
                continue

            chunk = self.chunks[authorized_indexes[authorized_index]]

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
                "score": float(score)
            })

        return results
