
import json
import re

import chromadb
from rank_bm25 import BM25Okapi

from src.config import (
    BASE_DIR,
    CHROMA_DB_PATH,
    CHROMA_COLLECTION_NAME
)
from src.embedding_model import get_embedding_model


CHUNKS_PATH = BASE_DIR / "data" / "processed" / "document_chunks.json"


class VectorStore:

    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DB_PATH)
        )

        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

        self.embedding_model = get_embedding_model()

        # Load chunks for BM25 keyword search.
        with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
            self.chunks = json.load(file)

        self.chunks_by_id = {
            chunk["chunk_id"]: chunk
            for chunk in self.chunks
        }

        self._bm25_by_role = {}

    @staticmethod
    def tokenize(text):
        return re.findall(r"\b\w+\b", text.lower())

    def _build_bm25_index(self):
        tokenized_documents = [
            self.tokenize(chunk["content"])
            for chunk in self.chunks
        ]

        return BM25Okapi(tokenized_documents)

    def add_documents(self, chunks):
        texts = [chunk["content"] for chunk in chunks]

        embeddings = self.embedding_model.generate_embeddings(texts)

        ids = [chunk["chunk_id"] for chunk in chunks]

        metadatas = [
            {
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "heading_path": chunk["heading_path"],
                "version": chunk["metadata"].get("version", ""),
                "status": chunk["metadata"].get("status", ""),
                "department": chunk["metadata"].get("department", "Restricted"),
                "sensitivity": chunk["metadata"].get("sensitivity", "restricted"),
                "allowed_roles": chunk["metadata"].get(
                    "allowed_roles", ["admin"]
                ),
                "last_updated": chunk["metadata"].get(
                    "last_updated", "unknown"
                )
            }
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        print(f"Successfully stored {len(chunks)} chunks!")

    def get_collection_count(self):
        return self.collection.count()

    def semantic_search(self, query, user_role, top_k=5):
        query_embedding = self.embedding_model.generate_single_embedding(query)

        candidate_k = min(top_k * 3, self.collection.count())

        if candidate_k == 0:
            return []

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=candidate_k,
            where={
                "allowed_roles": {
                    "$contains": user_role
                }
            }
        )

        search_results = []

        for i in range(len(results["ids"][0])):
            search_results.append({
                "chunk_id": results["ids"][0][i],
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
                "semantic_score": round(
                    1 - results["distances"][0][i], 4
                )
            })

        return search_results

    def keyword_search(self, query, user_role, top_k=5):
        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        # Filter documents by permission BEFORE returning BM25 results.
        authorized_indices = [
            index
            for index, chunk in enumerate(self.chunks)
            if user_role in chunk["metadata"].get(
                "allowed_roles", ["admin"]
            )
        ]

        if not authorized_indices:
            return []

        # authorized_corpus = [
        #     self.tokenize(self.chunks[index]["content"])
        #     for index in authorized_indices
        # ]

        # authorized_bm25 = BM25Okapi(authorized_corpus)
        # scores = authorized_bm25.get_scores(query_tokens)
        self._bm25_by_role = getattr(self, "_bm25_by_role", {})

        if user_role not in self._bm25_by_role:
            print(f"Building BM25 index for role: {user_role}")
            authorized_corpus = [
            self.tokenize(self.chunks[index]["content"])
            for index in authorized_indices
            ]

            self._bm25_by_role[user_role] = (
            authorized_indices,
            BM25Okapi(authorized_corpus)
            )

        cached_indices, authorized_bm25 = self._bm25_by_role[user_role]

        scores = authorized_bm25.get_scores(query_tokens)
        authorized_indices = cached_indices

        ranked_results = sorted(
            zip(authorized_indices, scores),
            key=lambda item: item[1],
            reverse=True
        )

        search_results = []

        for index, score in ranked_results:
            if score <= 0:
                continue

            chunk = self.chunks[index]

            search_results.append({
                "chunk_id": chunk["chunk_id"],
                "content": chunk["content"],
                "metadata": {
                    **chunk["metadata"],
                    "heading_path": chunk["heading_path"]
                },
                "bm25_score": round(float(score), 4)
            })

            if len(search_results) == top_k * 3:
                break

        return search_results

    def hybrid_search(self, query, user_role, top_k=5):
        # Run both retrieval methods with role-based access filtering.
        semantic_results = self.semantic_search(
            query, user_role, top_k
        )

        keyword_results = self.keyword_search(
            query, user_role, top_k
        )

        # Reciprocal Rank Fusion (RRF).
        rrf_scores = {}
        result_lookup = {}

        k = 60

        for rank, result in enumerate(semantic_results, start=1):
            chunk_id = result["chunk_id"]

            rrf_scores[chunk_id] = (
                rrf_scores.get(chunk_id, 0)
                + 1 / (k + rank)
            )

            result_lookup[chunk_id] = {
                **result,
                "semantic_rank": rank
            }

        for rank, result in enumerate(keyword_results, start=1):
            chunk_id = result["chunk_id"]

            rrf_scores[chunk_id] = (
                rrf_scores.get(chunk_id, 0)
                + 1 / (k + rank)
            )

            if chunk_id in result_lookup:
                result_lookup[chunk_id]["bm25_score"] = result[
                    "bm25_score"
                ]
                result_lookup[chunk_id]["keyword_rank"] = rank
            else:
                result_lookup[chunk_id] = {
                    **result,
                    "keyword_rank": rank
                }

        ranked_ids = sorted(
            rrf_scores,
            key=rrf_scores.get,
            reverse=False
        )

        hybrid_results = []

        for chunk_id in ranked_ids[:top_k]:
            result = result_lookup[chunk_id]

            hybrid_results.append({
                **result,
                "rrf_score": round(rrf_scores[chunk_id], 6)
            })

        return hybrid_results
