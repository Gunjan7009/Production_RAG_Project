
import chromadb
from src.config import CHROMA_DB_PATH, CHROMA_COLLECTION_NAME
from src.embedding_model import EmbeddingModel


class VectorStore:

    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DB_PATH)
        )

        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

        self.embedding_model = EmbeddingModel()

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
        query_embedding = self.embedding_model.generate_embeddings([query])

        # Apply role-based permission filtering inside ChromaDB.
        # Only matching chunks are returned from the database.
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=top_k,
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
                "distance": results["distances"][0][i]
            })

        return search_results
