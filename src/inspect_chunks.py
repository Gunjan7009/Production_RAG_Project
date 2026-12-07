
import json
from collections import defaultdict
from pathlib import Path

chunks_path = Path("data/processed/document_chunks.json")

with open(chunks_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

documents = defaultdict(list)

for chunk in chunks:
    documents[chunk["doc_id"]].append(chunk)

print("\n========== DOCUMENT AND CHUNK INVENTORY ==========")

for doc_id, doc_chunks in sorted(documents.items()):
    first_chunk = doc_chunks[0]
    metadata = first_chunk.get("metadata", {})

    print(f"\nDocument ID: {doc_id}")
    print(f"Title: {first_chunk['title']}")
    print(f"Version: {metadata.get('version', 'Unknown')}")
    print(f"Status: {metadata.get('status', 'Unknown')}")
    print(f"Total chunks: {len(doc_chunks)}")

    for chunk in doc_chunks:
        print(
            f"  - {chunk['chunk_id']} | "
            f"{chunk['heading_path']}"
        )

print("\nTotal documents:", len(documents))
print("Total chunks:", len(chunks))
