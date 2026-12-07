
import json
from collections import Counter
from src.config import BASE_DIR

CHUNKS_PATH = BASE_DIR / "data" / "processed" / "document_chunks.json"

def validate_chunks():
    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print("\n========== CHUNK VALIDATION ==========")

    print("Total chunks:", len(chunks))

    # Check required fields
    required_fields = [
        "chunk_id",
        "doc_id",
        "title",
        "heading_path",
        "content",
        "metadata"
    ]

    invalid_chunks = [
        chunk for chunk in chunks
        if any(field not in chunk or chunk[field] is None
               for field in required_fields)
        or not chunk["content"].strip()
    ]

    print("Invalid chunks:", len(invalid_chunks))

    # Count chunks by document
    counts = Counter(chunk["doc_id"] for chunk in chunks)

    print("\nChunks per document:")
    for doc_id, count in sorted(counts.items()):
        print(f"{doc_id}: {count}")

    print("\nAverage chunk length:",
          round(sum(len(c["content"]) for c in chunks) / len(chunks)))

    print("======================================")

if __name__ == "__main__":
    validate_chunks()
