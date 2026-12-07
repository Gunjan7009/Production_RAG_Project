
import re
import json
from pathlib import Path
from src.config import BASE_DIR

INPUT_PATH = BASE_DIR / "data" / "processed" / "extracted_documents.json"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "document_chunks.json"
RULES_PATH = BASE_DIR / "data" / "document_access_rules.json"


def chunk_document(document, access_rules):
    content = document["content"]
    metadata = document["metadata"]

    doc_id = metadata.get("doc_id")

    # Get document-specific access policy.
    # If no policy exists, use the restrictive default.
    policy = access_rules["documents"].get(
        doc_id,
        access_rules["default_policy"]
    )

    department = policy.get("department", "Restricted")
    sensitivity = policy.get("sensitivity", "restricted")
    allowed_roles = policy.get("allowed_roles", ["admin"])

    # Split content using Markdown headings.
    sections = re.split(r"(?m)(?=^#{1,6}\s+)", content)

    chunks = []
    heading_path = []

    for section in sections:
        section = section.strip()

        if not section:
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.+)", section)

        if heading_match:
            level = len(heading_match.group(1))
            heading = heading_match.group(2).strip()

            heading_path = heading_path[:level - 1]
            heading_path.append(heading)

            section_content = section[heading_match.end():].strip()
        else:
            section_content = section

        if not section_content:
            continue

        source_key = Path(
            metadata.get("file", metadata.get("doc_id"))
        ).stem

        # Attach access-control metadata to every chunk.
        chunk_metadata = {
            **metadata,
            "department": department,
            "sensitivity": sensitivity,
            "allowed_roles": allowed_roles,
            "last_updated": (
                metadata.get("last_updated")
                or metadata.get("effective_date")
                or "unknown"
            )
        }

        chunks.append({
            "chunk_id": f"{source_key}_{len(chunks) + 1}",
            "doc_id": doc_id,
            "title": metadata.get("title"),
            "heading_path": " > ".join(heading_path),
            "content": section_content,
            "metadata": chunk_metadata
        })

    return chunks


def create_chunks():
    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        documents = json.load(file)

    with open(RULES_PATH, "r", encoding="utf-8") as file:
        access_rules = json.load(file)

    all_chunks = []

    for document in documents:
        all_chunks.extend(chunk_document(document, access_rules))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(all_chunks, file, indent=4, ensure_ascii=False)

    print("Chunking completed successfully!")
    print(f"Documents processed: {len(documents)}")
    print(f"Total chunks created: {len(all_chunks)}")
    print(f"Saved at: {OUTPUT_PATH}")

    print("\nFirst 3 chunks:")
    for chunk in all_chunks[:3]:
        print("\n------------------------------")
        print("Chunk ID:", chunk["chunk_id"])
        print("Document:", chunk["title"])
        print("Heading:", chunk["heading_path"])
        print("Department:", chunk["metadata"]["department"])
        print("Sensitivity:", chunk["metadata"]["sensitivity"])
        print("Allowed roles:", chunk["metadata"]["allowed_roles"])
        print("Last updated:", chunk["metadata"]["last_updated"])


if __name__ == "__main__":
    create_chunks()
