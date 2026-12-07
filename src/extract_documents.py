
import re
from pathlib import Path
from src.config import BASE_DIR

DOCUMENTS_PATH = BASE_DIR / "data" / "raw" / "sample_documents_src"


def parse_document(file_path):
    content = file_path.read_text(encoding="utf-8")
    metadata = {}

    # Extract YAML-style metadata
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", content, re.DOTALL)

    if match:
        metadata_text = match.group(1)
        document_text = match.group(2)

        for line in metadata_text.splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                metadata[key.strip()] = value.strip()
    else:
        document_text = content

    return {
        "metadata": metadata,
        "content": document_text.strip()
    }


def extract_all_documents():
    documents = []

    for file_path in sorted(DOCUMENTS_PATH.glob("*.md")):
        document = parse_document(file_path)
        documents.append(document)

    print(f"Successfully extracted: {len(documents)} documents")

    for document in documents[:3]:
        print("\n------------------------------")
        print("Title:", document["metadata"].get("title"))
        print("Document ID:", document["metadata"].get("doc_id"))
        print("Content preview:")
        print(document["content"][:300])

    return documents


if __name__ == "__main__":
    extract_all_documents()
