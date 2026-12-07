
import csv
from datetime import datetime
from src.config import BASE_DIR

DOCUMENTS_PATH = BASE_DIR / "data" / "raw" / "sample_documents_src"

def generate_inventory():
    documents = []

    for file_path in sorted(DOCUMENTS_PATH.glob("*.md")):
        stat = file_path.stat()

        documents.append({
            "doc_id": file_path.stem,
            "filename": file_path.name,
            "extension": file_path.suffix.lower(),
            "department": (
                file_path.stem.split("-")[1]
                if file_path.stem.startswith("NX-")
                else "EXT"
            ),
            "file_size_kb": round(stat.st_size / 1024, 2),
            "last_modified": datetime.fromtimestamp(
                stat.st_mtime
            ).isoformat(timespec="seconds")
        })

    output_path = BASE_DIR / "data" / "document_inventory.csv"

    with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = [
            "doc_id",
            "filename",
            "extension",
            "department",
            "file_size_kb",
            "last_modified"
        ]

        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(documents)

    print("Markdown inventory generated successfully!")
    print(f"Total documents: {len(documents)}")
    print(f"Saved at: {output_path}")

if __name__ == "__main__":
    generate_inventory()
