
import json
from src.config import BASE_DIR
from src.extract_documents import extract_all_documents


def save_documents():
    documents = extract_all_documents()

    output_dir = BASE_DIR / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "extracted_documents.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(documents, file, indent=4, ensure_ascii=False)

    print("\nDocuments saved successfully!")
    print(f"Total documents saved: {len(documents)}")
    print(f"Output file: {output_path}")


if __name__ == "__main__":
    save_documents()
