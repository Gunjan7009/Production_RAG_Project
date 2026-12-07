
from pathlib import Path
from src.config import BASE_DIR

DOCUMENTS_PATH = BASE_DIR / "data" / "raw" / "sample_documents_src"

REQUIRED_FIELDS = [
    "doc_id",
    "title",
    "version",
    "effective_date",
    "owner",
    "status"
]

def check_metadata():
    files = sorted(DOCUMENTS_PATH.glob("*.md"))

    print("\n========== DOCUMENT METADATA AUDIT ==========\n")

    for file_path in files:
        content = file_path.read_text(encoding="utf-8")
        lines = content.splitlines()

        metadata = {}

        if lines and lines[0].strip() == "---":
            for line in lines[1:]:
                if line.strip() == "---":
                    break

                if ":" in line:
                    key, value = line.split(":", 1)
                    metadata[key.strip()] = value.strip()

        missing = [
            field for field in REQUIRED_FIELDS
            if not metadata.get(field)
        ]

        print(f"\nFile: {file_path.name}")
        print(f"Title: {metadata.get('title', 'MISSING')}")
        print(f"Version: {metadata.get('version', 'MISSING')}")
        print(f"Status: {metadata.get('status', 'MISSING')}")
        print(f"Missing fields: {missing if missing else 'None'}")

    print("\n==============================================")

if __name__ == "__main__":
    check_metadata()
