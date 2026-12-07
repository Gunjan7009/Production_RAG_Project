
from pathlib import Path
from collections import Counter

from src.config import DOCUMENTS_PATH

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def inspect_documents():
    files = [
        file
        for file in DOCUMENTS_PATH.rglob("*")
        if file.is_file() and file.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    print("\n========== DOCUMENT INVENTORY ==========\n")

    print(f"Total documents found: {len(files)}")

    extension_counts = Counter(
        file.suffix.lower() for file in files
    )

    print("\nDocuments by extension:")

    for extension, count in sorted(extension_counts.items()):
        print(f"{extension}: {count}")

    print("\nDocument list:")

    for index, file in enumerate(sorted(files), start=1):
        print(f"{index}. {file.relative_to(DOCUMENTS_PATH)}")

    print("\n========================================")


if __name__ == "__main__":
    inspect_documents()
