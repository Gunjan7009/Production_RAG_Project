
import csv
from collections import defaultdict
from pathlib import Path

from src.config import BASE_DIR


def check_duplicates():

    inventory_path = BASE_DIR / "data" / "document_inventory.csv"

    documents = defaultdict(list)

    with open(inventory_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            doc_id = row["doc_id"]
            documents[doc_id].append(row)

    print("\n========== POSSIBLE DUPLICATES ==========\n")

    found = False

    for doc_id, records in documents.items():

        if len(records) > 1:
            found = True

            print(f"\nDocument ID: {doc_id}")

            for record in records:
                print(
                    f"  - {record['filename']} "
                    f"({record['extension']})"
                )

    if not found:
        print("No matching document IDs found.")

    print("\n=========================================")


if __name__ == "__main__":
    check_duplicates()
