
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CHUNKS_PATH = BASE_DIR / "data" / "processed" / "document_chunks.json"
RULES_PATH = BASE_DIR / "data" / "document_access_rules.json"

DEPARTMENT_ROLES = {
    "ETH": {
        "sensitivity": "confidential",
        "allowed_roles": ["compliance_officer", "manager", "admin"]
    },
    "FIN": {
        "sensitivity": "internal",
        "allowed_roles": ["employee", "manager", "finance_manager", "admin"]
    },
    "HR": {
        "sensitivity": "internal",
        "allowed_roles": ["employee", "manager", "hr_manager", "admin"]
    },
    "IT": {
        "sensitivity": "confidential",
        "allowed_roles": ["it_admin", "admin"]
    },
    "OPS": {
        "sensitivity": "internal",
        "allowed_roles": ["employee", "intern", "manager", "operations_manager", "admin"]
    },
    "PUR": {
        "sensitivity": "confidential",
        "allowed_roles": ["procurement_manager", "finance_manager", "manager", "admin"]
    },
    "QMS": {
        "sensitivity": "confidential",
        "allowed_roles": ["quality_manager", "operations_manager", "admin"]
    },
    "EXT": {
        "sensitivity": "internal",
        "allowed_roles": [
            "intern", "employee", "manager", "finance_manager",
            "hr_manager", "it_admin", "compliance_officer",
            "procurement_manager", "operations_manager",
            "quality_manager", "admin"
        ]
    }
}


def generate_access_rules():
    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    with open(RULES_PATH, "r", encoding="utf-8") as file:
        rules = json.load(file)

    document_ids = set()

    for chunk in chunks:
        doc_id = chunk.get("metadata", {}).get("doc_id") or chunk.get("doc_id")
        if doc_id:
            document_ids.add(doc_id)

    documents = {}

    for doc_id in sorted(document_ids):
        prefix = doc_id.split("-")[1] if doc_id.startswith("NX-") else doc_id.split("-")[0]
        policy = DEPARTMENT_ROLES.get(prefix)

        if policy is None:
            policy = rules["default_policy"]

        documents[doc_id] = {
            "department": rules["departments"].get(prefix, "Unknown"),
            "sensitivity": policy["sensitivity"],
            "allowed_roles": policy["allowed_roles"]
        }

    rules["documents"] = documents

    with open(RULES_PATH, "w", encoding="utf-8") as file:
        json.dump(rules, file, indent=4, ensure_ascii=False)

    print("Access rules generated successfully!")
    print("Unique documents:", len(documents))
    print("Saved to:", RULES_PATH)


if __name__ == "__main__":
    generate_access_rules()
