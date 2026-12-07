
import json
from pathlib import Path

DATASET_PATH = Path("evals/evaluation_dataset.json")
CHUNKS_PATH = Path("data/processed/document_chunks.json")


def validate_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    questions = dataset["questions"]
    available_chunk_ids = {chunk["chunk_id"] for chunk in chunks}

    question_ids = [q["question_id"] for q in questions]

    print("\n========== EVALUATION DATASET VALIDATION ==========")
    print("Total questions:", len(questions))
    print("Unique question IDs:", len(set(question_ids)))

    missing_chunks = []

    for question in questions:
        for chunk_id in question["expected_relevant_chunk_ids"]:
            if chunk_id not in available_chunk_ids:
                missing_chunks.append(chunk_id)

    answerable = sum(q["answerable"] for q in questions)
    unanswerable = len(questions) - answerable

    print("Answerable questions:", answerable)
    print("Unanswerable questions:", unanswerable)
    print("Missing chunk IDs:", missing_chunks)

    assert len(questions) >= 25
    assert len(question_ids) == len(set(question_ids))
    assert not missing_chunks

    print("\nDataset validation passed!")


if __name__ == "__main__":
    validate_dataset()
