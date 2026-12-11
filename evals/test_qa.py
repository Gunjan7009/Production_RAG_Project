
from unittest.mock import MagicMock

import pytest

from src.qa_engine import (
    QAEngine,
    FALLBACK_ANSWER,
)


@pytest.fixture
def qa_engine(mocker):
    mocker.patch("src.qa_engine.VectorStore")
    mocker.patch("src.qa_engine.OpenAI")

    engine = QAEngine(retrieval_method="semantic")
    engine.save_trace = MagicMock()

    engine.vector_store.semantic_search.return_value = [
        {
            "chunk_id": "chunk_001",
            "content": "LOTO training is renewed every 2 years.",
            "metadata": {
                "doc_id": "NX-OPS-002",
                "title": "Lockout Tagout Procedure",
                "heading_path": "Training",
                "allowed_roles": ["intern", "admin"],
            },
            "distance": 0.2,
            "semantic_score": 0.8,
        }
    ]

    return engine


def mock_llm_response(content):
    response = MagicMock()
    response.choices[0].message.content = content
    return response


def test_answer_contains_citation_from_retrieved_context(qa_engine):
    qa_engine.client.chat.completions.create.return_value = (
        mock_llm_response(
            "LOTO training is renewed every 2 years. "
            "[NX-OPS-002 | chunk_001]"
        )
    )

    result = qa_engine.answer_question(
        question="How often is LOTO training renewed?",
        user_role="intern",
    )

    retrieved_ids = {
        chunk["chunk_id"] for chunk in result["retrieved_chunks"]
    }

    for citation in result["citations"]:
        assert citation["chunk_id"] in retrieved_ids


def test_unsupported_question_returns_exact_fallback(qa_engine):
    qa_engine.vector_store.semantic_search.return_value = []

    result = qa_engine.answer_question(
        question="What was the company revenue in 2035?",
        user_role="intern",
    )

    assert result["answer"] == FALLBACK_ANSWER
    assert result["citations"] == []
    assert result["status"] == "success"

    qa_engine.client.chat.completions.create.assert_not_called()


def test_invalid_citation_is_not_returned_as_valid(qa_engine):
    qa_engine.client.chat.completions.create.return_value = (
        mock_llm_response(
            "LOTO training is renewed every year. "
            "[NX-OPS-002 | unauthorized_chunk]"
        )
    )

    result = qa_engine.answer_question(
        question="How often is LOTO training renewed?",
        user_role="intern",
    )

    assert result["answer"] == FALLBACK_ANSWER
    assert result["citations"] == []
    assert len(result["invalid_citations"]) == 1


def test_answer_trace_contains_retrieval_information(qa_engine):
    qa_engine.client.chat.completions.create.return_value = (
        mock_llm_response(
            "LOTO training is renewed every 2 years. "
            "[NX-OPS-002 | chunk_001]"
        )
    )

    result = qa_engine.answer_question(
        question="How often is LOTO training renewed?",
        user_role="intern",
    )

    qa_engine.save_trace.assert_called_once()

    trace = qa_engine.save_trace.call_args[0][0]

    assert trace["trace_id"] == result["trace_id"]
    assert trace["question"] == result["question"]
    assert trace["user_role"] == "intern"
    assert trace["retrieved_chunks"]
    assert trace["retrieval_filters"]["allowed_roles"] == "intern"
    assert trace["prompt"] is not None


def test_unauthorized_retrieval_does_not_reach_llm(qa_engine):
    # Simulate retrieval returning no authorized documents.
    qa_engine.vector_store.semantic_search.return_value = []

    result = qa_engine.answer_question(
        question="What are the restricted Finance payment details?",
        user_role="intern",
    )

    assert result["answer"] == FALLBACK_ANSWER
    assert result["citations"] == []

    qa_engine.client.chat.completions.create.assert_not_called()
