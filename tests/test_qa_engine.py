
import pytest
from unittest.mock import MagicMock

from openai import (
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
    InternalServerError
)

from src.qa_engine import (
    QAEngine,
    FALLBACK_ANSWER,
    SERVICE_UNAVAILABLE_ANSWER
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
                "allowed_roles": ["intern", "admin"]
            },
            "distance": 0.2,
            "semantic_score": 0.8
        }
    ]

    return engine


def mock_llm_response(content):
    response = MagicMock()
    response.choices[0].message.content = content
    return response


def test_successful_answer_with_valid_citation(qa_engine):

    qa_engine.client.chat.completions.create.return_value = (
        mock_llm_response(
            "LOTO training is renewed every 2 years. "
            "[NX-OPS-002 | chunk_001]"
        )
    )

    result = qa_engine.answer_question(
        question="How often is LOTO training renewed?",
        user_role="intern"
    )

    assert "every 2 years" in result["answer"]
    assert result["status"] == "success"
    assert len(result["citations"]) == 1
    assert result["citations"][0]["doc_id"] == "NX-OPS-002"
    assert result["citations"][0]["chunk_id"] == "chunk_001"
    assert result["invalid_citations"] == []


def test_empty_llm_response_returns_fallback(qa_engine):

    qa_engine.client.chat.completions.create.return_value = (
        mock_llm_response(None)
    )

    result = qa_engine.answer_question(
        question="How often is LOTO training renewed?",
        user_role="intern"
    )

    assert result["answer"] == FALLBACK_ANSWER
    assert result["citations"] == []


def test_invalid_citation_returns_fallback(qa_engine):

    qa_engine.client.chat.completions.create.return_value = (
        mock_llm_response(
            "LOTO training is renewed every year. "
            "[NX-OPS-002 | fake_chunk]"
        )
    )

    result = qa_engine.answer_question(
        question="How often is LOTO training renewed?",
        user_role="intern"
    )

    assert result["answer"] == FALLBACK_ANSWER
    assert result["citations"] == []
    assert len(result["invalid_citations"]) == 1


def test_wrong_document_id_returns_fallback(qa_engine):

    qa_engine.client.chat.completions.create.return_value = (
        mock_llm_response(
            "LOTO training is renewed every 2 years. "
            "[NX-FIN-001 | chunk_001]"
        )
    )

    result = qa_engine.answer_question(
        question="How often is LOTO training renewed?",
        user_role="intern"
    )

    assert result["answer"] == FALLBACK_ANSWER
    assert result["citations"] == []
    assert len(result["invalid_citations"]) == 1


def test_no_retrieved_chunks_returns_fallback(qa_engine):

    qa_engine.vector_store.semantic_search.return_value = []

    result = qa_engine.answer_question(
        question="What is the company revenue?",
        user_role="intern"
    )

    assert result["answer"] == FALLBACK_ANSWER
    assert result["citations"] == []
    qa_engine.client.chat.completions.create.assert_not_called()


def test_timeout_returns_graceful_response(qa_engine):

    qa_engine.client.chat.completions.create.side_effect = (
        APITimeoutError(request=MagicMock())
    )

    result = qa_engine.answer_question(
        question="How often is LOTO training renewed?",
        user_role="intern"
    )

    assert result["answer"] == SERVICE_UNAVAILABLE_ANSWER
    assert result["status"] == "error"
    assert result["error"] == "timeout"
    assert result["citations"] == []


def test_connection_error_returns_graceful_response(qa_engine):

    qa_engine.client.chat.completions.create.side_effect = (
        APIConnectionError(request=MagicMock())
    )

    result = qa_engine.answer_question(
        question="How often is LOTO training renewed?",
        user_role="intern"
    )

    assert result["answer"] == SERVICE_UNAVAILABLE_ANSWER
    assert result["status"] == "error"
    assert result["error"] == "connection_error"
    assert result["citations"] == []


def test_rate_limit_returns_graceful_response(qa_engine):

    qa_engine.client.chat.completions.create.side_effect = (
        RateLimitError(
            message="Rate limit exceeded",
            response=MagicMock(status_code=429, headers={}),
            body=None
        )
    )

    result = qa_engine.answer_question(
        question="How often is LOTO training renewed?",
        user_role="intern"
    )

    assert result["answer"] == SERVICE_UNAVAILABLE_ANSWER
    assert result["status"] == "error"
    assert result["error"] == "rate_limit"
    assert result["citations"] == []


def test_provider_error_returns_graceful_response(qa_engine):

    qa_engine.client.chat.completions.create.side_effect = (
        InternalServerError(
            message="Provider error",
            response=MagicMock(status_code=500, headers={}),
            body=None
        )
    )

    result = qa_engine.answer_question(
        question="How often is LOTO training renewed?",
        user_role="intern"
    )

    assert result["answer"] == SERVICE_UNAVAILABLE_ANSWER
    assert result["status"] == "error"
    assert result["error"] == "provider_api_error"
    assert result["citations"] == []


def test_error_is_saved_in_trace(qa_engine):

    qa_engine.client.chat.completions.create.side_effect = (
        APITimeoutError(request=MagicMock())
    )

    result = qa_engine.answer_question(
        question="How often is LOTO training renewed?",
        user_role="intern"
    )

    assert result["status"] == "error"
    qa_engine.save_trace.assert_called_once()

    saved_trace = qa_engine.save_trace.call_args[0][0]

    assert saved_trace["error"] == "timeout"
    assert saved_trace["status"] == "error"
    assert saved_trace["trace_id"] == result["trace_id"]
