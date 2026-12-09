
from fastapi.testclient import TestClient

from src.rag_pipeline import app


def test_api_returns_503_when_provider_fails(mocker):

    mock_engine_class = mocker.patch(
        "src.rag_pipeline.QAEngine"
    )

    mock_engine = mock_engine_class.return_value

    mock_engine.answer_question.return_value = {
        "trace_id": "test-trace-001",
        "question": "How often is LOTO training renewed?",
        "user_role": "intern",
        "answer": (
            "The answer service is temporarily unavailable. "
            "Please try again later."
        ),
        "citations": [],
        "retrieved_chunks": [],
        "invalid_citations": [],
        "status": "error",
        "error": "rate_limit",
        "latency": {
            "retrieval_ms": 100,
            "llm_ms": 500,
            "total_ms": 600
        }
    }

    with TestClient(app) as client:

        response = client.post(
            "/ask",
            json={
                "question": "How often is LOTO training renewed?",
                "user_role": "intern"
            }
        )

    assert response.status_code == 503
    assert response.json()["status"] == "error"
    assert response.json()["error"] == "rate_limit"
    assert response.json()["citations"] == []


def test_api_rejects_empty_question():

    with TestClient(app) as client:

        response = client.post(
            "/ask",
            json={
                "question": "   ",
                "user_role": "intern"
            }
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Question cannot be empty."


def test_api_rejects_missing_question():

    with TestClient(app) as client:

        response = client.post(
            "/ask",
            json={
                "user_role": "intern"
            }
        )

    assert response.status_code == 422
