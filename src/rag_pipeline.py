
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.qa_engine import QAEngine


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared RAG resources when the application starts."""

    print("Starting Production RAG application...")

    app.state.qa_engine = QAEngine(
        retrieval_method="hybrid"
    )

    print("Production RAG application is ready!")

    yield

    print("Shutting down Production RAG application...")


app = FastAPI(
    title="Production RAG API",
    description="Company document question-answering API",
    version="1.0.0",
    lifespan=lifespan
)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    user_role: str = Field(min_length=1, max_length=100)


@app.get("/")
def home():
    return {
        "message": "Production RAG API is running"
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):

    question = request.question.strip()
    user_role = request.user_role.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    if not user_role:
        raise HTTPException(
            status_code=400,
            detail="User role cannot be empty."
        )

    try:
        engine = app.state.qa_engine

        result = engine.answer_question(
            question=question,
            user_role=user_role
        )

        # Handle OpenRouter/provider failures.
        if result.get("status") == "error":
            return JSONResponse(
                status_code=503,
                content=result
            )

        return result

    except Exception:
        logger.exception("Unexpected error while processing RAG request.")

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing your question."
        )
