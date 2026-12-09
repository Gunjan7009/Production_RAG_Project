
# Production RAG Q&A over Company Documents

## Project Overview

A production-style Retrieval-Augmented Generation (RAG)
system that answers questions using company documents.

## Key Features

- Document ingestion (PDF, DOCX, TXT, Markdown)
- Structure-aware document chunking
- Semantic search
- BM25 keyword search
- Hybrid retrieval
- Role-based access control
- Cited answers
- Answer tracing
- Evaluation suite

## Tech Stack

- Python
- OpenRouter
- ChromaDB
- Sentence Transformers
- BM25
- Jupyter Notebook
- Pytest
- GitHub Actions

## Project Structure

- data/: Company documents and processed data
- src/: Application source code
- evals/: Evaluation tests
- notebooks/: Experiments
- logs/: Application logs

## Setup

1. Clone the repository.
2. Create a virtual environment.
3. Install dependencies:

   pip install -r requirements.txt

4. Configure your .env file.

## Project Status

Phase 1: Project setup

## Retrieval evaluation

Run the permission-aware retrieval comparison suite with:

```powershell
.\venv\Scripts\python.exe -m pytest -q evals\test_retrieval_comparison.py
```

The suite uses the existing ChromaDB collection and local embedding model; it
does not call OpenRouter or rebuild the index. To save the metadata-only
comparison report as JSON:

```powershell
$env:RAG_EVAL_REPORT_PATH = "evals\retrieval_comparison_report.json"
.\venv\Scripts\python.exe -m pytest -q evals\test_retrieval_comparison.py
```
