# Production RAG Q&A over Company Documents

## Project Overview

A production-style Retrieval-Augmented Generation (RAG) system that answers questions using company documents.

The system combines semantic search and BM25 keyword search to retrieve relevant information, applies role-based access control before passing document content to the LLM, and generates answers with source citations.

It also includes answer tracing, retrieval evaluation, and automated testing through GitHub Actions.

## Key Features

- Document ingestion: PDF, DOCX, TXT, and Markdown.
- Structure-aware document chunking with heading paths.
- Semantic search using Sentence Transformers.
- BM25 keyword search.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- ChromaDB vector storage.
- Role-based access control during retrieval.
- LLM-generated answers with citations.
- Fallback responses for unsupported or restricted questions.
- End-to-end answer tracing and latency measurement.
- Retrieval and answer-quality evaluation.
- Automated testing with Pytest and GitHub Actions.

## Tech Stack

| Category | Technology |
|---|---|
| Language | Python |
| LLM Provider | OpenRouter |
| Embedding Model | Sentence Transformers |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| API Framework | FastAPI |
| Testing | Pytest |
| Experiments | Jupyter Notebook |
| CI/CD | GitHub Actions |

## Project Structure

Production_RAG/
│
├── .github/
│   └── workflows/
│       └── evals.yml
│
├── data/
│   ├── chroma_db/
│   ├── processed/
│   ├── raw/
│   ├── document_access_rules.json
│   └── document_inventory.csv
│
├── evals/
│   ├── __pycache__/
│   ├── evaluation_dataset.json
│   ├── retrieval_comparison_report.json
│   ├── test_permissions.py
│   ├── test_qa.py
│   ├── test_retrieval_comparison.py
│   └── test_retrieval.py
│
├── logs/
│
├── notebooks/
│   └── rag_experiments.ipynb
│
├── src/
│   ├── __init__.py
│   ├── build_vector_store.py
│   ├── check_duplicates.py
│   ├── check_metadata.py
│   ├── chunk_documents.py
│   ├── config.py
│   ├── document_inventory.py
│   ├── embedding_model.py
│   ├── extract_documents.py
│   ├── generate_access_rules.py
│   ├── hybrid_search.py
│   ├── inspect_chunks.py
│   ├── inspect_documents.py
│   ├── keyword_search.py
│   ├── qa_engine.py
│   ├── rag_pipeline.py
│   ├── save_processed_documents.py
│   ├── test_embeddings.py
│   ├── validate_chunks.py
│   ├── validate_evaluation_dataset.py
│   └── vector_store.py
│
├── tests/
│
├── .env
├── requirements.txt
└── README.md

## Dataset

The project uses a collection of 30 canonical company documents covering 8 departments.

The dataset includes different document types, sensitivity levels, and role-based access permissions.

Access-control metadata includes:

- `doc_id`
- `title`
- `department`
- `sensitivity`
- `allowed_roles`
- `last_updated`

Documents without declared access rules default to the most restrictive access setting.

## Setup and Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Production_RAG
```

### 2. Create a virtual environment

```powershell
python -m venv venv
```

### 3. Activate the environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file in the project root.

Configure the OpenRouter API key, base URL, model, and embedding model according to the application's configuration.

Example:

```env
OPENROUTER_API_KEY=your_api_key
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MODEL=openrouter/free
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Never commit your actual API key or `.env` file to GitHub.

## Document Ingestion and Indexing

The ingestion pipeline processes company documents and prepares them for retrieval.

The pipeline includes:

1. Extracting document content.
2. Preserving document headings and structure.
3. Creating structure-aware chunks.
4. Generating embeddings.
5. Storing chunks and embeddings in ChromaDB.
6. Building the keyword retrieval index.

Run the ingestion and indexing scripts from the project root using the appropriate sequence:

```powershell
python -m src.extract_documents
python -m src.chunk_documents
python -m src.build_vector_store
```

Ensure the configured document source paths are available before running the pipeline.

## Running the Application

Start the FastAPI application:

```powershell
uvicorn src.rag_pipeline:app --reload
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

Use the `/ask` endpoint to submit a question with a user role.

Example request:

```json
{
  "question": "What is the company's lockout-tagout training renewal period?",
  "user_role": "intern"
}
```

The application retrieves authorized document chunks and generates an answer with citations.

If the retrieved documents do not support an answer, the system returns a fallback response instead of guessing.

## Evaluation

### Run the complete test suite

```powershell
python -m pytest -q
```

### Run retrieval comparison tests

```powershell
python -m pytest -q evals/test_retrieval_comparison.py
```

The retrieval comparison suite evaluates semantic, BM25, and hybrid retrieval using the existing ChromaDB collection and local embedding model.

It does not call OpenRouter or rebuild the index.

### Export retrieval comparison results

```powershell
$env:RAG_EVAL_REPORT_PATH = "evals/retrieval_comparison_report.json"
python -m pytest -q evals/test_retrieval_comparison.py
```

### Notebook experiments

Open:

```text
notebooks/rag_experiments.ipynb
```

The notebook covers:

- Fixed-size vs structure-aware chunking.
- Semantic vs BM25 vs hybrid retrieval.
- Retrieval failure analysis.
- Evaluation metrics and conclusions.

## Evaluation Results

The following results were obtained during project evaluation.

| Metric | Result |
|---|---:|
| Semantic Recall@5 | 95.83% |
| BM25 Recall@5 | 87.50% |
| Hybrid Recall@5 | 91.67% |
| Semantic MRR@10 | 0.9000 |
| BM25 MRR@10 | 0.7309 |
| Hybrid MRR@10 | 0.8601 |
| Answer Correctness | 85% |
| Faithfulness | 60% |
| Citation Accuracy | 100% |
| Citation Validator Pass Rate | 100% |
| Citation Retrieval Grounding | 64% |
| Permission Violations Observed | 0 |
| Total Latency P50 | 9657.70 ms |
| Total Latency P95 | 73695.58 ms |

Note: Manual answer-quality metrics were calculated from 20 reviewed traces. Citation accuracy was calculated from 14 citation-bearing answers.

## CI/CD

GitHub Actions runs the automated evaluation suite on pull requests.

The workflow validates the project tests and retrieval quality to help detect regressions before changes are merged.

## Current Project Status

Core implementation, document ingestion, retrieval, role-based access control, answer generation, tracing, evaluation tests, and notebook experiments have been implemented.

Areas identified for further improvement:

- Improving answer faithfulness and retrieval-to-answer grounding.
- Reducing LLM response latency.
- Strengthening end-to-end answer-quality evaluation.

## Future Improvements

- Improve context grounding and citation-to-retrieval consistency.
- Optimize LLM response latency.
- Expand evaluation coverage.
- Explore reranking to improve retrieval relevance.

## Author

Developed as a Generative AI project focused on building a production-style, permission-aware RAG question-answering system.