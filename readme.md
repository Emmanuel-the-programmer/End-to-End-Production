Think of app as the product itself.
Tests protect us from breaking earlier features when adding new ones.
scripts are Small commands used by developers or administrators
data/

Stores local project data.

data/raw/: original PDFs and DOCX files
data/processed/: extracted or transformed data
Usually, raw documents should not be committed to Git if they contain private information.

frontend Contains the Streamlit user interface:

docs contains Project documentation:



requirements.txt: Python dependencies
.env.example: example environment variables
.gitignore: files Git should ignore
README.md: setup and usage instructions
Dockerfile: builds the application container
docker-compose.yml: runs API, frontend, PostgreSQL, and other services
.github/workflows/: automated testing and CI/CD


The main idea is separation:

app builds the system
tests verifies it
scripts operates it
frontend presents it
data/ supplies it
docs/ explains it

---

# Enterprise AI Knowledge & Operations Agent

This project will become a grounded enterprise assistant that can search company documents, answer questions with citations, and eventually execute authorized business operations.

## Current Status

Document ingestion, local Hugging Face embeddings, PostgreSQL/pgvector storage,
and the initial retrieval API are implemented.

## Planned MVP

```text
Upload PDF or DOCX
        |
        v
Extract and clean text
        |
        v
Split text into chunks
        |
        v
Generate embeddings
        |
        v
Store and search with PostgreSQL + pgvector
        |
        v
Generate a grounded answer with citations
```

## Repository Structure

```text
app/                 Application code
tests/               Automated tests
scripts/             Data-processing and developer commands
data/raw/            Original local documents
data/processed/      Generated processing artifacts
frontend/            Streamlit user interface
docs/                Architecture and project documentation
.github/workflows/   Continuous integration configuration
```

## Setup

The project requires Python 3.11 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

Copy `.env.example` to `.env` for local configuration. Do not commit API keys, `.env`, or private enterprise documents.

## Development Check

Run the test suite with:

```powershell
pytest
```

Start the retrieval API with:

```powershell
uvicorn app.api:app --reload
```

To bulk-ingest files already in `data/raw`, run:

```powershell
ingest-documents
```

Use `ingest-documents --raw-directory path\to\documents` to select another
directory.

The API exposes `GET /health`, `POST /documents`, `POST /search`, and
`POST /answer`. Uploads are limited to PDF, DOCX, and plain-text files. The
answer endpoint returns extractive responses with citations from retrieved chunks.
PostgreSQL with the pgvector extension must be running for document storage and
search.

## Implementation Order

1. Extract and chunk PDF and DOCX documents.
2. Add embeddings and PostgreSQL/pgvector storage.
3. Add tools, authorization, confirmation, memory, evaluation, and deployment.
