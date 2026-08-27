"""HTTP API for document retrieval."""

from collections.abc import Generator
import os
from pathlib import Path
from shutil import copyfileobj

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.answers import build_grounded_answer
from app.database import get_db_session
from app.ingestion import SUPPORTED_SUFFIXES
from app.storage import StorageResult, search_similar_chunks, store_document


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1, le=50)
    model_name: str | None = None


class SearchResult(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    document_type: str
    chunk_index: int
    text: str
    page_number: int | None = None


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


class CitationResponse(BaseModel):
    citation_id: str
    chunk_id: str
    document_name: str
    page_number: int | None = None


class AnswerResponse(BaseModel):
    query: str
    answer: str
    citations: list[CitationResponse]


class UploadResponse(BaseModel):
    document_id: str
    document_name: str
    chunks_stored: int


def get_session() -> Generator[Session, None, None]:
    session = get_db_session()
    try:
        yield session
    finally:
        session.close()


app = FastAPI(title="Enterprise AI Agent")


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/documents", response_model=UploadResponse, status_code=201)
def upload_document(
    file: UploadFile = File(...), session: Session = Depends(get_session)
) -> UploadResponse:
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    if not filename or suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=415, detail="Only .txt, .pdf, and .docx files are supported")

    raw_directory = Path(os.getenv("DATA_RAW_DIR", "data/raw"))
    raw_directory.mkdir(parents=True, exist_ok=True)
    destination = raw_directory / filename
    if destination.exists():
        raise HTTPException(status_code=409, detail="A document with that filename already exists")

    try:
        with destination.open("wb") as destination_file:
            copyfileobj(file.file, destination_file)
        result: StorageResult = store_document(destination, session)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        file.file.close()

    return UploadResponse(
        document_id=result.document_id,
        document_name=result.document_name,
        chunks_stored=result.chunks_stored,
    )


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest, session: Session = Depends(get_session)) -> SearchResponse:
    records = search_similar_chunks(
        request.query,
        session,
        limit=request.limit,
        model_name=request.model_name,
    )
    return SearchResponse(
        query=request.query,
        results=[
            SearchResult(
                chunk_id=record.chunk_id,
                document_id=record.document_id,
                document_name=record.document_name,
                document_type=record.document_type,
                chunk_index=record.chunk_index,
                text=record.text,
                page_number=record.page_number,
            )
            for record in records
        ],
    )


@app.post("/answer", response_model=AnswerResponse)
def answer(request: SearchRequest, session: Session = Depends(get_session)) -> AnswerResponse:
    records = search_similar_chunks(
        request.query,
        session,
        limit=request.limit,
        model_name=request.model_name,
    )
    grounded_answer = build_grounded_answer(request.query, records)
    return AnswerResponse(
        query=request.query,
        answer=grounded_answer.answer,
        citations=[
            CitationResponse(
                citation_id=citation.citation_id,
                chunk_id=citation.chunk_id,
                document_name=citation.document_name,
                page_number=citation.page_number,
            )
            for citation in grounded_answer.citations
        ],
    )
