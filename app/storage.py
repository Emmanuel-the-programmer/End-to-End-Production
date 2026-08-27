"""Storage layer for persisting document chunks with embeddings to the database."""

from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.orm import Session

from app.embeddings import embed_batch
from app.ingestion import chunk_document, DocumentChunk
from app.database import DocumentChunkRecord


@dataclass
class StorageResult:
    """Result of storing document chunks."""
    chunks_stored: int
    document_id: str
    document_name: str


def store_document(path: Path, db_session: Session, model_name: str | None = None) -> StorageResult:
    """Extract, embed, and store a document's chunks in the database.
    
    Args:
        path: Path to the document file.
        db_session: SQLAlchemy database session.
        model_name: Optional HuggingFace model name for embeddings.
    
    Returns:
        StorageResult with information about stored chunks.
    
    Raises:
        ValueError: If document type is unsupported or database operation fails.
    """
    # Extract and chunk the document
    chunks = chunk_document(path)
    if not chunks:
        return StorageResult(chunks_stored=0, document_id=path.stem, document_name=path.name)
    
    # Generate embeddings for all chunks
    texts = [chunk.text for chunk in chunks]
    embeddings = embed_batch(texts, model_name=model_name)
    
    # Store chunks with embeddings in database
    stored_count = 0
    for chunk, embedding in zip(chunks, embeddings):
        record = DocumentChunkRecord(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            document_name=chunk.document_name,
            document_type=chunk.document_type,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            embedding=embedding,
            page_number=chunk.page_number,
        )
        db_session.add(record)
        stored_count += 1
    
    db_session.commit()
    
    return StorageResult(
        chunks_stored=stored_count,
        document_id=chunks[0].document_id,
        document_name=chunks[0].document_name,
    )


def search_similar_chunks(query: str, db_session: Session, limit: int = 5, model_name: str | None = None) -> list[DocumentChunkRecord]:
    """Search for document chunks most similar to a query using vector similarity.
    
    Args:
        query: Query text to search for.
        db_session: SQLAlchemy database session.
        limit: Maximum number of results to return.
        model_name: Optional HuggingFace model name for embeddings.
    
    Returns:
        List of DocumentChunkRecord objects ordered by similarity (most similar first).
    """
    # Embed the query using the same model
    query_embedding = embed_batch([query], model_name=model_name)[0]
    
    # Use pgvector distance operator <-> for similarity search
    # Order by distance (closer is more similar)
    results = db_session.query(DocumentChunkRecord).order_by(
        DocumentChunkRecord.embedding.l2_distance(query_embedding)
    ).limit(limit).all()
    
    return results
