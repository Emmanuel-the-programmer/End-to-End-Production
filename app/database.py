"""Database models and utilities for storing document chunks and embeddings."""

import os
from datetime import datetime, timezone
from typing import Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import create_engine, Column, String, Integer, Float, DateTime, Index
from sqlalchemy.orm import declarative_base, Session, sessionmaker

Base = declarative_base()


class DocumentChunkRecord(Base):
    """Database record for a document chunk with embeddings."""

    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    chunk_id = Column(String, unique=True, nullable=False, index=True)
    document_id = Column(String, nullable=False, index=True)
    document_name = Column(String, nullable=False)
    document_type = Column(String, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    text = Column(String, nullable=False)
    embedding = Column(Vector(384), nullable=False)  # all-MiniLM-L6-v2 has 384-dim embeddings
    page_number = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), 
                        onupdate=lambda: datetime.now(timezone.utc), nullable=False)

    __table_args__ = (
        Index("ix_document_chunks_document_id", "document_id"),
        Index("ix_document_chunks_chunk_id", "chunk_id"),
    )

    def __repr__(self) -> str:
        return f"<DocumentChunkRecord(chunk_id={self.chunk_id}, document_id={self.document_id})>"


def get_engine():
    """Get SQLAlchemy engine for PostgreSQL connection."""
    database_url = os.getenv("DATABASE_URL", "postgresql+psycopg://postgres:postgres@localhost:5432/enterprise_ai")
    return create_engine(database_url, echo=False)


def get_session_factory():
    """Get session factory for database connections."""
    engine = get_engine()
    return sessionmaker(bind=engine, expire_on_commit=False)


def init_database():
    """Initialize database schema and pgvector extension."""
    engine = get_engine()
    
    # Enable pgvector extension
    with engine.connect() as connection:
        connection.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector")
        connection.commit()
    
    # Create tables
    Base.metadata.create_all(engine)


def get_db_session() -> Session:
    """Get a new database session."""
    SessionLocal = get_session_factory()
    return SessionLocal()
