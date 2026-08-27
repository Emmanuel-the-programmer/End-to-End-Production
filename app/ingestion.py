from dataclasses import dataclass
from pathlib import Path
import re
from typing import Callable


SUPPORTED_SUFFIXES = {".txt", ".pdf", ".docx"}


@dataclass(frozen=True)
class DocumentChunk:
    document_id: str
    document_name: str
    document_type: str
    chunk_id: str
    text: str
    chunk_index: int
    page_number: int | None = None


def clean_text(text: str) -> str:
    """Normalize extracted text without changing its words."""
    return re.sub(r"\s+", " ", text).strip()


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        from docx import Document

        document = Document(str(path))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    raise ValueError(f"Unsupported document type: {suffix or 'unknown'}")


def chunk_document(
    path: Path,
    *,
    chunk_size: int = 200,
    overlap: int = 40,
    text_extractor: Callable[[Path], str] = extract_text,
) -> list[DocumentChunk]:
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported document type: {path.suffix or 'unknown'}")
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller than chunk_size")

    text = clean_text(text_extractor(path))
    words = text.split()
    if not words:
        return []

    document_id = path.stem
    document_type = path.suffix.lower().lstrip(".")
    step = chunk_size - overlap
    chunks: list[DocumentChunk] = []
    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        if not chunk_words:
            break
        index = len(chunks)
        chunks.append(
            DocumentChunk(
                document_id=document_id,
                document_name=path.name,
                document_type=document_type,
                chunk_id=f"{document_id}:{index}",
                text=" ".join(chunk_words),
                chunk_index=index,
            )
        )
        if start + chunk_size >= len(words):
            break
    return chunks
