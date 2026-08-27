"""Grounded answer construction from retrieved document chunks."""

from dataclasses import dataclass

from app.database import DocumentChunkRecord


@dataclass(frozen=True)
class Citation:
    citation_id: str
    chunk_id: str
    document_name: str
    page_number: int | None


@dataclass(frozen=True)
class GroundedAnswer:
    answer: str
    citations: list[Citation]


def build_grounded_answer(
    query: str, records: list[DocumentChunkRecord]
) -> GroundedAnswer:
    """Build an extractive answer using only retrieved records."""
    if not records:
        return GroundedAnswer(
            answer=f"I could not find information relevant to: {query}",
            citations=[],
        )

    citations = [
        Citation(
            citation_id=f"[{index}]",
            chunk_id=record.chunk_id,
            document_name=record.document_name,
            page_number=record.page_number,
        )
        for index, record in enumerate(records, start=1)
    ]
    evidence = "\n".join(
        f"- {record.text} [{index}]" for index, record in enumerate(records, start=1)
    )
    return GroundedAnswer(
        answer=f"Relevant information found for '{query}':\n{evidence}",
        citations=citations,
    )
