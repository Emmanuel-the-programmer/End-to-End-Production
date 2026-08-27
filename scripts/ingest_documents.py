"""Bulk-ingest supported documents from the local raw-data directory."""

import argparse
import os
from pathlib import Path

from app.database import get_db_session, init_database
from app.ingestion import SUPPORTED_SUFFIXES
from app.storage import store_document


def find_documents(raw_directory: Path) -> list[Path]:
    """Return supported documents in deterministic filename order."""
    if not raw_directory.exists():
        return []
    return sorted(
        path for path in raw_directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def ingest_documents(raw_directory: Path) -> int:
    """Initialize storage and ingest all supported documents.

    Returns the number of documents that failed to ingest.
    """
    init_database()
    documents = find_documents(raw_directory)
    if not documents:
        print(f"No supported documents found in {raw_directory}")
        return 0

    failures = 0
    session = get_db_session()
    try:
        for path in documents:
            try:
                result = store_document(path, session)
                print(f"Ingested {result.document_name}: {result.chunks_stored} chunks")
            except Exception as error:
                session.rollback()
                failures += 1
                print(f"Failed {path.name}: {error}")
    finally:
        session.close()
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-directory",
        type=Path,
        default=Path(os.getenv("DATA_RAW_DIR", "data/raw")),
        help="Directory containing source documents (default: DATA_RAW_DIR or data/raw)",
    )
    args = parser.parse_args()
    return ingest_documents(args.raw_directory)


if __name__ == "__main__":
    raise SystemExit(main())
