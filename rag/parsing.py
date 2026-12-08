"""Parsing for local PDF and TXT documents."""

from pathlib import Path

from schemas import Document


def parse_document(path: Path) -> Document:
    """Read a supported source file into a document record."""
    # TODO: Extract text from PDF and TXT files and retain source information.
    raise NotImplementedError
