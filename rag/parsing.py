"""Parsing for local PDF and TXT documents into Markdown."""

from functools import lru_cache
import hashlib
import re
from pathlib import Path
import os

from docling.datamodel.base_models import ConversionStatus
from docling.document_converter import DocumentConverter

from schemas import Document

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def _normalize_text_whitespace(text: str) -> str:
    """Normalize line endings, inline spacing, and excessive blank lines."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ").replace("\u200b", "")
    lines = [" ".join(line.split()) for line in normalized.split("\n")]
    collapsed = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", collapsed).strip()


def _normalize_markdown_whitespace(text: str) -> str:
    """Normalize line endings and spacing while preserving Markdown structure."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ").replace("\u200b", "")
    lines = [line.rstrip() for line in normalized.split("\n")]
    collapsed = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", collapsed).strip()


def _build_document_id(source_path: Path) -> str:
    """Create a deterministic, collision-resistant document ID from the path."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", source_path.stem).strip("_") or "doc"
    digest = hashlib.sha256(str(source_path.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"{stem}_{digest}"


def _extract_txt(source_path: Path) -> str:
    """Read and decode a plain-text file."""
    raw_bytes = source_path.read_bytes()
    if b"\x00" in raw_bytes:
        raise ValueError(f"Invalid TXT file (binary content detected): {source_path}")

    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue

    raise ValueError(f"Unable to decode TXT file as UTF-8 or CP1252: {source_path}")


@lru_cache(maxsize=1)
def _get_converter() -> DocumentConverter:
    """Lazily initialize and reuse a Docling DocumentConverter instance."""
    return DocumentConverter()


def _extract_pdf_markdown(source_path: Path) -> str:
    """Convert a PDF file to Markdown using Docling."""
    try:
        result = _get_converter().convert(source_path)
    except Exception as exc:
        raise ValueError(f"Invalid or unreadable PDF file: {source_path}") from exc

    if result.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
        raise ValueError(f"Failed to parse PDF file ({result.status}): {source_path}")

    return result.document.export_to_markdown()


def parse_document(path: Path) -> Document:
    """Read a supported PDF or TXT file into a normalized Markdown Document record."""
    source_path = Path(path)

    if not source_path.exists():
        raise FileNotFoundError(f"Document not found: {source_path}")
    if not source_path.is_file():
        raise ValueError(f"Path is not a file: {source_path}")

    suffix = source_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix or '<none>'}': only .pdf and .txt are supported"
        )

    if source_path.stat().st_size == 0:
        raise ValueError(f"Document is empty: {source_path}")
    if source_path.stat().st_size > 50 * 1024 * 1024:
        raise ValueError(f"Document exceeds the 50 MB size limit: {source_path}")

    pages: dict[int, str] = {}
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(source_path))
            for number, pdf_page in enumerate(reader.pages, start=1):
                page_text = _normalize_text_whitespace(pdf_page.extract_text() or "")
                if page_text:
                    pages[number] = page_text
        except Exception:
            try:
                markdown = _extract_pdf_markdown(source_path)
                text = _normalize_markdown_whitespace(markdown)
                pages = {1: text}
            except Exception as exc:
                raise ValueError(f"Invalid or unreadable PDF file: {source_path}") from exc
        text = "\n\n".join(pages.values())
    else:
        text = _normalize_text_whitespace(_extract_txt(source_path))
    if not text:
        raise ValueError(f"Document contains no extractable text: {source_path}")

    return Document(
        id=_build_document_id(source_path),
        source_path=source_path,
        text=text,
    )
