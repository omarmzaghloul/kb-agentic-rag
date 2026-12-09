
def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text at paragraph, line, or word boundaries with character overlap."""
    
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be between 0 and chunk_size - 1")

    separators = ("\n\n", "\n", " ")
    chunks: list[str] = []
    start = 0
    while start + chunk_size < len(text):
        
        end = _find_chunk_end(text, start + chunk_overlap, start + chunk_size, separators)
        chunk = text[start:end].strip()
        if chunk and chunk not in chunks:
            chunks.append(chunk)
        next_start = end - chunk_overlap
        if next_start <= start:
            next_start = end
        start = next_start

    if start < len(text):
        tail = text[start:].strip()
        if tail and tail not in chunks:
            chunks.append(tail)
    return chunks


def _find_chunk_end(
    text: str, start: int, limit: int, separators: tuple[str, ...]
) -> int:
    """Try each separator in order, falling back to the character limit."""
    if not separators:
        return limit

    separator = separators[0]
    position = text.rfind(separator, start, limit)
    if position >= 0:
        return position + len(separator)
    return _find_chunk_end(text, start, limit, separators[1:])


def chunk_document_pages(
    document,
    chunk_size: int,
    chunk_overlap: int,
) -> list:
    """Chunk page text and preserve the exact page number for every chunk."""
    from schemas import Chunk

    chunks: list[Chunk] = []
    seen: set[tuple[str, str]] = set()

    if getattr(document, "pages", None):
        for page_number, page_text in document.pages.items():
            for offset, text in enumerate(chunk_text(page_text, chunk_size, chunk_overlap), start=1):
                key = (text, str(page_number))
                if key in seen:
                    continue
                seen.add(key)
                chunk_id = f"{document.id}_chunk_{len(chunks) + 1}"
                chunks.append(Chunk(
                    id=chunk_id,
                    document_id=document.id,
                    text=text,
                    page_number=int(page_number),
                    source_name=document.source_path.name,
                ))
    else:
        for offset, text in enumerate(chunk_text(document.text, chunk_size, chunk_overlap), start=1):
            key = (text, "none")
            if key in seen:
                continue
            seen.add(key)
            chunks.append(Chunk(
                id=f"{document.id}_chunk_{len(chunks) + 1}",
                document_id=document.id,
                text=text,
                page_number=None,
                source_name=document.source_path.name,
            ))
    return chunks
