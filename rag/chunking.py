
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
        chunks.append(text[start:end])
        start = end - chunk_overlap

    if start < len(text):
        chunks.append(text[start:])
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
