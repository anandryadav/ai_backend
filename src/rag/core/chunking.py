def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    normalized = text.strip()
    if not normalized:
        return []

    sections = _split_semantic_sections(normalized)
    chunks: list[str] = []
    for section in sections:
        chunks.extend(_size_chunk(section, chunk_size, chunk_overlap))
    return chunks


def _split_semantic_sections(text: str) -> list[str]:
    """Split on paragraph boundaries so Q&A blocks become separate chunks."""
    paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
    if len(paragraphs) <= 1:
        return [text]
    return paragraphs


def _size_chunk(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    normalized = text.strip()
    if not normalized:
        return []

    if len(normalized) <= chunk_size:
        return [normalized]

    separators = ["\n\n", "\n", ". ", " "]
    chunks: list[str] = []
    start = 0
    length = len(normalized)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            window = normalized[start:end]
            split_at = -1
            for separator in separators:
                idx = window.rfind(separator)
                if idx > chunk_size // 2:
                    split_at = idx + len(separator)
                    break
            if split_at > 0:
                end = start + split_at

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break

        start = max(end - chunk_overlap, start + 1)

    return chunks
