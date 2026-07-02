from pathlib import Path

from rag.core.chunking import chunk_text
from rag.core.documents import load_documents
from rag.core.protocols import (
    ChunkRecord,
    EmbeddingProvider,
    IngestResult,
    VectorRepository,
)
from rag.config import Settings


class IngestionService:
    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingProvider,
        vector_repo: VectorRepository,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._vector_repo = vector_repo

    def run(self, directory: Path) -> IngestResult:
        documents, warnings = load_documents(directory)
        documents_with_chunks: list[tuple] = []
        total_chunks = 0

        for document in documents:
            chunks = chunk_text(
                document.content,
                self._settings.chunk_size,
                self._settings.chunk_overlap,
            )
            if not chunks:
                warnings.append(f"Skipping file with no chunkable content: {document.filename}")
                continue

            embeddings = self._embedder.embed_texts(chunks)
            chunk_records = [
                ChunkRecord(chunk_index=index, content=content, embedding=embedding)
                for index, (content, embedding) in enumerate(zip(chunks, embeddings))
            ]
            documents_with_chunks.append((document, chunk_records))
            total_chunks += len(chunk_records)

        if not documents_with_chunks:
            from rag.core.documents import NoDocumentsFoundError

            raise NoDocumentsFoundError(
                f"No .txt or .md documents found in {directory}"
            )

        self._vector_repo.replace_index(documents_with_chunks)

        return IngestResult(
            files_processed=len(documents_with_chunks),
            chunks_created=total_chunks,
            warnings=warnings,
        )
