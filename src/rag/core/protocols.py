from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LoadedDocument:
    source_path: str
    filename: str
    content: str
    content_hash: str


@dataclass(frozen=True)
class ChunkRecord:
    chunk_index: int
    content: str
    embedding: list[float]


@dataclass(frozen=True)
class RetrievedChunk:
    content: str
    filename: str
    source_path: str
    distance: float


@dataclass(frozen=True)
class QAResult:
    answer: str
    sources: list[str]
    has_support: bool


@dataclass(frozen=True)
class IngestResult:
    files_processed: int
    chunks_created: int
    warnings: list[str]


class EmbeddingProvider(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class ChatCompletionProvider(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class VectorRepository(Protocol):
    def initialize(self) -> None: ...

    def has_index(self) -> bool: ...

    def replace_index(
        self,
        documents_with_chunks: list[tuple[LoadedDocument, list[ChunkRecord]]],
    ) -> None: ...

    def similarity_search(
        self, embedding: list[float], top_k: int
    ) -> list[RetrievedChunk]: ...
