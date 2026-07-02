"""Integration tests against live PostgreSQL/pgvector.

Requires: docker compose up -d

Run: uv run pytest -m integration
"""

from pathlib import Path

import pytest

from rag.config import Settings
from rag.core.protocols import ChunkRecord, LoadedDocument, QAResult
from rag.db.repository import PgVectorRepository
from rag.db.session import create_db_engine, create_session_factory, init_schema
from rag.services.ingestion import IngestionService
from rag.services.qa import QAService
from tests.helpers import postgres_available

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not postgres_available(),
        reason="PostgreSQL not available (run: docker compose up -d)",
    ),
]


def _unit_vector(index: int, dimension: int = 1536) -> list[float]:
    vector = [0.0] * dimension
    vector[index] = 1.0
    return vector


@pytest.fixture
def vector_repo(integration_settings: Settings) -> PgVectorRepository:
    engine = create_db_engine(integration_settings)
    init_schema(engine)
    session_factory = create_session_factory(engine)
    repository = PgVectorRepository(session_factory)
    repository.initialize()
    yield repository
    repository.replace_index([])
    engine.dispose()


class DeterministicEmbedder:
    """Maps known phrases to fixed unit vectors for predictable similarity search."""

    def __init__(self, dimension: int = 1536) -> None:
        self._dimension = dimension
        self._text_to_index = {
            "refund policy content": 0,
            "password reset content": 1,
        }

    def _vector_for(self, text: str) -> list[float]:
        lowered = text.lower()
        for phrase, index in self._text_to_index.items():
            if phrase in lowered:
                return _unit_vector(index, self._dimension)
        return _unit_vector(10, self._dimension)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._vector_for(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        query = text.lower()
        if "password" in query:
            return _unit_vector(1, self._dimension)
        if "refund" in query:
            return _unit_vector(0, self._dimension)
        return _unit_vector(50, self._dimension)


class StaticChatClient:
    def complete(self, system: str, user: str) -> str:
        if "password" in user.lower():
            return 'Click "Forgot password" on the login page.'
        if "refund" in user.lower():
            return "Customers may request a refund within 30 days of purchase."
        return "INSUFFICIENT_EVIDENCE"


class TestPgVectorRepositoryIntegration:
    def test_replace_index_and_similarity_search(self, vector_repo: PgVectorRepository) -> None:
        refund_doc = LoadedDocument(
            source_path="/docs/refund-policy.md",
            filename="refund-policy.md",
            content="refund policy content",
            content_hash="hash-refund",
        )
        password_doc = LoadedDocument(
            source_path="/docs/faq.txt",
            filename="faq.txt",
            content="password reset content",
            content_hash="hash-password",
        )
        vector_repo.replace_index(
            [
                (
                    refund_doc,
                    [ChunkRecord(0, "refund policy content", _unit_vector(0))],
                ),
                (
                    password_doc,
                    [ChunkRecord(0, "password reset content", _unit_vector(1))],
                ),
            ]
        )

        assert vector_repo.has_index() is True

        results = vector_repo.similarity_search(_unit_vector(1), top_k=2)

        assert len(results) >= 1
        assert results[0].filename == "faq.txt"
        assert results[0].distance == pytest.approx(0.0, abs=1e-6)

    def test_replace_index_clears_previous_data(self, vector_repo: PgVectorRepository) -> None:
        doc = LoadedDocument(
            source_path="/docs/only.txt",
            filename="only.txt",
            content="single chunk",
            content_hash="hash-only",
        )
        vector_repo.replace_index(
            [(doc, [ChunkRecord(0, "single chunk", _unit_vector(3))])]
        )
        assert vector_repo.has_index() is True

        vector_repo.replace_index([])

        assert vector_repo.has_index() is False


class TestIngestionServiceIntegration:
    def test_ingestion_persists_documents_to_postgres(
        self,
        vector_repo: PgVectorRepository,
        integration_settings: Settings,
        tmp_path: Path,
    ) -> None:
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "refund-policy.md").write_text(
            "refund policy content for customers",
            encoding="utf-8",
        )
        (docs_dir / "faq.txt").write_text(
            "password reset content for users",
            encoding="utf-8",
        )

        service = IngestionService(
            integration_settings,
            DeterministicEmbedder(integration_settings.embedding_dimension),
            vector_repo,
        )
        result = service.run(docs_dir)

        assert result.files_processed == 2
        assert result.chunks_created == 2
        assert vector_repo.has_index() is True

        search_results = vector_repo.similarity_search(_unit_vector(1), top_k=1)
        assert search_results[0].filename == "faq.txt"


class TestQAServiceIntegration:
    def test_end_to_end_ask_with_postgres_retrieval(
        self,
        vector_repo: PgVectorRepository,
        integration_settings: Settings,
    ) -> None:
        vector_repo.replace_index(
            [
                (
                    LoadedDocument(
                        source_path="/docs/refund-policy.md",
                        filename="refund-policy.md",
                        content="refund policy content",
                        content_hash="hash-refund",
                    ),
                    [ChunkRecord(0, "refund policy content", _unit_vector(0))],
                ),
                (
                    LoadedDocument(
                        source_path="/docs/faq.txt",
                        filename="faq.txt",
                        content="password reset content",
                        content_hash="hash-password",
                    ),
                    [ChunkRecord(0, "password reset content", _unit_vector(1))],
                ),
            ]
        )

        embedder = DeterministicEmbedder(integration_settings.embedding_dimension)
        qa = QAService(integration_settings, embedder, StaticChatClient(), vector_repo)

        result = qa.ask("How do I reset my password?")

        assert isinstance(result, QAResult)
        assert result.has_support is True
        assert result.sources == ["faq.txt"]
        assert "Forgot password" in result.answer

    def test_end_to_end_no_support_when_retrieval_misses(
        self,
        vector_repo: PgVectorRepository,
        integration_settings: Settings,
    ) -> None:
        vector_repo.replace_index(
            [
                (
                    LoadedDocument(
                        source_path="/docs/refund-policy.md",
                        filename="refund-policy.md",
                        content="refund policy content",
                        content_hash="hash-refund",
                    ),
                    [ChunkRecord(0, "refund policy content", _unit_vector(0))],
                ),
            ]
        )

        qa = QAService(
            integration_settings,
            DeterministicEmbedder(integration_settings.embedding_dimension),
            StaticChatClient(),
            vector_repo,
        )

        result = qa.ask("hi")

        assert result.has_support is False
        assert result.sources == []
