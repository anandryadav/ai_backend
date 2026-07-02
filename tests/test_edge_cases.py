from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from rag.cli.main import app
from rag.core.documents import NotADirectoryError, load_documents
from rag.core.protocols import ChunkRecord, IngestResult, LoadedDocument
from rag.services.qa import QAService


runner = CliRunner()


class RecordingVectorRepo:
    def __init__(self) -> None:
        self.replace_calls = 0
        self._has_index = False

    def initialize(self) -> None:
        return None

    def has_index(self) -> bool:
        return self._has_index

    def replace_index(self, documents_with_chunks) -> None:
        self.replace_calls += 1
        self._has_index = bool(documents_with_chunks)

    def similarity_search(self, embedding, top_k):
        return []


class FakeEmbedder:
    def embed_texts(self, texts):
        return [[0.0] * 1536 for _ in texts]

    def embed_query(self, text):
        return [0.0] * 1536


class FakeChat:
    def complete(self, system, user):
        return "answer"


def test_load_documents_rejects_file_path(tmp_path: Path):
    file_path = tmp_path / "single.txt"
    file_path.write_text("data", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        load_documents(file_path)


def test_ingestion_service_skips_files_without_chunks(settings):
    from rag.services.ingestion import IngestionService

    repo = RecordingVectorRepo()
    service = IngestionService(settings, FakeEmbedder(), repo)

    document = LoadedDocument(
        source_path="/tmp/blank.txt",
        filename="blank.txt",
        content="   ",
        content_hash="abc",
    )

    with patch("rag.services.ingestion.load_documents", return_value=([document], [])):
        with pytest.raises(Exception):
            service.run(Path("/tmp/docs"))


def test_cli_ingest_missing_directory():
    with patch("rag.cli.main.build_container") as build_container:
        from rag.core.documents import DirectoryNotFoundError

        container = build_container.return_value
        container.ingestion.run.side_effect = DirectoryNotFoundError(
            "Directory not found: /missing"
        )

        result = runner.invoke(app, ["ingest", "/missing"])

    assert result.exit_code == 1
    assert "Directory not found" in result.stderr


def test_qa_service_index_not_found(settings):
    repo = RecordingVectorRepo()
    service = QAService(settings, FakeEmbedder(), FakeChat(), repo)

    from rag.services.qa import IndexNotFoundError

    with pytest.raises(IndexNotFoundError):
        service.ask("What is the refund policy?")
