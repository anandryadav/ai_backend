from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from rag.cli.main import app
from rag.core.protocols import IngestResult, QAResult
from rag.services.qa import EmptyQuestionError, IndexNotFoundError


runner = CliRunner()


def test_cli_ask_empty_question():
    with patch("rag.cli.main.build_container") as build_container:
        container = build_container.return_value
        container.qa.ask.side_effect = EmptyQuestionError()

        result = runner.invoke(app, ["ask", "   "])

    assert result.exit_code == 1
    assert "Question cannot be empty" in result.stderr


def test_cli_ask_without_index():
    with patch("rag.cli.main.build_container") as build_container:
        container = build_container.return_value
        container.qa.ask.side_effect = IndexNotFoundError()

        result = runner.invoke(app, ["ask", "What is the refund policy?"])

    assert result.exit_code == 1
    assert "Index not found" in result.stderr


def test_cli_ask_success():
    with patch("rag.cli.main.build_container") as build_container:
        container = build_container.return_value
        container.qa.ask.return_value = QAResult(
            answer="Customers may request a refund within 30 days of purchase.",
            sources=["refund-policy.md"],
            has_support=True,
        )

        result = runner.invoke(app, ["ask", "What is the refund policy?"])

    assert result.exit_code == 0
    assert "Answer:" in result.stdout
    assert "refund-policy.md" in result.stdout


def test_cli_ingest_success(tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.txt").write_text("hello", encoding="utf-8")

    with patch("rag.cli.main.build_container") as build_container:
        container = build_container.return_value
        container.ingestion.run.return_value = IngestResult(
            files_processed=1,
            chunks_created=1,
            warnings=[],
        )

        result = runner.invoke(app, ["ingest", str(docs)])

    assert result.exit_code == 0
    assert "Ingestion complete" in result.stdout
