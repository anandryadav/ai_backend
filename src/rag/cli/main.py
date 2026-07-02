from pathlib import Path

import typer

from rag.cli.chat_session import run_chat_loop
from rag.container import build_container
from rag.core.constants import INDEX_NOT_FOUND_MESSAGE
from rag.core.documents import (
    DirectoryNotFoundError,
    NoDocumentsFoundError,
    NotADirectoryError,
)
from rag.core.exceptions import ConfigurationError, DatabaseError, OpenAIServiceError, RagError
from rag.core.formatting import format_qa_result
from rag.services.qa import EmptyQuestionError, IndexNotFoundError

app = typer.Typer(help="Local document Q&A CLI with OpenAI and PostgreSQL/pgvector")


def _exit_with_error(message: str, code: int = 1) -> None:
    typer.secho(message, fg=typer.colors.RED, err=True)
    raise typer.Exit(code)


@app.command("ingest")
def ingest(docs_path: Path = typer.Argument(..., help="Directory containing .txt and .md files")) -> None:
    """Read documents, chunk, embed, and persist the local index."""
    try:
        container = build_container()
        result = container.ingestion.run(docs_path.resolve())
    except (DirectoryNotFoundError, NotADirectoryError, NoDocumentsFoundError) as exc:
        _exit_with_error(str(exc))
    except (ConfigurationError, DatabaseError, OpenAIServiceError) as exc:
        _exit_with_error(str(exc))
    except RagError as exc:
        _exit_with_error(str(exc))

    for warning in result.warnings:
        typer.secho(warning, fg=typer.colors.YELLOW, err=True)

    typer.echo(
        f"Ingestion complete: {result.files_processed} file(s), {result.chunks_created} chunk(s)."
    )


@app.command("ask")
def ask(question: str = typer.Argument(..., help="Question to answer from indexed documents")) -> None:
    """Load the index, retrieve relevant chunks, and compose an answer."""
    try:
        container = build_container()
        result = container.qa.ask(question)
    except (EmptyQuestionError, IndexNotFoundError) as exc:
        _exit_with_error(str(exc))
    except (ConfigurationError, DatabaseError, OpenAIServiceError) as exc:
        _exit_with_error(str(exc))
    except RagError as exc:
        _exit_with_error(str(exc))

    typer.echo(format_qa_result(result))


@app.command("chat")
def chat() -> None:
    """Start an interactive Q&A session against the indexed documents."""
    try:
        container = build_container()
        if not container.vector_repo.has_index():
            _exit_with_error(INDEX_NOT_FOUND_MESSAGE)
        run_chat_loop(container.qa)
    except (ConfigurationError, DatabaseError) as exc:
        _exit_with_error(str(exc))
    except RagError as exc:
        _exit_with_error(str(exc))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
