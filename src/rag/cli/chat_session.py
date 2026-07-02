from collections.abc import Callable

import typer

from rag.core.exceptions import OpenAIServiceError, RagError
from rag.core.formatting import format_qa_result
from rag.services.qa import EmptyQuestionError, QAService

EXIT_COMMANDS = {"exit", "quit", ":q"}
WELCOME_MESSAGE = (
    "Interactive document Q&A. Ask questions from your indexed documents.\n"
    "Type 'exit', 'quit', or ':q' to leave.\n"
)
GOODBYE_MESSAGE = "Goodbye."


def run_chat_loop(
    qa: QAService,
    *,
    input_fn: Callable[[], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
) -> None:
    read_input = input_fn or _default_input
    write_output = output_fn or typer.echo

    write_output(WELCOME_MESSAGE)

    while True:
        try:
            question = read_input()
        except EOFError:
            write_output("")
            write_output(GOODBYE_MESSAGE)
            return
        except KeyboardInterrupt:
            write_output("")
            write_output(GOODBYE_MESSAGE)
            return

        normalized = question.strip()
        if not normalized:
            continue

        if normalized.lower() in EXIT_COMMANDS:
            write_output(GOODBYE_MESSAGE)
            return

        try:
            result = qa.ask(normalized)
        except EmptyQuestionError:
            continue
        except (OpenAIServiceError, RagError) as exc:
            typer.secho(str(exc), fg=typer.colors.RED, err=True)
            continue

        write_output(format_qa_result(result))
        write_output("")


def _default_input() -> str:
    return typer.prompt("You", prompt_suffix=": ")
