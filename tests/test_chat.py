from io import StringIO
from unittest.mock import patch

from typer.testing import CliRunner

from rag.cli.chat_session import run_chat_loop
from rag.cli.main import app
from rag.core.protocols import QAResult
from rag.services.qa import IndexNotFoundError


runner = CliRunner()


class FakeQAService:
    def __init__(self, responses: list[QAResult] | None = None) -> None:
        self.responses = list(responses or [])
        self.questions: list[str] = []

    def ask(self, question: str) -> QAResult:
        self.questions.append(question)
        if self.responses:
            return self.responses.pop(0)
        return QAResult(answer="Default answer.", sources=["faq.txt"], has_support=True)


def test_run_chat_loop_handles_multi_turn_and_exit():
    qa = FakeQAService(
        [
            QAResult(
                answer="Customers may request a refund within 30 days of purchase.",
                sources=["refund-policy.md"],
                has_support=True,
            ),
            QAResult(answer="Monday through Friday.", sources=["faq.txt"], has_support=True),
        ]
    )
    inputs = iter(
        [
            "What is the refund policy?",
            "What are your business hours?",
            "exit",
        ]
    )
    output = StringIO()

    run_chat_loop(qa, input_fn=lambda: next(inputs), output_fn=output.write)

    rendered = output.getvalue()
    assert qa.questions == [
        "What is the refund policy?",
        "What are your business hours?",
    ]
    assert "refund-policy.md" in rendered
    assert "faq.txt" in rendered
    assert "Goodbye." in rendered


def test_run_chat_loop_skips_empty_input():
    qa = FakeQAService()
    inputs = iter(["", "   ", "Hello?", "quit"])
    output = StringIO()

    run_chat_loop(qa, input_fn=lambda: next(inputs), output_fn=output.write)

    assert qa.questions == ["Hello?"]


def test_run_chat_loop_continues_after_question_error():
    class ErrorThenSuccessQAService:
        def __init__(self) -> None:
            self.calls = 0

        def ask(self, question: str) -> QAResult:
            self.calls += 1
            if self.calls == 1:
                from rag.core.exceptions import OpenAIServiceError

                raise OpenAIServiceError("temporary failure")
            return QAResult(answer="Recovered.", sources=["faq.txt"], has_support=True)

    qa = ErrorThenSuccessQAService()
    inputs = iter(["First question", "Second question", "exit"])
    output = StringIO()

    run_chat_loop(qa, input_fn=lambda: next(inputs), output_fn=output.write)

    assert qa.calls == 2
    assert "Recovered." in output.getvalue()


def test_cli_chat_without_index():
    with patch("rag.cli.main.build_container") as build_container:
        container = build_container.return_value
        container.vector_repo.has_index.return_value = False

        result = runner.invoke(app, ["chat"])

    assert result.exit_code == 1
    assert "Index not found" in result.stderr


def test_cli_chat_starts_session():
    with patch("rag.cli.main.build_container") as build_container, patch(
        "rag.cli.main.run_chat_loop"
    ) as run_chat_loop:
        container = build_container.return_value
        container.vector_repo.has_index.return_value = True

        result = runner.invoke(app, ["chat"])

    assert result.exit_code == 0
    run_chat_loop.assert_called_once_with(container.qa)
