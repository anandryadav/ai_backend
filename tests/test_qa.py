from rag.config import Settings
from rag.core.constants import NO_SUPPORT_ANSWER
from rag.core.formatting import format_qa_result
from rag.core.protocols import QAResult, RetrievedChunk
from rag.services.qa import QAService, _dedupe_sources


class FakeEmbedder:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 1536 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1] * 1536


class FakeChat:
    def __init__(self, response: str) -> None:
        self.response = response

    def complete(self, system: str, user: str) -> str:
        return self.response


class FakeVectorRepo:
    def __init__(self, chunks: list[RetrievedChunk] | None = None, has_index: bool = True) -> None:
        self.chunks = chunks or []
        self._has_index = has_index

    def initialize(self) -> None:
        return None

    def has_index(self) -> bool:
        return self._has_index

    def replace_index(self, documents_with_chunks) -> None:
        return None

    def similarity_search(self, embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        return self.chunks[:top_k]


def test_format_qa_result_with_support():
    result = QAResult(answer="Refund within 30 days.", sources=["refund-policy.md"], has_support=True)
    output = format_qa_result(result)
    assert output == "Answer: Refund within 30 days.\nSources: refund-policy.md"


def test_format_qa_result_without_support():
    result = QAResult(answer=NO_SUPPORT_ANSWER, sources=[], has_support=False)
    output = format_qa_result(result)
    assert "Sources: None" in output
    assert NO_SUPPORT_ANSWER in output


def test_dedupe_sources_preserves_order():
    assert _dedupe_sources(["a.md", "b.txt", "a.md"]) == ["a.md", "b.txt"]


def test_qa_service_returns_no_support_when_chunks_below_threshold(settings: Settings):
    repo = FakeVectorRepo(
        chunks=[
            RetrievedChunk(
                content="irrelevant",
                filename="faq.txt",
                source_path="/faq.txt",
                distance=0.9,
            )
        ]
    )
    service = QAService(settings, FakeEmbedder(), FakeChat("unused"), repo)

    result = service.ask("What is the refund policy?")

    assert result.has_support is False
    assert result.sources == []


def test_qa_service_returns_answer_with_sources(settings: Settings):
    repo = FakeVectorRepo(
        chunks=[
            RetrievedChunk(
                content="Customers may request a refund within 30 days.",
                filename="refund-policy.md",
                source_path="/refund-policy.md",
                distance=0.1,
            )
        ]
    )
    service = QAService(
        settings,
        FakeEmbedder(),
        FakeChat("Customers may request a refund within 30 days of purchase."),
        repo,
    )

    result = service.ask("What is the refund policy?")

    assert result.has_support is True
    assert result.sources == ["refund-policy.md"]
