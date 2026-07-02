from rag.config import Settings
from rag.core.constants import (
    EMPTY_QUESTION_MESSAGE,
    INDEX_NOT_FOUND_MESSAGE,
    INSUFFICIENT_EVIDENCE_SENTINEL,
    NO_SUPPORT_ANSWER,
)
from rag.core.exceptions import RagError
from rag.core.prompts import build_system_prompt, build_user_prompt
from rag.core.protocols import (
    ChatCompletionProvider,
    EmbeddingProvider,
    QAResult,
    VectorRepository,
)


class EmptyQuestionError(RagError):
    def __init__(self) -> None:
        super().__init__(EMPTY_QUESTION_MESSAGE)


class IndexNotFoundError(RagError):
    def __init__(self) -> None:
        super().__init__(INDEX_NOT_FOUND_MESSAGE)


class QAService:
    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingProvider,
        chat: ChatCompletionProvider,
        vector_repo: VectorRepository,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._chat = chat
        self._vector_repo = vector_repo

    def ask(self, question: str) -> QAResult:
        normalized = question.strip()
        if not normalized:
            raise EmptyQuestionError()

        if not self._vector_repo.has_index():
            raise IndexNotFoundError()

        query_embedding = self._embedder.embed_query(normalized)
        retrieved = self._vector_repo.similarity_search(
            query_embedding, self._settings.top_k
        )

        relevant = [
            chunk
            for chunk in retrieved
            if chunk.distance <= self._settings.similarity_threshold
        ]

        if not relevant:
            return QAResult(answer=NO_SUPPORT_ANSWER, sources=[], has_support=False)

        context_blocks = [
            f"[Source: {chunk.filename}]\n{chunk.content}" for chunk in relevant
        ]
        answer = self._chat.complete(
            build_system_prompt(),
            build_user_prompt(normalized, context_blocks),
        ).strip()

        if INSUFFICIENT_EVIDENCE_SENTINEL in answer:
            return QAResult(answer=NO_SUPPORT_ANSWER, sources=[], has_support=False)

        sources = _dedupe_sources(chunk.filename for chunk in relevant)
        return QAResult(answer=answer, sources=sources, has_support=True)


def _dedupe_sources(filenames) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for name in filenames:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered
