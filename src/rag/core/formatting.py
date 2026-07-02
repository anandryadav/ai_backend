from rag.core.constants import NO_SUPPORT_ANSWER
from rag.core.protocols import QAResult


def format_qa_result(result: QAResult) -> str:
    if not result.has_support:
        return f"Answer: {NO_SUPPORT_ANSWER}\nSources: None"
    sources = ", ".join(result.sources) if result.sources else "None"
    return f"Answer: {result.answer}\nSources: {sources}"
