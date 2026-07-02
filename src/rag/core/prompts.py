from rag.core.constants import INSUFFICIENT_EVIDENCE_SENTINEL


def build_system_prompt() -> str:
    return (
        "You are a helpful assistant that answers questions using ONLY the provided context. "
        "If the context does not contain enough information to answer the question, respond "
        f"with exactly: {INSUFFICIENT_EVIDENCE_SENTINEL}. "
        "Do not use outside knowledge. Keep answers concise and factual."
    )


def build_user_prompt(question: str, context_blocks: list[str]) -> str:
    context = "\n\n---\n\n".join(context_blocks)
    return (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer the question using only the context above."
    )
