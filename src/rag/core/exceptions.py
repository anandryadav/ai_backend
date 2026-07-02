class RagError(Exception):
    """Base error for RAG application."""


class ConfigurationError(RagError):
    """Missing or invalid configuration."""


class OpenAIServiceError(RagError):
    """OpenAI API call failed after retries."""


class DatabaseError(RagError):
    """Database connection or query failed."""
