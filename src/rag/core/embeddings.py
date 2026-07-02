from openai import OpenAI

from rag.config import Settings
from rag.core.exceptions import ConfigurationError, OpenAIServiceError
from rag.core.retry import with_retry


class OpenAIEmbedder:
    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise ConfigurationError(
                "OPENAI_API_KEY is required. Copy .env.example to .env and set your key."
            )
        self._settings = settings
        self._client = OpenAI(api_key=settings.openai_api_key)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        batch_size = self._settings.embed_batch_size

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]

            def _call() -> list[list[float]]:
                response = self._client.embeddings.create(
                    model=self._settings.openai_embedding_model,
                    input=batch,
                )
                return [item.embedding for item in response.data]

            try:
                batch_embeddings = with_retry(_call, retries=1)
            except Exception as exc:
                raise OpenAIServiceError(
                    f"Failed to generate embeddings: {exc}"
                ) from exc

            for embedding in batch_embeddings:
                if len(embedding) != self._settings.embedding_dimension:
                    raise ConfigurationError(
                        "Embedding dimension mismatch. Check EMBEDDING_DIMENSION and model settings."
                    )
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]
