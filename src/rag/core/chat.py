from openai import OpenAI

from rag.config import Settings
from rag.core.exceptions import ConfigurationError, OpenAIServiceError
from rag.core.retry import with_retry


class OpenAIChatClient:
    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise ConfigurationError(
                "OPENAI_API_KEY is required. Copy .env.example to .env and set your key."
            )
        self._settings = settings
        self._client = OpenAI(api_key=settings.openai_api_key)

    def complete(self, system: str, user: str) -> str:
        def _call() -> str:
            response = self._client.chat.completions.create(
                model=self._settings.openai_chat_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0,
            )
            return response.choices[0].message.content or ""

        try:
            return with_retry(_call, retries=1)
        except Exception as exc:
            raise OpenAIServiceError(f"Failed to generate answer: {exc}") from exc
