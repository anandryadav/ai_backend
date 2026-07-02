import pytest

from rag.config import Settings
from tests.helpers import INTEGRATION_DATABASE_URL


@pytest.fixture
def settings() -> Settings:
    return Settings(
        openai_api_key="test-key",
        database_url=INTEGRATION_DATABASE_URL,
        similarity_threshold=0.65,
        chunk_size=100,
        chunk_overlap=20,
    )


@pytest.fixture
def integration_settings() -> Settings:
    return Settings(
        openai_api_key="integration-test-key",
        database_url=INTEGRATION_DATABASE_URL,
        similarity_threshold=0.65,
        chunk_size=800,
        chunk_overlap=100,
        embedding_dimension=1536,
    )
