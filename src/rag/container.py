from dataclasses import dataclass

from rag.config import Settings, get_settings
from rag.core.chat import OpenAIChatClient
from rag.core.embeddings import OpenAIEmbedder
from rag.db.repository import PgVectorRepository
from rag.db.session import create_db_engine, create_session_factory, init_schema
from rag.services.ingestion import IngestionService
from rag.services.qa import QAService


@dataclass
class Container:
    settings: Settings
    embedder: OpenAIEmbedder
    chat: OpenAIChatClient
    vector_repo: PgVectorRepository
    ingestion: IngestionService
    qa: QAService


def build_container(settings: Settings | None = None) -> Container:
    resolved = settings or get_settings()
    engine = create_db_engine(resolved)
    init_schema(engine)
    session_factory = create_session_factory(engine)

    embedder = OpenAIEmbedder(resolved)
    chat = OpenAIChatClient(resolved)
    vector_repo = PgVectorRepository(session_factory)
    vector_repo.initialize()

    ingestion = IngestionService(resolved, embedder, vector_repo)
    qa = QAService(resolved, embedder, chat, vector_repo)

    return Container(
        settings=resolved,
        embedder=embedder,
        chat=chat,
        vector_repo=vector_repo,
        ingestion=ingestion,
        qa=qa,
    )
