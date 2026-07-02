from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, sessionmaker

from rag.core.exceptions import DatabaseError
from rag.core.protocols import ChunkRecord, LoadedDocument, RetrievedChunk
from rag.db.models import Chunk, Document
from rag.db.session import session_scope


class PgVectorRepository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def initialize(self) -> None:
        try:
            with session_scope(self._session_factory) as session:
                session.execute(select(func.count()).select_from(Document))
        except Exception as exc:
            raise DatabaseError(
                "Could not connect to PostgreSQL. Start it with: docker compose up -d"
            ) from exc

    def has_index(self) -> bool:
        try:
            with session_scope(self._session_factory) as session:
                count = session.scalar(select(func.count()).select_from(Chunk)) or 0
                return count > 0
        except Exception as exc:
            raise DatabaseError(
                "Could not connect to PostgreSQL. Start it with: docker compose up -d"
            ) from exc

    def replace_index(
        self,
        documents_with_chunks: list[tuple[LoadedDocument, list[ChunkRecord]]],
    ) -> None:
        try:
            with session_scope(self._session_factory) as session:
                session.execute(delete(Chunk))
                session.execute(delete(Document))
                session.flush()

                for loaded_doc, chunk_records in documents_with_chunks:
                    document = Document(
                        source_path=loaded_doc.source_path,
                        filename=loaded_doc.filename,
                        content_hash=loaded_doc.content_hash,
                    )
                    session.add(document)
                    session.flush()

                    for chunk_record in chunk_records:
                        session.add(
                            Chunk(
                                document_id=document.id,
                                chunk_index=chunk_record.chunk_index,
                                content=chunk_record.content,
                                embedding=chunk_record.embedding,
                            )
                        )
        except DatabaseError:
            raise
        except Exception as exc:
            raise DatabaseError(f"Failed to persist index: {exc}") from exc

    def similarity_search(
        self, embedding: list[float], top_k: int
    ) -> list[RetrievedChunk]:
        try:
            with session_scope(self._session_factory) as session:
                distance = Chunk.embedding.cosine_distance(embedding)
                stmt = (
                    select(Chunk, Document, distance.label("distance"))
                    .join(Document, Chunk.document_id == Document.id)
                    .order_by(distance)
                    .limit(top_k)
                )
                rows = session.execute(stmt).all()
                return [
                    RetrievedChunk(
                        content=chunk.content,
                        filename=document.filename,
                        source_path=document.source_path,
                        distance=float(dist),
                    )
                    for chunk, document, dist in rows
                ]
        except DatabaseError:
            raise
        except Exception as exc:
            raise DatabaseError(f"Failed to search index: {exc}") from exc
