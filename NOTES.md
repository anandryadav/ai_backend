# Notes

## Architecture overview

The app uses a layered design with dependency injection:

- **CLI (`rag/cli`)** — thin Typer handlers; parse args, call services, print results
- **Services (`rag/services`)** — orchestrate ingest and ask workflows
- **Core (`rag/core`)** — document loading, chunking, OpenAI adapters, prompts, formatting
- **DB (`rag/db`)** — SQLAlchemy models and `PgVectorRepository` for persistence/search
- **Container (`rag/container.py`)** — composition root wiring all dependencies

SOLID is applied via small Protocol interfaces (`EmbeddingProvider`, `ChatCompletionProvider`, `VectorRepository`) so services depend on abstractions and tests can inject fakes.

## Retrieval strategy

1. Embed the user question with OpenAI `text-embedding-3-small`
2. Query PostgreSQL/pgvector for top-k chunks using cosine distance (HNSW index)
3. Filter chunks above a configurable similarity threshold
4. Pass relevant chunks to OpenAI chat completion with a strict grounding prompt
5. Return deduplicated source filenames with the answer

If retrieval finds no relevant chunks, or the model returns an insufficient-evidence sentinel, the app responds with the standard no-support message.

## Known limitations

- Requires OpenAI API key (billable usage)
- Full re-index on each ingest (no incremental updates)
- English-oriented; no multilingual tuning
- No hybrid BM25 + vector retrieval
- No citation spans (filename-level sources only)
- Concurrent ingest from multiple processes is not supported
- Default unit tests mock external services; integration tests use live PostgreSQL with deterministic fake embeddings (no OpenAI calls)
