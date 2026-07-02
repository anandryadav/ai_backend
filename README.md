# RAG CLI — Local Document Q&A

A command-line application that ingests local `.txt` and `.md` documents, indexes them with OpenAI embeddings in PostgreSQL/pgvector, and answers questions with source references.

## Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Docker (for PostgreSQL + pgvector)
- OpenAI API key (`OPENAI_API_KEY`)

## Setup

1. Start PostgreSQL with pgvector:

```bash
docker compose up -d
```

2. Install dependencies:

```bash
uv sync
```

3. Configure environment:

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY
```

## Usage

### Ingest documents

```bash
uv run python app.py ingest ./docs
```

Reads `.txt` and `.md` files recursively, chunks them, generates embeddings, and persists the index in PostgreSQL.

### Ask a question

```bash
uv run python app.py ask "What is the refund policy?"
```

### Interactive chat

Start a session and ask multiple questions without restarting the CLI:

```bash
uv run python app.py chat
```

Type `exit`, `quit`, or `:q` to leave the session.

Example output:

```
Answer: Customers may request a refund within 30 days of purchase.
Sources: refund-policy.md
```

If the documents do not support an answer:

```
Answer: I could not find enough support for that answer in the provided documents.
Sources: None
```

## Run tests

Unit tests (default — no external services required):

```bash
uv run pytest
```

Integration tests (requires PostgreSQL via Docker):

```bash
docker compose up -d
uv run pytest -m integration
```

Run everything (unit + integration):

```bash
uv run pytest && uv run pytest -m integration
```

## Configuration

See `.env.example` for available settings:

| Variable | Description |
|----------|-------------|
| `DATABASE_URL` | PostgreSQL connection string |
| `OPENAI_API_KEY` | OpenAI API key (required) |
| `OPENAI_EMBEDDING_MODEL` | Embedding model (default: `text-embedding-3-small`) |
| `OPENAI_CHAT_MODEL` | Chat model (default: `gpt-4o-mini`) |
| `CHUNK_SIZE` | Target chunk size in characters |
| `CHUNK_OVERLAP` | Overlap between chunks |
| `TOP_K` | Number of chunks retrieved per question |
| `SIMILARITY_THRESHOLD` | Max cosine distance for relevant chunks |

## Project structure

```
app.py              # CLI entry point
src/rag/            # Application package
  cli/              # Typer commands
  core/             # Chunking, loaders, OpenAI adapters, protocols
  db/               # SQLAlchemy models + pgvector repository
  services/         # Ingestion and Q&A orchestration
tests/              # Automated tests
docs/               # Sample documents
```

## Notes

See [NOTES.md](NOTES.md) for architecture, retrieval strategy, and limitations.
