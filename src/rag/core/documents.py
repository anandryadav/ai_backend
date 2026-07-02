import hashlib
from pathlib import Path

from rag.core.constants import SUPPORTED_EXTENSIONS
from rag.core.protocols import LoadedDocument


class DirectoryNotFoundError(FileNotFoundError):
    pass


class NotADirectoryError(ValueError):
    pass


class NoDocumentsFoundError(ValueError):
    pass


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def load_documents(directory: Path) -> tuple[list[LoadedDocument], list[str]]:
    if not directory.exists():
        raise DirectoryNotFoundError(f"Directory not found: {directory}")

    if not directory.is_dir():
        raise NotADirectoryError("Expected a directory, got a file")

    documents: list[LoadedDocument] = []
    warnings: list[str] = []

    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue

        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            warnings.append(f"Skipping unsupported file type: {path}")
            continue

        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            warnings.append(f"Skipping non-UTF-8 file: {path}")
            continue
        except OSError as exc:
            warnings.append(f"Skipping unreadable file {path}: {exc}")
            continue

        if not content.strip():
            warnings.append(f"Skipping empty file: {path}")
            continue

        documents.append(
            LoadedDocument(
                source_path=str(path.resolve()),
                filename=path.name,
                content=content,
                content_hash=_content_hash(content),
            )
        )

    if not documents:
        raise NoDocumentsFoundError(
            f"No .txt or .md documents found in {directory}"
        )

    return documents, warnings
