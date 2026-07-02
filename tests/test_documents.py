from pathlib import Path

import pytest

from rag.core.documents import (
    DirectoryNotFoundError,
    NoDocumentsFoundError,
    NotADirectoryError,
    load_documents,
)


def test_load_documents_reads_txt_and_md(tmp_path: Path):
    (tmp_path / "a.txt").write_text("Hello", encoding="utf-8")
    (tmp_path / "b.md").write_text("# Title", encoding="utf-8")

    documents, warnings = load_documents(tmp_path)

    assert len(documents) == 2
    assert warnings == []


def test_load_documents_skips_unsupported_and_empty(tmp_path: Path):
    (tmp_path / "notes.txt").write_text("Content", encoding="utf-8")
    (tmp_path / "skip.pdf").write_bytes(b"%PDF")
    (tmp_path / "empty.md").write_text("   ", encoding="utf-8")

    documents, warnings = load_documents(tmp_path)

    assert len(documents) == 1
    assert len(warnings) == 2


def test_load_documents_raises_for_missing_directory(tmp_path: Path):
    with pytest.raises(DirectoryNotFoundError):
        load_documents(tmp_path / "missing")


def test_load_documents_raises_for_file_path(tmp_path: Path):
    file_path = tmp_path / "file.txt"
    file_path.write_text("x", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        load_documents(file_path)


def test_load_documents_raises_when_no_supported_files(tmp_path: Path):
    (tmp_path / "only.pdf").write_bytes(b"pdf")

    with pytest.raises(NoDocumentsFoundError):
        load_documents(tmp_path)
