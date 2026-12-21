"""Load the legislative corpus and split it into overlapping word-window chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    source: str
    text: str


@dataclass(frozen=True)
class Chunk:
    source: str
    text: str
    start_word: int


def load_corpus(corpus_dir: Path) -> list[Document]:
    """Load every legislative / guidance ``.txt`` file in ``corpus_dir``.

    Files whose name starts with ``Interview_`` are always skipped, even if one
    is copied into the folder by mistake. Under the study's ethics approval,
    participant interview data must never enter this pipeline, because indexed
    text can be sent to an external LLM API.
    """
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus folder not found: {corpus_dir}")

    documents: list[Document] = []
    for path in sorted(corpus_dir.glob("*.txt")):
        if path.name.lower().startswith("interview_"):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        # Several FTA PDFs converted to text unevenly: normalise line endings and
        # collapse long runs of blank lines so chunks are not mostly whitespace.
        text = text.replace("\r\n", "\n")
        text = re.sub(r"\n{3,}", "\n\n", text)
        if text.strip():
            documents.append(Document(source=path.name, text=text))

    if not documents:
        raise FileNotFoundError(f"No .txt documents found in {corpus_dir}")
    return documents


def chunk_document(document: Document, chunk_size: int, overlap: int) -> list[Chunk]:
    """Split one document into overlapping word-level windows.

    A fixed word window is used rather than sentence or paragraph splitting
    because the source documents are not consistently formatted.
    """
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("chunk_size must be positive and 0 <= overlap < chunk_size")

    words = document.text.split()
    chunks: list[Chunk] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(Chunk(document.source, " ".join(words[start:end]), start))
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


def build_chunks(documents: list[Document], chunk_size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, chunk_size, overlap))
    return chunks
