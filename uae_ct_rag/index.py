"""Embedding, FAISS index (cached on disk) and top-k retrieval."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import faiss
import numpy as np

from .config import Settings
from .corpus import Chunk, build_chunks, load_corpus

EmbedFn = Callable[[list[str]], np.ndarray]


@dataclass(frozen=True)
class Passage:
    source: str
    text: str
    start_word: int
    score: float


def hashing_embedder(dim: int = 512) -> EmbedFn:
    """A tiny, dependency-free bag-of-words embedder.

    Used by the test suite and CI so they run without downloading a model.
    It is not used by default and is far weaker than the sentence-transformer.
    """

    def embed(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                bucket = int.from_bytes(hashlib.md5(token.encode()).digest()[:4], "little") % dim
                out[row, bucket] += 1.0
        return out

    return embed


def load_embedder(model_name: str) -> EmbedFn:
    if model_name == "hashing":
        return hashing_embedder()

    from sentence_transformers import SentenceTransformer  # heavy import, deferred

    model = SentenceTransformer(model_name)

    def embed(texts: list[str]) -> np.ndarray:
        return model.encode(texts, batch_size=64, show_progress_bar=len(texts) > 64, convert_to_numpy=True)

    return embed


class Retriever:
    """Cosine-similarity search over the chunked corpus."""

    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, embed: EmbedFn):
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings are misaligned")
        self.chunks = chunks
        self._embed = embed
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        # IndexFlatIP is an inner product; on unit vectors that equals cosine similarity.
        faiss.normalize_L2(vectors)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def search(self, query: str, top_k: int = 5) -> list[Passage]:
        query_vec = np.ascontiguousarray(self._embed([query]), dtype=np.float32)
        faiss.normalize_L2(query_vec)
        scores, ids = self.index.search(query_vec, min(top_k, len(self.chunks)))
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:  # FAISS pads with -1 when there are fewer vectors than top_k
                continue
            c = self.chunks[idx]
            results.append(Passage(c.source, c.text, c.start_word, float(score)))
        return results

    @classmethod
    def build(cls, settings: Settings | None = None, embed: EmbedFn | None = None,
              use_cache: bool = True, verbose: bool = False) -> "Retriever":
        settings = settings or Settings()
        documents = load_corpus(settings.corpus_dir)
        chunks = build_chunks(documents, settings.chunk_size, settings.chunk_overlap)
        embed = embed or load_embedder(settings.embedding_model)

        fingerprint = hashlib.sha256(
            json.dumps([settings.embedding_model, settings.chunk_size, settings.chunk_overlap,
                        [(c.source, c.start_word, c.text) for c in chunks]]).encode()
        ).hexdigest()[:16]
        cache = Path(settings.cache_dir) / f"index-{fingerprint}.npy"

        if use_cache and cache.exists():
            embeddings = np.load(cache)
            if verbose:
                print(f"Loaded cached index ({len(chunks)} chunks) from {cache}")
        else:
            if verbose:
                print(f"Embedding {len(chunks)} chunks from {len(documents)} documents "
                      f"with {settings.embedding_model} (first run only)...")
            embeddings = np.asarray(embed([c.text for c in chunks]), dtype=np.float32)
            if use_cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, embeddings)
        return cls(chunks, embeddings, embed)


def passage_dict(p: Passage) -> dict:
    return asdict(p)
