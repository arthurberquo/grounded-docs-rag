"""Keyword, vector and hybrid search over the same chunks."""

import hashlib
import re
from enum import StrEnum
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from rank_bm25 import BM25Okapi

from grounded_docs.chunking import Chunk, chunk_sections
from grounded_docs.corpus import load_sections
from grounded_docs.fusion import reciprocal_rank_fusion

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache"
CANDIDATES = 30

_TOKEN = re.compile(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*")


class Mode(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


def tokenize(text: str) -> list[str]:
    """Lowercase tokens, keeping dotted names whole as well as in parts.

    `delta.appendOnly` yields the full name, so an exact lookup matches strongly, and
    also `delta` and `appendonly`, so a partial mention still matches.
    """
    tokens: list[str] = []
    for token in _TOKEN.findall(text.lower()):
        tokens.append(token)
        if "." in token:
            tokens.extend(token.split("."))
    return tokens


class Retriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("cannot build a retriever without chunks")
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.indexed_text) for c in chunks])
        self._embedder = TextEmbedding(EMBEDDING_MODEL, cache_dir=str(CACHE_DIR / "models"))
        self._reranker: TextCrossEncoder | None = None
        self._vectors = self._load_or_embed()

    @classmethod
    def from_docs(cls) -> "Retriever":
        return cls(chunk_sections(load_sections()))

    def _load_or_embed(self) -> np.ndarray:
        """Embed the chunks, reusing the cache only for the same model and text."""
        digest = hashlib.sha256(EMBEDDING_MODEL.encode())
        for chunk in self.chunks:
            digest.update(chunk.indexed_text.encode() + b"\0")
        path = CACHE_DIR / f"vectors-{digest.hexdigest()[:16]}.npy"
        if path.exists():
            return np.load(path)
        vectors = _normalize(
            np.array(list(self._embedder.passage_embed([c.indexed_text for c in self.chunks])))
        )
        CACHE_DIR.mkdir(exist_ok=True)
        np.save(path, vectors)
        return vectors

    def _rank_bm25(self, query: str) -> list[int]:
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")[:CANDIDATES]
        return [int(i) for i in order if scores[i] > 0]

    def _rank_dense(self, query: str) -> list[int]:
        vector = _normalize(np.array(list(self._embedder.query_embed(query))))[0]
        return [int(i) for i in np.argsort(-(self._vectors @ vector), kind="stable")[:CANDIDATES]]

    def _rerank(self, query: str, candidates: list[int]) -> list[int]:
        if self._reranker is None:
            self._reranker = TextCrossEncoder(RERANKER_MODEL, cache_dir=str(CACHE_DIR / "models"))
        texts = [self.chunks[i].indexed_text for i in candidates]
        scores = np.array(list(self._reranker.rerank(query, texts)))
        return [candidates[i] for i in np.argsort(-scores, kind="stable")]

    def search(self, query: str, mode: Mode = Mode.HYBRID_RERANK, top_k: int = 5) -> list[Chunk]:
        if not query.strip():
            raise ValueError("query must not be blank")
        if mode is Mode.BM25:
            ranked = self._rank_bm25(query)
        elif mode is Mode.DENSE:
            ranked = self._rank_dense(query)
        else:
            fused = reciprocal_rank_fusion([self._rank_bm25(query), self._rank_dense(query)])
            ranked = [index for index, _ in fused][:CANDIDATES]
            if mode is Mode.HYBRID_RERANK:
                ranked = self._rerank(query, ranked)
        return [self.chunks[i] for i in ranked[:top_k]]


def _normalize(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
