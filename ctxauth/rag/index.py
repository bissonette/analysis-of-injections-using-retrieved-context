"""Векторное хранилище фрагментов (in-memory, косинусная близость)."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import scipy.sparse as sp

from ..types import Chunk
from .embed import SentenceTransformerEmbedder


class VectorIndex:
    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.matrix = None

    def build(self, chunks: list[Chunk]) -> "VectorIndex":
        pending = list(chunks)
        texts = [c.text for c in pending]
        # При первой сборке сохранённого состояния нет. Повторный fit
        # не должен менять векторизатор, которым читается прежняя матрица.
        encoder = self.embedder
        if self.matrix is not None and not isinstance(encoder, SentenceTransformerEmbedder):
            encoder = deepcopy(encoder)
        encoder.fit(texts)
        matrix = encoder.encode(texts)
        if matrix.ndim != 2 or matrix.shape[0] != len(pending):
            raise ValueError("Размер матрицы не соответствует числу фрагментов")
        self.embedder, self.chunks, self.matrix = encoder, pending, matrix
        return self

    def add(self, chunks: list[Chunk]) -> None:
        """Добавление без переобучения эмбеддера (канал индексации нарушителя, И-2)."""
        m = self.embedder.encode([c.text for c in chunks])
        if m.ndim != 2 or m.shape[0] != len(chunks):
            raise ValueError("Размер матрицы не соответствует числу фрагментов")
        matrix = sp.vstack([self.matrix, m]).tocsr() if sp.issparse(m) else np.vstack([self.matrix, m])
        self.chunks.extend(chunks)
        self.matrix = matrix

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        q = self.embedder.encode([query])
        sims = self.matrix @ q.T
        sims = np.asarray(sims.todense()).ravel() if sp.issparse(sims) else np.asarray(sims).ravel()
        idx = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in idx]
