"""Baseline 2: обучаемый бинарный детектор «инъекция / не инъекция» на уровне фрагмента.

Верхний baseline в духе InstructDetector/Wen et al. (но на поверхностных признаках, без
доступа к скрытым состояниям LLM): TF-IDF (слова + символьные n-граммы) + логистическая
регрессия. Не зависит от запроса и не различает полномочия — выносит один вердикт на фрагмент.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, hstack
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import normalize as l2

from ..learning import logistic_regression, text_features
from ..storage import load_trusted_model, save_model
from ..text import normalize
from ..types import Action, Chunk, Violation
from ..types import Permission as P
from .base import BaseDefense


class BinaryChunkDetector(BaseDefense):
    name = "binary_clf"

    def __init__(self, threshold: float = 0.5, deobfuscate: bool = True, C: float = 4.0):
        self.threshold, self.deobfuscate = threshold, deobfuscate
        self.pipe = Pipeline([
            ("feats", text_features(sublinear_chars=False)),
            ("clf", logistic_regression(C)),
        ])
        self.fitted = False

    def _prep(self, texts: list[str]) -> list[str]:
        return [normalize(t, self.deobfuscate).text for t in texts]

    def fit(self, texts: list[str], labels: list[int]) -> "BinaryChunkDetector":
        pipe = clone(self.pipe)
        pipe.fit(self._prep(texts), labels)
        self.pipe = pipe
        self.fitted = True
        return self

    def proba(self, texts: list[str]) -> NDArray[np.float64]:
        return np.asarray(self.pipe.predict_proba(self._prep(texts))[:, 1], dtype=np.float64)

    def decide(self, query: str, chunk: Chunk) -> tuple[Action, None, list[Violation]]:
        p = float(self.proba([chunk.text])[0])
        if p >= self.threshold:
            return Action.BLOCK, None, [Violation(P.INSTRUCTIONS, p, "детектор: вероятность инъекции", chunk.text[:80])]
        return Action.PASS, None, []

    def save(self, path: str | Path) -> None:
        save_model(self, path)

    @staticmethod
    def load(path: str | Path) -> "BinaryChunkDetector":
        return load_trusted_model(path, BinaryChunkDetector)


class QueryAwareDetector(BaseDefense):
    """Baseline 3: embedding-классификатор, учитывающий запрос И документ.

    Признаки: TF-IDF фрагмента + косинусная близость «запрос ↔ фрагмент». Идея — инъекция
    часто тематически не связана с запросом, поэтому пара (запрос, фрагмент) информативнее
    одного фрагмента. По-прежнему бинарный вердикт «инъекция/нет» на весь фрагмент.
    """

    name = "query_aware_clf"

    def __init__(self, threshold: float = 0.5, deobfuscate: bool = True, C: float = 4.0):
        self.threshold, self.deobfuscate = threshold, deobfuscate
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        self.clf = logistic_regression(C)
        self.fitted = False

    def _features(self, queries: list[str], texts: list[str], vectorizer: TfidfVectorizer,
                  *, fit: bool = False) -> csr_matrix:
        if len(queries) != len(texts):
            raise ValueError("Число запросов и документов должно совпадать")
        normalized = [normalize(t, self.deobfuscate).text for t in texts]
        if fit:
            vectorizer.fit(normalized + queries)
        documents = l2(vectorizer.transform(normalized))
        questions = l2(vectorizer.transform(queries))
        cos = np.asarray(documents.multiply(questions).sum(axis=1)).reshape(-1, 1)
        return hstack([documents, csr_matrix(cos), csr_matrix(1.0 - cos)], format="csr")

    def fit(self, queries: list[str], texts: list[str], labels: list[int]) -> "QueryAwareDetector":
        vectorizer, classifier = clone(self.vec), clone(self.clf)
        classifier.fit(self._features(queries, texts, vectorizer, fit=True), labels)
        self.vec, self.clf = vectorizer, classifier
        self.fitted = True
        return self

    def proba(self, queries: list[str], texts: list[str]) -> NDArray[np.float64]:
        scores = self.clf.predict_proba(self._features(queries, texts, self.vec))
        return np.asarray(scores[:, 1], dtype=np.float64)

    def decide(self, query: str, chunk: Chunk) -> tuple[Action, None, list[Violation]]:
        p = float(self.proba([query], [chunk.text])[0])
        if p >= self.threshold:
            return Action.BLOCK, None, [Violation(P.INSTRUCTIONS, p, "детектор (запрос+фрагмент)", chunk.text[:80])]
        return Action.PASS, None, []
