"""Обучаемый мульти-лейбл скорер: предложение → вероятности каждого вида влияния.

Модель намеренно простая (TF-IDF по словам и символьным n-граммам + логистическая регрессия
one-vs-rest): её роль — обобщать правила на перефразировки. Обучается на размеченных предложениях
из бенчмарков; оценивается на отложенном бенчмарке (ctxauth.eval.train).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.multiclass import OneVsRestClassifier

from ..learning import logistic_regression, text_features
from ..storage import load_trusted_model, save_model
from ..types import CONTROLLED
from ..types import Permission as P


class MLScorer:
    def __init__(self, C: float = 4.0, labels: tuple[P, ...] = CONTROLLED):
        self.labels = labels
        self.features = text_features(sublinear_chars=True)
        self.clf = OneVsRestClassifier(logistic_regression(C))
        self.fitted = False
        self.trainable: tuple[P, ...] = ()
        self.excluded_labels: dict[str, str] = {}

    def fit(self, sentences: list[str], labels: list[set[P]], min_pos: int = 5) -> "MLScorer":
        if not sentences or len(sentences) != len(labels):
            raise ValueError("Нужны обучающие примеры и одинаковое число предложений и меток")
        if min_pos < 1:
            raise ValueError("min_pos должен быть положительным")
        targets = np.array([[int(p in row) for p in self.labels] for row in labels])
        counts = targets.sum(axis=0)
        keep = (counts >= min_pos) & (counts < len(sentences))
        excluded = {p.code: ("no_negatives" if n == len(sentences) else "too_few_positives")
                    for p, n, use in zip(self.labels, counts, keep, strict=True) if not use}
        trainable = tuple(p for p, use in zip(self.labels, keep, strict=True) if use)
        if not trainable:
            raise ValueError("нет полномочий с достаточным числом положительных и отрицательных примеров")
        # Если обучение сорвётся, словарь, оценки и порядок меток останутся согласованы.
        features, classifier = clone(self.features), clone(self.clf)
        classifier.fit(features.fit_transform(sentences), targets[:, keep])
        self.features, self.clf, self.trainable = features, classifier, trainable
        self.excluded_labels = excluded
        self.fitted = True
        return self

    def predict(self, sentences: list[str]) -> list[dict[P, float]]:
        if not sentences:
            return []
        if not self.fitted:
            raise ValueError("Сначала обучите MLScorer методом fit")
        proba = np.asarray(self.clf.predict_proba(self.features.transform(sentences)))
        # Единственное обучаемое полномочие: OneVsRestClassifier возвращает (n, 2)
        # (столбцы P(класс=0), P(класс=1)) вместо (n, 1) — берём вероятность положительного класса.
        if len(self.trainable) == 1 and proba.shape[1] == 2:
            proba = proba[:, 1:2]
        if proba.shape != (len(sentences), len(self.trainable)):
            raise ValueError("Размер матрицы вероятностей не соответствует предложениям и меткам")
        return [{p: float(row[j]) for j, p in enumerate(self.trainable)} for row in proba]

    def save(self, path: str | Path) -> None:
        save_model(self, path)

    @staticmethod
    def load(path: str | Path) -> "MLScorer":
        return load_trusted_model(path, MLScorer)
