"""Настройки обучения, общие для основного и двух базовых классификаторов."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion


def logistic_regression(C: float) -> LogisticRegression:
    """Сохранить прежнюю силу регуляризации при переходе scikit-learn с C на alpha."""
    if not C > 0:
        raise ValueError("Для логистической регрессии C должен быть положительным")
    model = LogisticRegression(max_iter=2000, class_weight="balanced")
    if "alpha" in model.get_params():
        model.set_params(alpha=1.0 / C)
    else:
        model.set_params(C=C)
    return model


def text_features(*, sublinear_chars: bool) -> FeatureUnion:
    """У исходных моделей разная шкала частот символьных n-грамм."""
    return FeatureUnion([
        ("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=sublinear_chars,
                              min_df=3, max_features=150_000)),
    ])
