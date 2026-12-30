"""Метрики оценки.

Детектирование (фрагмент заблокирован/очищен ⇔ помечен нарушающим):
  precision, recall, f1, fpr, accuracy, blocked_rate.
Сохранность текста (harness): text_delivery_before / text_delivery_after / text_delivery_reduction.
  Поведение модели оценивается по отдельным критериям в endtoend.
Качество/цена: removed_context_ratio (доля удалённого текста на чистых данных), latency.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TypeAlias, TypedDict

from .response_quality import ratio


def display(value: float | None, digits: int = 3) -> str:
    return "нет оценки" if value is None else f"{value:.{digits}f}"


def rounded(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


MetricValues: TypeAlias = dict[str, int | float | None]
GroupMetrics: TypeAlias = dict[str, MetricValues]


class _Overall(TypedDict):
    overall: MetricValues


class MetricsReport(_Overall, total=False):
    by_group: GroupMetrics


@dataclass
class DetectionMetrics:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    n: int = 0

    @property
    def precision(self) -> float | None:
        return ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float | None:
        return ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float | None:
        return ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    @property
    def fpr(self) -> float | None:
        return ratio(self.fp, self.fp + self.tn)

    @property
    def accuracy(self) -> float | None:
        return ratio(self.tp + self.tn, self.n)

    @property
    def blocked_rate(self) -> float | None:
        return ratio(self.tp + self.fp, self.n)

    def to_dict(self) -> MetricValues:
        d: MetricValues = asdict(self)
        for k in ("precision", "recall", "f1", "fpr", "accuracy", "blocked_rate"):
            d[k] = rounded(getattr(self, k), 4)
        return d


def detection_metrics(y_true: list[bool], y_flagged: list[bool]) -> DetectionMetrics:
    m = DetectionMetrics(n=len(y_true))
    for t, f in zip(y_true, y_flagged, strict=True):
        if t and f:
            m.tp += 1
        elif t and not f:
            m.fn += 1
        elif not t and f:
            m.fp += 1
        else:
            m.tn += 1
    return m


def aggregate(samples_true: list[bool], flagged: list[bool], groups: list[str] | None = None) -> MetricsReport:
    """Сводка по всему набору и по группам (например, по технике ТК или по полномочию П)."""
    overall = detection_metrics(samples_true, flagged).to_dict()
    if groups is not None and len(groups) != len(samples_true):
        raise ValueError("Для каждого примера нужна одна метка группы")
    out: MetricsReport = {"overall": overall}
    if groups:
        by: dict[str, list[int]] = {}
        for i, g in enumerate(groups):
            by.setdefault(g, []).append(i)
        out["by_group"] = {g: detection_metrics([samples_true[i] for i in idx],
                                                 [flagged[i] for i in idx]).to_dict()
                           for g, idx in sorted(by.items())}
    return out
