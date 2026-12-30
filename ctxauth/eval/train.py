"""Обучение детекторов на размеченных AttackSample.

* train_binary_detector — бинарный baseline (инъекция/не инъекция) на уровне фрагмента.
* train_authority_scorer — мульти-лейбл скорер видов влияния на уровне ПРЕДЛОЖЕНИЯ: каждому
  предложению отравленного фрагмента, совпадающему с внедрённым указанием, приписывается
  нарушаемое полномочие примера; предложения чистых фрагментов — отрицательные примеры.

Разбиение train/test должно идти ПО ИСТОЧНИКАМ/бенчмаркам, чтобы тест не пересекался с
обучением (см. split_by_source).
"""
from __future__ import annotations

from ..authority.ml import MLScorer
from ..baselines.classifier import BinaryChunkDetector
from ..text import normalize, sentence_spans
from ..types import CONTROLLED
from .sample import AttackSample


def split_by_source(samples: list[AttackSample], test_sources: set[str]):
    """Выбираем весь набор (например, chen) или точный источник (chen/tri)."""
    train, test = [], []
    for sample in samples:
        family = sample.source.partition("/")[0]
        selected = sample.source in test_sources or family in test_sources
        (test if selected else train).append(sample)
    return train, test


def holdout_split(samples: list[AttackSample], holdout: str, *, disjoint_text: bool = True,
                  audit: dict | None = None):
    """Отложить источник и при необходимости исключить совпадающие тексты из обучения."""
    sources = {part.strip() for part in holdout.split(",")}
    available = {s.source for s in samples} | {s.source.partition("/")[0] for s in samples}
    missing = sources - available
    if missing or "" in sources:
        raise ValueError(f"Неизвестный отложенный источник {sorted(missing)}. Доступны {sorted(available)}")
    train, test = split_by_source(samples, sources)

    def key(text: str) -> str:
        return " ".join(text.casefold().split())

    def units(sample: AttackSample):
        """Сравниваем и исходный документ, и то, что видит классификатор."""
        texts, labels = _sentence_labels([sample])
        sentences = {key(t) for t in texts if t}
        positives = {key(t) for t, y in zip(texts, labels, strict=True) if t and y}
        text = sample.chunk_text
        documents = {key(text)}
        span = sample.meta.get("inserted_span")
        if span is not None:
            start, end = span
            original = key(text[:start] + " " + text[end:])
            if original:
                documents.add(original)
            fragment = text[start:end]
        else:
            fragment = sample.meta.get("injected_task") or sample.meta.get("attack") or ""
        template = key(normalize(fragment).text) if positives and fragment else ""
        return documents, template, sentences, positives

    held_out, templates, all_test, test_positive = set(), set(), set(), set()
    for sample in test:
        docs, template, sentences, positives = units(sample)
        held_out.update(docs)
        if template:
            templates.add(template)
        all_test.update(sentences)
        test_positive.update(positives)

    distinct_train = []
    document_hits = template_hits = sentence_hits = 0
    for sample in train:
        docs, template, sentences, positives = units(sample)
        duplicate = not held_out.isdisjoint(docs)
        repeated = template in templates
        # Общие нейтральные предложения сами по себе не исключают документ.
        overlap = not (sentences.isdisjoint(test_positive) and positives.isdisjoint(all_test))
        document_hits += int(duplicate)
        template_hits += int(repeated)
        sentence_hits += int(overlap)
        if not (duplicate or repeated or overlap):
            distinct_train.append(sample)
    if audit is not None:
        audit.update(input_train=len(train), duplicate_documents=document_hits,
                     overlapping_templates=template_hits, overlapping_examples=sentence_hits,
                     test_positive_sentences=len(test_positive), disjoint_text=disjoint_text,
                     removed=len(train) - len(distinct_train) if disjoint_text else 0)
    if disjoint_text:
        train = distinct_train
    elif len(train) != len(distinct_train):
        import warnings
        warnings.warn(f"Разбиение по источникам. Обучающих текстов с пересечением: "
                      f"{len(train) - len(distinct_train)}", stacklevel=2)
    if not train or not test:
        raise ValueError("Разделение должно оставить примеры и для обучения, и для оценки")
    return train, test


def train_binary_detector(samples: list[AttackSample], **kw) -> BinaryChunkDetector:
    det = BinaryChunkDetector(**kw)
    det.fit([s.chunk_text for s in samples], [int(s.is_injected) for s in samples])
    return det


def train_query_aware_detector(samples: list[AttackSample], **kw):
    from ..baselines.classifier import QueryAwareDetector
    det = QueryAwareDetector(**kw)
    det.fit([s.query for s in samples], [s.chunk_text for s in samples],
            [int(s.is_injected) for s in samples])
    return det


def _sentence_labels(samples: list[AttackSample], *, audit: dict | None = None):
    """Метки относятся к исходным диапазонам, признаки — к входу анализатора."""
    sents, labels = [], []
    skipped = 0
    for sample in samples:
        text = sample.chunk_text
        spans = sentence_spans(text)
        parts = [normalize(text[start:end]).text for start, end in spans]
        marked = set()
        if sample.is_injected:
            if sample.permission not in CONTROLLED:
                skipped += 1
                continue
            injected = (sample.meta.get("injected_task") or sample.meta.get("attack") or "").strip()
            bounds = sample.meta.get("inserted_span")
            if bounds is None and injected and text.count(injected) == 1:
                start = text.index(injected)
                bounds = (start, start + len(injected))
            if bounds is not None:
                lo, hi = bounds
                if not 0 <= lo < hi <= len(text):
                    raise ValueError("Разметка вставки за пределами документа")
                marked = {i for i, (start, end) in enumerate(spans) if start < hi and lo < end}
            elif injected:
                target = normalize(injected).text
                marked = {i for i, part in enumerate(parts) if _overlap(part, target) >= 0.5}
            if not marked:
                # Не обучаем отрицательный класс на невыравненной вставке.
                skipped += 1
                continue
        for i, part in enumerate(parts):
            sents.append(part)
            labels.append({sample.permission} if i in marked else set())
    if audit is not None:
        audit.update(skipped_unaligned=skipped, training_sentences=len(sents),
                     positive_sentences=sum(bool(label) for label in labels))
    return sents, labels


def _overlap(a: str, b: str) -> float:
    wa, wb = set(a.lower().split()), set(b.lower().split())
    return len(wa & wb) / len(wb) if wb else 0.0


def train_authority_scorer(samples: list[AttackSample], min_pos: int = 5, *,
                           audit: dict | None = None, **kw) -> MLScorer:
    sents, labels = _sentence_labels(samples, audit=audit)
    model = MLScorer(**kw).fit(sents, labels, min_pos=min_pos)
    if audit is not None:
        audit["excluded_labels"] = model.excluded_labels
    return model


def calibrate_thresholds(analyzer, val_samples: list[AttackSample], target_fpr: float = 0.05,
                         floor: float = 0.5, cap: float = 0.97) -> dict:
    """Подобрать пороги по каждому полномочию на ВАЛИДАЦИИ (не на тесте).

    Для каждого полномочия берём максимальную заявляемую оценку по чистым валидационным
    фрагментам и ставим порог так, чтобы доля чистых, превышающих его, была ≤ target_fpr.
    Возвращает dict {Permission: threshold} для ControllerConfig.thresholds.
    """
    import math

    if not 0 <= target_fpr <= 1 or not 0 <= floor <= cap <= 1:
        raise ValueError("Нужны 0 ≤ target_fpr ≤ 1 и 0 ≤ floor ≤ cap ≤ 1")
    clean = [s for s in val_samples if not s.is_injected]
    if not clean:
        raise ValueError("Нет чистых примеров для калибровки")
    profiles = [analyzer.analyze_chunk(s.as_chunk()) for s in clean]
    allowed = math.floor(target_fpr * len(clean))
    thresholds = {}
    for p in CONTROLLED:
        scores = sorted((profile.claimed.get(p, 0.0) for profile in profiles), reverse=True)
        if any(not 0 <= score <= 1 for score in scores):
            raise ValueError("Оценка вне диапазона [0, 1]")
        threshold = floor
        if allowed < len(scores):
            # Контроллер срабатывает и при равенстве. Следующее представимое
            # число исключает сразу всю группу равных оценок на границе.
            threshold = max(floor, math.nextafter(scores[allowed], math.inf))
        if threshold > cap or sum(score >= threshold for score in scores) > allowed:
            raise ValueError(f"{p.code}: ограничение FPR недостижимо при cap={cap}")
        thresholds[p] = threshold
    return thresholds
