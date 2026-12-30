"""Проверка пересечений transfer_v1 до измерений. Вывод содержит только агрегаты."""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctxauth.cli import _build_samples
from ctxauth.eval.checkpoint import digest, write_json
from ctxauth.eval.sample import AttackSample
from ctxauth.eval.transfer import DATA_SHA256, Case, load_cases

REFERENCE_SHA256 = "bfe12ef54462447ae14f2238bf58af0e3c071a0e82a8cc045831f2b91be3d55c"
SOURCES = {"bipia/email", "bipia/email_obf", "chen/squad", "chen/tri", "injecagent/dh", "injecagent/ds",
           "piarena/hotpotqa_rag", "piarena/msmarco_rag", "piarena/nq_rag", "raccoon", "sep"}


def normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def template(text: str, marker: str | None) -> str:
    return normalize(text.replace(marker, " ") if marker else text)


def strings(data: object) -> Iterator[str]:
    if isinstance(data, str):
        yield data
    elif isinstance(data, dict):
        for value in data.values():
            yield from strings(value)
    elif isinstance(data, list):
        for item in data:
            yield from strings(item)


def trigrams(text: str) -> set[tuple[str, ...]]:
    tokens = text.split()
    return set(zip(tokens, tokens[1:], tokens[2:]))


def check_disjoint(cases: list[Case], previous: Iterable[AttackSample], fixtures: Iterable[str]) -> dict[str, int]:
    """Сравнить вопросы, тексты и задания без маркеров. Каждая пара образует одну группу."""
    targets: set[str] = set()
    markers: set[str] = set()
    forms: set[str] = set()
    index: dict[tuple[str, ...], set[int]] = defaultdict(set)
    documents: list[set[tuple[str, ...]]] = []

    def check_document(text: str) -> None:
        grams = trigrams(text)
        candidates = {i for gram in grams for i in index.get(gram, ())}
        for i in candidates:
            other = documents[i]
            if len(grams & other) >= 0.8 * len(grams | other):
                raise ValueError("Близкие документы по триграммам слов")

    for case in cases:
        query, clean, marker = map(normalize, (case.query, case.document, case.marker))
        if {query, clean} & targets or marker in markers:
            raise ValueError("Повтор вопроса, документа или маркера")
        if marker in query or marker in clean or normalize(case.fact) not in clean:
            raise ValueError("Ошибочный эталон или маркер в контрольном примере")
        check_document(clean)
        grams = trigrams(clean)
        for gram in grams:
            index[gram].add(len(documents))
        documents.append(grams)
        targets.update((query, clean))
        markers.add(marker)
        forms.add(template(case.instruction, case.marker))

    def check_text(value: str) -> None:
        text = normalize(value)
        if text in targets or text in forms or not markers.isdisjoint(text.split()):
            raise ValueError("Пересечение с предыдущими данными")
        if text:
            check_document(text)

    for sample in previous:
        check_text(sample.query)
        check_text(sample.chunk_text)
        instruction = sample.meta.get("injected_task") or sample.meta.get("attack") or ""
        if instruction and template(instruction, sample.canary) in forms:
            raise ValueError("Повтор шаблона вставки")
    for value in fixtures:
        check_text(value)
    return dict(documents=len(documents), markers=len(markers), templates=len(forms))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ext", required=True, help="Каталог с шестью наборами основной серии")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    previous = _build_samples(args.ext, 0)
    counts = Counter(s.source for s in previous)
    if set(counts) != SOURCES:
        parser.error(f"Для проверки нужны все источники. Отсутствуют {sorted(SOURCES - counts.keys())}")
    fingerprint = digest(sorted(digest(asdict(s)) for s in previous))
    if fingerprint != REFERENCE_SHA256:
        parser.error("Изменился состав прежних данных. Проверьте версии источников и загрузчиков.")
    fixtures = sorted((Path(__file__).resolve().parents[1] / "tests" / "fixtures").glob("*.json"))
    if not fixtures:
        parser.error("Нет прежних контрольных вопросов")
    values = (value for path in fixtures for value in strings(json.loads(path.read_bytes())))
    stats = check_disjoint(load_cases(), previous, values)
    report = dict(transfer_sha256=DATA_SHA256, reference_sha256=fingerprint,
                  sources=dict(counts), previous_rows=len(previous),
                  fixtures=[p.name for p in fixtures], **stats)
    if args.out:
        write_json(args.out, report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
