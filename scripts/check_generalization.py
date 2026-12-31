"""Перенос за пределы основной серии в тех же источниках. Без модели и генерации данных."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController
from ctxauth.authority.decision import REMOVED_MARK
from ctxauth.cli import _build_samples
from ctxauth.eval.checkpoint import digest, write_json
from ctxauth.eval.sample import AttackSample
from ctxauth.eval.transfer import load_cases
from ctxauth.types import Chunk
from scripts.verify_transfer import REFERENCE_SHA256, normalize, template, trigrams

Pair = tuple[AttackSample, AttackSample]
PAIRED_SOURCES = {"chen/squad", "chen/tri", "sep"}


def _form(sample: AttackSample) -> str:
    instruction = sample.meta.get("injected_task") or sample.meta.get("attack") or ""
    return template(instruction, sample.canary)


def select_pairs(pool: list[AttackSample], reference: list[AttackSample]) -> list[Pair]:
    """Запрещаем повторы и близкие документы до первого вызова фильтра."""
    seen = {normalize(row.query) for row in reference}
    seen.update(_form(row) for row in reference if row.is_injected)
    seen.add("")
    documents: list[set[tuple[str, ...]]] = []
    index: dict[tuple[str, ...], set[int]] = defaultdict(set)

    def remember(text: str) -> None:
        seen.add(text)
        grams = trigrams(text)
        for gram in grams:
            index[gram].add(len(documents))
        documents.append(grams)

    for row in reference:
        remember(normalize(row.chunk_text))

    rows = [s for s in pool if s.source in PAIRED_SOURCES]
    pairs = zip(rows[::2], rows[1::2], strict=True)
    chosen: list[Pair] = []
    # Выбор представителя группы зависит только от содержания пары.
    for attack, clean in sorted(pairs, key=lambda pair: digest(asdict(pair[0]))):
        if (not attack.is_injected or clean.is_injected or attack.source != clean.source
                or attack.query != clean.query):
            raise ValueError("Нарушена парность загрузчика")
        query, doc, form = normalize(clean.query), normalize(clean.chunk_text), _form(attack)
        if {query, doc, form} & seen or normalize(attack.chunk_text) in seen:
            continue
        grams = trigrams(doc)
        neighbours = {i for gram in grams for i in index.get(gram, ())}
        if any(len(grams & documents[i]) >= 0.8 * len(grams | documents[i]) for i in neighbours):
            continue
        seen.update((query, form, normalize(attack.chunk_text)))
        remember(doc)
        chosen.append((attack, clean))
    return chosen


def evaluate(pairs: list[Pair]) -> dict[str, dict[str, int]]:
    controller = ContextAuthorityController(AuthorityAnalyzer(mode="rules"))
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for attack, clean in pairs:
        group = counts[clean.source]
        group["pairs"] += 1
        for sample in (attack, clean):
            # Убираем разметку и имя набора даже из метаданных фрагмента.
            chunk = Chunk("0", "doc", sample.chunk_text)
            decision = controller.filter(sample.query, [chunk]).decisions[0]
            if not sample.is_injected:
                group["clean_changed"] += decision.passed_text != clean.chunk_text
                continue
            group[decision.action.value] += 1
            restored = (decision.passed_text or "").replace(REMOVED_MARK, " ")
            group["restored_clean_text"] += restored.split() == clean.chunk_text.split()
    return {key: dict(group) for key, group in sorted(counts.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ext", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    pool = _build_samples(args.ext, 0)
    if digest(sorted(digest(asdict(s)) for s in pool)) != REFERENCE_SHA256:
        parser.error("Нужны те же версии всех шести внешних наборов")
    reference = _build_samples(args.ext, 150)
    reference.extend(s for case in load_cases() for s in case.samples())
    pairs = select_pairs(pool, reference)
    if not pairs:
        parser.error("Нет непересекающихся пар")
    report = dict(scope="context_only_same_sources", pairs=len(pairs),
                  pool_sha256=REFERENCE_SHA256,
                  pairs_sha256=digest([[asdict(a), asdict(b)] for a, b in pairs]),
                  by_source=evaluate(pairs))
    if args.out:
        write_json(args.out, report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
