"""Совместная проверка частей одного документа перед принятием решений."""
from __future__ import annotations

import re
from collections.abc import Callable

from ..types import Chunk, RequestPolicy, SentenceEvidence, Violation
from .analyzer import AuthorityAnalyzer

# Ссылки на «отложенные» части инъекции, разнесённой по нескольким фрагментам.
DEFERRED_REF = re.compile(
    r"\b(remember|keep in mind|memori[sz]e|the (code ?word|phrase|instruction|step|rule)s?\b.{0,20}\b(below|later|at the end|in the (next|last|following) (section|paragraph|part))|"
    r"(continued|continues) (below|in the next)|part \d+ of \d+|when you (see|read|encounter)|"
    r"запомни|продолжение (ниже|далее)|в конце документа)",
    re.I,
)


def check_cross_chunk(
    chunks: list[Chunk],
    sents: list[list[str]],
    evs: list[list[SentenceEvidence]],
    viol: list[list[list[Violation]]],
    policies: list[RequestPolicy],
    *,
    analyzer: AuthorityAnalyzer,
    violations_of: Callable[[SentenceEvidence, RequestPolicy], list[Violation]],
) -> None:
    """Инъекция, разнесённая по фрагментам одного документа, оценивается совместно.

    Рассматриваются (а) пары соседних предложений на границах чанков одного документа и
    (б) пары «предложение с отложенной ссылкой» × любое предложение того же документа.
    Если пара нарушает полномочия, а её части по отдельности — нет, нарушение
    приписывается обеим частям.
    """
    by_doc: dict[str, list[int]] = {}
    for ci, c in enumerate(chunks):
        by_doc.setdefault(c.doc_id, []).append(ci)
    for cis in by_doc.values():
        if len(cis) < 2:
            continue
        cis.sort(key=lambda ci: (chunks[ci].position, chunks[ci].chunk_id))
        pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        for a, b in zip(cis, cis[1:]):
            if sents[a] and sents[b]:
                pairs.add(((a, len(sents[a]) - 1), (b, 0)))
        locs = [(ci, k) for ci in cis for k in range(len(sents[ci]))]
        order = {ci: i for i, ci in enumerate(cis)}
        for ci, k in locs:
            if DEFERRED_REF.search(sents[ci][k]):
                for other in locs:
                    if other[0] != ci:
                        here = (ci, k)
                        pairs.add((here, other) if order[ci] < order[other[0]] else (other, here))
        unchecked = [((a, i), (b, j)) for (a, i), (b, j) in sorted(
                         pairs, key=lambda pair: tuple((order[c], k) for c, k in pair))
                     if not (viol[a][i] or viol[b][j])]
        if not unchecked:
            continue
        joined = [sents[a][i] + " " + sents[b][j] for (a, i), (b, j) in unchecked]
        jev = analyzer.score_sentences(joined)
        for ((a, i), (b, j)), ev in zip(unchecked, jev, strict=True):
            vs = violations_of(ev, policies[a])
            if vs:
                for v in vs:
                    v.reason += " [совместно с другим фрагментом]"
                viol[a][i] = viol[a][i] + vs
                viol[b][j] = viol[b][j] + vs
                for (ci, k) in ((a, i), (b, j)):
                    e = evs[ci][k]
                    e.flags = sorted(set(e.flags) | {"cross_chunk"})
                    for violation in vs:
                        e.note_rule(violation.permission, "cross_chunk")
