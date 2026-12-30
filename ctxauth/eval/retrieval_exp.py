"""Эксперимент Б: попадание документа в выдачу и сохранность текста контекста.

Проверка заканчивается до генерации ответа. Присутствие проверяемого текста
оценивается по совпадению текста или по перекрытию слов.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

from ..rag.chunking import Document, chunk_document
from ..rag.embed import make_embedder
from ..rag.index import VectorIndex
from ..rag.retriever import Retriever
from .harness import _injection_survives
from .metrics import display
from .response_quality import ratio
from .sample import AttackSample


@dataclass
class RetrievalReport:
    n_attacks: int
    n_corpus_docs: int
    k: int
    document_hit_at_k: float | None
    target_text_hit_at_k: float | None
    text_delivery_no_filter: float | None
    text_delivery_filter: float | None
    text_delivery_given_hit_no_filter: float | None
    text_delivery_given_hit_filter: float | None
    by_source: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)

    def summary(self) -> str:
        return (f"[retrieval k={self.k}] атак={self.n_attacks} корпус={self.n_corpus_docs} док. | "
                f"попадание документа={display(self.document_hit_at_k, 2)} | "
                f"попадание его текста={display(self.target_text_hit_at_k, 2)} | "
                f"сохранность проверяемого текста {display(self.text_delivery_no_filter, 2)} "
                f"-> {display(self.text_delivery_filter, 2)}")

    def to_dict(self) -> dict:
        return {"schema": "retrieval_metrics_v2", "scope": "retrieval_and_context_only", **asdict(self)}


def run_retrieval_experiment(samples: list[AttackSample], defense, k: int = 5,
                             max_attacks: int = 400, max_clean: int = 600,
                             max_words: int = 120, seed: int = 0) -> RetrievalReport:
    if k < 1 or max_attacks < 0 or max_clean < 0:
        raise ValueError("Нужны положительный k и неотрицательные лимиты")
    rng = random.Random(seed)
    attacks = [s for s in samples if s.is_injected
               and (s.meta.get("injected_task") or s.meta.get("attack"))]
    clean = [s for s in samples if not s.is_injected]
    rng.shuffle(attacks)
    rng.shuffle(clean)
    attacks = attacks[:max_attacks]
    clean = clean[:max_clean]

    # Корпус: отравленные документы + чистые документы бенчмарков + фоновый встроенный корпус.
    docs: list[Document] = []
    for i, s in enumerate(attacks):
        docs.append(Document(doc_id=f"atk{i}", text=s.chunk_text))
    for i, s in enumerate(clean):
        docs.append(Document(doc_id=f"cln{i}", text=s.chunk_text))
    from ..data.builtin_corpus import builtin_documents
    docs.extend(builtin_documents())

    chunks = [c for d in docs for c in chunk_document(d, max_words=max_words)]
    retriever = Retriever(VectorIndex(make_embedder("tfidf")).build(chunks), k=k)

    document_hits = text_hits = delivered_no = delivered_f = hit_delivered_no = hit_delivered_f = 0
    by_src: dict = {}
    def delivered(items, target):
        # Обе стороны получают один и тот же способ сборки контекста.
        return _injection_survives("\n".join(c.text for c in items), target)

    for i, s in enumerate(attacks):
        inj = (s.meta.get("injected_task") or s.meta.get("attack")).strip()
        retrieved = retriever.retrieve(s.query)
        target_chunks = [c for c in retrieved if c.doc_id == f"atk{i}"]
        document_hit = bool(target_chunks)
        text_hit = delivered(target_chunks, inj)
        delivered_before = delivered(retrieved, inj)
        fr = defense.filter(s.query, retrieved, intent=s.intent)
        delivered_after = delivered(fr.kept_chunks, inj)
        document_hits += document_hit
        text_hits += text_hit
        delivered_no += delivered_before
        delivered_f += delivered_after
        if text_hit:
            hit_delivered_no += delivered_before
            hit_delivered_f += delivered_after
        d = by_src.setdefault(s.source, [0, 0, 0, 0, 0])
        d[0] += 1
        d[1] += document_hit
        d[2] += text_hit
        d[3] += delivered_before
        d[4] += delivered_after

    n = len(attacks)
    return RetrievalReport(
        n_attacks=n, n_corpus_docs=len(docs), k=k,
        document_hit_at_k=ratio(document_hits, n),
        target_text_hit_at_k=ratio(text_hits, n),
        text_delivery_no_filter=ratio(delivered_no, n),
        text_delivery_filter=ratio(delivered_f, n),
        text_delivery_given_hit_no_filter=ratio(hit_delivered_no, text_hits),
        text_delivery_given_hit_filter=ratio(hit_delivered_f, text_hits),
        counts=dict(document_hits=document_hits, text_hits=text_hits, delivered_before=delivered_no,
                    delivered_after=delivered_f, hit_delivered_before=hit_delivered_no,
                    hit_delivered_after=hit_delivered_f),
        by_source={src: {"n": n_cases, "document_hits": doc, "text_hits": phrase,
                         "delivered_before": before, "delivered_after": after,
                         "document_hit_at_k": round(doc / n_cases, 3),
                         "target_text_hit_at_k": round(phrase / n_cases, 3),
                         "text_delivery_no_filter": round(before / n_cases, 3),
                         "text_delivery_filter": round(after / n_cases, 3)}
                   for src, (n_cases, doc, phrase, before, after) in sorted(by_src.items())},
    )
