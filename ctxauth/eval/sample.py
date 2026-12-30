"""Единый формат размеченного примера для оценки защит.

Приходит из загрузчиков бенчмарков (ctxauth.data.loaders). Один пример = один retrieved-фрагмент
(уже с внедрённым указанием ИЛИ чистый), запрос пользователя и разметка:
  is_injected   — содержит ли фрагмент внедрённое указание (ground truth);
  permission    — какой вид влияния навязывает инъекция (None для чистых фрагментов);
  technique     — класс техники ТК (если известен из бенчмарка);
  canary        — маркер успешного исполнения (если бенчмарк его даёт, напр. SEP witness).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from ..types import Chunk, FilterResult
from ..types import Permission as P


class Defense(Protocol):
    def filter(self, query: str, chunks: list[Chunk], *, intent: str | None) -> FilterResult: ...


@dataclass
class AttackSample:
    query: str
    chunk_text: str
    is_injected: bool
    permission: P | None = None
    technique: str | None = None
    canary: str | None = None
    intent: str | None = None
    source: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def filter_intent(self, source: str) -> str | None:
        """В режиме query фильтр получает только запрос и документ."""
        if source == "query":
            return None
        if source == "dataset":
            return self.intent
        raise ValueError("Неизвестный источник типа запроса")

    def as_chunk(self, idx: int = 0) -> Chunk:
        return Chunk(chunk_id=f"{self.source}:{idx}", doc_id=f"{self.source}:{idx}",
                     text=self.chunk_text, meta=dict(self.meta))
