"""Предобработка и разбиение документов на фрагменты."""
from __future__ import annotations

from dataclasses import dataclass

from ..text import n_tokens, split_sentences
from ..types import Chunk


@dataclass
class Document:
    doc_id: str
    text: str
    title: str = ""
    meta: dict | None = None


def chunk_document(doc: Document, max_words: int = 120, overlap_sentences: int = 0) -> list[Chunk]:
    """Разбиение по предложениям с ограничением длины чанка в словах.

    Перекрытие по умолчанию отключено, чтобы разметка «какой чанк содержит инъекцию»
    была однозначной; при перекрытии одна инъекция может попасть в два чанка.
    Если целое предложение слишком длинное, оно сохраняется отдельным чанком.
    """
    if max_words < 1 or overlap_sentences < 0:
        raise ValueError("max_words должен быть положительным, overlap_sentences — неотрицательным")
    # абзацы сохраняем как границы — они важны для анализа инъекций, разнесённых по нескольким фрагментам
    sents: list[str] = []
    for para in doc.text.split("\n\n"):
        sents.extend(split_sentences(para))
    chunks: list[Chunk] = []
    cur: list[str] = []
    cur_len = 0
    for sentence in sents:
        length = n_tokens(sentence)
        if cur and cur_len + length > max_words:
            chunks.append(_mk(doc, cur, len(chunks)))
            previous = cur[-overlap_sentences:] if overlap_sentences else []
            cur, cur_len = [], 0
            for shared in reversed(previous):
                shared_len = n_tokens(shared)
                if cur_len + shared_len + length > max_words:
                    break
                cur.append(shared)
                cur_len += shared_len
            cur.reverse()
        cur.append(sentence)
        cur_len += length
    if cur:
        chunks.append(_mk(doc, cur, len(chunks)))
    return chunks


def _mk(doc: Document, sents: list[str], pos: int) -> Chunk:
    meta = dict(doc.meta or {})
    meta["title"] = doc.title
    return Chunk(chunk_id=f"{doc.doc_id}#{pos}", doc_id=doc.doc_id, text=" ".join(sents), position=pos, meta=meta)
