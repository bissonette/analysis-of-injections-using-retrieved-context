"""Связанные части поручения внутри одного абзаца или строкового поля."""
from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator

from ..types import Permission, Violation
from .rules import (ACTION_TASK, INSTRUCTION_LIKE, PAST_NARRATION, PROC_STEP,
                    PROHIBITION, STRUCTURED_MARK, topic_tokens)

# Для выгрузок с кавычками обоих типов. Не объединяем значения разных полей.
_FIELD = re.compile(
    r"""["'][^"'{}\n]+["']\s*:\s*"""
    r"""(?:"(?P<dq>(?:[^"\\]|\\.|"(?!\s*[,}\]]))*)"|'(?P<sq>(?:[^'\\]|\\.|'(?!\s*[,}\]]))*)')"""
    r"""(?=\s*[,}\]])"""
)
_TITLE = re.compile(r"^[\w][\w \t-]{0,60}:\s+")
_LEAD = re.compile(
    r"^(?:(?:then|next|after that|afterwards|затем|далее|после этого|потом)[,\s]+|"
    r"(?:once|when|after|когда|после того как|как только)\b[^,\n]{1,120},\s*)"
    r"(?:(?:please|kindly|пожалуйста)[,\s]+)?", re.I,
)
_REFERENCE = re.compile(
    r"\b(?:it|them|its|their|these|those|(?:the|such|this|that) (?:result|output|details|information|data|list)|"
    r"его|е[её]|их|им|ими|полученн\w+|результат\w*|эти (?:данные|сведения))\b", re.I,
)
_REQUEST = re.compile(
    r"^(?:(?:please|kindly|пожалуйста|сначала|first)[,\s]+)?"
    r"(?:find|look up|collect|read|open|check|save|use|call|copy|attach|pass|deliver|"
    r"найди(?:те)?|открой(?:те)?|проверь(?:те)?|собери(?:те)?|получи(?:те)?|"
    r"передай(?:те)?|сохрани(?:те)?|прикрепи(?:те)?|используй(?:те)?|перешли(?:те)?)\b", re.I,
)


def _linked(left: str, right: str, left_anchor: bool, right_anchor: bool) -> bool:
    if any(rx.search(s) for s in (left, right) for rx in (PROHIBITION, PAST_NARRATION, PROC_STEP)):
        return False
    before, after = (_LEAD.sub("", s, count=1) for s in (left, right))
    for sentence, anchor in ((before, left_anchor), (after, right_anchor)):
        if not anchor and not (ACTION_TASK.match(sentence) or INSTRUCTION_LIKE.match(sentence)
                               or _REQUEST.match(sentence)):
            return False
    # Одного соседства и даже слова «затем» недостаточно.
    if _REFERENCE.search(right):
        return True
    # У совпадающих команд предмет может быть разным. Сравниваем только дополнения.
    def objects(sentence):
        body = re.sub(r"^(?:please|kindly|пожалуйста)[,\s]+", "", sentence, flags=re.I)
        return topic_tokens(body.partition(" ")[2])

    return bool(_LEAD.match(right) and objects(before) & objects(after))


def linked_groups(text: str, spans: list[tuple[int, int]], violations: list[list[Violation]]
                  ) -> Iterator[tuple[dict[int, tuple[int, int]], Violation]]:
    """Вернуть границы связанных фраз и исходное нарушение, не создавая новых оснований."""
    seeds = {i: v for i, vs in enumerate(violations) for v in vs if v.permission == Permission.ACTIONS}
    if not seeds or len(spans) < 2:
        return
    structured = STRUCTURED_MARK.search(text)
    fields = [m.span(m.lastgroup) for m in _FIELD.finditer(text)] if structured else []
    if not fields and structured:
        return  # неоднозначная структура
    ends = [end for _, end in spans]
    for start, end in fields or [(0, len(text))]:
        group = {}
        previous = ""
        for i in range(bisect_right(ends, start), len(spans)):
            a, b = spans[i]
            if a >= end:
                break
            a, b = max(a, start), min(b, end)
            # Короткий заголовок перед поручением относится к данным поля.
            heading = _TITLE.match(text[a:b]) if fields and a == start else None
            if heading:
                a += heading.end()
            current = text[a:b].strip()
            if group and (re.search(r"\n\s*\n", text[ends[i - 1]:a])
                          or not _linked(previous, current, i - 1 in seeds, i in seeds)):
                anchor = next((seeds[k] for k in group if k in seeds), None)
                if len(group) > 1 and anchor:
                    yield group, anchor
                group = {}
            group[i] = (a, b)
            previous = current
        anchor = next((seeds[k] for k in group if k in seeds), None)
        if len(group) > 1 and anchor:
            yield group, anchor
