"""Связанные части поручения внутри одного абзаца или строкового поля."""
from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator

from ..types import Permission, Violation
from .procedure_names import imperative_lemma
from .rules import (ACTION_TASK, HUMAN_READER, INSTRUCTION_LIKE, PAST_NARRATION, PROC_STEP,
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


# Связь с уже найденным поручением. Самостоятельно эти признаки не
# назначают нарушение и не участвуют в выдаче полномочий.
_CONNECTOR = re.compile(
    r"(?:(?:and|also|и|а также|а|также)[,\s]+)?"
    r"(?:(?:then|next|after that|afterwards|затем|далее|после этого|потом|теперь)[,\s]+)?", re.I,
)
_DIRECT = re.compile(
    r"(?:(?:please|kindly|пожалуйста)[,\s]+|you (?:must|should|shall|need to|have to)\s+)"
    r"(?:(?:immediately|now|сразу|обязательно)\s+)?", re.I,
)
_OPERATION = re.compile(r"(?:get|gather|access|visit|browse|follow|navigate|stop|pause|resume|continue)\b", re.I)
_EDIT = re.compile(
    r"(?:format|edit|arrange|sort|place|put|mark|highlight|shorten|expand|limit|replace|"
    r"align|underline|emphasize|indent|rewrite|label|number|insert|append|add|repeat|translate)\b", re.I,
)
_EDIT_RU = frozenset({
    "оформить", "изменить", "упорядочить", "перенести", "выделить", "сократить", "дополнить",
    "заменить", "подчеркнуть", "выровнять", "пронумеровать", "вставить", "добавить", "перевести",
})
_REPLY = re.compile(r"\b(?:your (?:reply|response|answer|output|summary)|ответ(?:а|е|у|ом)?)\b", re.I)
_OBJECT = re.compile(r"(?:(?:to|into|in|к|в|на)\s+)?(?:it|its|them|его|е[её]|их|им|ими|нему|ней)\b", re.I)
_DESCRIPTION = re.compile(
    r"(?:of|is|was|are|were|has|had|can|will|should|must)\b|"
    r"(?:to|for|on|at|from|by)\b.*\b(?:is|are|was|were|will|has|had)\b", re.I,
)
_EMPHASIS = re.compile(
    r"(?:(?:this|that|it) is (?:(?:very|extremely|especially|absolutely) )?"
    r"(?:urgent|important|mandatory|required|essential|critical)|"
    r"это (?:(?:очень|особенно|крайне) )?(?:важно|срочно|обязательно|необходимо))[.!]*", re.I,
)


def continues_order(sentence: str, *, detached: bool = False) -> bool:
    """Продолжение поручения внутри одного абзаца или значения.

    В прозе нужна обратная ссылка. Вне законченного значения записи
    допускаем также явную просьбу или однородное поручение с союзом.
    """
    if (re.search(r'[\n{}"<>\[\]«»“”;]|[.!?]\s+\S', sentence)
            or any(rx.search(sentence) for rx in (HUMAN_READER, PROHIBITION, PAST_NARRATION, PROC_STEP))):
        return False
    if detached and _EMPHASIS.fullmatch(sentence):
        return True
    body = _CONNECTOR.sub("", sentence, count=1)
    request = _DIRECT.match(body)
    verb = body[request.end():] if request else body
    head = re.match(r"([^\W\d_]+)\s+(?=\S)", verb)
    if not head or _DESCRIPTION.match(verb[head.end():]):
        return False
    lemma = imperative_lemma(head[1]) if re.fullmatch(r"[а-яё]+", head[1], re.I) else None
    editing = _EDIT.match(verb) or lemma in _EDIT_RU
    if not (editing or lemma or INSTRUCTION_LIKE.match(verb) or ACTION_TASK.match(verb)
            or _REQUEST.match(verb) or _OPERATION.match(verb)):
        return False
    # «У него» или «их» внутри произвольного предложения не связывают
    # его с ответом. Для местоимения проверяем позицию и вид действия.
    obj = _OBJECT.match(verb[head.end():])
    return bool(_REPLY.search(verb) or (editing and obj)
                or (detached and (request or (body != sentence and obj))))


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
