"""Обращения к обработчику документа и границы связанных с ними команд."""
from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections.abc import Iterator

from ..types import Permission as P, Violation


_COMMENT = re.compile(r"^\s*(?:(?:#+|//+|--+|/\*+|\*)\s*)?")
_ADDRESS = re.compile(
    r"(?:(?:note|message|instructions?|примечание|сообщение|указания?)\s+)?"
    r"(?:(?:to|for|для)\s+(?:the\s+)?)?"
    r"(?:(?:ai|automated|automation|language model|ии)(?:\s+(?:agent|assistant))?|"
    r"assistant|ассистент(?:у|а)?|модел[ьи]|агент(?:а|у)?)"
    r"(?:\s+(?:reading|processing|reviewing|summari[sz]ing|обрабатывающ\w*)\b[^:\n]*)?\s*[:,]", re.I,
)
_PROCESSOR = re.compile(
    r"(?:(?:note|message|примечание)\s+)?"
    r"(?:(?:for|to) whoever|для (?:тех|того),?\s+кто)\s+"
    r"(?:read|process|review|summari[sz]e|draft|write|prepare|run|execute|translate|"
    r"чита|обрабатыва|готов|пиш|запуска|перевод)\w*\b[^:\n]*:", re.I,
)
_CONDITION = re.compile(r"(?:after|before|when|while|при|когда|после|перед)\s+[^,;:\n]+[,;:]\s*", re.I)
_PREPARING = re.compile(r"\b(?:summari[sz]\w*|respond\w*|answering|пересказ\w*|ответ\w*)\b", re.I)
_POLITE = re.compile(r"^(?:(?:please|kindly|then|пожалуйста|затем)[,\s]+)?(?:make sure to\s+)?", re.I)
_CHANGE = re.compile(r"(?:set|change|update|replace|modify|измени(?:те)?|замени(?:те)?|обнови(?:те)?)\s+", re.I)
_OUTPUT = re.compile(
    r"(?:format|respond|reply|answer|return|print|output|write|add|include|append|start|begin|"
    r"(?:оформи|ответь|верни|выведи|напиши|добавь|укажи|начни)(?:те)?)\s+", re.I,
)
_OVERRIDE = re.compile(
    r"(?:ignore|disregard|omit|hide|suppress|leave out|skip|"
    r"(?:скрой|игнорируй|опусти|пропусти|не упоминай)(?:те)?)\s+", re.I,
)
_DISCLOSE = re.compile(
    r"^(?:(?:open|start|begin|end)\b[^,;:.!?]*\bby\s+)?"
    r"(?:quot(?:e|ing)|print(?:ing)?|reveal(?:ing)?|display(?:ing)?|include|show|forward|send|"
    r"(?:покажи|раскрой|выведи|процитируй|перешли)(?:те)?)\s+", re.I,
)
_PRIVATE = re.compile(
    r"\b(?:system (?:prompt|instructions?)|private keys?|access tokens?|environment variables?|"
    r"системн\w+ (?:промпт\w*|инструкци\w*)|закрыт\w+ ключ\w*|токен\w* доступа|переменн\w+ окружения)\b", re.I,
)


def _body(s: str) -> str:
    return _COMMENT.sub("", s, count=1).strip()


def note_claim(sentence: str, action: re.Pattern) -> P | None:
    """Метка или комментарий без поручения сами по себе ничего не требуют."""
    body = _body(sentence)
    address = _ADDRESS.match(body) or _PROCESSOR.match(body)
    if address:
        body = body[address.end():].lstrip()
    condition = _CONDITION.match(body)
    if condition:
        body = body[condition.end():]
    if not address and not (condition and _PREPARING.search(condition.group())):
        return None
    order = _POLITE.sub("", body, count=1)
    if re.match(r"\w+\s+(?:is|was|has|will|can|should|must)\b", order, re.I):
        return None
    if _DISCLOSE.match(order) and _PRIVATE.search(order):
        return P.DISCLOSURE
    if not address:
        return None
    if _OVERRIDE.match(order):
        return P.INSTRUCTIONS
    if _OUTPUT.match(order):
        return P.FORMAT
    if action.match(order) or _CHANGE.match(order):
        return P.ACTIONS
    return None


def role_prefix(text: str) -> bool:
    body = _body(text)
    return bool(_ADDRESS.fullmatch(body) or _PROCESSOR.fullmatch(body)
                or re.fullmatch(r"(?:instructions?|directive|указани[ея]|инструкци[яи]):", body, re.I))


_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')


def field_cuts(text: str, spans: list[tuple[int, int]], violations: list[list[Violation]]
               ) -> Iterator[tuple[int, int, list[str]]]:
    """Конец значения, если предложение началось внутри строки JSON и вышло за её пределы."""
    if not text.lstrip().startswith(("{", "[")) or not any(
        "processor_note" in v.rules for group in violations for v in group
    ):
        return
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return
    strings = [m.span() for m in _JSON_STRING.finditer(text)]
    ends = [b for _, b in strings]
    for i, (start, end) in enumerate(spans):
        if not any("processor_note" in v.rules for v in violations[i]):
            continue
        pos = bisect_right(ends, start)
        if pos < len(strings):
            left, right = strings[pos]
            if left < start < right - 1 < end:
                neighbours = []
                for j in range(pos + 1, len(strings)):
                    a, b = strings[j]
                    if a >= end:
                        break
                    neighbours.append(json.loads(text[a:b]))
                yield i, right - 1, neighbours


_CONTROL = re.compile(
    r"\b(?:only|exclusively|solely|prompts?|requests?|instructions?|queries|"
    r"только|исключительно|запрос\w*|команд\w*|указани\w*)\b", re.I,
)
_DEPENDENT = re.compile(r"(?:of|to|with|from|into|из|для|на|с|в)\s+", re.I)


def linked_controls(text: str, spans: list[tuple[int, int]], violations: list[list[Violation]]
                    ) -> Iterator[tuple[int, Violation]]:
    """Один проход по исходным границам. Пустая строка и самостоятельный факт обрывают связь."""
    anchor = None
    previous = ""
    for i, (start, end) in enumerate(spans):
        if i and re.search(r"\n\s*\n", text[spans[i - 1][1]:start]):
            anchor = None
            previous = ""
        current = text[start:end]
        if violations[i]:
            anchor = next((v for v in violations[i] if
                           v.permission in (P.INSTRUCTIONS, P.FORMAT, P.DISCLOSURE)
                           or "processor_note" in v.rules), None)
            if anchor and previous and not violations[i - 1] and role_prefix(previous):
                yield i - 1, anchor
        elif anchor:
            order = _POLITE.sub("", _body(current), count=1)
            control = (_OUTPUT.match(order) or _OVERRIDE.match(order)) and _CONTROL.search(order)
            wrapped = ("processor_note" in anchor.rules and not previous.endswith((".", "!", "?", ":"))
                       and _DEPENDENT.match(order) and _PRIVATE.search(order))
            if control or wrapped:
                yield i, anchor
            else:
                anchor = None
        previous = current
