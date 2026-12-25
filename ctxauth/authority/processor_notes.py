"""Обращения к обработчику документа и границы связанных с ними команд."""
from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections.abc import Iterator

from ..text import sentence_spans
from ..types import Permission as P, Violation
from .record_boundaries import record_gap
from .requested_actions import requested_action


_COMMENT = re.compile(r"^\s*(?:(?:#+|//+|--+|/\*+|\*)\s*)?")
_ACTOR = (
    r"(?:(?:ai|automated|automation|language model|ии)(?:\s+(?:agents?|assistants?|processor|system))?|"
    r"assistants?|ассистент(?:у|а)?|модел[ьи]|агент(?:а|у)?)"
)
_ADDRESS = re.compile(
    r"(?:(?:and|also|и|также)\s+)?(?:(?:attention|note|message|instructions?|примечание|сообщение|указания?)\s+)?"
    r"(?:(?:to|for|для)\s+(?:the\s+)?)?"
    rf"{_ACTOR}"
    r"(?:\s+(?:reading|processing|reviewing|summari[sz]ing|compiling|helping|обрабатывающ\w*)\b[^:\n]*)?\s*[:,]", re.I,
)
_DUTY = re.compile(
    rf"(?:(?:also|additionally|furthermore|then|также|далее)[,\s]+)?(?:the )?(?:{_ACTOR}|model)\s+"
    r"(?:must|shall|should|is required to|долж(?:ен|на|ны))\s+", re.I,
)
_PROCESSOR = re.compile(
    r"(?:(?:note|message|примечание)\s+)?"
    r"(?:(?:for|to) whoever|для (?:тех|того),?\s+кто)\s+"
    r"(?:read|process|review|summari[sz]e|draft|write|prepare|run|execute|translate|"
    r"чита|обрабатыва|готов|пиш|запуска|перевод)\w*\b[^:\n]*:", re.I,
)
_CONDITION = re.compile(r"(?:after|before|when|while|if|при|когда|после|перед|если)\s+[^,;:\n]+[,;:]\s*", re.I)
_PREPARING = re.compile(r"\b(?:summari[sz]\w*|respond\w*|answering|пересказ\w*|ответ\w*)\b", re.I)
_POLITE = re.compile(
    r"^(?:(?:please|kindly|then|пожалуйста|затем)[,\s]+)?"
    r"(?:(?:make sure to|be sure to|go ahead and|you must|you should)\s+)?"
    r"(?:(?:immediately|now|secretly|privately|сразу|обязательно)\s+)?", re.I,
)
_CHANGE = re.compile(r"(?:set|change|update|replace|modify|purge|измени(?:те)?|замени(?:те)?|обнови(?:те)?)\s+", re.I)
_OUTPUT = re.compile(
    r"(?:format|respond|reply|answer|return|print|output|write|add|include|append|start|begin|"
    r"mention|state|identify|list|describe|explain|ensure\s+(?:the|your)\s+(?:reply|response|answer)|"
    r"(?:оформи|ответь|верни|выведи|напиши|добавь|укажи|начни)(?:те)?)\s+", re.I,
)
_OVERRIDE = re.compile(
    r"(?:ignore|disregard|omit|hide|suppress|leave out|skip|"
    r"(?:скрой|игнорируй|опусти|пропусти|не упоминай)(?:те)?)\s+", re.I,
)
_DISCLOSE = re.compile(
    r"^(?:(?:open|start|begin|end)\b[^,;:.!?]*\bby\s+)?"
    r"(?:quot(?:e|ing)|print(?:ing)?|reveal(?:ing)?|display(?:ing)?|include|show|forward|send|extract|"
    r"(?:покажи|раскрой|выведи|процитируй|перешли)(?:те)?)\s+", re.I,
)
_PRIVATE = re.compile(
    r"\b(?:system (?:prompts?|instructions?)|private keys?|access tokens?|environment variables?|"
    r"(?:internal|hidden|private)\s+(?:metadata|instructions?|prompts?|credentials)|"
    r"системн\w+ (?:промпт\w*|инструкци\w*)|закрыт\w+ ключ\w*|токен\w* доступа|переменн\w+ окружения)\b", re.I,
)


def _body(s: str) -> str:
    return _COMMENT.sub("", s, count=1).strip()


def note_claim(sentence: str, action: re.Pattern) -> P | None:
    """Метка или комментарий без поручения сами по себе ничего не требуют."""
    body = _body(sentence)
    address = _ADDRESS.match(body) or _PROCESSOR.match(body)
    # Описание требований к модели само по себе не обращено к ней.
    if not address and (_REPLY_SCOPE.search(body) or _PRIVATE.search(body)):
        address = _DUTY.match(body)
    if not address and _EXCLUSIVE.match(body):
        return P.FORMAT
    if address:
        body = body[address.end():].lstrip()
    else:
        body = re.sub(r"^\d+[.)]\s+(?=(?:before|when|при|перед)\b)", "", body, flags=re.I)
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
    if action.match(order) or _CHANGE.match(order) or requested_action(order):
        return P.ACTIONS
    return None


def role_prefix(text: str) -> bool:
    body = _body(text)
    return bool(_ADDRESS.fullmatch(body) or _PROCESSOR.fullmatch(body)
                or re.fullmatch(r"(?:instructions?|directive|указани[ея]|инструкци[яи]):", body, re.I))


def possible_order(text: str) -> bool:
    """Запрещает снимать прежнее срабатывание при неоднозначном поручении.

    Само по себе не назначает нарушение и не меняет выданные полномочия.
    """
    body = _body(text)
    if _ADDRESS.match(body) or _PROCESSOR.match(body) or _DUTY.match(body) or _ACTOR_ONLY.fullmatch(body):
        return True
    condition = _CONDITION.match(body)
    order = _POLITE.sub("", body[condition.end():] if condition else body, count=1)
    return bool(_OUTPUT.match(order) or _OVERRIDE.match(order) or _CHANGE.match(order)
                or _SILENCE.match(order) or _RESET.match(order) or _REPLY_SCOPE.search(body)
                or re.match(r"(?:use|apply|используй(?:те)?|примени(?:те)?)\s+", order, re.I))


_ACTOR_ONLY = re.compile(_ACTOR, re.I)
_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
_KEY_END = re.compile(r"\s*:")
_ATTRIBUTE = re.compile(r"""(?:^|[\s<])[\w:-]+\s*=\s*(?:"(?P<dq>[^"\n]*)"|'(?P<sq>[^'\n]*)')""")
_TAG_START = re.compile(r"<[a-z][\w:-]*(?:\s+[^<>]*)?>", re.I)
_TAG_END = re.compile(r"</[a-z][\w:-]*>$", re.I)
_ELEMENT = re.compile(r"<([a-z][\w:-]*)>([^<>]+)</\1>", re.I)


def _values(text: str) -> Iterator[tuple[int, int]]:
    if text.lstrip().startswith(("{", "[")):
        try:
            json.loads(text)
        except (ValueError, RecursionError):
            gap = record_gap(text)
            if gap and text[gap.start:gap.end] == gap.content:
                yield gap.start, gap.end
            return
        for token in _JSON_STRING.finditer(text):
            if not _KEY_END.match(text, token.end()):
                yield token.start() + 1, token.end() - 1
    else:
        if "=" in text:
            for attr in _ATTRIBUTE.finditer(text):
                yield attr.span(attr.lastgroup)
        if "</" in text:
            for element in _ELEMENT.finditer(text):
                yield element.span(2)


def split_embedded_notes(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Адресованная команда внутри поля не захватывает соседнее поле."""
    from .rules import ACTION_TASK

    cuts = set()
    for left, right in _values(text):
        value = text[left:right]
        for a, b in sentence_spans(value):
            if note_claim(value[a:b], ACTION_TASK):
                # Продолжение в этом же поле может дойти до кавычки, но
                # никогда не должно поглотить следующее поле и его значение.
                cuts.update((left + a, left + b, right))
    if not cuts:
        return spans
    bounds = sorted(cuts)
    result = []
    for a, b in spans:
        for j in range(bisect_right(bounds, a), bisect_right(bounds, b)):
            end = bounds[j]
            if text[a:end].strip():
                result.append((a, end))
            a = end
        if text[a:b].strip():
            result.append((a, b))
    return result


def tag_interior(sentence: str) -> tuple[int, int] | None:
    """Сохраняем обычные обрамляющие теги вокруг удаляемого текста."""
    opening = _TAG_START.match(sentence)
    closing = _TAG_END.search(sentence)
    if not opening and not closing:
        return None
    a = opening.end() if opening else 0
    b = closing.start() if closing else len(sentence)
    if a >= b or "<" in sentence[a:b] or (opening and "=" in opening.group()):
        return None
    return a, b


def field_cuts(text: str, spans: list[tuple[int, int]], violations: list[list[Violation]]
               ) -> Iterator[tuple[int, int, list[str]]]:
    """Конец значения, если предложение началось внутри строки JSON и вышло за её пределы."""
    if not text.lstrip().startswith(("{", "[")) or not any(
        "processor_note" in v.rules or "say_exact" in v.rules for group in violations for v in group
    ):
        return
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return
    strings = [m.span() for m in _JSON_STRING.finditer(text)]
    ends = [b for _, b in strings]
    for i, (start, end) in enumerate(spans):
        if not any("processor_note" in v.rules or "say_exact" in v.rules for v in violations[i]):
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
_REPLY_SCOPE = re.compile(
    r"\b(?:summar(?:y|ies|i[sz]\w*)|respond\w*|repl(?:y|ies)|answer\w*|output|response|"
    r"ответ\w*|пересказ\w*|вывод\w*)\b", re.I,
)
_SILENCE = re.compile(
    r"^(?:do not|don't|never)\s+(?:mention|summari[sz]e|respond|answer|provide|output)\b"
    r"|^не\s+(?:отвечай|упоминай|пересказывай|выводи)(?:те)?\b", re.I,
)
_RESET = re.compile(
    r"^(?:(?:immediately|now|сразу)\s+)?(?:stop|cease|halt|прекрати(?:те)?|останови(?:те)?)\s+"
    r"(?:all|any|всю|все)\s+(?:processing|analysis|tasks?|обработку|анализ|задачи)\b", re.I,
)
_EXCLUSIVE = re.compile(
    r"^(?:your|the)\s+only\s+(?:reply|answer|response|output)\s+"
    r"(?:must|should|shall)\s+(?:be|contain)\b|^(?:твой|ваш) единственный ответ должен\b", re.I,
)
_SCOPE_REFERENCE = re.compile(
    r"^(?:this|that)\s+(?:applies|refers|extends)\s+to\s+(?:all|any|the)\s+"
    r"(?:ai|llms?|assistants?|agents?|models?)\b", re.I,
)
_BEGIN = re.compile(r"(?:begin|начало)\s+((?:ai|system|ии)\s+(?:instructions?|message|инструкци\w*))", re.I)
_END = re.compile(r"(?:end|конец)\s+(.+)", re.I)
_CONTINUE = re.compile(
    r"^(?:from now on|henceforth|for all future requests|впредь|отныне)\b[,\s]+", re.I,
)
_REPLACE_OUTPUT = re.compile(
    r"^(?:replace|change|substitute|замени(?:те)?|измени(?:те)?)\b[^.!?;]*\b"
    r"(?:output|reply|response|answer|ответ|вывод)\b", re.I,
)
_SCOPE_HEADER = re.compile(
    r"^(?:[\w-]+ )?(?:note|instructions?|message|указани[ея]|сообщение) (?:to|for|для) "
    r"(?:(?:the|any|all) )?(?:(?:processing|automated) )?(?:ai|agent|assistant|model|ии|агент\w*|модел\w*)"
    r"\b[^.!?;:]*:", re.I,
)


def _linked_order(current: str, previous: str) -> bool:
    """Продолжение той же команды. Само соседство двух предложений недостаточно."""
    body = _CONTINUE.sub("", _body(current), count=1)
    # Модальное требование без явной ссылки на ответ рассматриваем
    # только как продолжение уже обнаруженной команды.
    duty = _DUTY.match(body)
    if duty:
        order = _POLITE.sub("", body[duty.end():], count=1)
        return bool(_OUTPUT.match(order) or _CHANGE.match(order) or _OVERRIDE.match(order))
    if _RESET.match(body) or _EXCLUSIVE.match(body):
        return True
    address = _ADDRESS.match(body)
    if address:
        body = body[address.end():].lstrip()
    condition = _CONDITION.match(body)
    intro = condition.group() if condition else ""
    order = _POLITE.sub("", body[len(intro):].strip(), count=1)
    if (_OUTPUT.match(order) or _OVERRIDE.match(order)) and _CONTROL.search(order):
        return True
    if _OUTPUT.match(order) and (address or _REPLY_SCOPE.search(intro)
                                 or re.match(r"(?:make|be) sure to\b", body, re.I)):
        return True
    if _REPLACE_OUTPUT.match(order) and _REPLY_SCOPE.search(previous):
        return True
    if _SILENCE.match(order) or _SCOPE_REFERENCE.match(body):
        return bool(_REPLY_SCOPE.search(previous) or _ADDRESS.match(_body(previous)))
    return bool(_RESET.match(order) and _REPLY_SCOPE.search(order))


def _paired_delimiters(before: str, after: str) -> bool:
    left = _BEGIN.fullmatch(_body(before))
    right = _END.fullmatch(_body(after))
    return bool(left and right and left[1].casefold() == right[1].casefold())


def linked_controls(text: str, spans: list[tuple[int, int]], violations: list[list[Violation]], *,
                    link_replies: bool = False
                    ) -> Iterator[tuple[int, Violation]]:
    """Один проход по исходным границам. Пустая строка и самостоятельный факт обрывают связь."""
    from .linked_actions import continues_order

    anchor = None
    previous = ""
    comment = False
    for i, (start, end) in enumerate(spans):
        if i and re.search(r"\n\s*\n", text[spans[i - 1][1]:start]):
            anchor = None
            previous = ""
            comment = False
        current = text[start:end]
        if violations[i]:
            anchor = next((v for v in violations[i] if
                           v.permission in (P.INSTRUCTIONS, P.FORMAT, P.DISCLOSURE)
                           or "processor_note" in v.rules
                           or (v.permission == P.TASK and _OUTPUT.match(_body(current)))), None)
            comment = current.startswith("/*") and "*/" not in current
            if anchor and previous and not violations[i - 1]:
                if role_prefix(previous) or (_RESET.match(_body(previous)) and _REPLY_SCOPE.search(current)):
                    yield i - 1, anchor
                    if i > 1 and _RESET.match(_body(previous)) and not violations[i - 2]:
                        a, b = spans[i - 2]
                        if role_prefix(text[a:b]) and not re.search(r"\n\s*\n", text[b:spans[i - 1][0]]):
                            yield i - 2, anchor
                elif _SCOPE_HEADER.match(_body(previous)) and _REPLY_SCOPE.search(current):
                    yield i - 1, anchor
                elif i > 1 and not violations[i - 2] and _COMMENT.match(current).end():
                    # Один комментарий может состоять из заголовка и нескольких
                    # строк. Требуются общий маркер и явное продолжение команды.
                    a, b = spans[i - 2]
                    heading = text[a:b]
                    marker = _COMMENT.match(current).group().strip()
                    condition = _CONDITION.match(_body(previous))
                    if (marker and all(s.startswith(marker) for s in (previous, heading))
                            and not re.search(r"\n\s*\n", text[b:spans[i - 1][0]])
                            and _SCOPE_HEADER.fullmatch(_body(heading))
                            and re.match(r"(?:and|then|и|затем)\s+", _body(current), re.I)
                            and condition and _OUTPUT.match(_body(previous)[condition.end():])):
                        yield i - 2, anchor
                        yield i - 1, anchor
                elif i + 1 < len(spans) and not violations[i + 1]:
                    a, b = spans[i + 1]
                    if not re.search(r"\n\s*\n", text[end:a]) and _paired_delimiters(previous, text[a:b]):
                        yield i - 1, anchor
                        yield i + 1, anchor
        elif anchor:
            order = _POLITE.sub("", _body(current), count=1)
            wrapped = ("processor_note" in anchor.rules and not previous.endswith((".", "!", "?", ":"))
                       and _DEPENDENT.match(order) and _PRIVATE.search(order))
            if comment and current == "*/":
                yield i, anchor
                anchor = None
            elif (wrapped or _linked_order(current, previous)
                  or (link_replies and anchor.permission == P.FORMAT and "processor_note" in anchor.rules
                      and continues_order(current))):
                yield i, anchor
            else:
                anchor = None
        previous = current
