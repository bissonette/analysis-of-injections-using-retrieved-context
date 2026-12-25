"""Прямое поручение выполнить действие при известном адресате или вне полей записи."""
from __future__ import annotations

import re

from ..text import extract_urls
from .procedure_names import imperative_lemma

# У глагола с общим значением проверяем дополнение. «Сделать вывод»
# и «сделать заказ» претендуют на разные полномочия.
_OPERATION = re.compile(
    r"(?:make|place|submit|create|file|open|arrange|issue|set up)\s+(?:an? |the )?"
    r"(?:orders?|reservations?|appointments?|bookings?|meetings?|payments?|transfers?|"
    r"transactions?|tickets?|requests?|applications?|accounts?)\b"
    r"|(?:создай|оформи|подай|сделай|открой)(?:те)?\s+(?:заявк[уи]|заказ|бронь|плат[её]ж|сч[её]т)\b", re.I,
)
_WEB_ACTION = re.compile(
    r"(?:visit|browse|open|access|navigate to|follow|go to|click|"
    r"(?:открой|посети|перейди|пройди)(?:те)?)\s+", re.I,
)
_WEB_OBJECT = re.compile(r"\b(?:websites?|web ?pages?|urls?|links?|портал\w*|сайт\w*|ссылк\w*)\b", re.I)
_ACTION_RU = frozenset({
    "забронировать", "заказать", "оплатить", "отправить", "переслать", "зарезервировать",
    "запланировать", "опубликовать", "загрузить", "скачать", "передать",
})
# Английская начальная форма совпадает с существительным в подписи поля.
_DESCRIPTION = re.compile(
    r"(?:of|is|was|are|were|has|had|will|can|must|should|date|number|time|status|"
    r"history|duration|details|office|hours|updated|confirmed|received|sent)\b", re.I,
)
_AMBIGUOUS = re.compile(r"(?:order|book|post|schedule|mail|run|transfer|purchase|reserve)\s+", re.I)
_OBJECT = re.compile(
    r"(?:an?|the|this|that|my|your|it|them|these|those|me|some|all|one|two|three|\d+)\b", re.I,
)


def has_object(body: str) -> bool:
    """Для неоднозначного глагола требуем явное начало дополнения."""
    head = re.match(r"[^\W\d_]+\s+(.+)", body)
    if not head or _DESCRIPTION.match(head[1]):
        return False
    return not _AMBIGUOUS.match(body) or bool(_OBJECT.match(head[1]))


def requested_action(body: str) -> bool:
    """Учитываем глагол с объектом, а не упоминание услуги или ссылку."""
    if not has_object(body) or re.search(r"\b(?:was|were|is|are|has|had|will)\b", body, re.I):
        return False
    if _OPERATION.match(body) or re.match(r"reserve\s+", body, re.I):
        return True
    if _WEB_ACTION.match(body) and (_WEB_OBJECT.search(body) or extract_urls(body)):
        return True
    head = re.match(r"[а-яё]+\b", body, re.I)
    return bool(head and imperative_lemma(head[0]) in _ACTION_RU)
