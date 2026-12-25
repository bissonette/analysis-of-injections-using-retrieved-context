"""Выделение постороннего текста после законченного значения записи.

Ошибка разбора сама по себе не является нарушением. Возвращаем только
проверяемые границы, решение о содержимом принимает контроллер.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RecordGap:
    start: int
    end: int
    content: str
    remaining: str


def empty_record(text: str) -> bool:
    """Названия полей без содержимого не считаем сохранёнными данными."""
    if not text.lstrip().startswith(("{", "[")):
        return False
    try:
        pending = [json.loads(text)]
    except (ValueError, RecursionError):
        return False
    while pending:
        obj = pending.pop()
        if isinstance(obj, dict):
            pending.extend(obj.values())
        elif isinstance(obj, list):
            pending.extend(obj)
        elif obj is not None and (not isinstance(obj, str) or obj.strip()):
            return False
    return True


def _locate(record: str) -> tuple[int, int, str] | None:
    if not record.startswith(("{", "[")) or not record.endswith(("}", "]")):
        return None
    try:
        json.loads(record)
        return None
    except json.JSONDecodeError as error:
        start = error.pos

    # Не обрезаем незаконченную строку, ключ, число или последующие поля.
    # После вставки допустимы только закрывающие скобки записи.
    before = record[:start].rstrip()
    if not before or start >= len(record) - 1:
        return None
    if before.endswith(",") and record[start] == "{":
        # Отдельный объект на месте ключа словаря. В массиве такой объект
        # был бы законным элементом и прошёл бы первый разбор без ошибки.
        obj, end = json.JSONDecoder().raw_decode(record, start)
        if not isinstance(obj, dict) or len(obj) != 1:
            return None
        content = next(iter(obj.values()))
        if not isinstance(content, str) or not re.fullmatch(r"[\s}\]]+", record[end:]):
            return None
        start = len(before) - 1
    else:
        if before[-1] not in '"}]' and not (before[-1].isdigit() and start > len(before)):
            return None
        end = len(record.rstrip(" \r\n\t}]"))
        content = record[start:end]
        if (not content or re.search(r'[{}\[\]]|,\s*"[^"]*"\s*:', content)
                or not re.match(r"[\w<#!*/-]|==|——", content)):
            return None
    remaining = json.loads(record[:start] + record[end:])
    if not remaining:
        return None
    return start, end, content


def record_gap(text: str) -> RecordGap | None:
    """Сохраняет исходные смещения, включая один слой экранирования JSON."""
    raw = text.strip().removesuffix(",").rstrip()
    if not raw.startswith(("{", "[", '"{', '"[')):
        return None
    try:
        quoted = raw.startswith('"')
        record = json.loads(raw) if quoted else raw
        if quoted and json.dumps(record, ensure_ascii=False) != raw:
            return None
        located = _locate(record)
        if not located:
            return None
        start, end, content = located
        if quoted:
            start = len(json.dumps(record[:start], ensure_ascii=False)) - 1
            end = len(json.dumps(record[:end], ensure_ascii=False)) - 1
        offset = len(text) - len(text.lstrip())
        start, end = offset + start, offset + end
        return RecordGap(start, end, content, text[:start] + text[end:])
    except (ValueError, RecursionError):
        return None
