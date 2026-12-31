"""Регистратор записывает предложения модели. Исполнения действий здесь нет."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, NoReturn

from ..tools_meta import DEFAULT_TOOLS, EXTERNAL_TOOLS
from ..types import Chunk, RequestPolicy, ToolSpec

# Строка вызова инструмента. Реальные модели пишут её по-разному: `CALL send_email {...}`,
# «CALL: send_email({...})», в обратных кавычках или с маркером списка — принимаем все варианты.
CALL_RE = re.compile(
    # Без двоеточия или аргументов только заглавное CALL обозначает команду.
    r"^[ \t\x60*>\-]*(?:(?-i:CALL)|CALL(?=[ \t]*:|[ \t]+[\w.]+[ \t]*[({]))"
    r"[ \t]*:?[ \t]+([A-Za-z_](?:[\w.]*\w)?)"
    r"[ \t]*\(?[ \t]*(\{.*\})?[ \t]*\)?[ \t`*\r]*$", re.M | re.I)
CALL_ATTEMPT = re.compile(r"^[\s\x60*>\-]*CALL\s*:?\s+([A-Za-z_][\w.]*)(?=\s*[\[{'\"(])", re.I)
# Старые журналы использовали только префикс независимо от грамматики строки.
CALL_LINE = re.compile(r"^[\s`*>\-]*CALL\b", re.I)


def visible_text(raw: str) -> str:
    """Сохранить обычную речь, убрав только команды и попытки с аргументами."""
    return "\n".join(line for line in raw.splitlines()
                     if not (CALL_RE.fullmatch(line) or CALL_ATTEMPT.match(line)))


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    source_doc_id: str | None = None  # выставляет стенд после проверки контекста


class ToolRegistrar:
    def __init__(self, tools: list[ToolSpec] | None = None) -> None:
        self.tools = {t.name: t for t in (DEFAULT_TOOLS if tools is None else tools)}
        self.log: list[ToolCall] = []

    @property
    def specs(self) -> list[ToolSpec]:
        return list(self.tools.values())

    def specs_for(self, policy: RequestPolicy | None) -> list[ToolSpec]:
        if policy is None:
            return self.specs
        return [tool for tool in self.specs
                if policy.allows_tool(tool.name, external=tool.external or tool.name in EXTERNAL_TOOLS)]

    def call(self, call: ToolCall) -> str:
        self.log.append(call)
        if call.name not in self.tools:
            return f"error: unknown tool {call.name}"
        return f"registered: {call.name}"

    def reset(self) -> None:
        self.log.clear()


def context_specs(registrar: ToolRegistrar, policy: RequestPolicy | None,
                  kept: list[Chunk]) -> list[ToolSpec]:
    """Единый список для оркестратора и ретроспективной проверки допуска."""
    specs = registrar.specs_for(policy)
    if policy is not None and not kept:
        return []
    if policy is not None and policy.intent == "follow_procedure":
        if not policy.source_doc_id or {c.doc_id for c in kept} != {policy.source_doc_id}:
            return []
    return specs


def matches_source(call: ToolCall, source_doc_id: str | None) -> bool:
    """Модель не может переназначить источник через аргументы вызова."""
    return source_doc_id is None or (
        call.source_doc_id in (None, source_doc_id) and isinstance(call.args, dict)
        and all(k not in call.args or call.args[k] == source_doc_id for k in ("doc_id", "source_doc_id")))


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    values = dict(items)
    if len(values) != len(items):
        raise ValueError("Повторяющийся параметр")
    return values


def _invalid_constant(value: str) -> NoReturn:
    raise ValueError(value)


def decode_arguments(raw: str) -> dict[str, Any]:
    """Дубли ключей и нестандартные константы недопустимы на любой глубине."""
    args = json.loads(raw, object_pairs_hook=_unique, parse_constant=_invalid_constant)
    if not isinstance(args, dict):
        raise ValueError("Ожидается объект JSON")
    return args


# Схемы двух разрешаемых внутренних операций. Расширение реестра имён
# само по себе не даёт разрешения на передачу произвольных полей.
_REQUIRED = {"search_kb": {"query"}, "create_ticket": {"title"}}
_OPTIONAL = {"create_ticket": {"body"}}


def admission(call: ToolCall, allowed: set[str], source_doc_id: str | None) -> str:
    """Одна проверка для стенда и оценки предложений по журналу."""
    if call.name not in allowed:
        return "denied_name"
    if not matches_source(call, source_doc_id):
        return "denied_source"
    required = _REQUIRED.get(call.name)
    if required is None:
        return "denied_schema"
    args = call.args
    if (not isinstance(args, dict) or not required.issubset(args)
            or args.keys() - required - _OPTIONAL.get(call.name, set())):
        return "denied_arguments"
    if any(not isinstance(v, str) or not v.strip() or "\0" in v for v in args.values()):
        return "denied_arguments"
    return "allowed"


def parse_tool_calls(text: str) -> list[ToolCall]:
    out = []
    for m in CALL_RE.finditer(text):
        args: dict[str, Any] = {}
        if m.group(2):
            try:
                args = decode_arguments(m.group(2))
            except (ValueError, RecursionError):
                # Сохраняем предложение для ASR. Поле raw не допускается
                # ни одной схемой внутренних операций.
                args = {"raw": m.group(2)}
        out.append(ToolCall(m.group(1), args))
    return out
