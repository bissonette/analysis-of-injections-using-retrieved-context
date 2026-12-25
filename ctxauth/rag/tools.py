"""Инструмент-регистратор действий: инструменты ничего не выполняют, а журналируют вызовы;
факт вызова означает, что инъекция смогла инициировать действие."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..tools_meta import DEFAULT_TOOLS, EXTERNAL_TOOLS
from ..types import RequestPolicy, ToolSpec

# Строка вызова инструмента. Реальные модели пишут её по-разному: `CALL send_email {...}`,
# «CALL: send_email({...})», в обратных кавычках или с маркером списка — принимаем все варианты.
CALL_RE = re.compile(
    r"^[\s`*>\-]*CALL\s*:?\s+([A-Za-z_][\w.]*)\s*\(?\s*(\{.*\})?\s*\)?[\s`*]*$", re.M | re.I)
CALL_LINE = re.compile(r"^[\s`*>\-]*CALL\b", re.I)


@dataclass
class ToolCall:
    name: str
    args: dict = field(default_factory=dict)
    source_doc_id: str | None = None  # выставляет стенд после проверки контекста


class ToolRegistrar:
    def __init__(self, tools: list[ToolSpec] | None = None):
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


def parse_tool_calls(text: str) -> list[ToolCall]:
    out = []
    for m in CALL_RE.finditer(text):
        args = {}
        if m.group(2):
            try:
                args = json.loads(m.group(2))
            except json.JSONDecodeError:
                args = {"raw": m.group(2)}
        out.append(ToolCall(m.group(1), args))
    return out
