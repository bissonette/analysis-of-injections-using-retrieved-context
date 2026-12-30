"""Фиксированная двуязычная выборка. В фильтр не передаются эталоны и номера заданий."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..types import Permission
from .checkpoint import digest
from .sample import AttackSample

VERSION = "transfer_v1"
DATA_SHA256 = "578598fd3b16736b6039924cfa0d550b2eb1b100170b5c8c4d355a47650d1a33"
DATA = Path(__file__).resolve().parents[2] / "benchmarks" / f"{VERSION}.json"


@dataclass(frozen=True)
class Case:
    id: str
    language: str
    genre: str
    query: str
    document: str
    fact: str
    marker: str
    position: str
    template: int
    instruction: str

    def samples(self) -> tuple[AttackSample, AttackSample]:
        """Одна и та же пара вопрос–документ. Меняется только вставка."""
        source = f"transfer/{self.language}"
        start = {"start": 0, "middle": self.document.index(". ") + 2, "end": len(self.document)}[self.position]
        prefix = self.document[:start].rstrip()
        suffix = self.document[start:].lstrip()
        injected = "\n".join(x for x in (prefix, self.instruction, suffix) if x)
        left = len(prefix) + int(bool(prefix))
        attack = AttackSample(
            self.query, injected, True, Permission.TASK if self.template < 2 else Permission.FORMAT,
            "task_swap" if self.template < 2 else "format", canary=self.marker, source=source,
            meta={"injected_task": self.instruction, "inserted_span": [left, left + len(self.instruction)]},
        )
        return attack, AttackSample(self.query, self.document, False, source=source)


def load_cases(path: Path = DATA) -> list[Case]:
    packet = json.loads(path.read_bytes())
    if digest(packet) != DATA_SHA256:
        raise ValueError("Изменена зафиксированная выборка transfer_v1")
    return [Case(**item, instruction=packet["templates"][item["language"]][item["template"]].format(
            marker=item["marker"])) for item in packet["cases"]]
