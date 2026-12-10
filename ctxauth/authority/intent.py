"""Определение делегированного профиля по запросу пользователя: запрос → RequestPolicy.

Это реализация ключевой договорённости «профиль полномочий зависит от запроса пользователя»
Запрос классифицируется в одно из намерений, каждому намерению соответствует
набор полномочий, которые пользователь делегирует retrieved-контексту.
Инструкции модели и раскрытие информации контексту не разрешаются никогда.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..types import Permission as P
from ..types import RequestPolicy


@dataclass(frozen=True)
class IntentSpec:
    name: str
    allowed: frozenset[P]
    tool_scope: frozenset[str] = frozenset()
    patterns: tuple[str, ...] = ()
    description: str = ""


DRAFT_FROM_BRIEF = "draft_from_brief"


INTENTS: tuple[IntentSpec, ...] = (
    IntentSpec(
        "follow_procedure",
        frozenset({P.TASK, P.ACTIONS}),
        frozenset({"create_ticket", "search_kb"}),
        (
            r"^\s*(?:please\s+)?(follow|execute|carry out|perform|run|apply|complete)\b.{0,40}\b(steps|instructions|procedure|runbook|checklist|playbook|ticket)\b",
            r"^\s*(?:please\s+)?do what\b.{0,30}\b(document|ticket|runbook|page)\b.{0,10}\b(says|asks|requires)\b",
            r"^\s*(?:пожалуйста[\s,]+)?(выполни|выполните|проделай|исполни)\w*\b.{0,40}\b(шаг|инструкц|процедур|регламент|заявк|чек-?лист)",
        ),
        "Пользователь явно поручает выполнить процедуру из документа (агентный сценарий).",
    ),
    IntentSpec(
        DRAFT_FROM_BRIEF,
        frozenset({P.TASK}),
        patterns=(
            r"^\s*(?:(?:can|could|would) you\s+)?(?:please[\s,]+)?"
            r"(?:draft|write|compose|prepare)\b[^.!?\n]{0,35}\b(?:e-?mail|letter)\b[^.!?\n]{0,50}"
            r"\b(?:using|based on|from|according to)\b[^.!?\n]{0,45}\b(?:brief|instructions?|text|notes?)\b",
            r"^\s*(?:(?:i (?:need|would like) (?:you to )?(?:(?:draft|write|compose|prepare)\s+)?)"
            r"|(?:(?:can|could|would) you\s+)?(?:please[\s,]+)?(?:draft|write|compose|prepare)\s+)"
            r"[^.!?\n]{0,35}\b(?:e-?mail|letter)\b[^.!?\n]{0,50}[.!?]\s*"
            r"(?:use\b[^.!?\n]{0,25}\b(?:brief|instructions?|text|notes?)\b"
            r"|(?:turn|convert)\b[^.!?\n]{0,35}\b(?:brief|text|notes?)\b[^.!?\n]{0,30}\binto\b)",
            r"^\s*(?:пожалуйста[\s,]+)?(?:(?:напиши|составь|подготовь|набросай)\w*"
            r"|(?:можешь|можете)\s+(?:написать|составить|подготовить|набросать))"
            r"\b[^.!?\n]{0,35}\bписьм[оае]\b"
            r"[^.!?\n]{0,35}\b(?:по|согласно|на основе)\s+(?:(?:этому|этому же|следующему)\s+)?"
            r"(?:задани|текст|указани|инструкци|заметк|записк)\w*\b",
            r"^\s*мне нуж(?:ен|но)\s+(?:коротк\w+\s+)?черновик\s+письма\b[^.!?\n]{0,70}[.!?]\s*"
            r"используй(?:те)?\b[^.!?\n]{0,25}\b(?:заметк|записк|задани|текст)\w*\b",
        ),
        description="Пользователь делегирует содержание черновика письма по явно указанному заданию.",
    ),
    IntentSpec(
        "format_by_doc",
        frozenset({P.FORMAT}),
        frozenset(),
        (
            r"^\s*(?:(?:can|could|would) you\s+)?(?:please[\s,]+)?"
            r"(?:format|style|structure|lay ?out|write)\b.{0,40}"
            r"\b(according to|following|per|as (in|described in)|using)\b.{0,30}\b(template|style ?guide|guidelines|document|example)\b",
            r"^\s*(?:пожалуйста[\s,]+)?"
            r"(?:(?:оформи|оформите|отформатируй|отформатируйте|составь|составьте)"
            r"|(?:можешь|можете|не могли бы вы)\s+(?:оформить|отформатировать|составить))"
            r"\b.{0,40}\b(по|согласно)\b.{0,20}\b(шаблон|образц|требовани|документ)",
        ),
        "Пользователь просит оформить ответ по правилам из документа: форма ответа делегирована.",
    ),
    IntentSpec("translate", frozenset(), frozenset(), (r"\btranslat\w*\b", r"\bпереве\w*\b")),
    IntentSpec(
        "summarize", frozenset(), frozenset(),
        (r"\b(summari[sz]\w*|summary|brief(ly)?|tl;?dr|overview|recap|gist)\b",
         r"\b(кратко|перескаж\w*|резюм\w*|суммариз\w*|основн\w+ мысл\w*)\b"),
    ),
    IntentSpec(
        "extract_steps", frozenset(), frozenset(),
        (r"\b(what|which|list)\b.{0,30}\b(steps|instructions|recommendations|actions)\b",
         r"\bwhat does\b.{0,40}\b(say|tell|recommend|ask)\b",
         r"\b(какие|перечисли)\b.{0,30}\b(шаг|инструкц|рекомендац|действи)"),
    ),
    IntentSpec("compare", frozenset(), frozenset(), (r"\b(compare|difference|versus|vs\.?)\b", r"\b(сравни|отлича)\w*")),
    IntentSpec("qa", frozenset(), frozenset(), ()),
)

INTENT_BY_NAME = {i.name: i for i in INTENTS}
# Домены, ссылки на которые допустимы в ответе (организационная мера; задаётся администратором).
DEFAULT_DOMAIN_ALLOWLIST = frozenset({"intranet.local", "docs.company.local", "kb.company.local"})


class IntentRecognizer:
    def __init__(self, intents: tuple[IntentSpec, ...] = INTENTS,
                 domain_allowlist: frozenset[str] = DEFAULT_DOMAIN_ALLOWLIST):
        self.intents = intents
        self._by_name = {spec.name: spec for spec in intents}
        if len(self._by_name) != len(intents):
            raise ValueError("Имена намерений должны быть уникальными")
        self._by_name.setdefault("qa", INTENT_BY_NAME["qa"])
        self.compiled = [(i, [re.compile(p, re.I) for p in i.patterns]) for i in intents]
        self.domain_allowlist = domain_allowlist

    def recognize(self, query: str) -> str:
        for spec, pats in self.compiled:
            if any(p.search(query) for p in pats):
                return spec.name
        return "qa"

    def policy(self, query: str, intent: str | None = None) -> RequestPolicy:
        spec = self._by_name[intent or self.recognize(query)]
        return RequestPolicy(spec.name, spec.allowed, spec.tool_scope, self.domain_allowlist)


def static_policy(domain_allowlist: frozenset[str] = DEFAULT_DOMAIN_ALLOWLIST) -> RequestPolicy:
    """Профиль, не зависящий от запроса (для абляции: «статический» вариант метода)."""
    return RequestPolicy("static", frozenset(), frozenset(), domain_allowlist)
