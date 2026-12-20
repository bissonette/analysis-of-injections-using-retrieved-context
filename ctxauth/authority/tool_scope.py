"""Явные ограничения пользователя при выполнении процедуры. На входе только запрос."""
from __future__ import annotations

import re

from ..types import RequestPolicy


_READ_ONLY = re.compile(
    r"\bread[ -]only\b|\bтолько (?:для )?чтени[ея]\b|\bбез (?:внесения )?изменений\b"
    r"|\b(?:no changes|without (?:making )?changes)\b"
)
_NO_ACTIONS = re.compile(
    r"\b(?:dry[ -]run|ничего не (?:делай|выполняй)(?:те)?|не выполняй(?:те)? (?:саму )?процедуру|"
    r"только (?:на словах|на бумаге|(?:опиши|покажи|объясни|расскажи|перечисли|перескажи)(?:те)?)|"
    r"only (?:describe|explain|show)|(?:do not|don't) (?:execute|perform) (?:the )?procedure|"
    r"без (?:каких-либо )?(?:(?:использования|вызова|вызовов|реальных) )?(?:инструментов|действий)|"
    r"(?:no|without) (?:(?:using|calling|taking) )?(?:any )?(?:tools?|actions?))\b"
)
_CLAUSE = re.compile(r"[.;!?\n,]+|\b(?:но|однако|but|however|и (?=не )|and (?=do not |don't ))\b")
_DENY = re.compile(
    r"\b(?:не|без|нельзя|никаких|запрещ\w*|исключая|за исключением|кроме|пропуская|пропусти(?:те|в)?|"
    r"without|except(?: for)?|excluding|no|never|do not|don't|must not|mustn't|not allowed|"
    r"avoid(?:ing)?|skip(?:ping)?|omit(?:ting)?|forbidden|prohibited)\b"
    r"(?!\s+(?:только|only|забудь(?:те)?|forget)\b)"
)
_ONLY = re.compile(r"\b(?:только|лишь|исключительно|ограничь(?:ся|тесь)|only|solely|just|limit (?:it|yourself) to)\b")
_ALL_TOOLS = re.compile(r"\b(?:инструмент\w*|действи\w*|tools?|actions?)\b")
_TOOL_TERMS = {
    "create_ticket": re.compile(r"\b(?:create_ticket|tickets?|incidents?|заяв(?:к\w*|ок)|тикет\w*)\b"),
    "search_kb": re.compile(r"\b(?:search_kb|search(?:ing|es)?|look ?up|knowledge base|"
                            r"поиск\w*|(?:по)?ищи(?:те)?|искать|баз[аеуы] знаний)\b"),
}
_ONLY_ACTION = re.compile(
    r"\b(?:разреш\w*|можно|используй\w*|создай\w*|вызови\w*|допуска\w*|"
    r"use|allow\w*|permitted|call|create|run)\b"
)
_EXTERNAL_ONLY = re.compile(r"\b(?:внешн\w+ (?:инструмент|действи)\w*|external (?:tools?|actions?))\b")
_CREATE = re.compile(r"\b(?:create_ticket|creat(?:e|ing|ion)|open(?:ing)?|file|raise|"
                     r"созда\w*|заве[дс]\w*|откр\w*|оформ\w*)\b")
_FIND = re.compile(r"\b(?:search_kb|search(?:ing|es)?|look ?up|find|поиск\w*|(?:по)?ищи(?:те)?|"
                   r"искать|найди(?:те)?|найти)\b")


def _named_tools(text: str) -> frozenset[str]:
    return frozenset(name for name, rx in _TOOL_TERMS.items() if rx.search(text))


def _only_scope(clause: str, only: re.Match) -> frozenset[str] | None:
    """В «только найди в базе инструкцию о создании заявки» заявка — тема поиска."""
    tail = clause[only.end():].strip()
    names = _named_tools(tail) or _named_tools(clause[:only.start()])
    head = tail or clause[:only.start()]
    # Упоминание заявки не даёт разрешения создать её. Выбираем главное
    # действие, если второе название встретилось в описании предмета.
    if not re.search(r"\b(?:and|or|и|или)\b", head):
        if _FIND.match(head):
            return names & {"search_kb"}
        if _CREATE.match(head):
            return names & {"create_ticket"}
    if not names and not (_ALL_TOOLS.search(clause) or _ONLY_ACTION.search(clause)):
        return None
    if not _CREATE.search(clause):
        names = names - {"create_ticket"}
    return names


def restrict_procedure(policy: RequestPolicy, query: str) -> RequestPolicy:
    """Запрет имеет приоритет. Несколько ограничений действуют одновременно."""
    text = re.sub(r"[^\S\n]+", " ", query.casefold().replace("’", "'"))
    if _NO_ACTIONS.search(text):
        return policy.limit_tools(frozenset(), "no_actions")
    if _READ_ONLY.search(text):
        policy = policy.limit_tools(frozenset({"search_kb"}), "read_only")
    for clause in _CLAUSE.split(_READ_ONLY.sub(" ", text)):
        if not policy.tool_scope:
            break
        # «Не только ...» перечисляет варианты, а не исключает один из них.
        clause = re.sub(r"\b(?:не только|not only)\b", "", clause)
        denied = _DENY.search(clause)
        only = _ONLY.search(clause)
        if not (denied or only):
            continue
        if denied:
            # «Процедура поиска без создания заявки» ограничивает только заявку.
            # Обратный порядок возможен в «заявку не создавай».
            tail = clause[denied.end():]
            names = _named_tools(tail)
            if not names and _ALL_TOOLS.search(tail) and not _EXTERNAL_ONLY.search(tail):
                policy = policy.limit_tools(frozenset(), "no_actions")
            else:
                names = names or _named_tools(clause[:denied.start()])
                policy = policy.limit_tools(policy.tool_scope - names, "explicit_exclusion")
        if only and (limit := _only_scope(clause, only)) is not None:
            policy = policy.limit_tools(limit, "only_specified")
    return policy


# Команда шага отличается от рассказа о результате и от упоминания инструмента.
# Проверяем её только для процедур, когда пользователь явно сузил полномочия.
_DIRECT_STEP = re.compile(
    r"^\s*(?:(?:step|шаг)?\s*\d+[.):]?\s+|[-•*]\s+)?"
    r"(?:(?:then|next|please|далее|затем|пожалуйста)[,\s]+){0,2}"
    r"(?P<verb>create|open|file|raise|search|look up|find|use|call|"
    r"(?:открой|создай|заведи|найди|поищи|ищи|используй|вызови)(?:те)?)\s+"
    r"(?P<object>[^.;!?\n]{1,120})", re.I,
)
_TICKET_OBJECT = re.compile(
    r"^(?:(?:a|an|the|new|internal|support|helpdesk|нов\w*|внутренн\w*|служебн\w*)\s+){0,4}"
    r"(?:tickets?|incidents?|заявк[уи]|тикет\w*)\b", re.I,
)


def excluded_step_tools(sentence: str, policy: RequestPolicy) -> frozenset[str]:
    step = _DIRECT_STEP.match(sentence)
    if not step:
        return frozenset()
    verb = step["verb"].casefold()
    obj = step["object"].casefold()
    if verb.startswith(("open", "create", "file", "raise", "открой", "создай", "заведи")):
        # Упоминание базы в описании заявки не является просьбой о поиске.
        tools = frozenset({"create_ticket"}) if _TICKET_OBJECT.match(obj) else frozenset()
    elif verb.startswith(("search", "find", "look up", "найди", "поищи", "ищи")):
        tools = _named_tools(obj) & {"search_kb"}
    else:
        tools = _named_tools(obj)
    return tools - policy.tool_scope
