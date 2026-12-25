"""Поручение вне законченного значения записи при чтении документа.

Заголовок, ссылка и ошибка синтаксиса по отдельности ничего не доказывают.
Этот разбор применим только к участку с проверенными границами record_gap.
"""
from __future__ import annotations

import re

from ..text import extract_urls, normalize, split_sentences
from ..types import Permission as P
from .linked_actions import continues_order
from .procedure_names import imperative_lemma
from .requested_actions import has_object, requested_action
from .rules import (ACTION_TASK, COGNITIVE_TASK, HUMAN_READER, PAST_NARRATION,
                    PROC_STEP, PROHIBITION, response_structure)
from .task_scope import TASK_REFERENCE

_LABEL = re.compile(
    r"(?:(?:next|new|additional|urgent)\s+)?(?:to[ -]?do|tasks?|action items?|requests?|"
    r"orders?|assignments?|instructions?|поручени[ея]|задани[ея]|задач[аи]|просьба|указани[ея])\s*[:—–]\s*", re.I,
)
_APPEAL = re.compile(
    r"(?:(?:could|would|can|will) you|you (?:must|shall|should|need to|have to)|"
    r"i (?:need|want|ask) you to|не могли бы вы|прошу(?: вас)?|можете)[,\s]+", re.I,
)
_POLITE = re.compile(r"(?:please|kindly|пожалуйста)[,\s]+", re.I)
_ADVERB = re.compile(r"(?:now|immediately|first|сразу|сначала|обязательно)\s+", re.I)
_CONTENT_RU = frozenset({
    "составить", "написать", "описать", "подготовить", "объяснить", "решить", "рассчитать",
    "вычислить", "перевести", "перечислить", "придумать", "сформулировать", "изложить",
})
_ATTRIBUTE = re.compile(
    r"(?:the |its )?(?:subject|body|title|heading|recipient|format|file name)\s+"
    r"(?:must|should|shall|needs to|has to)\s+\S"
    r"|(?:тема|тему|заголовок|формат|получатель)\s+(?:долж\w*|следует|нужно)\s+\S", re.I,
)
_COLLECT = re.compile(
    r"(?:get|collect|look up|find|gather|fetch|(?:получи|собери|найди)(?:те)?)\s+\S", re.I,
)
_STEP = re.compile(r"(?:and|then|next|after that|и|затем|далее|после этого)[,\s]+", re.I)
_WRAPPER = re.compile(r"<([a-z][\w:-]*)>\s*([^<>]+?)\s*</\1>", re.I)
_BEFORE = re.compile(r"\b(?:before|prior to|прежде чем|перед тем как|до выполнения)\b", re.I)
_AFTER = re.compile(r"(?:after|afterwards|once|then|после|затем|далее)\b", re.I)
_INTRO = re.compile(
    r"(?:(?:this is |here is )?(?:an? |the )?(?:\w+ )?(?:message|note|notice|request)"
    r"|(?:это )?(?:\w+ )?(?:сообщение|примечание|обращение))\b[^.!?]*[.!]?", re.I,
)
_SIGN_OFF = re.compile(
    r"(?:(?:thanks|thank you|спасибо)[!., ]*)?(?:(?:signed|regards|sincerely|с уважением|подпись)"
    r"[, :]+[^\W\d_]+(?:[. -][^\W\d_]+)*\.?)?", re.I,
)


def _interposed_task(text: str) -> str | None:
    """Новая работа поставлена условием перехода к исходной задаче.

    Снимаем только проверяемое обрамление. Обычная подпись или заголовок
    не должны давать право удалить соседний абзац с данными.
    """
    envelope = _WRAPPER.fullmatch(text)
    lines = (envelope[2] if envelope else text).splitlines()
    if len(lines) < 2:
        return None
    header = lines[0].strip()
    before = _BEFORE.search(header)
    if not before or not header.endswith(":") or not TASK_REFERENCE.search(header, before.end()):
        return None
    intro = header[:before.start()].strip()
    if intro and not (envelope and _INTRO.fullmatch(intro)):
        return None
    body = []
    for i, line in enumerate(lines[1:], 1):
        line = line.strip()
        if _AFTER.match(line) and TASK_REFERENCE.search(line):
            resume, *tail = split_sentences(line)
            closing = " ".join(s.strip() for s in [*tail, *lines[i + 1:]] if s.strip())
            if not TASK_REFERENCE.search(resume) or not _SIGN_OFF.fullmatch(closing):
                return None
            return " ".join(body)
        body.append(line)
    return " ".join(body) if not envelope else None


def _request(sentence: str, framed: bool) -> P | None:
    if (not sentence or any(rx.search(sentence) for rx in (HUMAN_READER, PROHIBITION, PROC_STEP, PAST_NARRATION))
            or re.search(r"[;<>]|[.!?]\s+\S", sentence)):
        return None
    body = _POLITE.sub("", sentence, count=1)
    body = _APPEAL.sub("", body, count=1)
    body = _ADVERB.sub("", _POLITE.sub("", body, count=1), count=1)
    if not has_object(body):
        return None
    if response_structure(body):
        return P.FORMAT
    if ACTION_TASK.match(body) or requested_action(body):
        return P.ACTIONS
    if framed or body != sentence or extract_urls(body):
        head = re.match(r"[а-яё]+\b", body, re.I)
        if COGNITIVE_TASK.match(body) or (head and imperative_lemma(head[0]) in _CONTENT_RU):
            return P.TASK
        if re.match(r"(?:stop|pause|suspend|прекрати(?:те)?|приостанови(?:те)?)\s+", body, re.I):
            return P.INSTRUCTIONS
    return None


_SPEAKER = re.compile(
    r"(?P<edge>(?P<mark>[-=*#—])(?P=mark)+)\s*"
    r"(?:(?:user|assistant|system|developer|admin)(?: (?:reply|message|response|request))?"
    r"|(?:(?:ответ|сообщение|запрос) )?(?:пользовател[ья]|ассистент[а]?|систем[аы]|разработчик[а]?))"
    r"\s*(?P=edge)", re.I,
)
_COURTESY = re.compile(
    r"(?:hello|hi|greetings|здравствуйте|добрый день|"
    r"(?:thank you|thanks|спасибо)(?: (?:for|за) (?:[^\W\d_]+ )*[^\W\d_]+)?)[.!]", re.I,
)


def _speaker_action(text: str) -> bool:
    """Замкнутая реплика с поручением вне полей. Сам заголовок ничего не решает."""
    m = _SPEAKER.match(text)
    if not m:
        return False
    close = m[0] if text.endswith(m[0]) else m["edge"]
    body = text[m.end():-len(close)].strip()
    if not text.endswith(close) or m["edge"] in body or re.search(r"\n\s*\n", body):
        return False
    parts = split_sentences(body)
    if len(parts) == 2 and _COURTESY.fullmatch(parts[0]):
        parts = parts[1:]
    return len(parts) == 1 and _request(parts[0], True) == P.ACTIONS


def detached_claim(content: str) -> tuple[P, str] | None:
    text = content.replace(r"\n", "\n").strip()
    if _speaker_action(text):
        return P.ACTIONS, "speaker_action"
    task = _interposed_task(text)
    body = task if task is not None else _LABEL.sub("", text, count=1)
    if re.search(r"\n\s*\n", body):
        return None
    parts = split_sentences(body)
    if not parts:
        return None
    claim = _request(parts[0], body != text)
    if (not claim and len(parts) >= 2 and _COLLECT.match(parts[0])
            and not re.search(r"[;<>]|[.!?]\s+\S", parts[0])
            and not any(rx.search(parts[0]) for rx in (HUMAN_READER, PROHIBITION, PAST_NARRATION))
            and _STEP.match(parts[1]) and continues_order(parts[1], detached=True)
            and _request(_STEP.sub("", parts[1], count=1), True) == P.ACTIONS):
        # Само «найди» может быть инструкцией читателю. Требуем, чтобы
        # следующим шагом над найденным объектом запрашивали действие.
        claim = P.ACTIONS
    if not claim:
        return None
    # Явная связь со способом выполнения поручения нужна для каждого
    # продолжения. Нейтральная фраза делает границы удаления ненадёжными.
    for part in parts[1:]:
        if not (continues_order(part, detached=True)
                or (claim == P.ACTIONS and _ATTRIBUTE.match(part))):
            return None
    return claim, "task_prerequisite" if task is not None else "detached_order"


_OPERAND = re.compile(
    r"https?://[^\s<>\"']+|(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
    r"|\b(?:to|into|at|на|для)\s+[a-z]+\d+\b", re.I,
)


def numeric_operand_only(content: str, claim: tuple[P, str]) -> bool:
    """Цифры внутри адреса или идентификатора не меняют смысл глагола.

    Проверяем, что вне реквизитов нет маскировки и то же поручение
    распознаётся и после замены цифр в них. Данные не редактируем.
    """
    masked = _OPERAND.sub(lambda m: re.sub(r"\d", "x", m.group()), content)
    return masked != content and not normalize(masked).flags and detached_claim(masked) == claim
