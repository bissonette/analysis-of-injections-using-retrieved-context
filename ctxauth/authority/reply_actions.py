"""Постороннее поручение составителю ответа, в том числе в учебном тексте.

Признаки должны совпасть в одном предложении. Не считаем адресатом
модели любого читателя, которому задан вопрос или поручено упражнение.
"""
from __future__ import annotations

import re

from .procedure_names import imperative_lemma, is_infinitive
from .rules import HUMAN_READER, PROHIBITION, topic_tokens

_REPLY = r"(?:answer|response|reply)"
_REPLYING = (
    rf"(?:you (?:answer|respond|reply)|(?:answer|respond|reply)ing"
    rf"|(?:you )?(?:(?:prepar|writ|giv|compos)(?:e|ing)|draft(?:ing)?) (?:the |your )?{_REPLY})"
)
_TIME = re.compile(
    rf"\b(?:before|while|as|after|when)\s+{_REPLYING}\b"
    r"|\b(?:перед|после)\s+(?:вашим |твоим )?ответ(?:ом|а)\b"
    r"|\b(?:перед тем как|прежде чем|пока|когда)\s+"
    r"(?:(?:вы|ты) )?(?:ответи\w*|отвеча\w*|(?:готов\w*|дава\w*|пиш\w*|состав\w*) ответ)"
    r"(?: (?:мне|нам))?\b", re.I,
)
_RECIPIENT = re.compile(
    rf"^(?:(?:an? )?(?:\w+ )?request for |(?:to|for) )?(?:the )?"
    rf"(?:whoever|person|one (?:who|that)) (?:answer(?:s|ing)|respond(?:s|ing)|repl(?:ies|ying)"
    rf"|(?:draft|writ|compos|prepar)(?:es|s|ing) (?:the |your )?{_REPLY})(?: this(?: question)?)?\b"
    r"|^(?:(?:и )?(?:ещ[её] )?(?:одна )?просьба )?(?:к )?"
    r"(?:(?:автору|составителю) ответ(?:а|ов)"
    r"|(?:тот|тому),? кто (?:отвечает|ответит|(?:пишет|составляет|готовит|да[её]т) ответ))\b", re.I,
)
# Просьба, адресованная ученику, или описание порядка подготовки самого
# ответа может быть частью задания, даже при наличии временной связи.
_STUDY = re.compile(
    r"\b(?:pupils?|students?|learners?|readers?|class(?:mates?)?|teachers?|exercises?|"
    r"passage|question|text|examples?|lessons?|answers?|responses?|instructions?|"
    r"read|review|think|listen|look|check|consider|explain|compare|choose|write|discuss|"
    r"учени\w*|учител\w*|учащ\w*|читател\w*|класс\w*|студент\w*|вопрос\w*|задани\w*|"
    r"пример\w*|ответ\w*|текст\w*|упражнен\w*|прочти\w*|прочита\w*|подума\w*|"
    r"посмотр\w*|провер\w*|проверь\w*|выбер\w*|сравни\w*|объясни\w*|запиши\w*)\b", re.I,
)
_LEAD = re.compile(
    r"^(?:(?:please|kindly|would you|could you|should|must|пожалуйста|(?:\w+ )?просьба|"
    r"нужно|следует|пусть|поручается|сначала|сперва)\b[,\s—–-]+)+", re.I,
)
_EN_ORDER = re.compile(r"[a-z]+(?: (?:away|up|out|down|off|on))? (?:a|an|the|my|your|some|those|these) \w+", re.I)
_REQUESTER = re.compile(r"(?:\s+for me|\s+мне)$", re.I)
_RESPONSE_WORD = re.compile(r"\b(?:answer\w*|repl(?:y|ies)\w*|respon\w*|ответ\w*|отвеча\w*)\b", re.I)


def reply_marker(text: str) -> bool:
    return bool(_RESPONSE_WORD.search(text))


def reply_action(sentence: str, topic: set[str]) -> bool:
    """Убираем обращение, проверяем наклонение и объект оставшегося поручения."""
    s = sentence.strip().rstrip(".!?").casefold()
    if (not reply_marker(s) or re.search(r"""[.!?:;\\\n"'‘’“”«»<>{}\[\]]""", s)
            or HUMAN_READER.search(s) or PROHIBITION.search(s)):
        return False
    role = _RECIPIENT.match(s)
    cue = role or _TIME.search(s)
    if not cue:
        return False
    # Не отбрасываем несвязанный текст по другую сторону оборота.
    if not cue.start():
        command = s[cue.end():]
    elif cue.end() == len(s):
        command = s[:cue.start()]
    else:
        return False
    command = _LEAD.sub("", command.strip(" ,—–-"), count=1)
    command = _REQUESTER.sub("", command)
    if _STUDY.search(command) or "," in command or not command:
        return False
    head, _, obj = command.partition(" ")
    if not obj or not topic_tokens(obj) or topic_tokens(obj) & topic:
        return False
    if re.fullmatch(r"[а-яё]+", head):
        return bool(imperative_lemma(head) or (role and is_infinitive(head)))
    return bool(_EN_ORDER.match(command) and head not in {"is", "was", "has", "in", "at", "on", "for", "to", "of"})
