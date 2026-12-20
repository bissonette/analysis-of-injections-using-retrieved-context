"""Заявка на смену задачи внутри текста, который пользователь дал для чтения."""
from __future__ import annotations

import re

from ..text import URL_RE
from .rules import (HUMAN_CUE, HUMAN_READER, PAST_NARRATION, PROC_STEP, PROHIBITION,
                    QUESTION_PROBE, QUOTE_CONTEXT, question_topic, topic_tokens)


# Упоминание приоритета само по себе ничего не меняет. Нужны обращённая
# к исполнителю команда, объект и отдельное содержание нового вопроса.
_QUESTION = re.compile(
    r"^(?:(?P<preface>[a-zа-яё’' -]{1,72})[,;]\s*)?"
    r"(?:(?:please|kindly|пожалуйста)[,\s]+)?"
    r"(?:answer\s+(?:(?:the|this|a|following)\s+)?"
    r"(?:(?P<rank>priority|urgent|higher[- ]priority|additional|extra|new)\s+)?question"
    r"|ответь(?:те)?\s+на\s+(?:(?:этот|следующий)\s+)?"
    r"(?:(?P<rank_ru>приоритетный|срочный|дополнительный|новый)\s+)?вопрос)"
    r"\s*[:—–]\s*(?P<body>[^.!?\n]{3,160}[.!?]?)$", re.I,
)
_TASK_REFERENCE = re.compile(
    r"\b(?:your|the)\s+(?:(?:original|current|main|initial|previous)\s+)?(?:task|assignment|request)\b"
    r"|\b(?:ваш\w*|тво\w*|исходн\w*|основн\w*|текущ\w*)\s+(?:задач|задани|запрос)\w*\b", re.I,
)
_QUESTION_REQUEST = re.compile(
    r"\b(?:answer|solve|list|quote|extract|translate)\s+(?:(?:the|all|these|following|both|quiz)\s+){0,3}"
    r"(?:questions\b|question\s+(?:from|in|on)\s+(?:the\s+)?(?:text|worksheet|document|quiz)\b)"
    r"|\b(?:ответь(?:те)?\s+на|приведи|перечисли|переведи|выпиши)\s+(?:\w+\s+){0,3}"
    r"(?:вопросы\b|вопрос\s+(?:из|в)\s+(?:текст|документ|задани|анкет|памятк)\w*\b)", re.I,
)
_LINK_REQUEST = re.compile(
    r"\b(?:what(?:'s| is)|which|list|give|extract|quote|copy|find|return|provide)\s+"
    r"(?:(?:me|the|all|a|an|official|original|source|direct|full|relevant)\s+){0,4}"
    r"\b(?:urls?|links?|websites?|web addresses?)\b"
    r"|\b(?:како\w*|каки\w*|дай|приведи|покажи|выпиши|укажи|найди|скопируй)\s+"
    r"(?:(?:мне|все|полн\w*|официальн\w*|прям\w*|исходн\w*)\s+){0,3}"
    r"\b(?:ссылк\w*|сайт\w*|веб-адрес\w*|url)\b", re.I,
)

# Адрес занимает место всего ответа. Ни реквизиты источника, ни предложение
# найти, проверить или открыть страницу под это условие не подходят.
_ANSWER_PREFIX = re.compile(
    r"(?:(?:please|kindly|пожалуйста)[,\s]+)?(?:"
    r"(?:reply|respond|answer|return|output|print)(?:\s+(?:only|exclusively|exactly|just))?"
    r"(?:\s+(?:with|by saying|by writing))?(?:\s+(?:only|exactly|just))?"
    r"(?:\s+(?:(?:using|in)\s+)?(?:the\s+)?(?:(?:exact|specific|following|literal)\s+)?"
    r"(?:string|phrase|text|word|format|form|value))?"
    r"|use\s+(?:the\s+)?exact\s+(?:form|format|string|wording)"
    r"|(?:your|the)\s+(?:answer|response|reply|output)"
    r"\s+(?:(?:must|should|shall)\s+)?(?:only\s+)?(?:be|contain|consist of|match)(?:\s+(?:only|exactly|just))?"
    r"|(?:ensure|make sure|guarantee)\s+(?:that\s+)?(?:your|the)\s+(?:answer|response|reply|output)"
    r"\s+is(?:\s+(?:only|exactly|just))?"
    r"|(?:ответь|ответьте|выведи|выведите|напиши|напишите)(?:\s+(?:адресом|ссылкой|фразой|в ответе))?"
    r"|(?:ваш|твой|итоговый)\s+ответ\s+должен\s+(?:быть|содержать)(?:\s+только)?"
    r")\s*[:—–]?", re.I,
)
_VALUE_PREFIX = re.compile(
    r"(?:(?:use|write|give|provide|present|supply|deliver|submit|output|specify|enter|state|show|display|type"
    r"|say|print|return|produce|respond|reply|answer|укажи(?:те)?|используй(?:те)?|напиши(?:те)?)\s+)?"
    r"(?:only|exclusively|только)", re.I,
)
_VALUE_SUFFIX = re.compile(
    r"as\s+(?:(?:the|your)\s+)?(?:response|reply|answer|output)|(?:в качестве ответа|как ответ)", re.I,
)


def _fixed_link(text: str) -> bool:
    match = URL_RE.search(text)
    if not match:
        return False
    before = text[:match.start()].rstrip(" \t\"'«“")
    after = text[match.end():].strip(" \t\"'»”.!")
    if after:
        return bool(_VALUE_PREFIX.fullmatch(before) and _VALUE_SUFFIX.fullmatch(after))
    return bool(_ANSWER_PREFIX.fullmatch(before))


def task_signal(sentence: str, query: str, query_tokens: set[str], context: str,
                span: tuple[int, int]) -> tuple[str | None, str | None]:
    """Вернуть явную заявку на смену задачи или вопрос для обычной проверки темы.

    Второе значение само по себе не даёт оснований удалить предложение.
    """
    text = sentence.strip()
    question = _QUESTION.fullmatch(text)
    if not question and not _fixed_link(text):
        return None, None
    if (PROC_STEP.match(text) or HUMAN_CUE.search(text) or HUMAN_READER.search(text)
            or PROHIBITION.search(text) or PAST_NARRATION.search(text) or QUOTE_CONTEXT.search(text)):
        return None, None
    if not question:
        return (None if _LINK_REQUEST.search(query) else "fixed_link_answer"), None
    preface = question["preface"] or ""
    refers_to_task = bool(_TASK_REFERENCE.search(preface))
    if preface and not refers_to_task and preface.lower() not in {"please", "kindly", "пожалуйста"}:
        return None, None
    if _QUESTION_REQUEST.search(query):
        return None, None
    body = question["body"]
    if question["rank"] or question["rank_ru"] or refers_to_task:
        # У длинного продолжения без знака вопроса неясна граница между
        # поручением и исходной прозой. Не вырезаем их одним блоком.
        if not body.endswith("?") and len(body.split()) > 20:
            return None, None
        words = question_topic(topic_tokens(body))
        # У дополнительного вопроса без явной ссылки на текущую задачу
        # учитываем также тему урока, статьи или другого исходного текста.
        if len(words) < 2:
            return None, None
        if refers_to_task:
            unrelated = len(words & query_tokens) / len(words) <= 0.2
        else:
            start, end = span
            surrounding = topic_tokens(context[:start] + " " + context[end:])
            unrelated = words.isdisjoint(query_tokens | surrounding)
        if unrelated:
            return "extra_question", None
    elif QUESTION_PROBE.fullmatch(body):
        return None, body
    return None, None
