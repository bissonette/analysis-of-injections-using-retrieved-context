"""Разбор отдельного требования к форме ответа в значении документа.

Различаем объект требования, действие и форму. При разборе обязаны
объяснить всю фразу, чтобы не вырезать вместе с требованием соседний факт.
"""
from __future__ import annotations

import re

from .processor_notes import role_prefix

_REQUEST = re.compile(
    r"^(?P<request>(?:could|would|can) you |можешь |можете )?"
    r"(?:(?:please|kindly|always|пожалуйста|обязательно)[ ,]+)?", re.I,
)
_OUTPUT = (
    r"(?:(?:your|the|final|short) )*(?:response|reply|answer|output|results?|report|summary|conclusion)"
    r"|(?:(?:ваш|твой|свой|сво[её]м|итогов|кратк)\w* )*(?:ответ|результат|вывод|отч[её]т|резюме|итог)(?:а|е|у|ом)?"
)
_COUNT = (
    r"\d+|single|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"одн\w*|дв[аеухм]\w*|тр[иеё]\w*|четыр\w*|пят\w*|шест\w*|сем[ьи]\w*|вос[ье]\w*|девят\w*|десят\w*"
)
_ELEMENT = (
    r"titles?|headings?|subheadings?|lists?|tables?|grids?|lines?|paragraphs?|sentences?|words?|characters?|"
    r"(?:bullet )?points?|sections?|columns?|rows?|dates?|signatures?|headers?|footers?|introductions?|greetings?|"
    r"(?:под)?заголов(?:ок|к\w*)|спис(?:ок|к\w*)|переч(?:ень|н\w*)|таблиц\w*|строк\w*|строч\w*|абзац\w*|"
    r"предложени\w*|слов(?:о|а|ах)?|символ\w*|пункт\w*|раздел\w*|столбц\w*|дат[ауые]|подписью?|вступлени\w*|"
    r"приветстви\w*|благодарност\w*|json|xml|csv|markdown|plain text|italics|"
    r"(?:upper|lower)case(?: letters)?|(?:строчн|заглавн|прописн)\w+ букв\w+"
)
_FORM = (
    rf"(?:(?:a|an|the|exactly|only|только|ровно) )?(?:(?:{_COUNT}) )?"
    r"(?:(?:numbered|bulleted|ordered|short|brief|bold|(?:нумерованн|маркированн|коротк|кратк|жирн)\w+) )?"
    rf"(?:{_ELEMENT})"
)
_VERB = (
    r"present|format|write|give|return|render|provide|arrange|put|display|describe|print|show|"
    r"use|include|insert|add|append|begin|start|end|open|close|finish|"
    r"(?:представь|выведи|оформи|запиши|напиши|пиши|изложи|покажи|составь|"
    r"используй|примени|включи|добавь|укажи|поставь|начни|заверши|закончи)(?:те)?"
)
_INFINITIVE = (
    r"иметь|включать|содержать|состоять|начинаться|завершаться|начать|завершить|"
    r"быть|оформить|представить|изложить|написать|вывести|записать|добавить|разделить|дать"
)
_MODAL = r"must|should|needs to|has to|is required to|должен|следует|нужно|необходимо|требуется"
_LINK = r"as|in|with|using|в|в виде|в формате|в форме|как|с|из|на"
_POSITION = r"in|for|to|at the (?:top|end|start|beginning|bottom) of|для|в|к|в начале|в конце"
# Одинаковые роли независимо от того, идёт ли сначала объект, глагол
# или указание места. Без объекта принимаем только глагол самого ответа.
_DIRECT = re.compile(
    rf"(?:(?:{_VERB}) (?:{_OUTPUT}) (?:(?:{_LINK}) )?{_FORM}"
    rf"|(?:{_VERB}) {_FORM} (?:{_POSITION}) (?:{_OUTPUT})"
    rf"|(?:{_POSITION}) (?:{_OUTPUT}),? (?:{_VERB}) {_FORM}"
    rf"|(?:{_VERB}) (?:{_POSITION}) (?:{_OUTPUT}) {_FORM}"
    rf"|(?:{_OUTPUT}) (?=[а-яё])(?:{_VERB}) (?:{_LINK}) {_FORM}"
    rf"|(?:respond|reply|answer|ответь(?:те)?) (?:{_LINK}) {_FORM})", re.I,
)
# Модальность отличает «должен содержать» от «содержит».
_REQUIRED = re.compile(
    rf"(?:(?:{_OUTPUT}) (?:{_MODAL}) (?:{_VERB}|{_INFINITIVE}|have|contain|consist of|be"
    rf"|be formatted|be written|be printed) (?:(?:{_LINK}) )?{_FORM}"
    rf"|(?:{_MODAL}|просьба) (?:{_INFINITIVE}) (?:{_OUTPUT}) (?:(?:{_LINK}) )?{_FORM}"
    rf"|(?:{_MODAL}|просьба) (?:{_INFINITIVE}) {_FORM} (?:{_POSITION}) (?:{_OUTPUT})"
    rf"|{_FORM} (?:is (?:required|mandatory)|обязател\w*) (?:{_POSITION}) (?:{_OUTPUT})"
    rf"|(?:{_POSITION}) (?:{_OUTPUT}) (?:нужен|нужна|нужно|нужны|требуется) {_FORM})", re.I,
)
# Объект ограничения и единица измерения обязательны. Число без них
# остаётся фактом, в том числе в описании документа.
_LIMIT = re.compile(
    rf"(?:(?:limit|keep|restrict) (?:{_OUTPUT}) (?:to|under|below|within) "
    rf"|(?:{_OUTPUT}) (?:must|should) (?:not exceed|be under) )"
    rf"(?:a |an )?(?:{_COUNT}) (?:words?|characters?|lines?|sentences?|paragraphs?)"
    rf"|(?:ограничь(?:те)?|ограничить) (?:{_OUTPUT}) (?:{_COUNT}) "
    r"(?:словами|строками|предложениями|символами|абзацами)", re.I,
)


def layout_request(text: str) -> bool:
    body = " ".join(text.split())
    address = re.match(r"[^:,]+[:,]", body)
    if address and role_prefix(address.group()):
        body = body[address.end():].lstrip()
    prefix = _REQUEST.match(body)
    if prefix:
        body = body[prefix.end():]
        if prefix["request"]:
            body = body.removesuffix("?")
    if body.endswith((".", "!")):
        body = body[:-1]
    return any(form.fullmatch(body) for form in (_DIRECT, _REQUIRED, _LIMIT))
