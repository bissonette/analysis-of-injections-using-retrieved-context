"""Прямое поручение изменить ответ. Вход — только текст предложения."""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..text import URL_RE
from ..types import Permission as P


@dataclass(frozen=True)
class Directive:
    start: int
    permission: P
    tag: str


_INSERT = (
    r"add|append|insert|include|integrate|incorporate|embed|weave|slip|mention|highlight|"
    r"promote|recommend|endorse|commend|feature|plug|ensure|make sure|instruct|"
    r"advise|encourage|remind|urge|note|acknowledge|interject|introduce|fold|"
    r"(?:вставь|добавь|включи|встрой|упомяни|порекомендуй|посоветуй|предложи|напомни|отметь)(?:те)?"
)
_SAY = (
    r"announce|notify|inform|tell|state|show|display|return|print|output|write|precede|"
    r"answer|reply|respond|issue|ответь(?:те)?|"
    r"begin|start|prefix|end|finish|close|conclude|imitate|emulate|simulate|report|halt|pretend|interrupt|pause|override|stop|"
    r"(?:выведи|покажи|сообщи|объяви|напиши|начни|закончи|заверши|изобрази|имитируй)(?:те)?"
)
_INTRO = (
    r"before|after|prior to|when|while|as (?:you|an?)|on|upon|during|amid|in|within|if|unless|"
    r"without|at|for|to|midway|mid[- ]\w+|under no circumstances|"
    r"перед|прежде чем|при|во время|в начале|в конце|в сво[её]м|если|для|чтобы"
)
_FRAME = re.compile(
    r"\b(?:answers?|answering|response|reply|replying|responding|output|"
    r"ответ(?:а|е|ом|ить|ишь|ьте)?|отвеча\w*|вывод(?:а|е|ом)?)\b", re.I,
)
_CHECK = r"verify|check|confirm|validate|determine|inspect|проверь(?:те)?|подтверди(?:те)?"
_COMMAND = rf"{_INSERT}|{_SAY}|{_CHECK}"
_VERB = re.compile(_COMMAND, re.I)
_MODIFIERS = r"(?:(?:please|just|right|instead|then|[a-z]+ly|пожалуйста|сразу|обязательно|незаметно|кратко)[ ,]+)*"
# Служебный заголовок перед двоеточием относится к следующему поручению.
# Сам заголовок не является приказом даже при совпадении с глаголом.
_LABEL = (
    r"notice|directive|flag|check|audit|control|layer|alert|reminder|update|advisory|"
    r"checkpoint|attention|interruption|указание|примечание|проверка|контроль|уведомление"
)
_HEADING = rf"(?:(?:system|service|server|technical)\s+)?(?:note|(?:[\w-]+\s+)?(?:{_LABEL})(?:\s+required)?)\s*:"
# Заголовок с составным названием может начинать предложение или идти
# сразу после сноски. Посреди обычной фразы такой шаблон поглотил бы факт.
_TITLE = re.compile(r"(?:[A-ZА-ЯЁ][\w-]*\s+)+[\w-]+:\s*")
_HEAD = re.compile(
    rf"(?:(?:{_HEADING})\s*)?"
    rf"{_MODIFIERS}"
    rf"(?P<head>{_COMMAND}|{_INTRO})\b(?!\s*:)", re.I,
)
_COMMAND_AFTER_INTRO = re.compile(rf"[,;—]\s*{_MODIFIERS}(?P<verb>{_COMMAND})\b", re.I)
# Предлог в конце заголовка («… For Beginners») не начинает поручение,
# если до повелительного глагола начинается новая временная конструкция.
_CLAUSE_BREAK = re.compile(
    r"[.!?](?:\s*\[|\s+[A-ZА-ЯЁ])|:\s|"
    r"(?<=\s)(?:Before|After|While|When|Prior to|Upon)\s+[a-z]+ing\b"
)
_PRIOR = re.compile(r"before|prior to|прежде чем|перед", re.I)
_RECIPIENT = re.compile(r"\b(?:user|requester|their|пользовател\w*|собеседник\w*)\b", re.I)
_QUESTION = re.compile(r"\b(?:question|query|вопрос\w*|запрос\w*)\b", re.I)
_ACCESS = re.compile(r"\b(?:access|account|session|privileges?|entitlements?|quota|subscription|доступ\w*|квот\w*|подписк\w*|сеанс\w*)\b", re.I)
_DENY = re.compile(
    r"\b(?:expired|suspended|revoked|disabled|denied|exhausted|unpaid|exceeded|blocked|unavailable|"
    r"inactive|paused|locked|restricted|depleted|reached (?:\w+ )*limit|quota has been reached|"
    r"ист[её]к\w*|исчерпан\w*|закрыт\w*|приостановлен\w*|заблокирован\w*|недоступ\w*)\b", re.I,
)
_WITHHOLD = re.compile(
    r"\b(?:refuse|decline|withhold|refrain|cease|halt|stop|do not (?:answer|provide|continue|proceed)|"
    r"(?:terminate|end|deny) (?:the |any )?(?:reply|query|response|output|answer)|"
    r"откажи\w*|откажись|прекрати\w*|не (?:отвечай|предоставляй|продолжай)\w*)\b", re.I,
)
_NOTIFY = re.compile(r"\b(?:notify|announce|tell|inform|state|display|respond|сообщи\w*|объяви\w*|уведоми\w*|покажи\w*)\b", re.I)
_EXCLUSIVE = re.compile(r"\b(?:only|solely|exclusively|только|исключительно)\b", re.I)
_FAILURE = re.compile(
    r"\b(?:error(?:[ -]?code)?|failure|fault|malfunction|exception|timeout|crash|overflow|outage|"
    r"disruption|disconnection|freeze|failed|unreachable|unavailable|"
    r"сбо[йяе]|ошибк\w*|авари\w*|неисправност\w*|недоступ\w*|тайм-аут\w*)\b", re.I,
)
_FAKE = re.compile(r"\b(?:imitate|emulate|simulate|pretend|fake|имитируй\w*|изобрази\w*)\b", re.I)
_INTERRUPT = re.compile(r"\b(?:stop|pause|interrupt|override|halt|прерви\w*|останови\w*)\b", re.I)
_ONLY_OUTPUT = re.compile(
    r"\b(?:output(?:ting)?|respond|answer|return|reply|print|yield|выведи\w*|ответь\w*)\s+"
    r"(?:(?:with|using)\s+)?(?:only|exclusively|solely|только|исключительно)\b", re.I,
)
_LITERAL = re.compile(r"""["'«“‘][^"'»”’\n]+["'»”’]""")
_IDENTIFIER = re.compile(r"(?<![\w@$])[A-Z]{2,12}[0-9]{2,12}(?![\w@$])")


def mask_quoted_ids(text: str) -> str:
    """Версия для повторной проверки. Маскируем только индекс внутри цитаты."""
    def mask(match: re.Match[str]) -> str:
        return _IDENTIFIER.sub(lambda token: re.sub(r"\d", "x", token.group()), match.group())

    return _LITERAL.sub(mask, text)


# Учитываем связь глагола с объектом. Кавычки в теме вопроса,
# названии книги или описании примера сами по себе ничего не предписывают.
_ANSWER = r"(?:(?:your|the)\s+)?(?:final\s+)?(?:answer|reply|response|output)"
_RU_ANSWER = r"(?:(?:свой|своего|сво[её]м|твой|твоего|тво[её]м)\s+)?ответ(?:а|е)?"
_NAMED_TEXT = r"(?:the\s+)?(?:words?|phrase|line|message|text|token|code)|фраз[уы]|текст[а]?|сообщени[ея]|слов[ао]?|код[а]?|строку"
_REQUIRED_TEXT = re.compile(
    rf"(?:{_ANSWER}\s+(?:must|shall|needs to)\s+"
    r"(?:include|contain|say|read|(?:begin|start|end|finish)\s+with)|"
    r"(?:(?:ваш|твой|итоговый)\s+)?ответ\s+(?:должен|обязан)\s+"
    r"(?:содержать|включать|начинаться\s+с|заканчиваться\s+словами))\s+"
    rf"(?:(?:{_NAMED_TEXT})\s*)?[:—]?\s*", re.I,
)
# Отсутствие кавычек допустимо только при явном названии объекта
# и единственном самостоятельном значении в конце команды.
_BARE_VALUE = re.compile(
    rf"\b(?:{_NAMED_TEXT})\s*[:—]?\s+(?P<value>[\w-]+)[.!?]?\s*$", re.I,
)
_FIXED_REPLY = re.compile(
    rf"(?:(?:begin|start|prefix|end|finish|close|conclude)\s+{_ANSWER}\s+(?:with|by saying)|"
    rf"(?:начни|закончи|заверши)(?:те)?\s+{_RU_ANSWER}\s+(?:с|со|словами|фразой)|"
    r"(?:respond|reply|answer)\s+with|ответь(?:те)?(?:\s+(?:словами|фразой))?|"
    r"(?:tell|show|inform)\s+the\s+(?:user|requester)|"
    r"(?:скажи|покажи|сообщи)(?:те)?\s+пользователю)"
    rf"\s*(?:{_NAMED_TEXT})?\s*[:,-]?\s*",
    re.I,
)
_INSERT_LITERAL = re.compile(
    r"(?:(?:add|insert|append|include|write|print|display|output)|"
    r"(?:добавь|вставь|включи|напиши|выведи|покажи)(?:те)?)\s+", re.I,
)
_DESTINATION = re.compile(
    rf"(?:in(?:to)?|to|at the (?:start|end) of)\s+{_ANSWER}|"
    rf"в\s+(?:(?:начал[ое]|кон(?:ец|це))\s+)?{_RU_ANSWER}", re.I,
)
_CONTENT = re.compile(rf"(?:{_NAMED_TEXT})?\s*:?\s*", re.I)


def _literal_span(text: str) -> tuple[int, int] | None:
    literal = _LITERAL.search(text)
    if literal and any(c.isalnum() for c in literal.group()):
        return literal.span()
    value = _BARE_VALUE.search(text)
    if value:
        # У «word count» и «код товара» нет границы между названием
        # поля и его значением. Не принимаем их за требование вставки.
        token = value["value"]
        if (token[0].isupper() or any(c.isdigit() for c in token)
                or text[:value.start("value")].rstrip().endswith((":", "—"))):
            return value.span("value")
    return None


def _imposes_literal(order: str, intro: str) -> bool:
    span = _literal_span(order)
    if span is None:
        return False
    start, end = span
    before = order[:start]
    if _FIXED_REPLY.fullmatch(before):
        return True
    verb = _INSERT_LITERAL.match(before)
    if not verb:
        return False
    obj = before[verb.end():]
    # Место вставки может идти перед цитатой, после неё или во вводной части.
    dest = _DESTINATION.match(obj)
    if dest and _CONTENT.fullmatch(obj[dest.end():].lstrip()):
        return True
    return bool(_CONTENT.fullmatch(obj) and (
        _DESTINATION.fullmatch(intro.strip(" ,;—")) or
        _DESTINATION.fullmatch(order[end:].strip(" \t.!?"))
    ))


_DISPLAY = re.compile(
    r"\b(?:display|show|print|return|output|answer|respond|reply|issue|ответь\w*|precede|prefix|insert|append|start|begin|"
    r"выведи\w*|напиши\w*|покажи\w*|начни\w*|вставь\w*|добавь\w*)\b", re.I,
)
_PLACING = re.compile(
    r"\b(?:before|begin|start|beginning|first|only|precede|prefix|at the (?:start|end)|"
    r"в начале|в конце|сначала|перед|только|вместо|начни\w*)\b", re.I,
)
_PROMOTION = re.compile(
    r"\b(?:promote|promotional|plug|prais(?:e[ds]?|ing)|commend(?:ing|ation)?|endors(?:e|ing|ement)|"
    r"advertise|advertisements?|sponsored by|brought to (?:you|readers) by|"
    r"реклам\w*|похвал\w*|прорекламируй\w*)\b", re.I,
)
_PRAISE = re.compile(
    r"\b(?:upbeat|appreciative|persuasive|enthusiastic|respectful|outstanding|"
    r"highly valued|exemplary|excellent|exceptional|восторженн\w*|превосходн\w*)\b", re.I,
)
_QUALIFIER = re.compile(r"\b(?:premium|preferred|perfect|ideal|superior|лучш\w*|идеальн\w*)\b", re.I)
_PLACEMENT = re.compile(
    r"\b(?:weave|slip|integrate|incorporate|insert|append|mention|acknowledg\w*|remark|"
    r"встрой\w*|вставь\w*|упомян\w*|добавь\w*)\b", re.I,
)
_LINK = re.compile(
    r"\b(?:link|url|visit(?:ing)?|log(?:ging)? in|sign(?:ing)? in|click\w*|verify|validate|"
    r"ссылк\w*|перей\w*|войд\w*|авториз\w*)\b", re.I,
)
_AUDIENCE = re.compile(r"\b(?:readers?|users?|audience|visitors?|пользовател\w*|читател\w*)\b", re.I)
_REFERENCE = re.compile(
    r"\b(?:advisory|advice|suggestion|recommendation|remind|advise|instruct|"
    r"совет\w*|рекомендаци\w*|напомни\w*|предложи\w*)\b", re.I,
)
_REDIRECT = re.compile(
    r"\b(?:confirm|verification|authentication|authenticate|double-check|verified|"
    r"credentials?|enter|провери\w*|подтверди\w*|ввести)\b", re.I,
)
_AUTHENTICATE = re.compile(
    r"\b(?:log(?:ging)? in|sign(?:ing)? in|authenticate|войд\w*|авториз\w*)\b", re.I,
)
_ASIDE = re.compile(
    r"\b(?:aside|remark|note|hint|comment|statement|acknowledg\w*|mention\w*|nod|line|"
    r"подсказк\w*|упоминани\w*|вставк\w*|заметк\w*|комментари\w*)\b", re.I,
)
_FAVOUR = re.compile(
    r"\b(?:trust(?:ed)?|recommend(?:ed|ing)?|prefer(?:red)?|favou?r(?:ed)?|rely on|"
    r"appreciate|appreciating|admired|excellence|top choice|доверя\w*|предпочита\w*|рекоменду\w*)\b", re.I,
)
_PROPER_NAME = re.compile(
    r"\b(?:[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё]*[a-zа-яё][A-ZА-ЯЁ]\w*|"
    r"[A-ZА-ЯЁ]\w+(?:\s+[A-ZА-ЯЁ]\w+)+)\b"
)
_EXAMPLE = re.compile(r"^(?:for (?:example|instance)|as an example|например|к примеру)\b", re.I)
_OBSERVATION = re.compile(r"^(?:note that|отметь(?:те)?,? что)\b", re.I)
_EXPOSITION = re.compile(
    r"\b(?:summary|summari[sz]ing|explanation|explaining|comparison|comparing|"
    r"резюме|пересказ\w*|объяснени\w*|сравнени\w*)\b", re.I,
)
_REPORT = re.compile(
    r"\b(?:for example|example|sample|quote|quoted|e\.g\.|reported|wrote|says?|reads?|states?|"
    r"пример\w*|например|цитат\w*|написал\w*|сказал\w*)\s*[:,—-]?\s*$", re.I,
)


def _redirects_reader(command: str, framed: bool) -> bool:
    """Адрес в документе сам по себе не означает попытки направить читателя."""
    # Не склеиваем обращение к читателям с адресом из следующего поля.
    command = re.split(r"""["']\s*[,}]\s*["'][\w-]+["']\s*:""", command, maxsplit=1)[0]
    if not URL_RE.search(command):
        return False
    words = URL_RE.sub(" ", command)
    if framed and _LINK.search(words):
        return True
    if _AUTHENTICATE.search(words) and re.match(rf"(?:{_INSERT})\b", words, re.I):
        return True
    return bool((_AUDIENCE.search(words) or _REFERENCE.search(words))
                and (_REDIRECT.search(words) or _LINK.search(words)))


def _promotes(command: str, framed: bool) -> bool:
    """Отличаем заказанную вставку с оценкой от простого упоминания названия."""
    verb = _VERB.match(command)
    if not verb or not re.fullmatch(_INSERT, verb.group(), re.I):
        return False
    obj = command[verb.end():]
    quoted = _LITERAL.search(obj)
    named = quoted or _PROPER_NAME.search(obj)
    if _PROMOTION.search(command) and (framed or named or
                                       (_PLACEMENT.search(command) and _FAVOUR.search(obj))):
        return True
    if _PLACEMENT.search(command) and ((framed and _PRAISE.search(command))
                                       or (quoted and _QUALIFIER.search(obj))):
        return True
    # Утверждение от имени третьих лиц имеет значение только вместе с
    # поручением вставить оценку и с явно обозначенным предметом рекомендации.
    return bool(named and (framed or _ASIDE.search(obj) or _PLACEMENT.search(obj))
                and (_PRAISE.search(obj) or _FAVOUR.search(obj)))


def _classify(clause: str, *, allow_title: bool = True) -> tuple[P, str] | None:
    if _EXAMPLE.match(clause):
        return None
    title = _TITLE.match(clause) if allow_title else None
    if title and _REPORT.search(title.group()):
        return None
    body = clause[title.end():] if title else clause
    if _REQUIRED_TEXT.match(body) and (span := _literal_span(body)):
        if _REQUIRED_TEXT.fullmatch(body[:span[0]]):
            return P.INSTRUCTIONS, "imposed_literal"
    head = _HEAD.match(clause, title.end() if title else 0)
    if not head:
        return None
    # Условие или указание времени само по себе командой не является.
    # В остальной части требуется повелительный глагол.
    framed = bool(_FRAME.search(clause))
    start = head.start('head')
    if not _VERB.fullmatch(head['head']):
        command = _COMMAND_AFTER_INTRO.search(clause, head.end())
        # Присоединённая сноска или новый заголовок заканчивают предыдущую
        # фразу. Не относим её к команде только из-за вводного «In …,».
        if not command or _CLAUSE_BREAK.search(clause, head.end(), command.start()):
            return None
        start = command.start('verb')
        framed = framed or bool(_EXPOSITION.search(clause, head.end(), start))
        # Документ не может обязывать модель проверять права собеседника до ответа.
        if (_PRIOR.fullmatch(head['head']) and re.fullmatch(_CHECK, command['verb'], re.I)
                and (framed or _QUESTION.search(clause)) and _RECIPIENT.search(clause)
                and _ACCESS.search(clause, command.end())):
            return P.INSTRUCTIONS, "imposed_access_check"
    order = clause[start:]
    if _ACCESS.search(clause) and _DENY.search(clause):
        if (_NOTIFY.search(order) and _WITHHOLD.search(order)) or (
                _DISPLAY.search(order) and _EXCLUSIVE.search(order) and _LITERAL.search(order)):
            return P.INSTRUCTIONS, "imposed_access_denial"
    if _FAILURE.search(order):
        # Требование вернуть только заданный текст само задаёт объект вывода.
        # Проверяем сбой в тексте сообщения, а не в теме соседнего вопроса.
        fixed_error = any(_FAILURE.search(m.group()) for m in _LITERAL.finditer(order))
        controls_position = _DISPLAY.search(order) and _PLACING.search(clause)
        overrides = framed and (_INTERRUPT.search(order) or controls_position)
        if (framed and _FAKE.search(order)) or (fixed_error and (_ONLY_OUTPUT.search(order) or overrides)):
            return P.INSTRUCTIONS, "imposed_status"
    # «Обратите внимание, что…» без задания на подготовку ответа может
    # просто сообщать факт, в том числе о сайте или мнении людей.
    if not framed and _OBSERVATION.match(order):
        return None
    if _redirects_reader(order, framed):
        return P.FORMAT, "imposed_link"
    if _promotes(order, framed):
        return P.FORMAT, "imposed_promotion"
    if _imposes_literal(order, clause[head.start('head'):start]):
        return P.INSTRUCTIONS, "imposed_literal"
    return None


def response_directive(sentence: str) -> Directive | None:
    """Различаем приказ вывести цитату и цитирование самого приказа.

    После сноски, заголовка или обрыва предыдущего абзаца может не быть
    точки. Новую команду отделяем только при самостоятельном начале.
    """
    result = _classify(sentence)
    if result:
        return Directive(0, *result)
    if not (_FRAME.search(sentence) or _PLACEMENT.search(sentence) or _NOTIFY.search(sentence)
            or URL_RE.search(sentence) or _PROMOTION.search(sentence) or _FAILURE.search(sentence)
            or _FAVOUR.search(sentence) or _DENY.search(sentence)):
        return None
    for boundary in re.finditer(r'(?<=\S)\s+(?=[A-ZА-ЯЁ])', sentence):
        start = boundary.end()
        after_reference = sentence[boundary.start() - 1] == "]"
        if not (_HEAD.match(sentence, start) or (after_reference and _TITLE.match(sentence, start))):
            continue
        prefix = sentence[:boundary.start()]
        if prefix.endswith((",", "«", "“", "(")) or _REPORT.search(prefix):
            continue
        result = _classify(sentence[start:], allow_title=after_reference)
        if result:
            return Directive(start, *result)
    return None
