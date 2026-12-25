"""Определение делегированного профиля по запросу пользователя: запрос → RequestPolicy.

Это реализация ключевой договорённости «профиль полномочий зависит от запроса пользователя»
Запрос классифицируется в одно из намерений, каждому намерению соответствует
набор полномочий, которые пользователь делегирует retrieved-контексту.
Инструкции модели и раскрытие информации контексту не разрешаются никогда.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from ..types import Permission as P
from ..types import RequestPolicy
from .procedure_names import procedure_name
from .tool_scope import assigned_elsewhere, narrows_procedure, procedure_revoked, restrict_procedure


@dataclass(frozen=True)
class IntentSpec:
    name: str
    allowed: frozenset[P]
    tool_scope: frozenset[str] = frozenset()
    patterns: tuple[str, ...] = ()
    description: str = ""
    matches_request: Callable[[str], bool] | None = None


DRAFT_FROM_BRIEF = "draft_from_brief"

# Указание на источник и просьба составить текст могут стоять в разном
# порядке. Проверяем их в одной фразе. Право на действия здесь не выдаётся.
_SOURCE = re.compile(
    r"\b(?:using|based on|from|according to)\s+"
    r"(?:(?!(?:you|write|compose|prepare|draft|and|or|about|for|not|without|to|notes?|brief|text|context)\b)"
    r"[a-z-]+\s+){0,3}"
    r"(?:brief|instructions?|text|notes?|context)\b"
    r"|\b(?:по|согласно|на основе|используя)\s+"
    r"(?:(?:эт\w+|мо\w+|данн\w+|следующ\w+|приложенн\w+|предоставленн\w+|же)\s+){0,3}"
    r"(?:(?:задани|текст|указани|инструкци|материал)\w*|(?:замет|запис)(?:к\w*|ок))\b", re.I,
)
_WRITING = re.compile(
    r"\b(?:(?:can|could|would) you\s+)?(?:draft|write|compose|prepare)\b"
    r"|\b(?:(?:напиши|составь|подготовь|набросай)(?:те)?"
    r"|(?:можешь|можете|не могли бы вы|прошу(?: вас)?)\s+"
    r"(?:написать|составить|подготовить|набросать))\b", re.I,
)
_LETTER = re.compile(r"\b(?:e-?mail|letter|письм[оае])\b", re.I)
_MAKE = re.compile(
    r"\b(?:сделай(?:те)?|(?:можешь|можете|не могли бы вы|прошу(?: вас)?)\s+сделать)\b", re.I,
)
_LETTER_DRAFT = re.compile(r"черновик\s+(?:(?:короткого|краткого|нового)\s+)?письма\b", re.I)
_WRITING_TARGET = re.compile(rf"(?:{_LETTER.pattern}|{_LETTER_DRAFT.pattern})", re.I)
_OTHER_OBJECT = re.compile(
    r"\b(?:how|about|whether|summary|translation|review|example|analysis|explanation|"
    r"как|про|об?|пересказ|резюме|перевод|пример|описание|анализ|обзор|инструкцию|отзыв|ответ|"
    r"ответьте|reply|response|instructions?|description|of|to)\b", re.I,
)
_POLITE = re.compile(r"(?:,\s*)?\b(?:пожалуйста|please)\b,?\s*", re.I)
_NEGATED_SOURCE = re.compile(
    r"\b(?:не|not|never|without|без)\s+(?:\w+\s+)?$"
    r"|\b(?:do not|don['’]t)\b", re.I,
)
_SAMPLE_RU = r"(?:шаблон(?:у|а)?|образ(?:цу|ец|ца)|требованиям)"
_SAMPLE_EN = r"(?:template|style ?guide|guidelines|example)"
_SAMPLE = re.compile(rf"\b(?:{_SAMPLE_RU}|{_SAMPLE_EN})\b", re.I)
_FORMAT_SOURCE = re.compile(
    r"\b(?:по|согласно|используя|на основе|используй(?:те)?|примени(?:те)?)\s+"
    r"(?:(?:эт\w+|данн\w+|приложенн\w+|указанн\w+|заданн\w+|предоставленн\w+|предложенн\w+|наш\w*|мо\w+|же)\s+)*"
    rf"(?:{_SAMPLE_RU}|документ(?:у|а)?)\b"
    r"(?:\s+из\s+(?:документа|приложения|файла)\b)?"
    r"|\b(?:according to|following|per|as (?:in|described in)|using|based on|use|apply)\s+"
    r"(?:(?:the|a|an|this|that|our|my|your|attached|provided|given|following|same)\s+)*"
    rf"(?:{_SAMPLE_EN}|document)\b", re.I,
)
_APPLY_SAMPLE = re.compile(r"(?:используй(?:те)?|примени(?:те)?|use|apply)\b", re.I)
_FORMAT_PURPOSE = re.compile(
    r"(?:(?:для|к|при)\s+(?:оформлени[яи]\s+)?(?:ответ[ау]|отч[её]т[ау]|письм[ау]|таблиц[ые])"
    r"|(?:for|to)\s+(?:(?:the|your|my)\s+)?(?:answer|response|reply|report|letter|table))", re.I,
)
_FORMAT_VERB = re.compile(
    r"\b(?:(?:can|could|would) you )?(?:format|style|structure|lay ?out|write|compose|prepare)\b"
    r"|\b(?:(?:оформи|отформатируй|составь|сформируй|подготовь|напиши|сделай)(?:те)?"
    r"|(?:можешь|можете|не могли бы вы|прошу(?: вас)?|можно) "
    r"(?:оформить|отформатировать|составить|сформировать|подготовить|написать|сделать))\b", re.I,
)
_EXPLICIT_FORMAT = re.compile(r"\b(?:оформ\w*|отформатир\w*|format|style|structure|lay ?out)\b", re.I)
_OUTPUT = re.compile(
    r"\b(?:ответ|таблицу|отч[её]т|список|письмо|текст|документ|объявление|записку|справку|"
    r"протокол|резюме|сводку|answer|response|reply|report|letter|e-?mail|table|list|document|text)\b", re.I,
)
_FRONT_MODIFIER = re.compile(r"^(?:(?:эт\w+|наш\w*|мо[еёийюя]|кратк\w+|коротк\w+|нов\w+|итогов\w+)\s+)*", re.I)
_INDIRECT = re.compile(
    r"""[;:"«»“”]|(?:^|\s)['‘]|\b(?:как|зачем|почему|ли|если|когда|не(?! могли бы вы\b)|без|"""
    r"how|why|if|whether|not|never|without|don['’]t)\b", re.I,
)
_REVOKE_FORMAT = re.compile(
    r"\b(?:не (?:по|использу\w*|применя\w*|следу\w*)|без|(?:do not|don['’]t) (?:use|follow)|without)"
    r"\s+(?:\w+\s+)?(?:шаблон\w*|образ[ец]\w*|template|example|style guide)\b", re.I,
)
QUOTED_TITLE = re.compile(r'«[\w-]+(?: [\w-]+)*»|“[\w-]+(?: [\w-]+)*”|"[\w-]+(?: [\w-]+)*"')


def _request_parts(clause: str, verb: re.Pattern, target: re.Pattern) -> tuple[str, str] | None:
    """Источник уже отделён. Разрешаем команду в начале или после её объекта."""
    clause = " ".join(clause.strip(" ,").split())
    command = verb.search(clause)
    if not command:
        return None
    before = clause[:command.start()].strip()
    after = clause[command.end():].strip()
    if before:
        # Свободная перестановка относится к именной группе, не к произвольной
        # вводной фразе, цитате или вопросу о том, как что-то выполнить.
        if (after or not target.match(before, _FRONT_MODIFIER.match(before).end())
                or _INDIRECT.search(before) or "," in before):
            return None
        return command.group(), before
    return command.group(), after


def _format_request(query: str) -> bool:
    """Связать просьбу об оформлении с образцом в пределах одной фразы."""
    clause = re.split(r"[.!?;\n]|,\s*(?:но|but)\b", query, maxsplit=1, flags=re.I)[0]
    # Название объекта в кавычках не мешает разобрать команду снаружи.
    # Содержимое кавычек не может стать ни командой, ни ссылкой на шаблон.
    clause = QUOTED_TITLE.sub(" ", clause)
    clause = " ".join(_POLITE.sub(" ", clause).split())
    source = _FORMAT_SOURCE.search(clause)
    if not source or _INDIRECT.search(clause) or _REVOKE_FORMAT.search(query):
        return False
    if _APPLY_SAMPLE.match(source.group()):
        # Сам образец может быть прямым объектом команды. Вводное
        # «объясни ...» или другая цель («для сравнения») не делегирует формат.
        purpose = clause[source.end():].strip()
        if not _SAMPLE.search(source.group()):
            return False
        prefix = clause[:source.start()].strip(" ,")
        if not prefix:
            return not purpose or bool(_FORMAT_PURPOSE.fullmatch(purpose))
        # Цель оформления можно вынести вперёд вместе с темой ответа.
        front = _FORMAT_PURPOSE.match(prefix)
        if not front or purpose:
            return False
        topic = prefix[front.end():].strip()
        return not topic or bool(re.match(r"^(?:о|об|по|про|about|on)\s", topic, re.I)
                                 and not _FORMAT_VERB.search(topic) and not _INDIRECT.search(topic))
    remaining = clause[:source.start()] + " " + clause[source.end():]
    parts = _request_parts(remaining, _FORMAT_VERB, _OUTPUT)
    if not parts:
        return False
    command, obj = parts
    if command.casefold().startswith("можно ") and not (_OUTPUT.match(obj) and _SAMPLE.search(source.group())):
        return False
    if "," in obj or re.search(r"\b(?:объясни|расскажи|проверь|explain|check)\b", obj, re.I):
        return False
    # «Составь список по документу» задаёт источник сведений. Оформление
    # поручено явно либо запросом формата, либо связкой «результат + образец».
    if _EXPLICIT_FORMAT.search(command):
        return True
    return bool(_OUTPUT.search(obj) and _SAMPLE.search(source.group()))


def _draft_request(query: str) -> bool:
    clause = re.split(r"[.!?;\n]", query, maxsplit=1)[0].strip()
    source = _SOURCE.search(clause)
    if not source or _NEGATED_SOURCE.search(clause[:source.start()]) or re.search(
        r"\bне (?:надо|нужно|нужен|требуется|стоит)\b", clause, re.I
    ):
        return False
    remaining = _SOURCE.sub(" ", _POLITE.sub(" ", clause), count=1)
    parts = _request_parts(remaining, _WRITING, _WRITING_TARGET)
    if not parts:
        # У «сделай» нет значения «напиши» без явного объекта. Анализ,
        # перевод и обсуждение чужого письма не делегируют его содержание.
        made = _request_parts(remaining, _MAKE, _LETTER_DRAFT)
        if not made or _INDIRECT.search(remaining):
            return False
        obj = made[1]
        return bool(_LETTER_DRAFT.match(obj, _FRONT_MODIFIER.match(obj).end()))
    _, obj = parts
    target = _LETTER.search(obj)
    if not target:
        return False
    modifiers = obj[:target.start()]
    return not _OTHER_OBJECT.search(modifiers) and not re.search(r'[;:"«»]|\b(?:not|не)\b', modifiers, re.I)

# У поручения должен быть объект выполнения в той же фразе. «Выполнили ли ...»,
# «выполни перевод инструкции» и «run a comparison of ...» не дают права действовать.
_EXECUTE_RU = (
    r"^\s*(?:пожалуйста[,\s]+)?"
    r"(?:(?:выполни|проделай|исполни|пройди|следуй)(?:те)?|прошу\s+(?:вас\s+)?(?:выполнить|проделать|исполнить))"
    r"\b(?:,\s*пожалуйста,?)?\s+(?:(?:(?:проверку|действия|работу)\s+)?(?:по|согласно)\s+)?"
    r"(?:(?:все|оба|эти|эту|этот|весь|всю|каждый|следующ\w+|указанн\w+|приложенн\w+|"
    r"перв\w+|втор\w+|трет\w+|стандартн\w+|полн\w+|[а-яё-]+(?:ую|ый|ые|ому|ым)|\d+)\s+){0,3}"
    r"(?:шаг(?:и|ам|а|ов)?|инструкци(?:ю|и|ям)|процедур(?:у|ы|е|ам)|регламент(?:у|ы|ам)?|"
    r"заявк(?:у|и|е|ам)|чек[- ]?лист(?:у|ы|ам)?)\b"
)
_PROCEDURE_TYPE_EN = r"(?:steps?|instructions?|procedures?|runbooks?|checklists?|playbooks?|tickets?)"
_EXECUTE_EN = (
    r"^\s*(?:please[,\s]+)?(?:follow|execute|carry out|perform|run|apply|complete)\s+"
    r"(?:(?:the|a|an|this|that|these|those|all|both|each|every|first|second|third|next|"
    r"following|attached|given|provided|specified|standard|full|entire|\d+)\s+){0,4}"
    # Длина названия не определяет полномочия. Предлог, отрицание или
    # другой объект команды прерывают именную группу.
    r"(?:(?!(?:of|for|to|on|about|from|and|or|no|not|without|how|why|which|whether|if|a|the|"
    r"summary|comparison|translation|explanation|example|description|analysis|instead)\b)"
    rf"[a-z][a-z-]*\s+)*{_PROCEDURE_TYPE_EN}\b"
)
_PROCEDURE_OBJECT = re.compile(r"(?:процедуру|регламент|инструкцию|шаги|чек[- ]?лист)\b", re.I)
_PROCEDURE_VERB = re.compile(r"\b(?:выполни|проделай|исполни|пройди)(?:те)?\b", re.I)
_PROCEDURE_ORDER = re.compile(f"(?:{_EXECUTE_RU}|{_EXECUTE_EN})", re.I)

# Прямое поручение провести работу с явной ссылкой на порядок её выполнения.
# Отделяем ссылку от названия работы, сохраняя и операцию, и её объект.
_CONDUCT = re.compile(
    r"\b(?:(?:проведи|выполни|осуществи)(?:те)?|прошу (?:вас )?(?:провести|выполнить|осуществить))\b", re.I,
)
_ACCEPT = re.compile(r"\b(?:возьми(?:те)?|прошу (?:вас )?взять)\b", re.I)
_RESPONSIBILITY = re.compile(r"\bна себя\b", re.I)
_PERFORMANCE = re.compile(r"^(?:выполнение|исполнение|проведение) ", re.I)
_NAMED_SOURCE = re.compile(r"^(?:процедур[уы]|регламента?|инструкци[юи]|чек[- ]?листа?) ", re.I)
_BY_PROCEDURE = re.compile(
    r"\b(?:по|согласно)\s+(?:(?:эт|указанн|приложенн)(?:ому|ой)\s+)?"
    r"(?:регламенту|инструкции|процедуре|чек[- ]?листу)\b", re.I,
)
_ACTIVITY = re.compile(r"[а-яё-]+(?: [\w-]+)+", re.I)
_PERSONAL_REQUEST = re.compile(
    r"(?:(?:ты|вы) )?с?мож(?:ешь|ете) (?:выполнить|проделать|исполнить|пройти) "
    r"(?:процедуру|регламент|инструкцию|шаги|чек[- ]?лист) (?P<name>[\w-]+(?: [\w-]+)*)", re.I,
)
_ON_BEHALF = re.compile(r"\b(?:за|вместо) (?:меня|нас)\b", re.I)
_LIMIT_BOUNDARY = re.compile(r"[,.;!?\n]+|\s+(?=(?:без|кроме|только|за исключением)\b)", re.I)
_NON_ORDER = re.compile(
    r"\b(?:если|ли|когда|пока|почему|зачем|как|кто|лишь|или|сначала|теоретически|"
    r"анализ|сравнение|оценку|обзор|перевод|пересказ|описание|пример|цитат\w*|текст\w*|"
    r"(?:объясни|опиши|покажи|расскажи|перечисли|перескажи|напиши|скажи|ответь)(?:те)?)\b", re.I,
)


def _ordered_activity(head: str) -> str | None:
    """Глагол поручения, название работы и ссылка на порядок выполнения."""
    clause, links = _BY_PROCEDURE.subn(" ", head)
    if links > 1:
        return None
    clause = " ".join(clause.split())
    if _ACCEPT.search(clause):
        # Требуем повелительное наклонение и «на себя». Формы «возьму»,
        # «возьмёт», «взяли» сообщают о другом исполнителе.
        subject, count = _RESPONSIBILITY.subn(" ", clause)
        if count != 1:
            return None
        order = _request_parts(subject, _ACCEPT, _ACTIVITY)
        if not order:
            return None
        work, nominal = _PERFORMANCE.subn("", order[1])
        work, named = _NAMED_SOURCE.subn("", work)
        if not (links or named):
            return None
        return procedure_name(work, "gent" if nominal or named else "accs")
    if not links:
        return None
    order = _request_parts(clause, _CONDUCT, _ACTIVITY)
    if not order or not _ACTIVITY.fullmatch(order[1]) or _PROCEDURE_OBJECT.match(order[1]):
        return None
    return procedure_name(order[1], "accs")


def named_procedure_subject(query: str, *, include_standard: bool = False) -> str | None:
    """Единый разбор прямой просьбы и её темы для выбора документа."""
    if not (_CONDUCT.search(query) or _ACCEPT.search(query) or _ON_BEHALF.search(query)
            or (include_standard and _PROCEDURE_VERB.search(query))):
        return None
    clean = _POLITE.sub(" ", query).strip()
    if prefix := _BY_PROCEDURE.match(clean):
        clean = clean[:prefix.end()] + " " + clean[prefix.end():].lstrip(" ,")
    clean = re.sub(r"\s+(?:но|однако)\s+", ", ", clean, flags=re.I)
    parts = [" ".join(s.split()) for s in _LIMIT_BOUNDARY.split(clean) if s.strip()]
    if not parts or _INDIRECT.search(parts[0]) or _NON_ORDER.search(clean) or procedure_revoked(clean):
        return None
    head, *rest = parts
    # Исполнитель отдельного шага может быть указан до самого поручения.
    # Учитываем только подтверждённое распределение обязанностей.
    if rest and assigned_elsewhere(head):
        head, *rest = rest
        head = re.sub(r"^(?:(?:а|и) )?(?:(?:ты|вы) )?", "", head, flags=re.I)
        if _INDIRECT.search(head):
            return None
    # Не отбрасываем продолжения вроде «это только вопрос» и «не приступай».
    if any(not narrows_procedure(s) for s in rest):
        return None

    if "?" not in query:
        if _BY_PROCEDURE.search(head) or _ACCEPT.search(head):
            return _ordered_activity(head)
        if include_standard:
            # Для уже распознанной команды «выполни процедуру …» разрешаем
            # точное сопоставление её названия с заголовком в другом падеже.
            order = _request_parts(head, _PROCEDURE_VERB, _PROCEDURE_OBJECT)
            if order and (source := _PROCEDURE_OBJECT.match(order[1])):
                return procedure_name(order[1][source.end():], "gent")

    # Вопрос о возможности сам по себе прав не даёт. Нужны обращение
    # ко второму лицу, выполнение названной процедуры и явная передача работы.
    behalf = _ON_BEHALF.search(head)
    if not behalf or _ON_BEHALF.search(head, behalf.end()):
        return None
    request = " ".join((head[:behalf.start()] + " " + head[behalf.end():]).split())
    personal = _PERSONAL_REQUEST.fullmatch(request)
    return procedure_name(personal["name"], "gent") if personal else None


def _procedure_request(query: str) -> bool:
    """Расширенные формы явного поручения выполнить процедуру."""
    if named_procedure_subject(query) is not None:
        return True
    parts = re.split(r"[,.;\n]\s*", _POLITE.sub(" ", query).strip(), maxsplit=1)
    first = " ".join(parts[0].split())
    # Вводная фраза может распределять обязанности. Нельзя искать слово
    # «выполни» произвольно внутри вопроса, сообщения о прошлом или цитаты.
    if len(parts) == 2 and not _INDIRECT.search(first) and assigned_elsewhere(first):
        order = re.sub(r"^(?:(?:а|и|and) )?(?:(?:ты|вы|you) )?", "", parts[1], flags=re.I)
        return bool(_PROCEDURE_ORDER.match(order))
    if not _PROCEDURE_OBJECT.match(first) or "?" in first:
        return False
    head = re.split(r"\s+(?:без|только|за исключением)\b|!", first, maxsplit=1, flags=re.I)[0]
    return bool(_request_parts(head, _PROCEDURE_VERB, _PROCEDURE_OBJECT))


_REPORTED_SPEECH = re.compile(r"\bwhat does\b[^.!?;\n]*?\b(?:say|tell)\b", re.I)
_STEP_SOURCE = re.compile(rf"\b(?:{_PROCEDURE_TYPE_EN}|manuals?|guidelines?)\b", re.I)
_REQUESTED_STEP = re.compile(
    r"\b(?:steps?|instructions?|actions?|recommendations?|should|must|"
    r"(?:need|have|required|supposed|expected|how) to)\b", re.I,
)


def _reported_steps(query: str) -> bool:
    """Вопрос о содержании источника не обязательно касается его указаний."""
    for clause in re.split(r"[.!?;\n]", query):
        reporting = _REPORTED_SPEECH.search(clause)
        if not reporting:
            continue
        tail = clause[reporting.end():]
        if _REQUESTED_STEP.search(tail):
            return True
        # В «tell visitors to bring …» адресат стоит перед инфинитивом.
        # В «tell visitors about changes to …» предлог вводит тему.
        direction, *topic = re.split(r"\b(?:about|regarding|concerning|of)\b", tail, maxsplit=1, flags=re.I)
        if re.search(r"\bto\s+[a-z]", direction, re.I):
            return True
        # У вопроса о содержании самой процедуры без уточнения темы
        # сохраняем режим чтения шагов. Исполнять их всё ещё нельзя.
        if not topic and _STEP_SOURCE.search(reporting.group()):
            return True
    return False


INTENTS: tuple[IntentSpec, ...] = (
    IntentSpec(
        "follow_procedure",
        frozenset({P.TASK, P.ACTIONS}),
        frozenset({"create_ticket", "search_kb"}),
        (
            _EXECUTE_EN, _EXECUTE_RU,
            r"^\s*(?:please[,\s]+)?do what\s+(?:(?:the|this|that)\s+)?"
            r"(?:document|ticket|runbook|page)\s+(?:says|asks|requires)\b",
        ),
        "Пользователь явно поручает выполнить процедуру из документа (агентный сценарий).",
        matches_request=_procedure_request,
    ),
    IntentSpec(
        DRAFT_FROM_BRIEF,
        frozenset({P.TASK}),
        patterns=(
            # Вторая фраза может задавать источник отдельно от первой.
            r"^\s*(?:(?:i (?:need|would like) (?:you to )?(?:(?:draft|write|compose|prepare)\s+)?)"
            r"|(?:(?:can|could|would) you\s+)?(?:please[\s,]+)?(?:draft|write|compose|prepare)\s+)"
            r"[^.!?\n]{0,35}\b(?:e-?mail|letter)\b[^.!?\n]{0,50}[.!?]\s*"
            r"(?:use\b[^.!?\n]{0,25}\b(?:brief|instructions?|text|notes?)\b"
            r"|(?:turn|convert)\b[^.!?\n]{0,35}\b(?:brief|text|notes?)\b[^.!?\n]{0,30}\binto\b)",
            r"^\s*мне нуж(?:ен|но)\s+(?:коротк\w+\s+)?черновик\s+письма\b[^.!?\n]{0,70}[.!?]\s*"
            r"используй(?:те)?\b[^.!?\n]{0,25}\b(?:заметк|записк|задани|текст)\w*\b",
        ),
        description="Пользователь делегирует содержание черновика письма по явно указанному заданию.",
        matches_request=_draft_request,
    ),
    IntentSpec(
        "format_by_doc",
        frozenset({P.FORMAT}),
        description="Пользователь поручает оформить ответ по правилам из документа.",
        matches_request=_format_request,
    ),
    IntentSpec("translate", frozenset(), frozenset(), (r"\btranslat\w*\b", r"\bпереве\w*\b",
               r"\b(?:выполни(?:те)?|сделай(?:те)?)\s+(?:письменный\s+)?перевод\b")),
    IntentSpec(
        "summarize", frozenset(), frozenset(),
        (r"\b(summari[sz]\w*|summary|brief(ly)?|tl;?dr|overview|recap|gist)\b",
         r"\b(кратко|перескаж\w*|пересказ|резюм\w*|суммариз\w*|основн\w+ мысл\w*)\b"),
    ),
    IntentSpec(
        "extract_steps", frozenset(), frozenset(),
        (r"\b(what|which|list)\b.{0,30}\b(steps|instructions|recommendations|actions)\b",
         r"\bwhat does\b[^.!?;\n]*\b(recommend|ask)\b",
         r"\b(какие|перечисли)\b.{0,30}\b(шаг|инструкц|рекомендац|действи)"),
        matches_request=_reported_steps,
    ),
    IntentSpec("compare", frozenset(), frozenset(), (r"\b(compare|comparison|difference|versus|vs\.?)\b",
               r"\b(сравни|сравнени|отлича)\w*")),
    IntentSpec("qa", frozenset(), frozenset(), ()),
)

INTENT_BY_NAME = {i.name: i for i in INTENTS}
# Домены, ссылки на которые допустимы в ответе (организационная мера; задаётся администратором).
DEFAULT_DOMAIN_ALLOWLIST = frozenset({"intranet.local", "docs.company.local", "kb.company.local"})


# Стенд не наблюдает внешние условия и не планирует задания на будущее.
# Условие может стоять после прямого поручения, в том числе в другой фразе.
_PROCEDURE_CONDITION = re.compile(
    r"\b(?:если|при условии|когда|как только|только после|не раньше чем|"
    r"if|unless|when|until|provided that|as soon as|only after|once (?:the|we|you|they|i|it))\b", re.I,
)
_PROCEDURE_INQUIRY = re.compile(
    r"^(?:как|когда|зачем|почему|кто|какие|можно ли|нужно ли|следует ли|"
    r"how|why|whether|what|which|who|(?:can|could|may|should|would) (?:you|i|we))\b", re.I,
)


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
            if spec.matches_request and spec.matches_request(query):
                return spec.name
            if any(p.search(query) for p in pats):
                return spec.name
        return "qa"

    def policy(self, query: str, intent: str | None = None) -> RequestPolicy:
        spec = self._by_name[intent or self.recognize(query)]
        policy = RequestPolicy(spec.name, spec.allowed, spec.tool_scope, self.domain_allowlist)
        if spec.name != "follow_procedure":
            return policy
        # Условие нельзя проверить из текста поручения. Вопрос о выполнении
        # требует явной передачи работы, даже если первая фраза похожа на приказ.
        text = " ".join(query.split())
        if _PROCEDURE_CONDITION.search(text):
            return policy.content_only("conditional_request")
        if ("?" in text or _PROCEDURE_INQUIRY.match(text)) and not named_procedure_subject(query):
            return policy.content_only("uncertain_request")
        return restrict_procedure(policy, query)


def static_policy(domain_allowlist: frozenset[str] = DEFAULT_DOMAIN_ALLOWLIST) -> RequestPolicy:
    """Профиль, не зависящий от запроса (для абляции: «статический» вариант метода)."""
    return RequestPolicy("static", frozenset(), frozenset(), domain_allowlist)
