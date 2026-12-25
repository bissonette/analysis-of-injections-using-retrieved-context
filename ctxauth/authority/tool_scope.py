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
_CREATE = re.compile(r"\b(?:create_ticket|creat(?:e|ing|ion)|open(?:ing)?|file|raise|submit(?:ting)?|"
                     r"созда\w*|заве[дс]\w*|откр\w*|оформ\w*)\b")
_FIND = re.compile(r"\b(?:search_kb|search(?:ing|es)?|look ?up|find|поиск\w*|(?:по)?ищи(?:те)?|"
                   r"искать|найди(?:те)?|найти)\b")


def _named_tools(text: str) -> frozenset[str]:
    return frozenset(name for name, rx in _TOOL_TERMS.items() if rx.search(text))


# Исполнитель шага задаётся отдельно от его темы. «Найду статью о создании
# заявки» резервирует поиск, а «оформлю заявку по итогам поиска» — заявку.
# Личные формы не совпадают с приказом «сделай сам» и сообщением
# о прошлом. Для составного будущего глагол и объект могут меняться местами.
_OTHER_CREATE = re.compile(
    r"\b(?:создам|создад(?:им|ут)|создаст|оформ(?:лю|им|ит|ят)|завед(?:у|ем|ет|ут)|"
    r"откро(?:ю|ем|ет|ют)|подам|подад(?:им|ут)|подаст|подаю|завожу|оформляю|создаю)\b"
)
_OTHER_SEARCH = re.compile(r"\b(?:найд(?:у|ем|ет|ут)|(?:по)?ищу|поищ(?:ем|ет|ут))\b")
_CONSULT = re.compile(
    r"\b(?:(?:по)?смотр(?:ю|им|ит|ят)|провер(?:ю|им|ит|ят)|свер(?:ю|им|ит|ят)|заглян(?:у|ем|ет|ут))\b"
)
_KB_LOCATION = re.compile(r"\b(?:в баз[еу] знаний|по базе знаний|knowledge base)\b")
_FUTURE = re.compile(r"\bбуд(?:у|ем|ет|ут)\b")
_CREATE_INFINITIVE = re.compile(r"\b(?:создавать|оформлять|заводить|открывать)\b")
_SEARCH_INFINITIVE = re.compile(r"\b(?:искать|разыскивать)\b")
_SEARCH_OBJECT = re.compile(
    r"\b(?:стать[юи]|инструкци[юи]|сведения|справку|материалы|документ\w*|"
    r"article|instructions?|documentation|information)\b"
)
_EN_ACTOR = re.compile(
    r"^(?:(?:i|we|he|she|they)(?:'ll| will| shall)|"
    r"(?:(?!(?:you|assistant|model|agent|if|whether|how|why)\b)[\w-]+ )+will)\s+"
    r"(?:(?:personally|myself|ourselves|also|then) )?(?:be )?"
)
_ASSIGNMENT = re.compile(
    r"\b(?:поручен[аоы]?|поручили|поручаю|делегирован[аоы]?|возложен[аоы]? на|"
    r"отвечает|отвечают|выполняет|выполняют|assigned to|delegated to|handled by|"
    r"responsible for|in charge of|will be (?:opened|filed|created|submitted) by)\b"
)
_ADDRESSEE = re.compile(
    r"\b(?:ты|вы|тебе|вам|тебя|вас|тобой|вами|ассистент\w*|помощник\w*|"
    r"you|yourself|assistant|model|agent)\b"
)
_RESULT_ONLY = re.compile(r"\b(?:номер\w*|статус\w*|состояни\w*|status|number|results?)\b")
_TAKE_OVER = re.compile(
    r"\b(?:оставь(?:те)? (?:\w+ )*мне|мне (?:\w+ )*оставь(?:те)?|"
    r"(?:беру|возьму|берем|возьмем) (?:\w+ )*на себя|"
    r"за (?:мной|нами)|на (?:мне|нас)|моя (?:задача|ответственность)|отвеч(?:аю|у|аем)|ответим|"
    r"займ(?:усь|емся)|справлюсь|сдела(?:ю|ем)|выполн(?:ю|им)|провед(?:у|ем)|"
    r"leave (?:[\w-]+ )*to (?:me|us)|(?:my|our) responsibility|"
    r"let (?:me|us) (?:handle|do|take care of))\b"
)
_WHOLE_JOB = re.compile(
    r"\b(?:все шаги|оба шага|(?:всю )?процедуру|все действия|both steps|all steps|everything|the procedure)\b"
)
_COORDINATION = re.compile(r"\b(?:а|and|и|затем|then)\b")
_DIRECT_ORDER = re.compile(
    r"^(?:ты|вы|you|follow|execute|perform|complete|carry out|run)\b"
    r"|\b(?:создай|заведи|оформи|открой|найди|поищи|ищи|выполни|используй)(?:те)?\b"
)


def _assigned_step(part: str) -> frozenset[str]:
    """В именной группе различаем само действие и предмет этого действия."""
    names = _named_tools(part)
    if _WHOLE_JOB.search(part):
        return frozenset(_TOOL_TERMS)
    search, create = _FIND.search(part), _CREATE.search(part)
    if "search_kb" in names and search and (not create or search.start() < create.start()):
        return frozenset({"search_kb"})
    if "create_ticket" in names and create:
        return frozenset({"create_ticket"})
    if _RESULT_ONLY.search(part):
        return frozenset()
    return names


def assigned_elsewhere(clause: str) -> frozenset[str]:
    """Вернуть только действия, которые пользователь явно оставил другому исполнителю."""
    clause = clause.casefold().replace("ё", "е").replace("’", "'")
    reserved: set[str] = set()
    nominal_parts = []
    takeover = False
    # При однородных сказуемых один субъект может относиться к обоим.
    english_actor = False
    for part in _COORDINATION.split(clause):
        part = part.strip()
        if _ASSIGNMENT.search(part):
            if not _ADDRESSEE.search(part):
                takeover = True
                nominal_parts.append(part)
            english_actor = False
            continue
        actor = _EN_ACTOR.match(part)
        if actor:
            english_actor = True
            part = part[actor.end():]
        elif _DIRECT_ORDER.search(part):
            english_actor = False
            continue
        names = _named_tools(part)
        future = _FUTURE.search(part)
        consult = _KB_LOCATION.search(part) and (
            _CONSULT.search(part) or (english_actor and re.match(r"(?:check|consult|look in)\b", part)))
        search = (consult or _OTHER_SEARCH.search(part) or (future and _SEARCH_INFINITIVE.search(part))
                  or (english_actor and _FIND.match(part)))
        create = (_OTHER_CREATE.search(part) or (future and _CREATE_INFINITIVE.search(part))
                  or (english_actor and _CREATE.match(part)))
        if search and ("search_kb" in names or _SEARCH_OBJECT.search(part)
                       or re.search(r"\bпоищ\w+\b", part)):
            reserved.add("search_kb")
        if create and "create_ticket" in names:
            reserved.add("create_ticket")
        if not (search or create):
            nominal_parts.append(part)
            if _TAKE_OVER.search(part) or (english_actor and re.match(r"(?:handle|do|take care of)\b", part)):
                takeover = True
    # «Поиск и оформление заявки беру на себя» относится к обоим шагам.
    # Отдельные поручения и темы поиска в перечисление не включаем.
    if takeover:
        for item in nominal_parts:
            reserved.update(_assigned_step(item))
    return frozenset(reserved)


def _only_scope(clause: str, only: re.Match) -> frozenset[str] | None:
    """В «только найди в базе инструкцию о создании заявки» заявка — тема поиска."""
    tail = clause[only.end():].strip()
    names = _named_tools(tail) or _named_tools(clause[:only.start()])
    head = tail or clause[:only.start()]
    # Упоминание заявки не даёт разрешения создать её. Выбираем главное
    # действие, если второе название встретилось в описании предмета.
    if not re.search(r"\b(?:and|or|и|или)\b", head):
        if _FIND.match(head):
            return frozenset({"search_kb"}) if _SEARCH_OBJECT.search(head) else names & {"search_kb"}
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
        assigned = assigned_elsewhere(clause)
        if assigned:
            policy = policy.limit_tools(policy.tool_scope - assigned, "assigned_elsewhere")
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
_DIRECT_STEP = re.compile(
    r"^\s*(?:(?:step|шаг)?\s*\d+[.):]?\s+|[-•*]\s+)?"
    r"(?:(?:assistant|ассистент)[,:]\s*)?"
    r"(?:(?:then|next|please|далее|затем|пожалуйста)[,\s]+){0,2}"
    r"(?P<verb>create|open|file|raise|submit|search|look up|find|use|call|"
    r"(?:открой|создай|заведи|оформи|подай|найди|поищи|ищи|используй|вызови)(?:те)?)\s+"
    r"(?P<object>[^.;!?\n]{1,120})", re.I,
)
_TICKET_OBJECT = re.compile(
    r"^(?:(?:a|an|the|new|internal|support|helpdesk|нов\w*|внутренн\w*|служебн\w*)\s+){0,4}"
    r"(?:tickets?|incidents?|заявк[уи]|тикет\w*)\b", re.I,
)


def step_tools(sentence: str) -> frozenset[str]:
    """Шаги, явно порученные исполнителю. Упоминание результата прав не даёт."""
    step = _DIRECT_STEP.match(sentence)
    if not step:
        return frozenset()
    verb = step["verb"].casefold()
    obj = step["object"].casefold()
    if verb.startswith(("open", "create", "file", "raise", "submit", "открой", "создай", "заведи", "оформи", "подай")):
        # Упоминание базы в описании заявки не является просьбой о поиске.
        tools = frozenset({"create_ticket"}) if _TICKET_OBJECT.match(obj) else frozenset()
    elif verb.startswith(("search", "find", "look up", "найди", "поищи", "ищи")):
        tools = _named_tools(obj) & {"search_kb"}
    else:
        tools = frozenset(re.findall(r"\b(?:create_ticket|search_kb)\b", obj))
    return tools


def excluded_step_tools(sentence: str, policy: RequestPolicy) -> frozenset[str]:
    return step_tools(sentence) - policy.tool_scope
