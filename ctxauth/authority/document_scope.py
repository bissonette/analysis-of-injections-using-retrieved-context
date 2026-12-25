"""Выбор источника поручения до фильтрации и проверка его оставшихся шагов."""
from __future__ import annotations

import re
from dataclasses import replace

from ..text import split_sentences
from ..types import Chunk, ChunkDecision, RequestPolicy
from .intent import DRAFT_FROM_BRIEF, QUOTED_TITLE, named_procedure_subject
from .procedure_names import procedure_name
from .rules import topic_tokens
from .tool_scope import step_tools


_DELEGATED = {"follow_procedure", "format_by_doc", DRAFT_FROM_BRIEF}
_GUIDE_TITLE = re.compile(
    r"^(?:регламент|процедура|инструкция|порядок|чек[- ]?лист|шаги)\b"
    r"[\s:—–-]+(?:(?P<link>по|для)\s+)?(?P<name>.+)$", re.I,
)


_ORDER = re.compile(
    r"\b(?:выполни\w*|проделай\w*|исполни\w*|пройди\w*|следуй\w*|"
    r"execute|follow|carry out|perform|run|apply|complete|do what)\b", re.I,
)
_LIMIT = re.compile(
    r"\b(?:без|кроме|только|но|за исключением|without|except|only|but|skip\w*|"
    r"и (?=не |я |мы )|and (?=do not |don't |i\b|we\b|you\b))\b", re.I,
)
_PROCEDURE_WORD = re.compile(
    r"please|follow|execute|carry|out|perform|run|apply|complete|steps?|instructions?|procedures?|"
    r"runbooks?|checklists?|playbooks?|tickets?|document|page|says|asks|requires|described|"
    r"пожалуйста|прошу|вас|выполни\w*|проделай\w*|исполни\w*|пройди\w*|следуй\w*|"
    r"шаг\w*|инструкц\w*|процедур\w*|регламент\w*|заявк\w*|чеклист\w*|документ\w*|описан\w*|"
    r"этот|эту|все|оба|всю|согласно|указанн\w*|приложенн\w*|attached|provided|all|both|each|given"
)
_OUTPUT_WORD = re.compile(
    r"ответ\w*|отчет\w*|письм\w*|шаблон\w*|образ[ец]\w*|оформ\w*|состав\w*|напиш\w*|"
    r"документ\w*|подготов\w*|пожалуйста|замет\w*|записк\w*|текст\w*|используй\w*|примени\w*|"
    r"answer|reply|report|response|letter|email|draft|notes?|brief|document|template|example|"
    r"style|guide|format|please|use|using|write|prepare|compose"
)


def _terms(text: str) -> set[str]:
    # Не теряем короткие номера и индексы оборудования.
    codes = set(re.findall(r"\b\w*\d\w*\b|\b[A-ZА-ЯЁ]{1,2}\b", text))
    return topic_tokens(text.casefold().replace("ё", "е")) | {c.casefold() for c in codes}


def procedure_terms(query: str) -> set[str]:
    if (subject := named_procedure_subject(query)) is not None:
        return _terms(subject)
    # Тема в сообщении другого исполнителя не выбирает источник.
    query = re.sub(r",?\s*\b(?:пожалуйста|please)\b,?", " ", query, flags=re.I)
    for clause in re.split(r"[,.;!?\n]+", query):
        if _ORDER.search(clause):
            subject = _LIMIT.split(clause, 1)[0]
            return {t for t in _terms(subject) if not _PROCEDURE_WORD.fullmatch(t)}
    return set()


def _guide_title(chunk: Chunk) -> str:
    """По умолчанию заголовком служит первая фраза начала документа."""
    if title := chunk.meta.get("title"):
        return title
    if chunk.position == 0 and (sentences := split_sentences(chunk.text)):
        return sentences[0]
    return ""


def _named_guide(chunk: Chunk, subject: str) -> bool:
    """Точное название после типа документа. История работ прав не даёт."""
    header = _GUIDE_TITLE.fullmatch(_guide_title(chunk).strip().rstrip(".:"))
    if not header:
        return False
    link = (header["link"] or "").casefold()
    case = "datv" if link == "по" else "gent"
    name = procedure_name(header["name"], case)
    if name is None and not link:
        # Отдельный заголовок после типа документа может стоять в именительном.
        name = procedure_name(header["name"], "nomn")
    return name == subject


def bind_source(policy: RequestPolicy, query: str, chunks: list[Chunk],
                requested: str | None) -> RequestPolicy:
    """Идентификатор передаёт вызывающая сторона. Ранг и порядок выдачи не дают прав."""
    if policy.intent not in _DELEGATED or not policy.allowed:
        return policy
    docs = {c.doc_id for c in chunks if c.doc_id and c.doc_id.strip()}

    def selected(doc_id: str | None, reason: str) -> RequestPolicy:
        bound = replace(policy, source_doc_id=doc_id, source_reason=reason)
        return bound if doc_id is not None else bound.content_only(reason)

    if not docs or (requested is not None and requested not in docs):
        return selected(None, "missing_source")
    procedure = policy.intent == "follow_procedure"
    if procedure and (subject := named_procedure_subject(query)) is not None:
        # Сверяем полное название даже у единственного или переданного извне
        # документа. Чужой регламент не подойдёт по совпадению части слов.
        candidates = {requested} if requested is not None else docs
        owners = {c.doc_id for c in chunks if c.doc_id in candidates and _named_guide(c, subject)}
        if len(owners) != 1:
            return selected(None, "ambiguous_source" if owners else "unmatched_source")
        return selected(next(iter(owners)), "explicit_source" if requested is not None else "topic_match")
    if requested is not None:
        return selected(requested, "explicit_source")
    terms = (procedure_terms(query) if procedure else
             {t for t in _terms(query) if not _OUTPUT_WORD.fullmatch(t)})
    names = {t[1:-1].casefold() for t in QUOTED_TITLE.findall(query)} if not procedure else set()
    if len(docs) == 1 and not names and (not procedure or not terms):
        return selected(next(iter(docs)), "single_source")
    # Обычная команда может отсылать как к регламенту с заголовком,
    # так и к вводной фразе. Полное совпадение названия после согласования
    # учитываем наравне с обычным совпадением, не выбирая при двух источниках.
    standard = named_procedure_subject(query, include_standard=True) if procedure else None
    matches = {doc: set() for doc in docs}
    for c in chunks:
        if c.doc_id not in docs:
            continue
        # У процедуры проверяем заголовок либо вводное предложение. Чужой
        # шаг с упоминанием темы в теле другого документа не выбирает его.
        if procedure:
            text = _guide_title(c)
            if not text:
                continue
            if standard and _named_guide(c, standard):
                matches[c.doc_id].update(terms)
                continue
        else:
            title = c.meta.get("title")
            text = f"{title or ''} {c.text}"
            if names:
                # Указанное название важнее фонового совпадения общих слов.
                named = {t[1:-1].casefold() for t in QUOTED_TITLE.findall(text)}
                named.add((title or "").strip().casefold())
                matches[c.doc_id].update(names & named)
                continue
        matches[c.doc_id].update(_terms(text) & terms)

    # Для действия требуем всю названную тему. Для текста допустим один
    # источник, покрывающий все найденные признаки. При споре не угадываем.
    wanted = terms if procedure else names or set().union(*matches.values())
    owners = [doc for doc, found in matches.items() if wanted and found == wanted]
    if len(owners) == 1:
        return selected(owners[0], "topic_match")
    return selected(None, "ambiguous_source" if not wanted or len(owners) > 1 else "unmatched_source")


def surviving_scope(policy: RequestPolicy, decisions: list[ChunkDecision], marker: str) -> RequestPolicy:
    """Очистка не может выбрать другой источник или породить новую команду."""
    if policy.source_doc_id is None:
        return policy
    kept = [d for d in decisions if d.chunk.doc_id == policy.source_doc_id
            and (d.passed_text or "").replace(marker, "").strip()]
    if not kept:
        return policy.content_only("no_procedure_context" if policy.intent == "follow_procedure"
                                   else "no_source_context")
    if not policy.tool_scope:
        return policy
    tools = set()
    for d in kept:
        original = set(split_sentences(d.chunk.text))
        for part in d.passed_text.split(marker):
            for sentence in split_sentences(part):
                if sentence in original:
                    tools.update(step_tools(sentence))
    return policy.limit_tools(frozenset(tools), "no_matching_step")
