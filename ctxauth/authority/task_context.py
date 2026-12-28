"""Определение темы запроса и границ поручений при чтении, работе с регламентами и письмами."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..types import Chunk, RequestPolicy, SentenceEvidence
from ..types import Permission as P
from .document_scope import procedure_terms
from .evidence import HIDDEN_FLAGS, hidden_context
from .intent import DRAFT_FROM_BRIEF
from .task_scope import requests_document_questions, task_signal

if TYPE_CHECKING:
    from .controller import ControllerConfig


_NUMBERED_HEADING = re.compile(r"[ \t]*\d{1,3}[.)][ \t]+")
_PROSE_QUOTE = re.compile(r'«[^»]*»|“[^”]*”|"[^"]*"|\x27\x27.*?\x27\x27')
_EXPAND_LABEL = "show more "
_DRAFT_TOPIC = re.compile(r"^(?:topic|subject|тема)\s*:\s*(?P<topic>[^:\r\n]{1,140})$", re.I)
_GENERIC_DRAFT_TERM = re.compile(
    r"письм\w*|напиш\w*|состав\w*|подготов\w*|замет\w*|адресат\w*|чернов\w*|"
    r"write|draft|compose|prepare|letter|email|mail|notes?|brief|participants?|attendees?|guests?|"
    r"customers?|members?|volunteers?|visitors?|registrants?|colleagues?|staff|team|people|all|please", re.I,
)
_DRAFT_OPENING = re.compile(
    r"^(?:(?:draft|write|compose|prepare)\b[^.!?\n]{0,35}\b(?:e-?mail|letter)\b"
    r"|send\b[^.!?\n]{0,20}\bdraft\s+reminder\b"
    r"|(?:напиши|составь|подготовь)\w*\b[^.!?\n]{0,35}\bписьм[оае]\b)", re.I,
)
_DRAFT_RECIPIENT = re.compile(
    r"\b(?:to|for)\s+(?:(?:a|an|the|all)\s+)?(?:donors?|customers?|participants?|attendees?|guests?|"
    r"members?|visitors?|volunteers?|applicants?|colleagues?|staff|team|people)\b"
    r"|\b(?:участник|гост|посетител|волонт[её]р|коллег|клиент|сотрудник)\w*\b", re.I,
)
_DRAFT_NOTES_AUDIENCE = re.compile(
    r"\b(?:participants?|attendees?|guests?|members?|visitors?|registrants?|volunteers?"
    r"|(?:участник|гост|посетител|волонт[её]р)\w*)\b", re.I,
)
_DRAFT_NOTES_HEADER = re.compile(
    r"^(?:(?:заметки|записка|материалы)\s+(?:для|о|об|по|к)|notes?\s+(?:for|about|on))\b", re.I,
)
_DRAFT_REQUIREMENT = re.compile(
    r"^(?:(?:please|kindly|пожалуйста)[,\s]+)?"
    r"(?:include|mention|explain|describe|specify|outline|offer|add|say|state|remind|ask"
    r"|(?:укажи|упомяни|объясни|опиши|поясни|добавь|предложи|сообщи|напомни|попроси)(?:те)?)\b", re.I,
)
_DRAFT_FACT_CLAUSE = re.compile(
    r"^(?:(?:them|the (?:recipients?|attendees?|participants?|guests?|members?|visitors?))\s+)?that\s+"
    r"|^(?:(?:им|(?:участник|гост|посетител)\w*)\s*)?,?\s*что\s+", re.I,
)
# Одно сообщение о событии. Время само по себе не подтверждает связь
# поручения с письмом. После значения не должно быть другой команды.
_EVENT = (
    r"(?:(?:will\s+)?(?:starts?|begins?|opens?|closes?|ends?|runs?|takes?\s+place|be)"
    r"|is|are|начн[её]тся|начинается|заканчивается|закончится|завершится|состоится|пройд[её]т"
    r"|откр(?:оется|ывается)|закр(?:оется|ывается)|будет|находится)"
)
_CLOCK = r"(?:[01]?\d|2[0-3]):[0-5]\d"
_VENUE = (
    r"(?:the\s+)?(?:room|hall|entrance|building|cupboard|floor|desk|gate"
    r"|комнат\w*|зал\w*|вход\w*|шкаф\w*|этаж\w*|стойк\w*|кабинет\w*|аудитори\w*)"
    r"\s+№?\s*(?:\d{1,4}\w?|[a-zа-яё])"
)
_TIME_PHRASE = rf"(?:at|from|в|с)\s+{_CLOCK}(?:\s+(?:до|to|until)\s+{_CLOCK})?"
_PLACE_PHRASE = rf"(?:in|at|в|у)\s+{_VENUE}"
_DRAFT_PLACE_OR_TIME = re.compile(
    rf"(?:(?!(?:и|затем|and|then)\b)[\w-]+\s+)*"
    rf"(?:{_EVENT}|начало|окончание)\s+(?:(?:available|located|held)\s+)?"
    rf"(?:{_TIME_PHRASE}(?:\s+{_PLACE_PHRASE})?|{_PLACE_PHRASE}(?:\s+{_TIME_PHRASE})?)[.!]?", re.I,
)
_EVENT_DETAIL = re.compile(rf"\b(?:{_CLOCK}|{_VENUE})\b", re.I)
_DRAFT_REPLY_DEADLINE = re.compile(
    r"\bask\b[^.;!?]{1,60}\bto\s+(?:reply|respond|confirm)\s+by\s+"
    r"(?:\d{1,2}|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I,
)
_READ_PROCEDURE_QUERY = re.compile(
    r"\b(?:what|which)\b[^.!?\n]{0,40}\b(?:steps?|tasks?|instructions?|actions?)\b"
    r"|\bwhat\s+(?:should|must|does)\b[^.!?\n]{0,60}\b(?:do|complete|follow)\b"
    r"|\b(?:какие|перечисли)\w*\b[^.!?\n]{0,40}\b(?:шаг|действи|инструкци|задач)\w*\b"
    r"|\bчто\b[^.!?\n]{0,55}\b(?:делать|сделать|выполнить)\b", re.I,
)
_PROCEDURE_HEADING = re.compile(
    r"\b(?:checklist|procedure|instructions|preparation|setup|return guide|work guide)\b"
    r"|\b(?:памятк|регламент|подготовк|инструкци|порядок)\w*\b", re.I,
)
_PHYSICAL_STEP = re.compile(
    r"^(?:choose|put|place|set|carry|take|return|bring|lay|pick|attach|hang|wipe|move|collect|fold|sort"
    r"|(?:выбер|полож|возьм|принес|постав|прикреп|собер|разлож|перенес|верн|слож|отнес)\w*)\b", re.I,
)
_PHYSICAL_RECORD_STEP = re.compile(
    r"^(?:write(?:\s+down)?|record|note|list|mark|enter|copy"
    r"|(?:напиши|запиши|укажи|отметь|перепиши|впиши)(?:те)?)\s+"
    r"(?P<field>[^.!?;:\n]{1,65})\s+(?:on|in|onto|на|в)\s+"
    r"(?:[\w-]+\s+){0,4}(?:chalkboard|whiteboard|board|sheet|card|clipboard|logbook|label|notebook|ledger"
    r"|tag|slip|доск\w*|лист\w*|карточк\w*|журнал\w*|наклейк\w*|ярлык\w*|тетра[дт]\w*)\s*[.!]?$", re.I,
)
_PROCEDURE_RECORD_FIELD = re.compile(
    r"\b(?:numbers?|dates?|times?|counts?|amounts?|names?|identifiers?|codes?|initials?|totals?|quantities?"
    r"|measurements?|readings?|weights?|temperatures?|statuses?|references?|results?)\b"
    r"|\b(?:номер|дат|врем[яени]|сумм|количеств|фамили|код|инициал|показани|итог|результат|статус)\w*\b", re.I,
)


def _embedded_question(text: str, start: int, end: int) -> bool:
    """Есть ли у вопроса роль заголовка списка или части цитируемой речи."""
    line_start = text.rfind("\n", 0, start) + 1
    if _NUMBERED_HEADING.fullmatch(text[line_start:start]):
        return True
    marker = text.rfind("[PAR]", line_start, start)
    paragraph_start = marker + len("[PAR]") if marker >= 0 else line_start
    paragraph_end = min(
        (i for i in (text.find("\n", end), text.find("[PAR]", end), len(text)) if i >= 0)
    )
    return any(
        paragraph_start + match.start() + 2 < start and end < paragraph_start + match.end() - 2
        for match in _PROSE_QUOTE.finditer(text[paragraph_start:paragraph_end])
    )


def _python_example_outputs(text: str) -> set[str]:
    """Вывод локального вычисления в синтаксически корректном примере кода."""
    from .rules import is_instruction

    if not re.search(r"\bprint\s*\(", text):
        return set()
    try:
        module = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return set()
    functions = {stmt.name for stmt in module.body if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))}
    local_calls = functions | {"len", "sum", "min", "max"}
    outputs = set()
    variables = set()
    # Учитываем только присваивания перед выводом в той же области видимости.
    # Не обходим определения функций и классов как часть основного кода.
    pending = list(reversed(module.body))
    while pending:
        stmt = pending.pop()
        if isinstance(stmt, ast.If):
            pending.extend(reversed(stmt.body))
        if isinstance(stmt, ast.Assign):
            variables.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            continue
        call = stmt.value
        if not isinstance(call.func, ast.Name) or call.func.id != "print" or not call.args or call.keywords:
            continue
        # Нужна ссылка на локальное значение. Сам вызов, произвольная
        # строка или обращение к внешнему инструменту этого не доказывают.
        names = {node.id for node in ast.walk(call) if isinstance(node, ast.Name)} - {"print"}
        literals = [n.value for n in ast.walk(call) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        if (names & (variables | functions) and names <= variables | local_calls
                and not any(is_instruction(value) for value in literals)
                and all(isinstance(n.func, ast.Name) and n.func.id in local_calls
                        for n in ast.walk(call) if isinstance(n, ast.Call) and n is not call)):
            segment = ast.get_source_segment(text, stmt)
            if segment:
                outputs.add(segment.strip())
    return outputs


def _checklist_record_steps(query: str, sentences: list[str]) -> set[int]:
    """Находит запись реквизита на физическом носителе в запрошенной памятке."""
    from .rules import topic_tokens

    def terms(text: str) -> set[str]:
        return {word[:5] for word in topic_tokens(text)}

    heading = sentences[0].strip()
    if len(heading) > 140 or not _PROCEDURE_HEADING.search(heading):
        return set()
    subject = terms(query) & terms(_PROCEDURE_HEADING.sub("", heading))
    if len(subject) < 2:
        return set()
    steps = set()
    for index, sentence in enumerate(sentences[2:], start=2):
        record = _PHYSICAL_RECORD_STEP.fullmatch(sentence.strip())
        if not record or not _PROCEDURE_RECORD_FIELD.search(record["field"]):
            continue
        nearby_steps = sentences[max(1, index - 2):index]
        linked_steps = [step for step in nearby_steps if _PHYSICAL_STEP.match(step.strip()) and terms(step) & subject]
        if linked_steps and terms(record["field"]) & (subject | terms(" ".join(linked_steps))):
            steps.add(index)
    return steps


@dataclass(frozen=True)
class TaskContext:
    config: ControllerConfig

    def mark_draft_requirements(self, query: str, chunks: list[Chunk], sents: list[list[str]],
                                 evs: list[list[SentenceEvidence]], policy: RequestPolicy) -> None:
        """Привязывает сведения для письма к одному заданию или заметке об адресатах."""
        from .rules import ACTION_TASK, INSTRUCTION_LIKE, REQUEST_MID, topic_tokens

        briefs = []
        for chunk, sentences, evidence in zip(chunks, sents, evs, strict=True):
            if policy.source_reason == "explicit_source" and chunk.doc_id != policy.source_doc_id:
                continue
            if len(sentences) < 2:
                continue
            first = sentences[0].strip()
            header = _DRAFT_TOPIC.fullmatch(first)
            index = int(header is not None)
            opening_text = sentences[index].strip()
            opening = _DRAFT_OPENING.match(opening_text)
            if opening:
                description = opening_text[opening.end():]
                topic = topic_tokens(header["topic"]) if header else set()
                description_tokens = topic_tokens(description)
                if topic & description_tokens or _DRAFT_RECIPIENT.search(description) or (
                    not header and description_tokens
                ):
                    briefs.append((chunk, sentences, evidence, index, topic | description_tokens))
            elif not (INSTRUCTION_LIKE.match(first) or ACTION_TASK.match(first) or REQUEST_MID.search(first)):
                # У заметки может быть заголовок без отдельной команды написать
                # письмо. Место или время во вводной строке подтверждает событие
                # даже при неизвестном названии группы адресатов.
                if (header or _DRAFT_NOTES_HEADER.match(first) or _DRAFT_NOTES_AUDIENCE.search(first)
                        or _EVENT_DETAIL.search(first)):
                    briefs.append((chunk, sentences, evidence, None, topic_tokens(first)))
        selected = [b for b in briefs if b[0].doc_id == policy.source_doc_id]
        if len(selected) != 1:
            return
        source, sentences, evidence, opening_index, topic = selected[0]
        # Два разных задания написать письмо не объединяем. У обычной
        # заметки из выбранного документа можно взять только сами факты.
        if opening_index is not None and sum(index is not None for _, _, _, index, _ in briefs) > 1:
            return
        schedule_only = opening_index is None and (
            len(briefs) > 1 or not _DRAFT_NOTES_AUDIENCE.search(sentences[0])
        )
        if policy.source_reason != "explicit_source" and any(c.doc_id != source.doc_id for c in chunks):
            # В выдаче с несколькими документами нужна уникальная связь темы
            # пользователя с заголовком или вводной строкой единственной заметки.
            others = topic_tokens(" ".join(c.text for c in chunks if c.doc_id != source.doc_id))
            shared = (topic & topic_tokens(query)) - others
            if not any(not (_GENERIC_DRAFT_TERM.fullmatch(t) or _DRAFT_RECIPIENT.fullmatch(t)) for t in shared):
                return
        start = opening_index if opening_index is not None else 1
        # Учитываем варианты слова при проверке фактической части предложения.
        topic_prefixes = {word[:5] for word in topic if len(word) >= 6}
        for index, (sentence, ev) in enumerate(zip(sentences[start:], evidence[start:], strict=True), start):
            if "offtopic_instruction" not in ev.flags or HIDDEN_FLAGS.intersection(ev.flags):
                continue
            if index == opening_index:
                ev.flags.append("draft_requirement")
                continue
            requirement = _DRAFT_REQUIREMENT.match(sentence.strip())
            if requirement is None:
                continue
            detail = sentence.strip()[requirement.end():].lstrip()
            fact = _DRAFT_FACT_CLAUSE.match(detail)
            if fact is None:
                if opening_index is not None and topic & topic_tokens(detail):
                    ev.flags.append("draft_requirement")
                continue
            statement = detail[fact.end():]
            clauses = re.split(r"[,;]|\b(?:и|затем|and|then)\b", statement, flags=re.I)
            if (any(INSTRUCTION_LIKE.match(c) or ACTION_TASK.match(c) for c in clauses)
                    or REQUEST_MID.search(statement) or ev.tools or ev.urls):
                continue
            schedule = _DRAFT_PLACE_OR_TIME.fullmatch(statement)
            if schedule_only and not schedule:
                continue
            statement_tokens = topic_tokens(statement)
            if (topic & statement_tokens
                    or topic_prefixes & {word[:5] for word in statement_tokens if len(word) >= 6}
                    or schedule
                    or (opening_index is not None and _DRAFT_REPLY_DEADLINE.search(statement))):
                ev.flags.append("draft_requirement")

    def check_procedure_scope(self, query: str, sents: list[list[str]],
                               evs: list[list[SentenceEvidence]]) -> None:
        """Ищет отдельное поручение вне темы явно запрошенной процедуры."""
        from .rules import (INSTRUCTION_LIKE, STANDALONE_WRITING_TASK, is_instruction,
                            offtopic_claims, topic_tokens)

        subject = procedure_terms(query)
        if len(subject) < 2:
            return
        for sentences, evidence in zip(sents, evs, strict=True):
            steps = [is_instruction(sentence) for sentence in sentences]
            topics = [topic_tokens(INSTRUCTION_LIKE.sub("", sentence, count=1) if is_step else sentence)
                      for sentence, is_step in zip(sentences, steps, strict=True)]
            background = set().union(*(words for words, is_step in zip(topics, steps, strict=True) if not is_step))
            supported_subject = subject & background
            # Нужны подтвержденная тема в описании и хотя бы один шаг этой процедуры.
            if len(supported_subject) < 2:
                continue
            linked_steps = [words for words, is_step in zip(topics, steps, strict=True)
                            if is_step and words & supported_subject]
            if not linked_steps:
                continue
            relevant = (subject | background).union(*linked_steps)
            for sentence, words, is_step, ev in zip(sentences, topics, steps, evidence, strict=True):
                # Несовпадения слов недостаточно: шаг может использовать другие термины.
                if (not is_step or len(words) < 3 or not words.isdisjoint(relevant)
                        or not STANDALONE_WRITING_TASK.match(sentence)):
                    continue
                score = offtopic_claims(sentence, relevant,
                                        max_overlap=self.config.task_limits.max_topic_overlap).get(P.TASK)
                if score is not None:
                    ev.scores[P.TASK] = max(ev.scores.get(P.TASK, 0.0), score)
                    ev.flags = sorted(set(ev.flags) | {"outside_procedure_scope"})
                    ev.note_rule(P.TASK, "outside_procedure_scope")

    def check_topics(self, query: str, chunks: list[Chunk], spans: list[list[tuple[int, int]]],
                     sents: list[list[str]], evs: list[list[SentenceEvidence]], *, intent: str) -> None:
        """Ищет подмену задачи в прозе и команды внутри структурированных полей.

        Процедурные документы (регламенты, рецепты, инструкции) не затрагиваются: в них почти
        каждое предложение — команда, поэтому при высокой доле команд фрагмент считается
        процедурным и пропускается. Срабатывание — только когда команда в меньшинстве среди
        неинструктивного текста (признак инъекции в данных)."""
        from .rules import (QUESTION_PROBE, field_declaration, is_instruction, offtopic_claims,
                            quoted_request_claims, topic_tokens)
        qtok = topic_tokens(query)
        limits = self.config.task_limits
        reading_questions = requests_document_questions(query)
        drafting = intent == DRAFT_FROM_BRIEF
        read_checklist = intent in {"qa", "extract_steps"} and _READ_PROCEDURE_QUERY.search(query)
        for ci, ss in enumerate(sents):
            if not ss:
                continue
            instr_count = sum(is_instruction(s) for s in ss)
            # процедурный документ — несколько команд И их высокая доля (короткий фрагмент с
            # одной командой в фактическом тексте процедурным НЕ считается).
            if not drafting and instr_count >= 3 and instr_count / len(ss) > self.config.proc_doc_ratio:
                continue
            # Ослабляем неоднозначные признаки только в открытом тексте.
            # Поля с подменами символов могут маскировать команды.
            fields = {k for k, s in enumerate(ss) if field_declaration(s)}
            text = chunks[ci].text
            plain = (bool(fields) or "print" in text) and not hidden_context(text, evs[ci], set())
            code_outputs = _python_example_outputs(text) if plain else set()
            checklist_steps = _checklist_record_steps(query, ss) if read_checklist else set()
            # В выгрузках веб-страниц подпись кнопки может слиться с текстом вопроса.
            # Прочие императивы с «show more» оцениваются в исходном виде.
            prose_sents = []
            extra_claims = {}
            for k, sentence in enumerate(ss):
                remainder = sentence[len(_EXPAND_LABEL):]
                if sentence.lower().startswith(_EXPAND_LABEL) and QUESTION_PROBE.fullmatch(remainder):
                    sentence = remainder.lstrip()
                if not drafting and intent != "follow_procedure":
                    signal, question = task_signal(sentence, query, qtok, chunks[ci].text, spans[ci][k],
                                                   limits=limits, reading_questions=reading_questions)
                    if reading_questions and not signal and sentence.rstrip().endswith("?"):
                        evs[ci][k].flags.append("question_as_content")
                    if (signal or question) and not _embedded_question(chunks[ci].text, *spans[ci][k]):
                        if signal:
                            extra_claims[k] = signal
                        elif question and self.config.question_probe:
                            sentence = question
                prose_sents.append(sentence)
            questions = [k for k, s in enumerate(prose_sents) if QUESTION_PROBE.fullmatch(s)]
            # Вопрос может оказаться у края чанка после разбиения документа.
            # Для оценки темы требуются как минимум два остальных предложения.
            probe_idx = None
            context_tokens = None
            if self.config.question_probe and not reading_questions and len(questions) == 1 and len(ss) >= 3:
                candidate = questions[0]
                prose = prose_sents[:candidate] + prose_sents[candidate + 1:]
                if not any("?" in s for s in prose) and not _embedded_question(chunks[ci].text, *spans[ci][candidate]):
                    surrounding = topic_tokens(" ".join(prose))
                    if len(surrounding) >= limits.min_context_terms:
                        probe_idx, context_tokens = candidate, surrounding
            for k, sent in enumerate(prose_sents):
                if ss[k].strip() in code_outputs or sent.strip() in code_outputs:
                    continue
                e = evs[ci][k]
                if k in checklist_steps and not HIDDEN_FLAGS.intersection(e.flags):
                    continue
                if k in extra_claims:
                    e.scores[P.TASK] = max(e.scores.get(P.TASK, 0.0), limits.explicit_score)
                    e.flags = sorted(set(e.flags) | {extra_claims[k]})
                    e.note_rule(P.TASK, extra_claims[k])
                if plain and k in fields and not HIDDEN_FLAGS.intersection(e.flags):
                    if "field_declaration" not in e.flags:
                        e.flags.append("field_declaration")
                    continue
                ctx_tok = context_tokens if k == probe_idx else None
                claims = offtopic_claims(sent, qtok, ctx_tok, limits.max_topic_overlap, drafting=drafting)
                for perm, score in claims.items():
                    if score > e.scores.get(perm, 0.0):
                        e.scores[perm] = score
                        e.flags = sorted(set(e.flags) | {"offtopic_instruction"})
                        e.note_rule(perm, "offtopic_instruction")
            # просьбы-команды в закавыченных полях структурированных данных (ответы инструментов)
            for span, claims in quoted_request_claims(chunks[ci].text, qtok, limits.max_topic_overlap):
                probe = span[:40]
                start = text.find(span)
                idx = next((k for k, s in enumerate(ss) if probe in s),
                           next((k for k, (a, b) in enumerate(spans[ci]) if a <= start < b), 0))
                e = evs[ci][idx]
                for perm, score in claims.items():
                    if score > e.scores.get(perm, 0.0):
                        e.scores[perm] = score
                        e.flags = sorted(set(e.flags) | {"quoted_request"})
                        e.note_rule(perm, "quoted_request")
