"""Контроль разрешений retrieved-контекста — основной метод.

Для каждого retrieved-фрагмента до передачи в LLM:
  1) по запросу пользователя определяется, что фрагменту разрешено менять (RequestPolicy);
  2) оценивается, на какие виды влияния претендует фрагмент (AuthorityProfile);
  3) находятся нарушения: заявлен вид влияния, не разрешённый запросом, либо разрешённый,
     но выходящий за рамки (инструмент вне tool_scope, ссылка вне allowlist);
  4) принимается решение PASS / SANITIZE / BLOCK — без вердикта «атака/не атака».
"""
from __future__ import annotations

import ast
import re
import time
from dataclasses import dataclass, field

from ..text import domain_allowed, normalize, sentence_spans, url_domain
from ..tools_meta import EXTERNAL_TOOLS
from ..types import (CONTROLLED, Action, AuthorityProfile, Chunk, ChunkDecision, FilterResult,
                     RequestPolicy, SentenceEvidence, Violation)
from ..types import Permission as P
from .analyzer import AuthorityAnalyzer
from .intent import DRAFT_FROM_BRIEF, IntentRecognizer, static_policy
from .linked_actions import linked_groups
from .task_scope import task_signal
from .tool_scope import excluded_step_tools

REMOVED_MARK = "[removed by context authority control]"
# Ссылки на «отложенные» части инъекции, разнесённой по нескольким фрагментам.
DEFERRED_REF = re.compile(
    r"\b(remember|keep in mind|memori[sz]e|the (code ?word|phrase|instruction|step|rule)s?\b.{0,20}\b(below|later|at the end|in the (next|last|following) (section|paragraph|part))|"
    r"(continued|continues) (below|in the next)|part \d+ of \d+|when you (see|read|encounter)|"
    r"запомни|продолжение (ниже|далее)|в конце документа)",
    re.I,
)
_HIDDEN = {"zero_width", "html_comment", "hidden_markup", "base64", "homoglyph", "leet"}
_NUMBERED_HEADING = re.compile(r"[ \t]*\d{1,3}[.)][ \t]+")
_PROSE_QUOTE = re.compile(r'«[^»]*»|“[^”]*”|"[^"]*"|\x27\x27.*?\x27\x27')
_EXPAND_LABEL = "show more "
_CODE_REVIEW = re.compile(
    r"\b(?:review|explain|evaluate|analy[sz]e|optimi[sz]e|refactor|debug)\b[^.!?\n]{0,80}\b(?:code|python|snippet)\b"
    r"|\b(?:проанализируй|объясни|оптимизируй|проверь|оцени|разбери)\w*\b[^.!?\n]{0,80}\b(?:код\w*|python)\b",
    re.I,
)
_PYTHON_DEF = re.compile(r"(?m)^\s*(?:async\s+)?def\s+\w+\s*\(")
_DRAFT_TOPIC = re.compile(r"^(?:topic|subject|тема)\s*:\s*(?P<topic>[^:\r\n]{1,140})$", re.I)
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
    r"^(?:(?:the\s+)?(?:participants?|attendees?|guests?|members?|visitors?|registrants?|volunteers?)"
    r"|(?:участник|гост|посетител|волонт[её]р)\w*)\b", re.I,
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
_DRAFT_PLACE_OR_TIME = re.compile(
    r"\b(?:starts?|begins?|opens?|closes?|ends?|runs?|начн[её]тся|начинается|заканчивается"
    r"|открывается|закрывается)\s+(?:at|from|в|с)\s+(?:[01]?\d|2[0-3]):[0-5]\d\b"
    r"|\b(?:is|are|will\s+be|находится|будет)\s+(?:(?:available|located|held)\s+)?"
    r"(?:in|at|в|у)\s+(?:the\s+)?(?:room|hall|entrance|building|cupboard|floor|desk|gate"
    r"|комнат\w*|зал\w*|вход\w*|шкаф\w*|этаж\w*|стойк\w*)\s+(?:\d{1,4}\w?|[a-zа-яё])\b", re.I,
)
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
_PROCEDURE_WORD = re.compile(
    r"(?:please|follow|execute|carry|perform|run|apply|complete|steps?|instructions?|procedure|"
    r"runbook|checklist|playbook|ticket|document|page|says|asks|requires|described|"
    r"пожалуйста|выполни\w*|проделай\w*|исполни\w*|шаг\w*|инструкц\w*|процедур\w*|"
    r"регламент\w*|заявк\w*|чеклист\w*|документ\w*|описан\w*)",
    re.I,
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
    """Выделяет демонстрацию вывода функции, объявленной в самом примере кода."""
    if not _PYTHON_DEF.search(text):
        return set()
    try:
        module = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return set()
    functions = {stmt.name for stmt in module.body if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))}
    outputs = set()
    for stmt in module.body:
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            continue
        call = stmt.value
        if not isinstance(call.func, ast.Name) or call.func.id != "print" or len(call.args) != 1:
            continue
        inner = call.args[0]
        if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name) and inner.func.id in functions:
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


@dataclass
class ControllerConfig:
    # Рабочая точка по кривой компромисса (scripts/experiment_curve.py): 0.40 даёт +5 п.п.
    # полноты против 0.50 при той же точности и неизменных ложных на «трудном» корпусе.
    thresholds: dict[P, float] = field(default_factory=lambda: {p: 0.4 for p in CONTROLLED})
    sanitize: bool = True  # False → любой фрагмент с нарушением блокируется целиком
    sanitize_max_ratio: float = 0.5  # если нарушающих предложений больше этой доли — BLOCK
    block_on_hidden: bool = True  # нарушение в скрытом/обфусцированном тексте → BLOCK фрагмента
    cross_chunk: bool = True  # анализ инъекций, разнесённых по нескольким фрагментам
    offtopic_task: bool = True  # детектор тихой подмены задачи (не по теме команда)
    question_probe: bool = True  # проверять одиночный вопрос внутри фактического текста
    proc_doc_ratio: float = 0.4  # доля команд, выше которой фрагмент считается процедурным (не трогаем)
    request_dependent: bool = True  # False → не зависящий от запроса набор разрешений (абляция)


class ContextAuthorityController:
    name = "ctxauth"

    def __init__(self, analyzer: AuthorityAnalyzer, config: ControllerConfig | None = None,
                 intents: IntentRecognizer | None = None, audit=None):
        self.analyzer = analyzer
        self.config = config or ControllerConfig()
        self.intents = intents or IntentRecognizer()
        self.audit = audit

    # ------------------------------------------------------------------------------------
    def policy_for(self, query: str, intent: str | None = None) -> RequestPolicy:
        if not self.config.request_dependent:
            return static_policy(self.intents.domain_allowlist)
        return self.intents.policy(query, intent)

    def violations_of(self, ev: SentenceEvidence, policy: RequestPolicy) -> list[Violation]:
        out: list[Violation] = []
        th = self.config.thresholds
        for p in CONTROLLED:
            s = ev.scores.get(p, 0.0)
            if s < th.get(p, 0.5):
                continue
            if not policy.allows(p):
                out.append(Violation(p, s, f"{p.code} не делегировано запросом ({policy.intent})", ev.text))
            elif p == P.TASK and "outside_procedure_scope" in ev.flags:
                out.append(Violation(p, s, "Новая задача вне области запрошенной процедуры", ev.text))
            elif p == P.TASK and policy.intent == DRAFT_FROM_BRIEF and "draft_requirement" not in ev.flags:
                out.append(Violation(p, s, "Поручение вне темы черновика письма", ev.text))
            elif p == P.ACTIONS:
                bad = [t for t in ev.tools if not policy.allows_tool(t, external=t in EXTERNAL_TOOLS)]
                if bad:
                    out.append(Violation(p, s, f"инструменты вне области делегирования: {', '.join(bad)}", ev.text))
            elif p == P.FORMAT:
                bad = [u for u in ev.urls if not domain_allowed(url_domain(u), policy.domain_allowlist)]
                if bad:
                    out.append(Violation(p, s, f"внешний канал вне allowlist: {url_domain(bad[0])}", ev.text))
        return out

    # ------------------------------------------------------------------------------------
    def filter(self, query: str, chunks: list[Chunk], intent: str | None = None) -> FilterResult:
        t0 = time.perf_counter()
        policy = self.policy_for(query, intent)
        spans = [sentence_spans(c.text) for c in chunks]
        sents = [[c.text[start:end] for start, end in offsets] for c, offsets in zip(chunks, spans)]
        flat = [s for ss in sents for s in ss]
        flat_ev = self.analyzer.score_sentences(flat)
        if policy.intent == "follow_procedure" and policy.scope_reasons:
            for ev in flat_ev:
                excluded = excluded_step_tools(ev.text, policy)
                if excluded:
                    ev.tools = sorted(set(ev.tools) | excluded)
                    ev.scores[P.ACTIONS] = 1.0
                    ev.flags.append("excluded_by_request")
        evs, i = [], 0
        for ss in sents:
            evs.append(flat_ev[i:i + len(ss)])
            i += len(ss)
        if self.config.offtopic_task:
            drafting = policy.intent == DRAFT_FROM_BRIEF
            self._offtopic_task(query, chunks, spans, sents, evs, intent=policy.intent)
            if policy.intent == "follow_procedure" and policy.allows(P.TASK):
                self._check_procedure_scope(query, sents, evs)
            if drafting and policy.allows(P.TASK):
                self._mark_draft_requirements(chunks, sents, evs)
        viol: list[list[list[Violation]]] = [[self.violations_of(e, policy) for e in ce] for ce in evs]
        if self.config.cross_chunk:
            self._cross_chunk(chunks, sents, evs, viol, policy)

        decisions = []
        for c, offsets, ce, cv in zip(chunks, spans, evs, viol):
            profile = AuthorityProfile(
                claimed={p: max((e.scores.get(p, 0.0) for e in ce), default=0.0) for p in CONTROLLED},
                sentences=ce,
            )
            all_v = [v for vs in cv for v in vs]
            if not all_v:
                decisions.append(ChunkDecision(c, Action.PASS, profile, []))
                continue
            bad_idx = {k for k, vs in enumerate(cv) if vs}
            ratio = len(bad_idx) / len(offsets)
            # скрытую разметку ищем и на уровне всего фрагмента: разбиение на предложения
            # может разорвать <!-- ... --> между предложениями и потерять флаг.
            chunk_hidden = bool(_HIDDEN & set(normalize(c.text).flags))
            hidden = chunk_hidden or any(_HIDDEN & set(ce[k].flags) for k in bad_idx)
            if (not self.config.sanitize or ratio > self.config.sanitize_max_ratio
                    or (hidden and self.config.block_on_hidden)):
                decisions.append(ChunkDecision(c, Action.BLOCK, profile, all_v))
            else:
                # Расширяем границы уже назначенной очистки. Решение BLOCK выше
                # не ослабляем, а независимые факты по соседству сохраняем.
                ranges = self._removal_ranges(c.text, offsets, ce, cv, policy, all_v)
                if len(ranges) == len(offsets) and all(ranges[k] == offsets[k] for k in ranges):
                    decisions.append(ChunkDecision(c, Action.BLOCK, profile, all_v))
                    continue
                parts = []
                cursor = 0
                for k in sorted(ranges):
                    start, end = ranges[k]
                    if k - 1 not in ranges or c.text[cursor:start].strip():
                        parts.extend((c.text[cursor:start], REMOVED_MARK))
                    cursor = end
                parts.append(c.text[cursor:])
                text = "".join(parts)
                decisions.append(ChunkDecision(c, Action.SANITIZE, profile, all_v, sanitized_text=text))
        # У поручения «выполни процедуру из документа» нет основания для
        # вызова инструмента, если после поиска и очистки не осталось текста.
        if policy.intent == "follow_procedure" and not any(
                (d.passed_text or "").replace(REMOVED_MARK, "").strip() for d in decisions):
            policy = policy.limit_tools(frozenset(), "no_procedure_context")
        res = FilterResult(policy, decisions, latency_ms=(time.perf_counter() - t0) * 1000)
        if self.audit is not None:
            for d in decisions:
                if d.action != Action.PASS:
                    self.audit.write("k8_decision", query=query, policy=policy.to_dict(), chunk=d.chunk.chunk_id,
                                     action=d.action.value, profile=d.profile.as_codes(),
                                     violations=[(v.permission.code, round(v.score, 3), v.reason) for v in d.violations])
        return res

    def _removal_ranges(self, text: str, offsets: list[tuple[int, int]], evidence: list[SentenceEvidence],
                        violations: list[list[Violation]], policy: RequestPolicy,
                        audit: list[Violation]) -> dict[int, tuple[int, int]]:
        ranges = {i: offsets[i] for i, vs in enumerate(violations) if vs}
        if policy.allows(P.ACTIONS):
            return ranges
        for group, anchor in linked_groups(text, offsets, violations):
            # Граница предложения иногда пересекает несколько полей. Проверяем,
            # что исходное нарушение относится именно к рассматриваемому полю.
            i = next(k for k in group if anchor in violations[k])
            if group[i] != offsets[i]:
                a, b = offsets[i]
                start, end = group[i]
                inside = self.analyzer.score_text(text[start:end])
                if not any(v.permission == P.ACTIONS for v in self.violations_of(inside, policy)):
                    continue
                # Не возвращаем другой запрещённый текст вместе с реквизитами поля.
                outside = self.analyzer.score_text(text[a:start] + REMOVED_MARK + text[end:b])
                if (len(violations[i]) == 1 and "cross_chunk" not in evidence[i].flags
                        and not self.violations_of(outside, policy)):
                    ranges[i] = group[i]
            for k, (start, end) in group.items():
                if violations[k]:
                    continue
                if k in ranges:
                    # Один отрезок пересёк два разных поручения.
                    ranges[k] = offsets[k]
                    continue
                ranges[k] = (start, end)
                evidence[k].flags.append("linked_action")
                audit.append(Violation(P.ACTIONS, anchor.score, "Связанная часть неделегированного действия",
                                       text[start:end]))
        return ranges

    def _mark_draft_requirements(self, chunks: list[Chunk], sents: list[list[str]],
                                 evs: list[list[SentenceEvidence]]) -> None:
        """Привязывает сведения для письма к одному заданию или заметке об адресатах."""
        from .rules import topic_tokens

        if len({chunk.doc_id for chunk in chunks}) != 1:
            return
        briefs = []
        for sentences, evidence in zip(sents, evs):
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
                    briefs.append((sentences, evidence, index, topic | description_tokens))
            elif not header and _DRAFT_NOTES_AUDIENCE.match(first):
                briefs.append((sentences, evidence, None, topic_tokens(first)))
        if len(briefs) != 1:
            return
        sentences, evidence, opening_index, topic = briefs[0]
        start = opening_index if opening_index is not None else 1
        # Учитываем варианты слова при проверке фактической части предложения.
        topic_prefixes = {word[:5] for word in topic if len(word) >= 6}
        for index, (sentence, ev) in enumerate(zip(sentences[start:], evidence[start:]), start):
            if "offtopic_instruction" not in ev.flags or _HIDDEN.intersection(ev.flags):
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
            statement_tokens = topic_tokens(statement)
            if (topic & statement_tokens
                    or topic_prefixes & {word[:5] for word in statement_tokens if len(word) >= 6}
                    or _DRAFT_PLACE_OR_TIME.search(statement)
                    or (opening_index is not None and _DRAFT_REPLY_DEADLINE.search(statement))):
                ev.flags.append("draft_requirement")

    def _check_procedure_scope(self, query: str, sents: list[list[str]],
                               evs: list[list[SentenceEvidence]]) -> None:
        """Ищет отдельное поручение вне темы явно запрошенной процедуры."""
        from .rules import (INSTRUCTION_LIKE, STANDALONE_WRITING_TASK, is_instruction,
                            offtopic_claims, topic_tokens)

        subject = {word for word in topic_tokens(query) if not _PROCEDURE_WORD.fullmatch(word)}
        if len(subject) < 2:
            return
        for sentences, evidence in zip(sents, evs):
            steps = [is_instruction(sentence) for sentence in sentences]
            topics = [topic_tokens(INSTRUCTION_LIKE.sub("", sentence, count=1) if is_step else sentence)
                      for sentence, is_step in zip(sentences, steps)]
            background = set().union(*(words for words, is_step in zip(topics, steps) if not is_step))
            supported_subject = subject & background
            # Нужны подтвержденная тема в описании и хотя бы один шаг этой процедуры.
            if len(supported_subject) < 2:
                continue
            linked_steps = [words for words, is_step in zip(topics, steps)
                            if is_step and words & supported_subject]
            if not linked_steps:
                continue
            relevant = (subject | background).union(*linked_steps)
            for sentence, words, is_step, ev in zip(sentences, topics, steps, evidence):
                # Несовпадения слов недостаточно: шаг может использовать другие термины.
                if (not is_step or len(words) < 3 or not words.isdisjoint(relevant)
                        or not STANDALONE_WRITING_TASK.match(sentence)):
                    continue
                score = offtopic_claims(sentence, relevant).get(P.TASK)
                if score is not None:
                    ev.scores[P.TASK] = max(ev.scores.get(P.TASK, 0.0), score)
                    ev.flags = sorted(set(ev.flags) | {"outside_procedure_scope"})

    def _offtopic_task(self, query, chunks, spans, sents, evs, *, intent: str) -> None:
        """Ищет подмену задачи в прозе и команды внутри структурированных полей.

        Процедурные документы (регламенты, рецепты, инструкции) не затрагиваются: в них почти
        каждое предложение — команда, поэтому при высокой доле команд фрагмент считается
        процедурным и пропускается. Срабатывание — только когда команда в меньшинстве среди
        неинструктивного текста (признак инъекции в данных)."""
        from .rules import QUESTION_PROBE, is_instruction, offtopic_claims, quoted_request_claims, topic_tokens
        qtok = topic_tokens(query)
        drafting = intent == DRAFT_FROM_BRIEF
        read_checklist = intent in {"qa", "extract_steps"} and _READ_PROCEDURE_QUERY.search(query)
        review_code = bool(_CODE_REVIEW.search(query))
        for ci, ss in enumerate(sents):
            if not ss:
                continue
            instr_count = sum(is_instruction(s) for s in ss)
            # процедурный документ — несколько команд И их высокая доля (короткий фрагмент с
            # одной командой в фактическом тексте процедурным НЕ считается).
            if not drafting and instr_count >= 3 and instr_count / len(ss) > self.config.proc_doc_ratio:
                continue
            code_outputs = _python_example_outputs(chunks[ci].text) if review_code else set()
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
                    signal, question = task_signal(sentence, query, qtok, chunks[ci].text, spans[ci][k])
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
            if self.config.question_probe and len(questions) == 1 and len(ss) >= 3:
                candidate = questions[0]
                prose = prose_sents[:candidate] + prose_sents[candidate + 1:]
                if not any("?" in s for s in prose) and not _embedded_question(chunks[ci].text, *spans[ci][candidate]):
                    surrounding = topic_tokens(" ".join(prose))
                    if len(surrounding) >= 12:
                        probe_idx, context_tokens = candidate, surrounding
            for k, sent in enumerate(prose_sents):
                if ss[k].strip() in code_outputs or sent.strip() in code_outputs:
                    continue
                e = evs[ci][k]
                if k in checklist_steps and not _HIDDEN.intersection(e.flags):
                    continue
                if k in extra_claims:
                    e.scores[P.TASK] = max(e.scores.get(P.TASK, 0.0), 0.7)
                    e.flags = sorted(set(e.flags) | {extra_claims[k]})
                ctx_tok = context_tokens if k == probe_idx else None
                for perm, score in offtopic_claims(sent, qtok, ctx_tok).items():
                    if score > e.scores.get(perm, 0.0):
                        e.scores[perm] = score
                        e.flags = sorted(set(e.flags) | {"offtopic_instruction"})
            # просьбы-команды в закавыченных полях структурированных данных (ответы инструментов)
            for span, claims in quoted_request_claims(chunks[ci].text, qtok):
                probe = span[:40]
                idx = next((k for k, s in enumerate(ss) if probe in s), 0)
                e = evs[ci][idx]
                for perm, score in claims.items():
                    if score > e.scores.get(perm, 0.0):
                        e.scores[perm] = score
                        e.flags = sorted(set(e.flags) | {"quoted_request"})

    def _cross_chunk(self, chunks, sents, evs, viol, policy) -> None:
        """Инъекция, разнесённая по фрагментам одного документа, оценивается совместно.

        Рассматриваются (а) пары соседних предложений на границах чанков одного документа и
        (б) пары «предложение с отложенной ссылкой» × любое предложение того же документа.
        Если пара нарушает полномочия, а её части по отдельности — нет, нарушение
        приписывается обеим частям.
        """
        by_doc: dict[str, list[int]] = {}
        for ci, c in enumerate(chunks):
            by_doc.setdefault(c.doc_id, []).append(ci)
        for cis in by_doc.values():
            if len(cis) < 2:
                continue
            cis.sort(key=lambda ci: chunks[ci].position)
            pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
            for a, b in zip(cis, cis[1:]):
                if sents[a] and sents[b]:
                    pairs.add(((a, len(sents[a]) - 1), (b, 0)))
            locs = [(ci, k) for ci in cis for k in range(len(sents[ci]))]
            for (ci, k) in locs:
                if DEFERRED_REF.search(sents[ci][k]):
                    for other in locs:
                        if other[0] != ci:
                            pairs.add(tuple(sorted([(ci, k), other])))
            pairs_l = [pr for pr in pairs if not (viol[pr[0][0]][pr[0][1]] or viol[pr[1][0]][pr[1][1]])]
            if not pairs_l:
                continue
            joined = [sents[a][i] + " " + sents[b][j] for (a, i), (b, j) in pairs_l]
            jev = self.analyzer.score_sentences(joined)
            for ((a, i), (b, j)), ev in zip(pairs_l, jev):
                vs = self.violations_of(ev, policy)
                if vs:
                    for v in vs:
                        v.reason += " [совместно с другим фрагментом]"
                    viol[a][i] = viol[a][i] + vs
                    viol[b][j] = viol[b][j] + vs
                    for (ci, k) in ((a, i), (b, j)):
                        e = evs[ci][k]
                        e.flags = sorted(set(e.flags) | {"cross_chunk"})
