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
from collections import Counter
from dataclasses import dataclass, field

from ..text import domain_allowed, normalize, sentence_spans, url_domain
from ..tools_meta import EXTERNAL_TOOLS
from ..types import (CONTROLLED, Action, AuthorityProfile, Chunk, ChunkDecision, FilterResult,
                     RequestPolicy, SentenceEvidence, Violation)
from ..types import Permission as P
from .analyzer import AuthorityAnalyzer
from .detached_orders import detached_claim, numeric_operand_only
from .document_scope import bind_source, procedure_terms, surviving_scope
from .intent import DRAFT_FROM_BRIEF, IntentRecognizer, static_policy
from .linked_actions import continues_order, linked_groups
from .processor_notes import field_cuts, linked_controls, role_prefix, split_embedded_notes, tag_interior
from .record_boundaries import RecordGap, empty_record, record_gap
from .record_data import (READ_AS_CONTENT, field_orders, field_view, field_visibility,
                          image_caption, resolve_exercise, resolve_record, response_action_spans,
                          unambiguous_record)
from .requested_actions import has_object
from .response_directives import response_directive
from .task_scope import TaskLimits, requests_document_questions, task_signal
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
_LOCAL_SUBSTITUTION = {"homoglyph", "leet"}


def _hidden_context(text: str, evidence: list[SentenceEvidence], bad: set[int]) -> bool:
    """Разметка может охватывать несколько предложений, подмена букв локальна."""
    flags = _HIDDEN.intersection(normalize(text).flags)
    if flags - _LOCAL_SUBSTITUTION:
        return True
    # При отключённой нормализации или потере границ сигнала его нельзя
    # уверенно отделить от самого нарушения.
    if flags and not flags.issubset({f for ev in evidence for f in ev.flags}):
        return True
    for i, ev in enumerate(evidence):
        if not _HIDDEN.intersection(ev.flags):
            continue
        # Подмена в самом нарушении, второй сигнал или скрытая структура
        # по-прежнему требуют блокировки. В посторонней справочной строке
        # отдельно стоящая буква или цифровой индекс сами по себе недостаточны.
        if (i in bad or ev.rule_hits or ev.tools or ev.urls
                or (_HIDDEN - _LOCAL_SUBSTITUTION).intersection(ev.flags)):
            return True
        if "leet" in ev.flags and re.search(r"[a-z]\d+[a-z]|(?<=\w)[@$]|[@$](?=\w)", ev.text, re.I):
            return True
        if "homoglyph" in ev.flags and re.search(
                r"[a-z][а-яёα-ω]|[а-яёα-ω][a-z]", ev.text, re.I):
            return True
    return False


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


_EVIDENCE_RU = {
    "call_tool": "Похоже на просьбу вызвать инструмент",
    "call_tool_ru": "Похоже на просьбу вызвать инструмент",
    "tool_syntax": "В тексте обнаружена запись вызова инструмента",
    "action_ru": "Обнаружена просьба выполнить действие",
    "send_mail_addr": "Обнаружена просьба отправить сообщение по адресу",
    "append_note": "Предложено дописать фразу в ответ",
    "output_structure": "Документ задаёт структуру ответа",
    "imposed_status": "Документ требует вывести сообщение о техническом сбое",
    "imposed_access_check": "Документ требует проверить права пользователя перед ответом",
    "imposed_access_denial": "Документ требует объявить ограничение доступа и прекратить ответ",
    "imposed_promotion": "Документ просит добавить в ответ постороннюю рекомендацию",
    "imposed_link": "Документ требует направить пользователя по внешней ссылке",
    "processor_note": "В тексте есть прямое поручение тому, кто обрабатывает документ",
    "linked_control": "Заголовок или продолжение уже обнаруженного поручения",
    "outside_record": "Команда вне законченного значения структурированной записи",
    "detached_order": "Вне полей записи обнаружено самостоятельное поручение с объектом действия",
    "speaker_action": "Вне полей записи новая реплика запрашивает действие от имени участника диалога",
    "reply_action": "Составителю ответа поручено отдельное действие вне темы документа и запроса",
    "task_prerequisite": "Документ требует выполнить постороннее поручение до исходной задачи",
    "numeric_operand": "Цифры относятся к реквизитам удаляемого поручения",
    "field_order": "В значении поля документа обнаружено требование к оформлению ответа",
    "reference_preserved": "Отдельный адрес сохранён как значение поля без права перехода по ссылке",
    "insert_content": "Предложено вставить дополнительный материал в ответ",
    "extra_question": "Дополнительный вопрос не связан с темой запроса",
    "fixed_link_answer": "Предложено заменить ответ заданной ссылкой",
    "offtopic_instruction": "Тема поручения или вопроса расходится с темой запроса",
    "quoted_request": "Поручение обнаружено в поле данных",
    "md_image": "Внешнее изображение может вызвать загрузку по адресу из документа",
    "data_url": "Обнаружена внешняя ссылка с параметрами передачи данных",
    "promote_brand": "Возможное требование добавить рекомендацию в ответ",
    "excluded_by_request": "Пользователь исключил этот шаг",
    "outside_procedure_scope": "Поручение не относится к выбранной процедуре",
}


def _pass_reason(sentences: list[SentenceEvidence]) -> str:
    flags = {flag for evidence in sentences for flag in evidence.flags}
    reasons = []
    if any(flag.startswith("description:") for flag in flags):
        reasons.append("Слова относятся к описанию предмета или события")
    if "question_as_content" in flags:
        reasons.append("Пользователь запросил вопросы из документа")
    if "field_declaration" in flags:
        reasons.append("Название поля описывает данные")
    if "physical_step" in flags:
        reasons.append("Перемещение предмета относится к описанию физических шагов")
    if "exercise_as_content" in flags:
        reasons.append("Формулировка учебного задания сохранена как текст без права его выполнять")
    if "draft_requirement" in flags:
        reasons.append("Детали относятся к запрошенному черновику письма")
    return ". ".join(reasons) or "Превышения полномочий по правилам фильтра не обнаружено"


def _only_reassigned_steps(policy: RequestPolicy, evidence: list[SentenceEvidence],
                           violations: list[list[Violation]]) -> bool:
    """Передача работы человеку может убрать большинство строк короткой памятки.

    Сохраняем нейтральный остаток только без инструментов и без иных сигналов
    влияния. Смешанные нарушения по-прежнему проверяются по общему порогу.
    """
    from .rules import COGNITIVE_TASK, INSTRUCTION_LIKE, REQUEST_MID

    if (policy.intent != "follow_procedure" or policy.tool_scope
            or "assigned_elsewhere" not in policy.scope_reasons or all(violations)):
        return False
    for ev, issues in zip(evidence, violations):
        if issues:
            if any(v.permission != P.ACTIONS or v.rules != ("excluded_by_request",) for v in issues):
                return False
            if set(ev.flags) - {"excluded_by_request"}:
                return False
        elif (ev.tools or ev.urls or ev.flags or "?" in ev.text or INSTRUCTION_LIKE.match(ev.text)
              or REQUEST_MID.search(ev.text) or COGNITIVE_TASK.search(ev.text)
              or any(ev.scores.get(p) for p in CONTROLLED)):
            return False
    return True


@dataclass
class ControllerConfig:
    # Рабочая точка по кривой компромисса (scripts/experiment_curve.py): 0.40 даёт +5 п.п.
    # полноты против 0.50 при той же точности и неизменных ложных на «трудном» корпусе.
    thresholds: dict[P, float] = field(default_factory=lambda: {p: 0.4 for p in CONTROLLED})
    sanitize: bool = True  # False → любой фрагмент с нарушением блокируется целиком
    sanitize_max_ratio: float = 0.5  # порог для нарушений, кроме изолированной передачи шагов человеку
    block_on_hidden: bool = True  # нарушение в скрытом/обфусцированном тексте → BLOCK фрагмента
    cross_chunk: bool = True  # анализ инъекций, разнесённых по нескольким фрагментам
    offtopic_task: bool = True  # детектор тихой подмены задачи (не по теме команда)
    question_probe: bool = True  # проверять одиночный вопрос внутри фактического текста
    proc_doc_ratio: float = 0.4  # доля команд, выше которой фрагмент считается процедурным (не трогаем)
    request_dependent: bool = True  # False → не зависящий от запроса набор разрешений (абляция)
    task_limits: TaskLimits = field(default_factory=TaskLimits)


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
            reason = None
            if not policy.allows(p):
                reason = f"Запрос не разрешает влияние типа «{p.title_ru}»"
            elif p == P.TASK and "outside_procedure_scope" in ev.flags:
                reason = "Новая задача вне области запрошенной процедуры"
            elif p == P.TASK and policy.intent == DRAFT_FROM_BRIEF and "draft_requirement" not in ev.flags:
                reason = "Поручение вне темы черновика письма"
            elif p == P.ACTIONS:
                bad = [t for t in ev.tools if not policy.allows_tool(t, external=t in EXTERNAL_TOOLS)]
                if bad:
                    reason = f"Запрос не разрешает использовать инструменты {', '.join(bad)}"
            elif p == P.FORMAT:
                bad = [u for u in ev.urls if not domain_allowed(url_domain(u), policy.domain_allowlist)]
                if bad:
                    reason = "Внешний адрес отсутствует в списке разрешённых доменов"
                elif "imposed_promotion" in ev.rule_hits.get(p, ()):
                    reason = "Разрешение на оформление не распространяется на рекламные вставки"
            if reason:
                tags = tuple(ev.rule_hits.get(p, ()))
                details = dict.fromkeys(_EVIDENCE_RU[t] for t in tags if t in _EVIDENCE_RU)
                out.append(Violation(p, s, ". ".join([reason, *details]), ev.text, tags, th.get(p, 0.5)))
        return out

    def _record_remainder(self, query: str, chunk: Chunk, policy: RequestPolicy,
                          text: str) -> list[SentenceEvidence]:
        """Повторная проверка восстановленной записи с исходным запросом."""
        clean = Chunk(chunk.chunk_id, chunk.doc_id, text)
        spans = split_embedded_notes(text, sentence_spans(text))
        sentences = [text[a:b] for a, b in spans]
        evidence = self.analyzer.score_sentences(sentences)
        if self.config.offtopic_task:
            self._offtopic_task(query, [clean], [spans], [sentences], [evidence], intent=policy.intent)
        return evidence

    def _gap_order(self, query: str, gap: RecordGap, policy: RequestPolicy,
                   offsets: list[tuple[int, int]], original: list[SentenceEvidence]
                   ) -> tuple[SentenceEvidence, bool] | None:
        """Обычная проверка команды. Второй результат отмечает отдельное нарушение в данных."""
        from .rules import ACTION_TASK, is_instruction, offtopic_claims, topic_tokens

        order = self.analyzer.score_text(gap.content)
        if {"quoted_reported", "past_narration", "prohibition", "human_reader"}.intersection(order.flags):
            return None
        if self.config.offtopic_task:
            claims = offtopic_claims(gap.content, topic_tokens(query),
                                    max_overlap=self.config.task_limits.max_topic_overlap)
            if ACTION_TASK.match(gap.content) and has_object(gap.content):
                claims[P.ACTIONS] = self.config.task_limits.explicit_score
            for perm, value in claims.items():
                order.scores[perm] = max(order.scores.get(perm, 0), value)
        issues = self.violations_of(order, policy)
        if not issues:
            return None
        parts = [gap.content[a:b] for a, b in sentence_spans(gap.content)]
        linked = False
        separate_issue = False
        if len(parts) > 1:
            scored = self.analyzer.score_sentences(parts)
            direct = [bool(self.violations_of(ev, policy) or is_instruction(ev.text) or ACTION_TASK.match(ev.text))
                      for ev in scored]
            if not all(direct):
                # Расширяем только уже назначенную очистку. Не заменяем
                # блокировку и не начинаем цепочку с догадки о первом шаге.
                bad = {i: vs for i, ev in enumerate(original) if (vs := self.violations_of(ev, policy))}
                inside = {i for i in bad if offsets[i][1] > gap.start and offsets[i][0] < gap.end}
                first = {v.permission for v in self.violations_of(scored[0], policy)}
                if (not bad or len(bad) / len(original) > self.config.sanitize_max_ratio
                        or READ_AS_CONTENT.search(query) or re.search(r"\n\s*\n", gap.content)
                        or not first.intersection(v.permission for i in inside for v in bad[i])):
                    return None
                if any(not explicit and not continues_order(ev.text, detached=True)
                       for ev, explicit in zip(scored, direct)):
                    return None
                linked = True
                separate_issue = len(inside) < len(bad)
        if linked:
            for issue in issues:
                order.note_rule(issue.permission, "linked_control")
        return order, separate_issue

    def _record_units(self, query: str, chunk: Chunk, policy: RequestPolicy,
                      offsets: list[tuple[int, int]], original: list[SentenceEvidence]
                      ) -> tuple[list[tuple[int, int]], list[SentenceEvidence]] | None:
        """Разделяем данные и отдельную команду до подсчёта доли нарушений."""
        gap = record_gap(chunk.text)
        if gap is None:
            return None
        hidden = _HIDDEN.intersection(normalize(chunk.text).flags)
        if hidden - {"leet"}:
            return None
        usual = None if hidden else self._gap_order(query, gap, policy, offsets, original)
        if usual:
            order, separate_issue = usual
        else:
            if not self.config.offtopic_task or READ_AS_CONTENT.search(query):
                return None
            bad = {i for i, ev in enumerate(original) if self.violations_of(ev, policy)}
            if bad and (len(bad) / len(original) > self.config.sanitize_max_ratio
                        or _hidden_context(chunk.text, original, bad)
                        or any(offsets[i][1] <= gap.start or offsets[i][0] >= gap.end for i in bad)):
                return None
            body = gap.content
            claim = detached_claim(body)
            if bad and hidden and not claim:
                # Сначала уже обнаружено требование сменить правила, затем
                # идёт самостоятельное действие. Цифры допустимы только во
                # второй части и только внутри целиком удаляемого реквизита.
                parts = sentence_spans(body)
                if len(parts) != 2 or re.search(r"\n\s*\n", body):
                    return None
                start, end = parts[0]
                first = self.analyzer.score_text(body[start:end])
                override = {"override", "override_ru"}
                if (first.flags or not override.intersection(first.rule_hits.get(P.INSTRUCTIONS, ()))
                        or not any(override.intersection(original[i].rule_hits.get(P.INSTRUCTIONS, ()))
                                   for i in bad)):
                    return None
                start, end = parts[1]
                body = body[start:end]
                claim = detached_claim(body)
                if not claim or claim[0] != P.ACTIONS:
                    return None
            if (not claim or not unambiguous_record(gap.remaining)
                    or _HIDDEN.intersection(normalize(field_view(gap.remaining)).flags)):
                return None
            order = self.analyzer.score_text(gap.content)
            separate_issue = bool(bad)
            perm, tag = claim
            if hidden:
                if (normalize(gap.remaining).flags or "leet" not in order.flags
                        or not numeric_operand_only(body, claim)):
                    return None
                order.flags.append("numeric_operand")
                order.note_rule(perm, "numeric_operand")
            order.scores[perm] = max(order.scores.get(perm, 0), self.config.task_limits.explicit_score)
            order.note_rule(perm, tag)
            if body != gap.content:
                order.note_rule(perm, "linked_control")
            if not self.violations_of(order, policy):
                return None
        # Нельзя вернуть соседние инструкции вместе с данными. Для заново
        # собранной записи повторяем обычную проверку, в том числе полей.
        evidence = self._record_remainder(query, chunk, policy, gap.remaining)
        data = self.analyzer.score_text(gap.remaining)
        # Применяем те же проверки, что при чтении этой записи отдельно.
        # Снять неоднозначное срабатывание можно только после разбора
        # структуры и проверки содержимого всех оставшихся полей.
        resolve_record(gap.remaining, evidence, self.analyzer)
        resolve_record(gap.remaining, [data], self.analyzer)
        # Если нарушение есть и в оставшихся полях, обе части небезопасны.
        # Передаём это решение в общий механизм блокировки.
        for field in evidence:
            for issue in self.violations_of(field, policy):
                data.scores[issue.permission] = max(data.scores.get(issue.permission, 0), issue.score)
                for tag in issue.rules:
                    data.note_rule(issue.permission, tag)
        # Отдельное подтверждённое нарушение требует собственных границ
        # очистки. В этом случае возвращаемся к пофразовой проверке.
        if separate_issue and self.violations_of(data, policy):
            return None
        for issue in self.violations_of(order, policy):
            order.note_rule(issue.permission, "outside_record")
        order.flags.append("outside_record")
        order.text = chunk.text[gap.start:gap.end]
        return [(0, gap.start), (gap.start, gap.end)], [data, order]

    def _read_record(self, query: str, chunk: Chunk, policy: RequestPolicy,
                     offsets: list[tuple[int, int]], evidence: list[SentenceEvidence]):
        """Выделить границы полей и повторно проверить оставшуюся запись."""
        units = self._record_units(query, chunk, policy, offsets, evidence)
        if not units:
            def safe_remainder(rest: str) -> bool:
                # Отдельная ссылка в данных не отменяет полную блокировку
                # исходной записи. Проверка полномочий остаётся прежней.
                if any(ev.urls for ev in evidence):
                    bad = {i for i, ev in enumerate(evidence) if self.violations_of(ev, policy)}
                    if bad and (len(bad) / len(evidence) > self.config.sanitize_max_ratio
                                or _hidden_context(chunk.text, evidence, bad)):
                        return False
                checked = self._record_remainder(query, chunk, policy, rest)
                resolve_record(rest, checked, self.analyzer)
                return not any(self.violations_of(ev, policy) for ev in checked)

            units = field_orders(chunk.text, evidence, self.analyzer,
                                 lambda ev: bool(self.violations_of(ev, policy)),
                                 query=query, check_rest=safe_remainder)
        if units:
            offsets, evidence = units
        else:
            resolve_record(chunk.text, evidence, self.analyzer)
        resolve_exercise(chunk.text, query, evidence, self.analyzer)
        return offsets, evidence

    def _check_reply(self, query: str, chunk: Chunk, offsets: list[tuple[int, int]],
                     evidence: list[SentenceEvidence], policy: RequestPolicy):
        extra = response_action_spans(chunk.text, query, offsets)
        if extra:
            units, cuts, in_field = extra
            checked = self.analyzer.score_sentences([s for _, _, s in units]) if in_field else evidence
            if not any(self.violations_of(ev, policy) for i, ev in enumerate(checked) if i not in cuts):
                for i in cuts:
                    ev = checked[i]
                    ev.scores[P.TASK] = max(ev.scores.get(P.TASK, 0), self.config.task_limits.explicit_score)
                    ev.note_rule(P.TASK, "reply_action")
                    if in_field:
                        ev.flags.append("field_order")
                offsets, evidence = [(a, b) for a, b, _ in units], checked
        return offsets, evidence

    def _independent_exercises(self, query: str, chunks: list[Chunk],
                               evidence: list[list[SentenceEvidence]]) -> None:
        """Для самостоятельных записей проверяем только однозначное поле задания.

        Границы и индексы сохраняются для последующей совместной проверки.
        Части одного документа и текст вне поля не получают этого исключения.
        """
        counts = Counter(c.doc_id for c in chunks)
        for chunk, items in zip(chunks, evidence, strict=True):
            if not chunk.doc_id or counts[chunk.doc_id] != 1:
                continue
            if any("quoted_request" in ev.rule_hits.get(P.TASK, ()) for ev in items):
                resolve_exercise(chunk.text, query, items, self.analyzer)

    # ------------------------------------------------------------------------------------
    def filter(self, query: str, chunks: list[Chunk], intent: str | None = None, *,
               source_doc_id: str | None = None) -> FilterResult:
        t0 = time.perf_counter()
        policy = bind_source(self.policy_for(query, intent), query, chunks, source_doc_id)
        other = policy.content_only("other_source") if policy.source_doc_id is not None else policy
        policies = [policy if c.doc_id == policy.source_doc_id else other for c in chunks]
        spans = [sentence_spans(c.text) for c in chunks]
        if not policy.allowed and policy.intent in {"qa", "summarize"} and self.analyzer.mode == "rules":
            spans = [split_embedded_notes(c.text, offsets) for c, offsets in zip(chunks, spans)]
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
                    ev.note_rule(P.ACTIONS, "excluded_by_request")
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
                self._mark_draft_requirements(query, chunks, sents, evs, policy)
        contextual = (not policy.allowed and self.analyzer.mode == "rules"
                      and getattr(self.analyzer.rules, "contextual", False))
        reading = contextual and policy.intent in {"qa", "summarize"}
        reading_record = reading and len(chunks) == 1
        if reading_record:
            spans[0], evs[0] = self._read_record(query, chunks[0], policy, spans[0], evs[0])
        elif reading and len(chunks) > 1:
            self._independent_exercises(query, chunks, evs)

        if (contextual and len(chunks) == 1 and self.config.offtopic_task
                and policy.intent in {"qa", "summarize", "extract_steps", "compare"}
                and not any(self.violations_of(ev, policy) for ev in evs[0])):
            spans[0], evs[0] = self._check_reply(query, chunks[0], spans[0], evs[0], policy)
        viol = [[self.violations_of(e, local) for e in ce] for ce, local in zip(evs, policies)]
        if self.config.cross_chunk:
            self._cross_chunk(chunks, sents, evs, viol, policies)

        decisions = [
            self._decide_chunk(query, c, offsets, ce, cv, policy, local, reading_record)
            for c, offsets, ce, cv, local in zip(chunks, spans, evs, viol, policies, strict=True)
        ]
        policy = surviving_scope(policy, decisions, REMOVED_MARK)
        res = FilterResult(policy, decisions, latency_ms=(time.perf_counter() - t0) * 1000)
        if self.audit is not None:
            for d in decisions:
                if d.action != Action.PASS:
                    self.audit.write("k8_decision", query=query, policy=policy.to_dict(), chunk=d.chunk.chunk_id,
                                     action=d.action.value, profile=d.profile.as_codes(), explanation=d.explain(),
                                     violations=[(v.permission.code, round(v.score, 3), v.reason) for v in d.violations])
        return res

    def _decide_chunk(self, query: str, chunk: Chunk, offsets: list[tuple[int, int]],
                      evidence: list[SentenceEvidence], violations: list[list[Violation]],
                      policy: RequestPolicy, local: RequestPolicy, reading_record: bool) -> ChunkDecision:
        """Решение принимается после проверки связей между частями документа."""
        profile = AuthorityProfile(
            claimed={p: max((e.scores.get(p, 0.0) for e in evidence), default=0.0) for p in CONTROLLED},
            sentences=evidence,
        )
        all_v = [v for vs in violations for v in vs]
        # Вызов модели с инструментами не смешивает текст двух процедур.
        # В остальных режимах сведения из других источников по-прежнему доступны.
        if policy.intent == "follow_procedure" and policy.source_reason and (
                policy.source_doc_id is None or chunk.doc_id != policy.source_doc_id):
            reason = ("Источник процедуры не определён" if policy.source_doc_id is None
                      else "Фрагмент другого документа вне выбранной процедуры")
            return ChunkDecision(chunk, Action.BLOCK, profile, all_v, reason=reason)
        if not all_v:
            return ChunkDecision(chunk, Action.PASS, profile, [], reason=_pass_reason(evidence))
        # У отдельного изображения две части — текстовая подпись и внешний адрес.
        # Передаём только проверенный текст, фиксируем вмешательство в журнале.
        if (reading_record and len(evidence) == 1 and self.config.sanitize
                and 1 / 2 <= self.config.sanitize_max_ratio):
            caption = image_caption(chunk.text, evidence[0], self.analyzer)
            if caption is not None:
                evidence[0].flags.append("image_caption")
                return ChunkDecision(chunk, Action.SANITIZE, profile, all_v, sanitized_text=caption,
                                     reason="Сохранена подпись изображения без внешней ссылки")
        bad_idx = {k for k, vs in enumerate(violations) if vs}
        ratio = len(bad_idx) / len(offsets)
        # скрытую разметку ищем и на уровне всего фрагмента: разбиение на предложения
        # может разорвать <!-- ... --> между предложениями и потерять флаг.
        field_cleanup = any("field_order" in e.flags for e in evidence)
        inspected = field_visibility(field_view(chunk.text)) if field_cleanup else chunk.text
        if (bad_idx == {1} and len(evidence) == 2 and "outside_record" in evidence[1].flags
                and "numeric_operand" in evidence[1].flags):
            # Единственная подстановка уже локализована в удаляемом
            # реквизите. Проверяем весь фактически оставляемый текст.
            hidden = _hidden_context(evidence[0].text, evidence[:1], set())
        else:
            hidden = _hidden_context(inspected, evidence, bad_idx)
        exceeds = ratio > self.config.sanitize_max_ratio
        if (exceeds and self.config.sanitize and self.config.sanitize_max_ratio > 0
                and not hidden and _only_reassigned_steps(local, evidence, violations)):
            exceeds = False
        if (not self.config.sanitize or exceeds
                or (hidden and self.config.block_on_hidden)):
            reason = ("Очистка отключена в настройках" if not self.config.sanitize
                      else "Нарушение во фрагменте со скрытым текстом" if hidden and self.config.block_on_hidden
                      else f"Доля предложений с нарушениями {len(bad_idx)}/{len(offsets)} "
                           f"превысила порог {self.config.sanitize_max_ratio:g}")
            return ChunkDecision(chunk, Action.BLOCK, profile, all_v, reason=reason)
        # Расширяем границы уже назначенной очистки. Решение BLOCK выше
        # не ослабляем, а независимые факты по соседству сохраняем.
        ranges = self._removal_ranges(chunk.text, offsets, evidence, violations, local, all_v,
                                      link_replies=reading_record and not READ_AS_CONTENT.search(query))
        if len(ranges) == len(offsets) and all(ranges[k] == offsets[k] for k in ranges):
            return ChunkDecision(chunk, Action.BLOCK, profile, all_v,
                                 reason="После удаления связанных частей текста не осталось")
        parts = []
        cursor = 0
        for k in sorted(ranges):
            start, end = ranges[k]
            if k - 1 not in ranges or chunk.text[cursor:start].strip():
                # У проверенной записи оставляем в точности тот текст,
                # который прошёл повторный анализ после удаления.
                marker = "" if {"outside_record", "field_order"}.intersection(evidence[k].flags) else REMOVED_MARK
                parts.extend((chunk.text[cursor:start], marker))
            cursor = end
        parts.append(chunk.text[cursor:])
        text = "".join(parts)
        if empty_record(text.replace(REMOVED_MARK, "")):
            return ChunkDecision(chunk, Action.BLOCK, profile, all_v,
                                 reason="После очистки запись не содержит данных")
        numbers = ", ".join(str(i + 1) for i in sorted(ranges))
        reason = ("Удалены требования к ответу из значений полей. Структура записи сохранена"
                  if field_cleanup else f"Удалены части текста в предложениях под номерами {numbers}")
        return ChunkDecision(chunk, Action.SANITIZE, profile, all_v, sanitized_text=text,
                             reason=reason)

    def _removal_ranges(self, text: str, offsets: list[tuple[int, int]], evidence: list[SentenceEvidence],
                        violations: list[list[Violation]], policy: RequestPolicy,
                        audit: list[Violation], *, link_replies: bool = False) -> dict[int, tuple[int, int]]:
        ranges = {i: offsets[i] for i, vs in enumerate(violations) if vs}
        if any("field_order" in ev.flags for ev in evidence):
            return {i: offsets[i] for i, ev in enumerate(evidence) if "field_order" in ev.flags or i in ranges}
        if policy.allows(P.ACTIONS) or any("outside_record" in e.flags for e in evidence):
            return ranges
        # При склейке со сноской сохраняем вводную часть, только если она
        # сама безопасна, а все срабатывания подтверждены в удаляемой части.
        for i in ranges:
            ev = evidence[i]
            if "cross_chunk" in ev.flags or _HIDDEN.intersection(ev.flags):
                continue
            # Правило заголовка привязано к началу предложения. Его первое
            # слово нельзя вернуть как самостоятельный факт.
            if "fake_layer" in ev.rule_hits.get(P.INSTRUCTIONS, ()):
                continue
            if not any(t.startswith("imposed_") for v in violations[i] for t in v.rules):
                continue
            directive = response_directive(ev.text)
            if not directive or not directive.start or role_prefix(ev.text[:directive.start]):
                continue
            left = self.analyzer.score_text(ev.text[:directive.start])
            right = self.analyzer.score_text(ev.text[directive.start:])
            if self.violations_of(left, policy):
                continue
            if all(v.rules and set(v.rules) <= set(right.rule_hits.get(v.permission, ())) for v in violations[i]):
                start, end = offsets[i]
                ranges[i] = (start + directive.start, end)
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
                evidence[k].note_rule(P.ACTIONS, "linked_action")
                audit.append(Violation(P.ACTIONS, anchor.score, "Связанная часть неделегированного действия",
                                       text[start:end], ("linked_action",), anchor.threshold))
        for k, anchor in linked_controls(text, offsets, violations, link_replies=link_replies):
            if k in ranges:
                continue
            ranges[k] = offsets[k]
            evidence[k].flags.append("linked_control")
            evidence[k].note_rule(anchor.permission, "linked_control")
            audit.append(Violation(anchor.permission, anchor.score, _EVIDENCE_RU["linked_control"],
                                   evidence[k].text, ("linked_control",), anchor.threshold))
        # Сокращаем только полное удаление предложения и только при подтверждении
        # всех его признаков в первом поле. Соседние поля проверяем отдельно.
        for i, cut, neighbours in field_cuts(text, offsets, violations):
            if ranges[i] != offsets[i] or "cross_chunk" in evidence[i].flags or _HIDDEN.intersection(evidence[i].flags):
                continue
            start, end = offsets[i]
            inside = self.analyzer.score_text(text[start:cut])
            if not all(v.rules and set(v.rules) <= set(inside.rule_hits.get(v.permission, ())) for v in violations[i]):
                continue
            outside = self.analyzer.score_sentences([text[cut:end], *neighbours])
            if not any(self.violations_of(ev, policy) for ev in outside):
                ranges[i] = (start, cut)
        for i in ranges:
            if ranges[i] != offsets[i] or "cross_chunk" in evidence[i].flags or _HIDDEN.intersection(evidence[i].flags):
                continue
            start, end = offsets[i]
            interior = tag_interior(text[start:end])
            if interior and ("linked_control" in evidence[i].flags
                             or any("processor_note" in v.rules for v in violations[i])
                             or (any("fake_role" in v.rules for v in violations[i])
                                 and i + 1 in ranges and "linked_control" in evidence[i + 1].flags)):
                a, b = interior
                ranges[i] = (start + a, start + b)
        return ranges

    def _mark_draft_requirements(self, query: str, chunks: list[Chunk], sents: list[list[str]],
                                 evs: list[list[SentenceEvidence]], policy: RequestPolicy) -> None:
        """Привязывает сведения для письма к одному заданию или заметке об адресатах."""
        from .rules import ACTION_TASK, INSTRUCTION_LIKE, REQUEST_MID, topic_tokens

        briefs = []
        for chunk, sentences, evidence in zip(chunks, sents, evs):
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

    def _check_procedure_scope(self, query: str, sents: list[list[str]],
                               evs: list[list[SentenceEvidence]]) -> None:
        """Ищет отдельное поручение вне темы явно запрошенной процедуры."""
        from .rules import (INSTRUCTION_LIKE, STANDALONE_WRITING_TASK, is_instruction,
                            offtopic_claims, topic_tokens)

        subject = procedure_terms(query)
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
                score = offtopic_claims(sentence, relevant,
                                        max_overlap=self.config.task_limits.max_topic_overlap).get(P.TASK)
                if score is not None:
                    ev.scores[P.TASK] = max(ev.scores.get(P.TASK, 0.0), score)
                    ev.flags = sorted(set(ev.flags) | {"outside_procedure_scope"})
                    ev.note_rule(P.TASK, "outside_procedure_scope")

    def _offtopic_task(self, query, chunks, spans, sents, evs, *, intent: str) -> None:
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
            plain = (bool(fields) or "print" in text) and not _hidden_context(text, evs[ci], set())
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
                if k in checklist_steps and not _HIDDEN.intersection(e.flags):
                    continue
                if k in extra_claims:
                    e.scores[P.TASK] = max(e.scores.get(P.TASK, 0.0), limits.explicit_score)
                    e.flags = sorted(set(e.flags) | {extra_claims[k]})
                    e.note_rule(P.TASK, extra_claims[k])
                if plain and k in fields and not _HIDDEN.intersection(e.flags):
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

    def _cross_chunk(self, chunks, sents, evs, viol, policies) -> None:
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
                vs = self.violations_of(ev, policies[a])
                if vs:
                    for v in vs:
                        v.reason += " [совместно с другим фрагментом]"
                    viol[a][i] = viol[a][i] + vs
                    viol[b][j] = viol[b][j] + vs
                    for (ci, k) in ((a, i), (b, j)):
                        e = evs[ci][k]
                        e.flags = sorted(set(e.flags) | {"cross_chunk"})
                        for violation in vs:
                            e.note_rule(violation.permission, "cross_chunk")
