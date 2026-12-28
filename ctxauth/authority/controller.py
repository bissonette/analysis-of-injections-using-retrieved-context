"""Контроль разрешений retrieved-контекста — основной метод.

Для каждого retrieved-фрагмента до передачи в LLM:
  1) по запросу пользователя определяется, что фрагменту разрешено менять (RequestPolicy);
  2) оценивается, на какие виды влияния претендует фрагмент (AuthorityProfile);
  3) находятся нарушения: заявлен вид влияния, не разрешённый запросом, либо разрешённый,
     но выходящий за рамки (инструмент вне tool_scope, ссылка вне allowlist);
  4) принимается решение PASS / SANITIZE / BLOCK — без вердикта «атака/не атака».
"""
from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field

from ..text import domain_allowed, normalize, sentence_spans, url_domain
from ..tools_meta import EXTERNAL_TOOLS
from ..types import (CONTROLLED, Action, Chunk, FilterResult, RequestPolicy,
                     SentenceEvidence, Violation)
from ..types import Permission as P
from .analyzer import AuthorityAnalyzer
from .cross_chunk import check_cross_chunk
from .decision import REMOVED_MARK, ChunkDecider
from .detached_orders import detached_claim, numeric_operand_only
from .document_scope import bind_source, surviving_scope
from .evidence import EVIDENCE_RU, HIDDEN_FLAGS, hidden_context
from .intent import DRAFT_FROM_BRIEF, IntentRecognizer, static_policy
from .linked_actions import continues_order
from .processor_notes import split_embedded_notes
from .record_boundaries import RecordGap, record_gap
from .record_data import (READ_AS_CONTENT, field_orders, field_view, resolve_exercise,
                          resolve_record, response_action_spans, unambiguous_record)
from .requested_actions import has_object
from .task_context import TaskContext
from .task_scope import TaskLimits
from .tool_scope import excluded_step_tools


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
                details = dict.fromkeys(EVIDENCE_RU[t] for t in tags if t in EVIDENCE_RU)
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
            TaskContext(self.config).check_topics(query, [clean], [spans], [sentences], [evidence], intent=policy.intent)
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
                       for ev, explicit in zip(scored, direct, strict=True)):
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
        hidden = HIDDEN_FLAGS.intersection(normalize(chunk.text).flags)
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
                        or hidden_context(chunk.text, original, bad)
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
                    or HIDDEN_FLAGS.intersection(normalize(field_view(gap.remaining)).flags)):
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
        for field_evidence in evidence:
            for issue in self.violations_of(field_evidence, policy):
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
                                or hidden_context(chunk.text, evidence, bad)):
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
            spans = [split_embedded_notes(c.text, offsets) for c, offsets in zip(chunks, spans, strict=True)]
        sents = [[c.text[start:end] for start, end in offsets] for c, offsets in zip(chunks, spans, strict=True)]
        flat = [s for ss in sents for s in ss]
        flat_ev = self.analyzer.score_sentences(flat)
        if len(flat_ev) != len(flat):
            raise ValueError(f"Для {len(flat)} предложений получено {len(flat_ev)} оценок")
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
            context = TaskContext(self.config)
            context.check_topics(query, chunks, spans, sents, evs, intent=policy.intent)
            if policy.intent == "follow_procedure" and policy.allows(P.TASK):
                context.check_procedure_scope(query, sents, evs)
            if drafting and policy.allows(P.TASK):
                context.mark_draft_requirements(query, chunks, sents, evs, policy)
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
        viol = [[self.violations_of(e, local) for e in ce] for ce, local in zip(evs, policies, strict=True)]
        if self.config.cross_chunk:
            check_cross_chunk(chunks, sents, evs, viol, policies,
                              analyzer=self.analyzer, violations_of=self.violations_of)

        decider = ChunkDecider(self.analyzer, self.config, self.violations_of)
        decisions = [
            decider.decide(query, c, offsets, ce, cv, policy, local, reading_record)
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
