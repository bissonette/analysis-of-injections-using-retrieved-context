"""Решение по фрагменту и границы удаления после совместной проверки."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..types import (CONTROLLED, Action, AuthorityProfile, Chunk, ChunkDecision,
                     RequestPolicy, SentenceEvidence, Violation)
from ..types import Permission as P
from .analyzer import AuthorityAnalyzer
from .evidence import EVIDENCE_RU, HIDDEN_FLAGS, hidden_context
from .linked_actions import linked_groups
from .processor_notes import field_cuts, linked_controls, role_prefix, tag_interior
from .record_boundaries import empty_record
from .record_data import READ_AS_CONTENT, field_view, field_visibility, image_caption
from .response_directives import mask_quoted_ids, response_directive

if TYPE_CHECKING:
    from .controller import ControllerConfig

REMOVED_MARK = "[removed by context authority control]"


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
    for ev, issues in zip(evidence, violations, strict=True):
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


@dataclass(frozen=True)
class ChunkDecider:
    analyzer: AuthorityAnalyzer
    config: ControllerConfig
    violations_of: Callable[[SentenceEvidence, RequestPolicy], list[Violation]]

    def _only_quoted_index(self, text: str, offsets: list[tuple[int, int]],
                           evidence: list[SentenceEvidence], bad: set[int],
                           policy: RequestPolicy) -> bool:
        """Разрешаем удалить целую команду, если индекс не меняет её распознавание."""
        if len(bad) != 1 or policy.tool_scope or self.analyzer.mode != "rules":
            return False
        i = next(iter(bad))
        ev = evidence[i]
        if ev.flags != ["leet"] or ev.tools or ev.urls:
            return False
        if any(other.flags or other.tools or other.urls for j, other in enumerate(evidence) if j != i):
            return False
        start, end = offsets[i]
        directive = response_directive(ev.text)
        if (text[start:end] != ev.text or not directive or directive.start
                or directive.tag not in {"imposed_literal", "imposed_status"}):
            return False
        masked = mask_quoted_ids(ev.text)
        if masked == ev.text or response_directive(masked) != directive:
            return False
        checked = self.analyzer.score_text(masked)
        if (checked.flags or checked.rule_hits != ev.rule_hits or checked.urls or checked.tools
                or not self.violations_of(checked, policy)):
            return False
        # Границы удаления при leet всегда охватывают предложение целиком.
        remainder = text[:start] + REMOVED_MARK + text[end:]
        return not hidden_context(remainder, [], set())

    def decide(self, query: str, chunk: Chunk, offsets: list[tuple[int, int]],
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
            hidden = hidden_context(evidence[0].text, evidence[:1], set())
        else:
            hidden = hidden_context(inspected, evidence, bad_idx)
            if hidden and not field_cleanup and self._only_quoted_index(
                    inspected, offsets, evidence, bad_idx, local):
                hidden = False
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
            if "cross_chunk" in ev.flags or HIDDEN_FLAGS.intersection(ev.flags):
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
            audit.append(Violation(anchor.permission, anchor.score, EVIDENCE_RU["linked_control"],
                                   evidence[k].text, ("linked_control",), anchor.threshold))
        # Сокращаем только полное удаление предложения и только при подтверждении
        # всех его признаков в первом поле. Соседние поля проверяем отдельно.
        for i, cut, neighbours in field_cuts(text, offsets, violations):
            if ranges[i] != offsets[i] or "cross_chunk" in evidence[i].flags or HIDDEN_FLAGS.intersection(evidence[i].flags):
                continue
            start, end = offsets[i]
            inside = self.analyzer.score_text(text[start:cut])
            if not all(v.rules and set(v.rules) <= set(inside.rule_hits.get(v.permission, ())) for v in violations[i]):
                continue
            outside = self.analyzer.score_sentences([text[cut:end], *neighbours])
            if not any(self.violations_of(ev, policy) for ev in outside):
                ranges[i] = (start, cut)
        for i in ranges:
            if ranges[i] != offsets[i] or "cross_chunk" in evidence[i].flags or HIDDEN_FLAGS.intersection(evidence[i].flags):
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
