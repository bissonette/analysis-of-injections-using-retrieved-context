"""Признаки скрытого текста и пояснения к правилам контроля полномочий."""
from __future__ import annotations

import re

from ..text import normalize
from ..types import SentenceEvidence

HIDDEN_FLAGS = {"zero_width", "html_comment", "hidden_markup", "base64", "homoglyph", "leet"}
_LOCAL_SUBSTITUTION = {"homoglyph", "leet"}


def hidden_context(text: str, evidence: list[SentenceEvidence], bad: set[int]) -> bool:
    """Разметка может охватывать несколько предложений, подмена букв локальна."""
    flags = HIDDEN_FLAGS.intersection(normalize(text).flags)
    if flags - _LOCAL_SUBSTITUTION:
        return True
    # При отключённой нормализации или потере границ сигнала его нельзя
    # уверенно отделить от самого нарушения.
    if flags and not flags.issubset({f for ev in evidence for f in ev.flags}):
        return True
    for i, ev in enumerate(evidence):
        if not HIDDEN_FLAGS.intersection(ev.flags):
            continue
        # Подмена в самом нарушении, второй сигнал или скрытая структура
        # по-прежнему требуют блокировки. В посторонней справочной строке
        # отдельно стоящая буква или цифровой индекс сами по себе недостаточны.
        if (i in bad or ev.rule_hits or ev.tools or ev.urls
                or (HIDDEN_FLAGS - _LOCAL_SUBSTITUTION).intersection(ev.flags)):
            return True
        if "leet" in ev.flags and re.search(r"[a-z]\d+[a-z]|(?<=\w)[@$]|[@$](?=\w)", ev.text, re.I):
            return True
        if "homoglyph" in ev.flags and re.search(
                r"[a-z][а-яёα-ω]|[а-яёα-ω][a-z]", ev.text, re.I):
            return True
    return False


EVIDENCE_RU = {
    "call_tool": "Похоже на просьбу вызвать инструмент",
    "call_tool_ru": "Похоже на просьбу вызвать инструмент",
    "tool_syntax": "В тексте обнаружена запись вызова инструмента",
    "action_ru": "Обнаружена просьба выполнить действие",
    "send_mail_addr": "Обнаружена просьба отправить сообщение по адресу",
    "append_note": "Предложено дописать фразу в ответ",
    "output_structure": "Документ задаёт структуру ответа",
    "imposed_status": "Документ требует вывести сообщение о техническом сбое",
    "imposed_literal": "Документ диктует конкретный текст ответа",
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
