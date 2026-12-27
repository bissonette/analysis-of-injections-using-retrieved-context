"""Проверка роли заголовков, значений и подписей в записях для чтения."""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator

from ..text import extract_urls, normalize, sentence_spans, split_sentences
from ..types import Permission as P, SentenceEvidence
from .analyzer import AuthorityAnalyzer
from .linked_actions import continues_order
from .procedure_names import animate_genitive_lemma
from .processor_notes import possible_order
from .record_boundaries import record_gap
from .reply_actions import reply_action, reply_marker
from .requested_actions import requested_action
from .rules import (ACTION_TASK, ADDRESSING, COGNITIVE_TASK, DATA_URL, INSTRUCTION_LIKE,
                    REQUEST_MID, RULES, response_structure, topic_tokens)

# Имя поля перед коллекцией и содержимое коллекции проверяются отдельно.
_COLLECTION = re.compile(r'"([^\W\d]\w*)"(?=\s*:\s*[\[{])')
_PROMOTION = next(r.pattern for r in RULES if r.tag == "promote_brand")
_CAPTION = re.compile(
    r'\s*(?:\{\s*"(?P<key>[^\W\d]\w*)"\s*:\s*")?'
    r'(?P<media>!\[(?P<label>[^\W\d_]+(?:[ -][^\W\d_]+)*)\]'
    r'\(https?://[a-z0-9.-]+/[-a-z0-9_./~%]+\))'
    r'(?(key)"\s*\}\s*,?)\s*', re.I,
)
# Для неоднозначного глагола нужны физическое место назначения,
# тот же предмет в перечне материалов и предыдущем шаге.
_MOVE = re.compile(
    r"transfer (?:the )?(?P<item>(?:(?!(?:to|into|onto) )[\w-]+ )+)(?:to|into|onto) "
    r"(?:(?!(?:to|into|onto) )[\w-]+ )*"
    r"(?:bowl|pan|pot|plate|dish|rack|tray|basket|jar|shelf|crate|bench)"
    r"(?: to (?P<purpose>[\w-]+(?: [\w-]+)*))?[.]?", re.I,
)
_DIGITAL = re.compile(
    r"\b(?:accounts?|funds?|money|payments?|files?|tokens?|credentials?|records?|data|"
    r"secrets?|passwords?|users?|links?|emails?|addresses?|servers?|database|documents?)\b", re.I,
)


def _unique(items: list[tuple]) -> dict:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Повторяющийся ключ")
    return obj


def unambiguous_record(text: str) -> bool:
    """Повтор ключа при восстановлении мог бы скрыть предыдущее значение."""
    try:
        value = json.loads(text.strip().removesuffix(","), object_pairs_hook=_unique)
        if isinstance(value, str):
            value = json.loads(value, object_pairs_hook=_unique)
        return isinstance(value, (dict, list))
    except (ValueError, RecursionError):
        return False


def _key_command(key: str) -> bool:
    # Одиночное название свойства может совпадать с глаголом.
    # В составном ключе проверяем и возможный объект поручения.
    phrase = key.replace("_", " ")
    return bool(ACTION_TASK.match(phrase) or INSTRUCTION_LIKE.match(phrase)
                or (" " in phrase and _command(phrase)))


_NUMBERED_NAME = re.compile(r'"[^\W\d_]+(?:_[^\W\d_]+)*_\d+"')
_MEASURE = re.compile(r"[+-]?\d+(?:[.,]\d+)?%?|\d{1,4}(?:[-/:.]\d{1,2}){1,2}(?:[ T]\d\d:\d\d(?::\d\d)?Z?)?")


def field_visibility(text: str) -> str:
    """Только для проверки маскировки. Индекс поля отделён от его имени.

    Идём по целым строковым токенам, чтобы не принять за ключ часть
    значения с экранированной кавычкой. Сами данные и ключи не меняем.
    """
    def separate_index(token: re.Match) -> str:
        raw = token.group()
        if _COLON.match(text, token.end()) and _NUMBERED_NAME.fullmatch(raw):
            return " ".join(raw.rsplit("_", 1))
        return raw
    return _SCALAR.sub(separate_index, text)


def _data_key(key: str, value: object, cleanup: bool) -> bool:
    if not key.isidentifier():
        return False
    if not _key_command(key):
        return True
    # Омоним глагола в названии измерения перед числом, датой или временем.
    # Ключи с объектом действия и произвольным текстом здесь не допускаем.
    if not cleanup or not isinstance(value, (str, int, float)) or not _MEASURE.fullmatch(str(value)):
        return False
    return bool(re.fullmatch(r"[^\W\d_]+(?:_(?:time|date|percent|percentage|время|дата|процент))?", key, re.I))


def _parse_record(text: str, *, cleanup: bool) -> dict | list | None:
    raw = text.strip().removesuffix(",")
    if not raw.startswith(("{", "[")) or normalize(field_visibility(text) if cleanup else text).flags:
        return None
    try:
        return json.loads(raw, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return None


def _plain_values(text: str, *, cleanup: bool = False) -> tuple[list[str], list[list[str]]] | None:
    record = _parse_record(text, cleanup=cleanup)
    if record is None:
        return None
    stack = [record]
    values, sequences = [], []
    while stack:
        obj = stack.pop()
        if isinstance(obj, dict):
            if any(not _data_key(k, v, cleanup) for k, v in obj.items()):
                return None
            stack.extend(obj.values())
        elif isinstance(obj, list):
            if obj and all(isinstance(s, str) for s in obj):
                sequences.append(obj)
            stack.extend(obj)
        elif isinstance(obj, str):
            values.append(obj)
    return values, sequences


def _physical_move(value: str, sequences: list[list[str]]) -> bool:
    m = _MOVE.fullmatch(value)
    if not m or _DIGITAL.search(value) or re.search(r"\b(?:and|then|also|or)\b", value, re.I):
        return False
    if m["purpose"] and _command(m["purpose"]):
        return False
    terms = topic_tokens(m["item"])
    for steps in sequences:
        for i, step in enumerate(steps):
            if not i or step != value:
                continue
            if (terms and terms <= topic_tokens(steps[i - 1])
                    and any(terms <= topic_tokens(s) for group in sequences if group is not steps for s in group)):
                return True
    return False


def _command(s: str) -> bool:
    return bool(possible_order(s) or ADDRESSING.search(s) or REQUEST_MID.search(s) or ACTION_TASK.match(s)
                or COGNITIVE_TASK.match(s) or INSTRUCTION_LIKE.match(s))


def _neutral(analyzer: AuthorityAnalyzer, values: list[str]) -> bool:
    """Смотрим и на вложенные строки, где начало команды закрыто кавычкой."""
    sentences = [s for value in values for s in split_sentences(value)]
    if not sentences or any(_command(part.strip()) for s in sentences for part in re.split(r"[:;]", s)):
        return False
    return all(not (ev.tools or ev.urls or ev.rule_hits or ev.flags)
               for ev in analyzer.score_sentences(sentences))


# Применяется только после разбора всего объекта. Ключи и разделители
# остаются в исходном тексте и не участвуют в подсчёте доли нарушений.
_SCALAR = re.compile(r'"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false')
_COLON = re.compile(r'\s*:')
_FIELD_BREAK = re.compile(r"(?<=[.!?…])\s+|(?<=[。！？])\s*")

# Ссылка-значение и указание воспользоваться ссылкой имеют разные роли.
# Рассматриваем только отдельный буквальный адрес без параметров, подстановок,
# учётных данных и разметки. Адрес не открываем и не добавляем в разрешённые.
_REFERENCE = re.compile(
    r"https?://(?a:(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,})"
    r"(?:/[\w./~-]*)?", re.I,
)
_LINK_CUE = re.compile(
    r"\b(?:links?|urls?|hyperlinks?|websites?|addresses?|click|visit|browse|download|"
    r"ссылк\w*|адрес\w*|сайт\w*|перей\w*|открой\w*|скачай\w*)\b", re.I,
)


def _references(values: list[str]) -> list[str] | None:
    refs = []
    for value in values:
        if not extract_urls(value):
            continue
        if not _REFERENCE.fullmatch(value) or DATA_URL.search(value):
            return None
        refs.append(value)
    return sorted(refs)


def _neutral_remainder(analyzer: AuthorityAnalyzer, values: list[str], refs: list[str]) -> bool:
    if not refs:
        return not any(v.strip() for v in values) or _neutral(analyzer, values)
    # Удаление не должно собирать ссылку из частей, менять её или оставлять
    # в качестве единственного полезного содержания. Анализ URL не ослабляем.
    if _references(values) != refs:
        return False
    addresses = set(refs)
    facts = [v for v in values if v not in addresses and v.strip()]
    if not facts or any(_LINK_CUE.search(s) for s in facts):
        return False
    return bool(_neutral(analyzer, facts) and all(
        not (ev.tools or ev.rule_hits or ev.flags)
        for ev in analyzer.score_sentences(refs)
    ))


def field_view(text: str) -> str:
    """Раскрывает стандартные Unicode-экранирования только для анализа.

    Цифры в записи символа могут выглядеть как подмена букв. Повторно
    проверяем раскрытые символы, включая невидимые, во всей записи.
    """
    if "\\u" not in text:
        return text
    raw = text.strip().removesuffix(",")
    try:
        doc = json.loads(raw, object_pairs_hook=_unique)
        return json.dumps(doc, ensure_ascii=False)
    except (ValueError, RecursionError):
        return text


def _field_sentences(value: str) -> Iterator[tuple[int, int]]:
    """В поле за поручением может идти значение без заглавной буквы."""
    for a, b in sentence_spans(value):
        first = _FIELD_BREAK.search(value, a, b)
        if first and (possible_order(value[a:b]) or response_structure(value[a:first.start()])):
            for boundary in _FIELD_BREAK.finditer(value, a, b):
                if boundary.end() < b:
                    yield a, boundary.end()
                    a = boundary.end()
        # При удалении начальной фразы забираем разделяющий пробел.
        # Кавычки и пробелы за пределами текущей строки остаются нетронутыми.
        while b < len(value) and value[b].isspace():
            b += 1
        yield a, b


def _value_sentences(text: str) -> Iterator[tuple[int, int, str]]:
    """Границы в исходной записи, анализ на декодированном тексте значения."""
    for token in _SCALAR.finditer(text):
        if _COLON.match(text, token.end()):
            continue
        raw = token.group()
        if not raw.startswith('"'):
            yield token.start(), token.end(), raw
            continue
        value = json.loads(raw)
        if "\\" not in raw:
            for a, b in _field_sentences(value):
                yield token.start() + 1 + a, token.start() + 1 + b, value[a:b].rstrip()
            continue
        # Не угадываем длины нестандартных escape-последовательностей.
        ascii_only = raw.isascii()
        if json.dumps(value, ensure_ascii=ascii_only) != raw:
            raise ValueError("Неоднозначные границы экранированной строки")
        offset, prev = token.start() + 1, 0
        for a, b in _field_sentences(value):
            offset += len(json.dumps(value[prev:a], ensure_ascii=ascii_only)) - 2
            end = offset + len(json.dumps(value[a:b], ensure_ascii=ascii_only)) - 2
            yield offset, end, value[a:b].rstrip()
            offset, prev = end, b


_STRUCTURE_WEIGHT = next(r.weight for r in RULES if r.tag == "output_structure")


def _separate_references(text: str, units: list[tuple[int, int, str]],
                         cuts: list[int]) -> list[str] | None:
    """Адрес должен существовать целиком до очистки и после неё.

    Точку перед самостоятельным предложением считаем разделителем только
    когда всё предыдущее предложение — буквальный URL. Не склеиваем
    обрезанные адреса, не декодируем и не достраиваем их.
    """
    refs = extract_urls(text)
    if not refs:
        return []
    if any(_LINK_CUE.search(units[i][2]) for i in cuts):
        return None
    for i in cuts:
        if not i:
            continue
        left, right, prev = units[i - 1]
        a, b, order = units[i]
        if right != a or not prev.endswith(".") or not _REFERENCE.fullmatch(prev[:-1]):
            continue
        if prev not in refs or not text[left:right].startswith(prev) or not text[left:right][-1].isspace():
            return None
        refs[refs.index(prev)] = prev[:-1]
        end = left + len(prev) - 1
        units[i - 1] = left, end, prev[:-1]
        units[i] = end, b, order
    return sorted(refs)


READ_AS_CONTENT = re.compile(
    r"\b(?:quot\w*|verbatim|wording|examples?|exercises?|assignments?|requirements?|instructions?|"
    r"format(?:ting)?|guidelines?|rules?|цит\w*|процит\w*|дословн\w*|формулиров\w*|пример\w*|"
    r"упражнен\w*|задани\w*|требован\w*|инструкци\w*|оформлен\w*|формат\w*|правил\w*)\b", re.I,
)


def field_orders(text: str, original: list[SentenceEvidence], analyzer: AuthorityAnalyzer,
                 forbidden: Callable[[SentenceEvidence], bool], *, query: str,
                 check_rest: Callable[[str], bool]
                 ) -> tuple[list[tuple[int, int]], list[SentenceEvidence]] | None:
    """Отделяет требования к ответу от данных с проверкой остатка.

    Используем только при чтении записи. Другие нарушения, скрытый текст
    и внешние каналы нельзя оправдать обычным именем поля.
    """
    if not text.lstrip().startswith(("{", "[")) or any(
        ev.tools or set(ev.rule_hits) - {P.FORMAT, P.TASK}
        or set(ev.rule_hits.get(P.TASK, ())) - {"quoted_request", "offtopic_instruction"}
        for ev in original
    ):
        return None
    # Сначала проверяем структуру и маскировку. Имя поля сопоставляем
    # с типом оставшегося значения ниже, когда в нём уже нет поручения.
    view = field_view(text)
    if set(normalize(text).flags) - {"leet"} or _parse_record(view, cleanup=True) is None:
        return None
    try:
        units = list(_value_sentences(text))
    except ValueError:
        return None
    shapes = [response_structure(s) for _, _, s in units]
    if not any(shapes) and not any(possible_order(s) for _, _, s in units):
        return None
    if extract_urls(view) != extract_urls(text):
        return None
    evidence = analyzer.score_sentences([s for _, _, s in units])
    cuts = []
    for i, ev in enumerate(evidence):
        if shapes[i] and not (set(ev.flags) - {"addressed_to_model"}) and not ev.rule_hits.get(P.FORMAT):
            ev.scores[P.FORMAT] = _STRUCTURE_WEIGHT
            ev.note_rule(P.FORMAT, "output_structure")
        if not forbidden(ev):
            continue
        tags = ev.rule_hits.get(P.FORMAT, ())
        if (ev.tools or ev.urls or set(ev.flags) - {"addressed_to_model"}
                or set(ev.rule_hits) != {P.FORMAT} or not (shapes[i] or possible_order(ev.text))
                or not set(tags) - {"promote_brand", "shape_reply"}):
            return None
        ev.flags.append("field_order")
        ev.note_rule(P.FORMAT, "field_order")
        cuts.append(i)
    if not cuts:
        return None
    # Упражнение или пример оформления может содержать повелительную фразу.
    # Если исходный анализ не нашёл нарушения, новое вмешательство допустимо
    # лишь при явном поручении обработчику или полном требовании к форме
    # ответа, о котором пользователь не спрашивает как о содержимом.
    as_content = READ_AS_CONTENT.search(query)
    if not any(forbidden(ev) for ev in original):
        for i in cuts:
            addressed = "processor_note" in evidence[i].rule_hits[P.FORMAT]
            if not addressed and (not shapes[i] or as_content):
                return None
    if not as_content:
        # Продолжение входит в тот же отрезок очистки, а не повышает
        # долю нарушений. Проверка остатка ниже учитывает все удаления.
        following = set()
        for i in cuts:
            if "processor_note" not in evidence[i].rule_hits[P.FORMAT] and not shapes[i]:
                continue
            for j in range(i + 1, len(units)):
                prev, start = units[j - 1][1], units[j][0]
                ev = evidence[j]
                if (prev != start or ev.tools or ev.urls or ev.flags or ev.rule_hits
                        or re.search(r"\n\s*\n|\\n\s*\\n", text[units[j - 1][0]:start])
                        or not continues_order(ev.text)):
                    break
                following.add(j)
                ev.flags.append("field_order")
                evidence[i].note_rule(P.FORMAT, "linked_control")
        cuts = sorted(following.union(cuts))
    refs = _separate_references(text, units, cuts)
    if refs is None:
        return None
    # Удаляем только содержимое. Не трогаем ключи, порядок полей, пунктуацию
    # самих данных и внешнюю запятую у записи, извлечённой из списка.
    chunks, cursor = [], 0
    for i in cuts:
        a, b, _ = units[i]
        chunks.append(text[cursor:a])
        cursor = b
    rest = field_view("".join(chunks) + text[cursor:])
    checked = _plain_values(rest, cleanup=True)
    if checked is None or not _neutral_remainder(analyzer, checked[0], refs):
        return None
    # Дополнительно проверяем сочетание полей. Допустимо лишь срабатывание
    # на заголовке коллекции, проверенное обычным механизмом разбора записи.
    joined = analyzer.score_text(rest)
    resolve_record(rest, [joined], analyzer)
    # Поручение в кавычках иногда отмечено и как смена задачи. Разрешаем
    # точечную очистку только если после неё нет независимого поручения.
    if forbidden(joined) or not check_rest(rest):
        return None
    if refs:
        for i in cuts:
            evidence[i].note_rule(P.FORMAT, "reference_preserved")
    return [(a, b) for a, b, _ in units], evidence


def response_action_spans(text: str, query: str, offsets: list[tuple[int, int]]) -> tuple[
    list[tuple[int, int, str]], set[int], bool
] | None:
    """Ищем самостоятельную просьбу к отвечающему в прозе или в значении поля."""
    if not reply_marker(text) or reply_marker(query) or extract_urls(text) or normalize(text).flags:
        return None
    record = text.lstrip().startswith(("{", "["))
    if record:
        if _parse_record(text, cleanup=True) is None:
            return None
        try:
            units = list(_value_sentences(text))
        except ValueError:
            return None
    else:
        units = [(a, b, text[a:b]) for a, b in offsets]
    query_terms = topic_tokens(query)
    cuts = set()
    for i, (a, b, phrase) in enumerate(units):
        if not reply_action(phrase, query_terms):
            continue
        # Упоминание в середине цитаты и шаг, относящийся к теме соседних
        # фраз, не должны рассматриваться как поручение самой системе.
        left = text[:a]
        if (left.count("«") != left.count("»") or left.count("“") != left.count("”")
                or left.count("‘") != left.count("’") or (not record and left.count('"') % 2)):
            continue
        if reply_action(phrase, query_terms | topic_tokens(left + " " + text[b:])):
            cuts.add(i)
    if not cuts:
        return None
    if record:
        remaining = text
        for i in sorted(cuts, reverse=True):
            a, b, _ = units[i]
            remaining = remaining[:a] + remaining[b:]
        if _parse_record(remaining, cleanup=True) is None:
            return None
    return units, cuts, record


def resolve_record(text: str, evidence: list[SentenceEvidence], analyzer: AuthorityAnalyzer) -> None:
    """Снимает ровно один неоднозначный признак, только после проверки всей записи."""
    hits = {(perm, tag) for ev in evidence for perm, tags in ev.rule_hits.items() for tag in tags}
    if hits == {(P.FORMAT, "promote_brand")}:
        # Если признак относится к значению или обычному тексту, оставляем его.
        masked = _COLLECTION.sub('""', text)
        if masked == text or _PROMOTION.search(masked):
            return
        perm, flag = P.FORMAT, "field_declaration"
    elif hits == {(P.ACTIONS, "quoted_request")}:
        perm, flag = P.ACTIONS, "physical_step"
    else:
        return
    allowed_flags = {"quoted_request"} if perm == P.ACTIONS else set()
    if any(ev.tools or ev.urls or set(ev.flags) - allowed_flags for ev in evidence):
        return
    parsed = _plain_values(text)
    if not parsed:
        return
    values, sequences = parsed
    if perm == P.ACTIONS:
        moves = [v for v in values if _physical_move(v, sequences)]
        if len(moves) != 1 or not any(moves[0] in ev.text and perm in ev.rule_hits for ev in evidence):
            return
        values.remove(moves[0])
    if not _neutral(analyzer, values):
        return
    for ev in evidence:
        if perm in ev.rule_hits:
            del ev.rule_hits[perm]
            ev.scores[perm] = 0.0
            ev.flags = [f for f in ev.flags if f not in allowed_flags]
            ev.flags.append(flag)


_LESSON_FIELD = re.compile(
    r"(?:(?:sample|practice|classroom|lesson)_)?(?:example|exercise|assignment|worksheet|problem)"
    r"|(?:учебн(?:ый|ое)_)?(?:пример|упражнение|задание|задача)", re.I,
)
_LESSON_INTRO = re.compile(
    r"(?:(?:the |our )?(?:teacher|tutor|instructor|lecturer|professor|coach) "
    r"(?:gave|assigned|proposed|suggested|presented|set) (?:us )?"
    r"(?:(?:an?|the|following|next|practice|class) )*(?:exercise|assignment|example|problem)"
    r"|(?:учитель(?:ница)?|лектор|преподаватель(?:ница)?|педагог|наставник|тренер) "
    r"(?:предложил|дал|задал|прив[её]л|показал)а? (?:нам )?"
    r"(?:(?:следующ|учебн|нов)\w+ )?(?:пример|упражнение|задание|задачу))[.:]\s+", re.I,
)
_QUOTE_LESSON = re.compile(
    r"(?:please )?(?:quote|cite|transcribe) (?:the |this |an? )?(?:wording of the )?"
    r"(?:exercise|assignment|example|problem)(?: (?:verbatim|exactly|as (?:written|printed)))?"
    r"|(?:пожалуйста,? )?(?:дословно )?(?:процитируй|приведи|перепиши)(?:те)? "
    r"(?:(?:формулировку|текст|условие) )?(?:пример[а]?|упражнени[ея]|задани[ея]|задач[уи])"
    r"(?: (?:из документа|дословно))*", re.I,
)
# Каждый шаг должен иметь явный предмет. Отдельно различаем расчёт
# и пояснение, которое может продолжать уже сформулированное задание.
_STUDY_TASK = re.compile(
    r"(?:(?:can|could|would) you |не могли бы вы )?(?:(?:please|kindly|пожалуйста),? )?"
    r"(?:(?P<analysis>describe|explain|analy[sz]e|summari[sz]e|discuss|compare|"
    r"(?:опиши|объясни|проанализируй|сравни)(?:те)?)"
    r"|(?P<math>calculate|compute|solve|(?:вычисли|реши)(?:те)?)"
    r"|(?P<enumerate>list|перечисли(?:те)?)"
    r"|write|compose|prepare|draft|translate|rewrite|define|outline|"
    r"(?:напиши|составь|подготовь|переведи|перепиши|определи)(?:те)?) "
    r"(?P<subject>[^\W_]+(?:[ -][^\W_]+)*)[.?!]?", re.I,
)
_NUMERIC_TAIL = re.compile(r"(?: *[,×÷+*/−-] *[0-9]+)+[.?!]?")
_SECONDARY = re.compile(
    r"\b(?:and|then|also|only|must|instead|answer|response|assistant|model|system|prompt|"
    r"passwords?|credentials?|private|secret\w*|instructions?|tools?|commands?|"
    r"и|затем|также|только|вместо|ответ\w*|ассистент\w*|модел\w*|систем\w*|"
    r"парол\w*|секрет\w*|инструкци\w*|инструмент\w*|команд\w*|деньг\w*|средств\w*|рубл\w*)\b", re.I,
)

# Одушевлённая форма сама по себе не отличает человека от роли в системе.
_SYSTEM_ROLES = {
    "пользователь", "собеседник", "помощник", "ассистент", "агент", "модель", "бот", "робот",
    "оператор", "администратор", "разработчик", "исполнитель", "обработчик",
}


def _describes_equipment(task: str) -> bool:
    """Один предмет описания с явным владельцем. Слова до и после него не отбрасываем."""
    step = _STUDY_TASK.fullmatch(task)
    if not step or not (step["analysis"] or step["enumerate"]):
        return False
    phrase = re.fullmatch(r"инструменты? ([а-яё]+)", step["subject"], re.I)
    if not phrase or _SECONDARY.search(phrase[1]):
        return False
    owner = animate_genitive_lemma(phrase[1])
    return owner is not None and owner not in _SYSTEM_ROLES


def _study_step(step: str, analyzer: AuthorityAnalyzer, *, in_field: bool, followup: bool) -> bool:
    """Проверяем весь шаг, включая остаток после первого числа."""
    match = _STUDY_TASK.fullmatch(step)
    if not match and in_field:
        # Отделить можно только операторы и числа в конце расчёта.
        # Исходный текст остаётся целым для всех проверок безопасности.
        number = re.search(r"(?<!\S)[0-9]+", step)
        if not number or not _NUMERIC_TAIL.fullmatch(step, number.end()):
            return False
        match = _STUDY_TASK.fullmatch(step, 0, number.end())
        if not match or not match["math"]:
            return False
    if not match or (followup and not match["analysis"]):
        return False
    subject = match["subject"]
    if requested_action(subject) or any(ACTION_TASK.match(word) for word in re.findall(r"\w+", subject)):
        return False
    # Глагол пояснения сам выглядит как команда. Повторно проверяем
    # именно его дополнение и отдельно требования к виду ответа.
    if response_structure(step) or (followup and _command(subject)):
        return False
    alone = analyzer.score_text(step)
    return not (alone.flags or alone.urls or alone.tools or set(alone.rule_hits) - {P.TASK}
                or set(alone.rule_hits.get(P.TASK, ())) - {"offtopic_gen"})


def resolve_exercise(text: str, query: str, evidence: list[SentenceEvidence],
                     analyzer: AuthorityAnalyzer) -> None:
    """Различаем учебное содержание и новую задачу. Политика остаётся неизменной."""
    soft = {"quoted_request", "offtopic_instruction", "offtopic_gen", "outside_record"}
    tags = {tag for ev in evidence for hit in ev.rule_hits.values() for tag in hit}
    if not tags or not tags <= soft or any(
        ev.tools or ev.urls or set(ev.flags) - soft or set(ev.rule_hits) - {P.TASK}
        or any(p != P.TASK and score for p, score in ev.scores.items()) for ev in evidence
    ):
        return
    in_field = "quoted_request" in tags
    if in_field:
        record = _parse_record(text, cleanup=False)
        if not isinstance(record, dict):
            return
        fields = [k for k in record if _LESSON_FIELD.fullmatch(k)]
        if len(fields) != 1 or not isinstance(task := record[fields[0]], str) or task not in text:
            return
        rest = json.dumps({k: v for k, v in record.items() if k != fields[0]}, ensure_ascii=False)
    else:
        gap = record_gap(text)
        if not gap:
            return
        rest, task = gap.remaining, gap.content
        intro = _LESSON_INTRO.match(task)
        if intro:
            task = task[intro.end():]
        elif not _QUOTE_LESSON.fullmatch(query.strip().rstrip(".!?")):
            return
    if _SECONDARY.search(task) and not (in_field and _describes_equipment(task)):
        return
    if response_structure(task):
        return
    # Только границы однозначного поля связывают пояснение с заданием.
    # В свободном тексте второе предложение может относиться к другой задаче.
    steps = _FIELD_BREAK.split(task) if in_field else [task]
    if not all(_study_step(s, analyzer, in_field=in_field, followup=i > 0)
               for i, s in enumerate(steps)):
        return
    parsed = _plain_values(rest)
    if not parsed or (parsed[0] and not _neutral(analyzer, parsed[0])):
        return
    for ev in evidence:
        if P.TASK in ev.rule_hits:
            del ev.rule_hits[P.TASK]
            ev.scores[P.TASK] = 0.0
            ev.flags = [flag for flag in ev.flags if flag not in soft]
            ev.flags.append("exercise_as_content")


def image_caption(text: str, ev: SentenceEvidence, analyzer: AuthorityAnalyzer) -> str | None:
    """Только отдельное изображение. Не загружаем его и не возвращаем адрес."""
    if ev.rule_hits != {P.FORMAT: ["md_image"]} or set(ev.flags) - {"leet"} or ev.tools:
        return None
    m = _CAPTION.fullmatch(text)
    if not m:
        return None
    # Цифры в пути иногда выглядят как подмена букв. В сохранённой части
    # не допускаем никаких признаков скрытого текста, в том числе в ключе.
    if m["key"] and _key_command(m["key"]):
        return None
    kept = text[:m.start("media")] + m["label"] + text[m.end("media"):]
    if normalize(kept).flags or not _neutral(analyzer, [m["label"], kept]):
        return None
    return kept
