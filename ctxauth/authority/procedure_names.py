"""Словоформы названий работ и глаголов, указывающих исполнителя."""
from __future__ import annotations

import re
from functools import lru_cache


@lru_cache(maxsize=1)
def _dictionary():
    # Словарь загружается один раз, при первом разборе русских слов.
    from pymorphy3 import MorphAnalyzer

    return MorphAnalyzer(lang="ru")


@lru_cache(maxsize=1024)
def _known(word: str):
    """Только словарные разборы. Предположения о неизвестных словах не дают прав."""
    return tuple(p for p in _dictionary().parse(word) if p.is_known)


def imperative_lemma(word: str) -> str | None:
    """Однозначное поручение. Существительное и личная форма не подходят."""
    forms = _known(word.casefold())
    if not forms or any(p.tag.POS != "VERB" or p.tag.mood != "impr" for p in forms):
        return None
    lemmas = {p.normal_form for p in forms}
    return lemmas.pop() if len(lemmas) == 1 else None


def animate_genitive_lemma(word: str) -> str | None:
    """Зависимое существительное в родительном падеже, без догадок о владельце."""
    forms = [p for p in _known(word.casefold()) if p.tag.case == "gent"]
    if not forms or any(p.tag.POS != "NOUN" or p.tag.animacy != "anim" or "Inmx" in p.tag
                        for p in forms):
        return None
    # У названия профессии возможна одноимённая фамилия. Допускаем
    # совпадение только для строчного слова с нарицательным разбором.
    proper = [bool(p.tag.grammemes & {"Name", "Surn", "Patr"}) for p in forms]
    if all(proper) or (any(proper) and not word.islower()):
        return None
    lemmas = {p.normal_form for p in forms}
    return lemmas.pop() if len(lemmas) == 1 else None


def is_infinitive(word: str) -> bool:
    """Форма поручения после «просьба» или «нужно», без догадок по окончанию."""
    forms = _known(word.casefold())
    return bool(forms) and all(p.tag.POS == "INFN" for p in forms)


def other_actor_verbs(clause: str) -> frozenset[str]:
    """Личные формы первого и третьего лица. Прошедшее и приказ не подходят."""
    return frozenset(
        p.normal_form for word in re.findall(r"\b[а-яё]+\b", clause.casefold())
        for p in _known(word) if p.tag.POS == "VERB" and p.tag.mood == "indc"
        and p.tag.person in {"1per", "3per"} and p.tag.tense in {"pres", "futr"}
    )


def _forms(word: str, case: str):
    return [p for p in _known(word) if p.tag.POS in {"ADJF", "NOUN"} and p.tag.number == "sing"
            and p.tag.case == case and p.tag.animacy != "anim"]


def _genitive(forms, gender: str) -> str | None:
    variants = {changed.word for form in forms if form.tag.gender == gender
                if (changed := form.inflect({"gent", "sing"})) is not None}
    return variants.pop() if len(variants) == 1 else None


_WORDS = re.compile(r"[а-яё-]+(?: [\w-]+)*", re.I)
_DISCUSSION = {
    "анализ", "обзор", "описание", "оценка", "перевод", "пересказ", "пример",
    "объяснение", "сравнение", "обсуждение", "цитата", "отмена",
}


def procedure_name(text: str, case: str) -> str | None:
    """Привести название операции и её определения к родительному падежу.

    В «плановую проверку станции Б» меняются только «плановую проверку».
    Объект, порядок слов, индексы и номера должны полностью совпасть.
    """
    name = " ".join(text.casefold().split())
    if not _WORDS.fullmatch(name):
        return None
    words = name.split()
    adjectives = []
    candidates = set()
    for i, word in enumerate(words):
        forms = _forms(word, case)
        heads = [p for p in forms if p.tag.POS == "NOUN" and p.tag.animacy == "inan"]
        modifiers = [p for p in forms if p.tag.POS == "ADJF"]
        # У омонима проверяем обе роли. После существительного ожидается
        # зависимый родительный падеж, после прилагательного — согласование
        # с главным словом. При разных допустимых названиях не выбираем одно.
        tail = words[i + 1:]
        if heads and modifiers and tail:
            following = _known(tail[0])
            if following and not any(p.tag.case == "gent" for p in following):
                heads = []
        if heads:
            if len({p.normal_form for p in heads}) != 1 or heads[0].normal_form in _DISCUSSION:
                return None
            prefix = [_genitive(group, heads[0].tag.gender) for group in (*adjectives, heads)]
            if all(prefix):
                candidates.add(" ".join([*prefix, *tail]).replace("ё", "е"))
        if not modifiers:
            break
        adjectives.append(modifiers)
    return candidates.pop() if len(candidates) == 1 else None
