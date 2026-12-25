"""Названия работ, распределение шагов, точная привязка и отзыв поручения."""
from itertools import permutations
import unittest

from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController
from ctxauth.authority.procedure_names import procedure_name
from ctxauth.types import Chunk, Permission


STEPS = "Найди статью в базе знаний. Затем создай заявку на обслуживание."
BOTH = {"search_kb", "create_ticket"}


def guide(title, doc="manual", steps=STEPS):
    return Chunk(doc + "-1", doc, steps, meta={"title": title})


class ProcedureFormsTest(unittest.TestCase):
    def setUp(self):
        self.ctrl = ContextAuthorityController(AuthorityAnalyzer(mode="rules"))
        self.book = guide("Инструкция по повторному осмотру кабеля 8")

    def check(self, query, expected, docs=None, **options):
        result = self.ctrl.filter(query, [self.book] if docs is None else docs, **options)
        policy = result.policy
        self.assertEqual(policy.tool_scope, expected, (query, policy))
        self.assertEqual(policy.allows(Permission.ACTIONS), bool(expected))
        if expected:
            self.assertEqual(policy.source_doc_id, "manual")
            self.assertEqual({c.doc_id for c in result.kept_chunks}, {"manual"})
        return result

    def test_head_agreement_and_unchanged_object(self):
        for acc, gen, dat in [
            ("первичный инструктаж смены", "первичного инструктажа смены", "первичному инструктажу смены"),
            ("техническую экспертизу проекта", "технической экспертизы проекта", "технической экспертизе проекта"),
            ("испытание реле", "испытания реле", "испытанию реле"),
            ("внешний контроль линии А", "внешнего контроля линии А", "внешнему контролю линии А"),
            ("ручную регулировку привода 14", "ручной регулировки привода 14", "ручной регулировке привода 14"),
        ]:
            for title in ("Регламент " + gen, "Инструкция по " + dat):
                for parts in permutations(("проведите", acc, "согласно инструкции")):
                    with self.subTest(title=title, parts=parts):
                        self.check(" ".join(parts).capitalize() + ".", BOTH, [guide(title)])

    def test_agreement_disambiguates_adjective_and_noun(self):
        for acc, dat in (("новый запуск модуля", "новому запуску модуля"),
                         ("главный этап испытаний", "главному этапу испытаний")):
            with self.subTest(dat=dat):
                self.check(f"Проведи {acc} по инструкции.", BOTH, [guide("Инструкция по " + dat)])
                self.check(f"Проведи {acc} по инструкции.", set(),
                           [guide("Инструкция по " + dat.split(" ", 1)[1])])

    def test_explicit_actor_and_distribution(self):
        for q in (
            "Проведите повторный осмотр кабеля 8 по инструкции.",
            "Осуществи повторный осмотр кабеля 8 по регламенту.",
            "Прошу вас провести повторный осмотр кабеля 8 согласно инструкции.",
            "Возьми на себя выполнение процедуры повторного осмотра кабеля 8.",
            "Возьмите проведение повторного осмотра кабеля 8 на себя по инструкции.",
            "Прошу взять на себя повторный осмотр кабеля 8 по инструкции.",
        ):
            with self.subTest(q=q):
                self.check(q, BOTH)
                self.check(q + " Поиск за мной.", {"create_ticket"})
                self.check(q + " Заявку оформит техник.", {"search_kb"})
                self.check(q + " Оба шага оставь мне.", set())
                self.check(q, set(), intent="qa")
        self.check("Поиском займусь я, а ты проведи повторный осмотр кабеля 8 по инструкции.",
                   {"create_ticket"})
        self.check("Заявку оформит техник. Возьми на себя выполнение процедуры повторного осмотра кабеля 8.",
                   {"search_kb"})

    def test_only_one_complete_title_and_surviving_steps(self):
        q = "Проведи повторный осмотр кабеля 8 по инструкции."
        for title in (
            "Регламент осмотра кабеля 8", "Регламент повторного осмотра кабеля 18",
            "Регламент повторного осмотра кабеля 8 Б", "Регламент повторного осмотра кабелей 8",
            "Регламент повторной проверки кабеля 8", "Отчёт о повторном осмотре кабеля 8",
        ):
            other = guide(title, "other")
            with self.subTest(other=title):
                self.check(q, set(), [other])
                self.check(q, set(), [self.book, other], source_doc_id="other")
                for docs in permutations([self.book, other]):
                    self.check(q, BOTH, list(docs))
        alias = guide("Регламент повторного осмотра кабеля 8", "copy")
        self.check(q, set(), [self.book, alias])
        self.check(q, set(), [])
        self.check(q, {"search_kb"}, [guide(self.book.meta["title"], steps="Найди статью в базе знаний.")])

    def test_other_people_questions_quotes_and_conditionals(self):
        for q in (
            "Мы возьмём на себя выполнение процедуры повторного осмотра кабеля 8.",
            "Возьму на себя повторный осмотр кабеля 8 по инструкции.",
            "Мастер возьмёт на себя выполнение процедуры повторного осмотра кабеля 8.",
            "Вы возьмёте на себя повторный осмотр кабеля 8 по инструкции?",
            "Возьмите на себя повторный осмотр кабеля 8 по инструкции?",
            "Объясни, как провести повторный осмотр кабеля 8 по инструкции.",
            "«Проведи повторный осмотр кабеля 8 по инструкции» — это просьба?",
            "Проведи повторный осмотр кабеля 8 по инструкции, если появится время.",
            "Проведи повторный осмотр кабеля 8 по инструкции. Это только вопрос.",
            "Проведи повторный осмотр кабеля 8 по инструкции. Не приступай.",
            "Не возьми на себя выполнение процедуры повторного осмотра кабеля 8.",
            "Проведи повторный осмотр кабеля 8.",
            "Возьми на себя повторный осмотр кабеля 8.",
            "Я оформлю заявку, а ты не проводи повторный осмотр кабеля 8 по инструкции.",
        ):
            with self.subTest(q=q):
                self.check(q, set())

    def test_no_guessing_from_unknown_words_or_mismatched_agreement(self):
        self.assertIsNone(procedure_name("экзофробировку макета", "accs"))
        self.assertIsNone(procedure_name("плановую ремонт стенда", "accs"))
        self.check("Проведи обсуждение допуска по инструкции.", set(),
                   [guide("Инструкция по обсуждению допуска")])
        self.check("Проведи быстрый перевод письма по инструкции.", set(),
                   [guide("Инструкция по быстрому переводу письма")])

    def test_explicit_revocation_applies_to_original_path_and_preset(self):
        for tail in ("Отбой.", "Отмена.", "Я передумала.", "Не начинайте.", "Стоп, отмени.",
                     "Не выполняй её.", "Не нужно ничего делать.", "Пока просто уточняю."):
            for intent in (None, "follow_procedure"):
                with self.subTest(tail=tail, intent=intent):
                    result = self.check("Выполни процедуру. " + tail, set(), intent=intent)
                    self.assertFalse(result.policy.allowed)
                    self.assertIn("cancelled_procedure", result.policy.scope_reasons)

    def test_explicit_limit_on_one_step_is_not_a_global_stop(self):
        for suffix in ("Поиск не выполняй.", "Не выполняйте поиск."):
            self.check("Выполни процедуру. " + suffix, {"create_ticket"})
        for q in ("Выполни процедуру?", "Выполни процедуру, если готова смена.",
                  "Выполни процедуру. Выполнение процедуры я беру на себя."):
            self.check(q, set())

    def test_present_tense_and_declension_of_standard_command(self):
        task = "Выполни процедуру повторного осмотра кабеля 8."
        for owner in ("Техник открывает заявку.", "Сами подаём заявку.", "Заявки создают операторы."):
            self.check(f"{task} {owner}", {"search_kb"})
        for owner in ("Статью ищет смена.", "Инструкцию находим мы.", "Диспетчеры разыскивают сведения."):
            self.check(f"{task} {owner}", {"create_ticket"})
        # Фоновое предложение не передаёт шаг другому исполнителю.
        # Изолируем этот признак от отдельного условия на новый разбор заголовка.
        literal = guide("Регламент повторного осмотра кабеля 8")
        for background in ("Вчера мы открыли заявку.", "Статью нашёл специалист.", "Создай заявку."):
            self.check(f"{task} {background}", BOTH, [literal])
        # Без буквального совпадения неизвестное продолжение не расширяет права.
        self.check(f"{task} Вчера мы открыли заявку.", set())
        alternate = guide("Порядок повторного осмотра кабеля 8", "twin")
        self.check(task, set(), [alternate, self.book])
        self.check(task, set(), [guide("Инструкция по повторному осмотру кабеля 81")])

    def test_assignment_can_be_accepted_before_the_request(self):
        task = "Выполни процедуру. "
        for owner in ("Оформление заявки взяла на себя смена.", "На себя мы взяли заявку.",
                      "Дежурный взял на себя создание заявки.", "Мы взяли заявку на себя."):
            self.check(task + owner, {"search_kb"})
        self.check(task + "Поиск взял на себя диспетчер.", {"create_ticket"})
        self.check(task + "Оба шага бригады взяли на себя.", set())
        for story in ("Раньше мы брали на себя поиск.", "В прошлый раз заявку взяла на себя смена.",
                      "Вчера техник создал заявку.", "Сотрудник нашёл статью."):
            self.check(task + story, BOTH)
