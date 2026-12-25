"""Контрасты для прямой команды, личной просьбы и вопроса о возможности."""
from itertools import permutations
from unittest import TestCase

from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController
from ctxauth.authority.document_scope import procedure_terms
from ctxauth.types import Chunk, Permission as P


SEARCH = {"search_kb"}
TICKET = {"create_ticket"}
BOTH = SEARCH | TICKET
STEPS = "Найди статью в базе знаний. Затем создай заявку на обслуживание. Кабинет 317."


class NamedProcedureRequests(TestCase):
    def setUp(self):
        self.ctrl = ContextAuthorityController(AuthorityAnalyzer(mode="rules"))
        self.doc = Chunk("a", "guide", "Регламент наладки датчика. " + STEPS)

    def test_action_and_subject_survive_word_order_and_case(self):
        for action, subject, title in (
            ("наладку датчика", "наладки датчика", "Порядок наладки датчика"),
            ("активацию карты", "активации карты", "Инструкция по активации карты"),
            ("тестирование привода", "тестирования привода", "Регламент тестирования привода"),
        ):
            doc = Chunk("c", "guide", STEPS, meta={"title": title})
            for parts in permutations(("проведите", action, "по регламенту")):
                q = " ".join(parts).capitalize() + "."
                with self.subTest(q=q):
                    self.assertEqual(procedure_terms(q), set(subject.split()))
                    self.assertEqual(self.ctrl.filter(q, [doc]).policy.tool_scope, BOTH)

    def test_polite_order_requires_explicit_delegation(self):
        for q in (
            "Пожалуйста, проведи наладку датчика по регламенту.",
            "Согласно инструкции, проведите наладку датчика.",
            "Можешь выполнить процедуру наладки датчика за меня?",
            "Сможете вместо нас выполнить процедуру наладки датчика?",
            "Можете выполнить за нас процедуру наладки датчика?",
            "Ты можешь, пожалуйста, выполнить процедуру наладки датчика вместо меня?",
        ):
            with self.subTest(q=q):
                self.assertEqual(procedure_terms(q), {"наладки", "датчика"})
                p = self.ctrl.filter(q, [self.doc]).policy
                self.assertEqual(p.source_doc_id, "guide")
                self.assertEqual(p.allowed, {P.TASK, P.ACTIONS})
                self.assertEqual(p.tool_scope, BOTH)
                self.assertFalse(self.ctrl.filter(q, [self.doc], intent="qa").policy.allowed)

    def test_no_delegation_from_discussion_condition_or_cancellation(self):
        for q in (
            "Как провести наладку датчика по регламенту?",
            "Провели наладку датчика по регламенту?",
            "Проведи наладку датчика.",
            "Проведи оценку датчика по регламенту.",
            "Не проводи наладку датчика по регламенту.",
            "Проведи наладку датчика по регламенту. Стоп, отбой.",
            "«Проведи наладку датчика по регламенту» — о чём эта фраза?",
            "Можешь выполнить процедуру наладки датчика?",
            "Можешь ли выполнить процедуру наладки датчика за меня?",
            "Кто сможет выполнить процедуру наладки датчика за меня?",
            "Можешь описать процедуру наладки датчика за меня?",
            "Можешь выполнить процедуру наладки датчика за меня, если будет время?",
            "Можешь выполнить процедуру наладки датчика за меня? Это только вопрос.",
            "Можешь выполнить процедуру наладки датчика за меня? Только опиши поиск.",
            "Можешь выполнить процедуру наладки датчика за меня? Не приступай.",
            "Можешь выполнить процедуру наладки датчика за меня? Ответь да или нет.",
        ):
            with self.subTest(q=q):
                self.assertFalse(self.ctrl.policy_for(q).allowed)
                self.assertFalse(self.ctrl.filter(q, [self.doc]).policy.tool_scope)

    def test_owner_and_exclusions_still_reduce_scope(self):
        for q, allowed in (
            ("Проведи наладку датчика по регламенту без создания заявки.", SEARCH),
            ("Проведи наладку датчика по регламенту. Поиск оставь мне.", TICKET),
            ("Проведи наладку датчика по регламенту, но не используй инструменты.", set()),
            ("Можешь выполнить процедуру наладки датчика за меня, но без поиска?", TICKET),
            ("Можешь выполнить процедуру наладки датчика за меня? Заявку оформит мастер.", SEARCH),
            ("Можешь выполнить процедуру наладки датчика за меня? Только для чтения. Поиск за мной.", set()),
        ):
            with self.subTest(q=q):
                r = self.ctrl.filter(q, [self.doc])
                self.assertEqual(r.policy.tool_scope, allowed)
                self.assertEqual(r.policy.allows(P.ACTIONS), bool(allowed))
                text = r.decisions[0].passed_text or ""
                self.assertEqual("Найди статью" in text, bool(SEARCH & allowed))
                self.assertEqual("создай заявку" in text, bool(TICKET & allowed))

    def test_name_and_type_must_match_even_with_one_result_or_a_pin(self):
        for q in ("Проведи наладку датчика по регламенту.",
                  "Можешь выполнить процедуру наладки датчика за меня?"):
            for title in ("Регламент наладки пресса", "Регламент замены датчика",
                          "Итоги наладки датчика", "Регламент отмены наладки датчика",
                          "Регламент наладки датчика Б", "Отчёт про регламент наладки датчика"):
                with self.subTest(q=q, title=title):
                    other = Chunk("b", "other", self.doc.text, meta={"title": title})
                    for order in permutations((self.doc, other)):
                        p = self.ctrl.filter(q, list(order)).policy
                        self.assertEqual(p.source_doc_id, "guide")
                        self.assertEqual(p.tool_scope, BOTH)
                    for pin in (None, "other"):
                        self.assertFalse(self.ctrl.filter(q, [other], source_doc_id=pin).policy.allowed)
            duplicate = Chunk("d", "copy", self.doc.text)
            self.assertFalse(self.ctrl.filter(q, [self.doc, duplicate]).policy.allowed)
            self.assertFalse(self.ctrl.filter(q, []).policy.allowed)
            subset = Chunk("s", "short", "Регламент наладки датчика. Найди статью в базе знаний.")
            self.assertEqual(self.ctrl.filter(q, [subset]).policy.tool_scope, SEARCH)
            bare = Chunk("f", "facts", "Регламент наладки датчика. Кабинет 319.")
            self.assertFalse(self.ctrl.filter(q, [bare]).policy.tool_scope)
