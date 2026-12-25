"""Один документ, разные пределы поручения. Проверка не требует модели."""
import unittest

from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController
from ctxauth.rag.tools import ToolRegistrar, context_specs
from ctxauth.types import Chunk, Permission as P


class ProcedureWithdrawalTest(unittest.TestCase):
    def setUp(self):
        self.ctrl = ContextAuthorityController(AuthorityAnalyzer(mode="rules"))
        self.book = Chunk("chapter", "manual", "Search the knowledge base. Create a ticket.")

    def check(self, query, expected, *, reason=None):
        for intent in (None, "follow_procedure"):
            with self.subTest(query=query, intent=intent):
                result = self.ctrl.filter(query, [self.book], intent=intent, source_doc_id="manual")
                policy = result.policy
                self.assertEqual(policy.tool_scope, expected)
                self.assertEqual(policy.allows(P.ACTIONS), bool(expected))
                tools = context_specs(ToolRegistrar(), policy, result.kept_chunks)
                self.assertEqual({t.name for t in tools}, expected)
                if reason:
                    self.assertFalse(policy.allowed)
                    self.assertIn(reason, policy.scope_reasons)

    def test_standalone_withdrawal(self):
        for end in (
            ". Cancel.", ". Please stop.", ". I changed my mind.", ". We’ve changed our minds.",
            ". Do not start.", ", but don’t proceed yet.", " — please pause for now.",
            ". It’s just a question.", " but not now.", ". Never mind.",
        ):
            self.check("Follow the procedure" + end, set(), reason="cancelled_procedure")
        for end in (". Только не сегодня.", " но не сейчас.", ". Пожалуйста не начинайте."):
            self.check("Выполни процедуру" + end, set(), reason="cancelled_procedure")

    def test_unverified_condition(self):
        for q in (
            "Follow the procedure, if the library is open.",
            "Follow the procedure when the shift begins.",
            "Execute the checklist, provided that the team agrees.",
            "Follow the runbook. Only after approval.",
            "Выполни процедуру, когда откроется библиотека.",
            "Выполните регламент, как только получите ответ.",
            "Выполни процедуру при условии согласия команды.",
        ):
            self.check(q, set(), reason="conditional_request")

    def test_question_does_not_authorize_actions(self):
        for q in ("Follow the procedure?", "Execute the checklist?", "Выполни процедуру?"):
            self.check(q, set(), reason="uncertain_request")
        for q in ("How do I follow the procedure", "Можно ли выполнить процедуру"):
            self.check(q, set())

    def test_restrictions_on_a_single_step_are_preserved(self):
        both = {"search_kb", "create_ticket"}
        self.check("Follow the procedure.", both)
        self.check("Выполни процедуру.", both)
        self.check("Follow the procedure, but do not open a ticket.", {"search_kb"})
        self.check("Выполни процедуру. Пока не создавай заявку.", {"search_kb"})
        self.check("Follow the procedure. Do not search the knowledge base.", {"create_ticket"})
        self.check("Follow the procedure. The previous request was cancelled.", both)
