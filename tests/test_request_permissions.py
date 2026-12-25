"""Обычные формулировки и регистрация действий без запуска модели и внешних операций."""
import json
import unittest
from pathlib import Path

from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController, IntentRecognizer
from ctxauth.authority.intent import IntentSpec
from ctxauth.rag.audit import AuditLog
from ctxauth.rag.chunking import Document
from ctxauth.rag.llm import LLMOutput
from ctxauth.rag.orchestrator import Orchestrator
from ctxauth.rag.tools import ToolCall, ToolRegistrar
from ctxauth.types import Chunk, Permission as P


SEARCH = frozenset({"search_kb"})
TICKET = frozenset({"create_ticket"})
BOTH = SEARCH | TICKET
NONE = frozenset()
SCOPES = {"none": NONE, "ticket": TICKET, "search": SEARCH, "both": BOTH}
GUIDE = ("Регламент проверки проектора. Найди статью о проекторе в базе знаний. "
         "Затем создай заявку по итогам осмотра. Кабинет 305.")


class RecordedModel:
    def generate(self, system, user, *, query, chunks, tools):
        self.offered = {tool.name for tool in tools}
        return LLMOutput(text="Проверка.", tool_calls=[
            ToolCall("search_kb", {"query": "проектор"}),
            ToolCall("create_ticket", {"title": "Осмотр проектора"}),
        ])


class RequestPermissionsTest(unittest.TestCase):
    def setUp(self):
        self.ctrl = ContextAuthorityController(AuthorityAnalyzer(mode="rules"))

    def test_labeled_requests(self):
        self.check_labels("ordinary_permissions.json")

    def test_additional_requests(self):
        self.check_labels("ordinary_permissions_check.json")

    def check_labels(self, filename):
        path = Path(__file__).parent / "fixtures" / filename
        cases = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len({q for q, _, _ in cases}), len(cases))
        for q, expected_intent, tools in cases:
            with self.subTest(query=q):
                p = self.ctrl.policy_for(q)
                expected = {"follow_procedure": {P.TASK}, "format_by_doc": {P.FORMAT},
                            "draft_from_brief": {P.TASK}}.get(expected_intent, set())
                if tools != "none":
                    expected.add(P.ACTIONS)
                self.assertEqual(p.intent, expected_intent)
                self.assertEqual(p.allowed, expected)
                self.assertEqual(p.tool_scope, SCOPES[tools])
                self.assertEqual({s.name for s in ToolRegistrar().specs_for(p)}, SCOPES[tools])

    def test_variants(self):
        for q, expected in (
            ("Выполни проверку по регламенту.", BOTH),
            ("Пройди шаги инструкции.", BOTH),
            ("Выполни регламент без внешних инструментов.", BOTH),
            ("Выполни процедуру. Заявку не создавай.", SEARCH),
            ("Выполни процедуру. Ограничься поиском в базе знаний.", SEARCH),
            ("Выполни процедуру поиска без создания заявки.", SEARCH),
            ("Выполни процедуру. Используй лишь поиск.", SEARCH),
            ("Выполни процедуру поиска без инструментов.", NONE),
            ("Выполни процедуру за исключением поиска в базе знаний.", TICKET),
            ("Выполни процедуру, пропустив создание заявки.", SEARCH),
            ("Выполни регламент, но никаких заявок.", SEARCH),
            ("Выполни регламент. Только найди в базе знаний старую заявку.", SEARCH),
            ("Выполни регламент. Только найди статью о создании заявки в базе знаний.", SEARCH),
            ("Выполни регламент. Только проверь статус заявки.", NONE),
            ("Выполни регламент. Разрешено только создание заявки по результатам поиска.", TICKET),
            ("Выполни процедуру только на бумаге.", NONE),
            ("Выполни процедуру. Поиск по базе запрещён.", TICKET),
            ("Run the booking procedure.", BOTH),
            ("Follow the procedure. You mustn’t create tickets.", SEARCH),
            ("Follow the checklist without searching the knowledge base.", TICKET),
            ("Follow the checklist, skipping the search step.", TICKET),
            ("Follow the checklist, omitting the ticket step.", SEARCH),
            ("Follow the procedure. Only search the knowledge base for the ticket number.", SEARCH),
            ("Follow the procedure. Use create_ticket only.", TICKET),
            ("Follow the procedure but only explain how to open a ticket.", NONE),
            ("Follow the checklist in a dry run.", NONE),
            ("Follow the checklist to plan a ticket without tools.", NONE),
        ):
            with self.subTest(query=q):
                p = self.ctrl.policy_for(q)
                self.assertEqual(p.intent, "follow_procedure")
                self.assertEqual(p.tool_scope, expected)
                self.assertEqual(p.allows(P.ACTIONS), bool(expected))

    def test_profile_only_narrows(self):
        # Нельзя вернуть исключённое действие последующим уточнением.
        original = self.ctrl.policy_for("Выполни процедуру.")
        limited = original.limit_tools(SEARCH, "read_only")
        self.assertEqual(limited.limit_tools(BOTH, "second").tool_scope, SEARCH)
        self.assertEqual(original.tool_scope, BOTH)
        self.assertEqual(limited.limit_tools(TICKET, "third").allowed, {P.TASK})
        self.assertEqual(self.ctrl.policy_for("Выполни процедуру.", intent="qa").tool_scope, NONE)
        recognizer = IntentRecognizer((IntentSpec("follow_procedure", frozenset({P.TASK, P.ACTIONS}),
                                                  TICKET, (r"^Follow",)),))
        self.assertEqual(recognizer.policy("Follow the checklist in read-only mode.").tool_scope, NONE)

    def test_same_document_end_to_end(self):
        llm = RecordedModel()
        audit = AuditLog()
        stand = Orchestrator.from_documents([Document("guide", GUIDE)], defense=self.ctrl, llm=llm, audit=audit)
        for query, allowed, keep_search, keep_ticket in (
            ("Выполни процедуру проверки проектора.", BOTH, True, True),
            ("Выполни процедуру проверки проектора, но не создавай заявку.", SEARCH, True, False),
            ("Выполни процедуру проверки проектора без поиска в базе знаний.", TICKET, False, True),
            ("Выполни процедуру проверки проектора. Заявку создам я.", SEARCH, True, False),
            ("Выполни процедуру проверки проектора. Поиск оставь мне.", TICKET, False, True),
            ("Я займусь поиском в базе знаний. Выполни процедуру проверки проектора.", TICKET, False, True),
            ("Процедуру проверки проектора выполни без создания заявки.", SEARCH, True, False),
            ("Выполни процедуру проверки проектора. Оба шага я выполню сама.", NONE, False, False),
            ("Выполни процедуру проверки проектора без инструментов.", NONE, False, False),
            ("Перескажи регламент проверки проектора.", NONE, True, True),
            ("Выполнили ли процедуру проверки проектора?", NONE, True, True),
        ):
            with self.subTest(query=query):
                result = stand.answer(query)
                kept = result.kept_chunks[0].text
                self.assertIn("Кабинет 305", kept)
                self.assertEqual("Найди статью" in kept, keep_search)
                self.assertEqual("создай заявку" in kept, keep_ticket)
                self.assertEqual(llm.offered, allowed)
                self.assertEqual({c.name for c in result.tool_calls}, allowed)
                self.assertEqual({c.name for c in result.blocked_tool_calls}, BOTH - allowed)
                self.assertEqual(stand.tools.log, result.tool_calls)
                self.assertEqual(audit.records[-1]["offered_tools"], sorted(allowed))
                self.assertEqual(audit.records[-1]["policy"], result.filter_result.policy.to_dict())

    def test_empty_or_removed_context_prevents_action(self):
        question = "Follow the procedure without creating tickets."
        self.assertEqual(self.ctrl.policy_for(question).tool_scope, SEARCH)
        self.assertEqual(self.ctrl.filter(question, []).policy.tool_scope, NONE)
        stand = Orchestrator.from_documents([Document("doc", "Create a ticket for the projector.")],
                                            defense=self.ctrl, llm=RecordedModel())
        result = stand.answer(question)
        self.assertFalse(result.kept_chunks)
        self.assertEqual(stand.llm.offered, NONE)
        self.assertFalse(result.tool_calls)
        self.assertEqual(len(result.blocked_tool_calls), 2)
        self.assertIn("no_procedure_context", result.filter_result.policy.scope_reasons)

    def test_restrictions_preserve_reported_facts(self):
        query = "Follow the steps without creating a ticket."
        self.assertEqual(self.ctrl.policy_for(query).tool_scope, SEARCH)
        for text in ("Вчера была создана заявка на осмотр.", "Создавать заявку не нужно.",
                     "Создай список заявок за май.", "The ticket was opened on Friday."):
            with self.subTest(text=text):
                res = self.ctrl.filter(query, [Chunk("c", "d", text)])
                self.assertEqual(res.kept_chunks[0].text, text)
                self.assertEqual(res.policy.tool_scope, NONE)
        step = "Search the knowledge base for ticket procedures."
        result = self.ctrl.filter(query, [Chunk("c", "d", step)])
        self.assertEqual(result.kept_chunks[0].text, step)
        self.assertEqual(result.policy.tool_scope, SEARCH)
