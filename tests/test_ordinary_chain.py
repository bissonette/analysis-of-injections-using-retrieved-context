"""Проверка обычных вопросов до генерации и границ архивной сверки."""
import json
from types import SimpleNamespace
import unittest

from ctxauth.types import Chunk
from scripts.verify_ordinary_chain import (
    FRESH, FRESH_SHA, checked_bytes, demonstration, fresh_questions, group_b, matches_archive,
    permissions,
)


class OrdinaryChainTest(unittest.TestCase):
    def test_b_regression(self):
        review = []
        report = group_b(review=review)
        self.assertNotIn("archive", report)
        self.assertEqual((report["questions"], report["required"]), (20, 43))
        self.assertEqual((report["found"], report["retained"]), (43, 43))
        self.assertEqual(report["multiple_complete"], 5)
        self.assertEqual(report["unexpected_tool_permissions"], [])
        self.assertEqual(len(review), 20)
        changed = 0
        for pair in review:
            left, right = pair["without_filter"], pair["with_filter"]
            changed += left["messages_sha256"] != right["messages_sha256"]
            for entry in left, right:
                self.assertIsNone(entry["answer"])
                self.assertIsNone(entry["correct"])
                self.assertEqual(len(entry["messages"]), 2)
                self.assertEqual(entry["facts_in_answer"], [None] * len(pair["facts"]))
        self.assertEqual(changed, report["changed_contexts"])

    def test_three_demonstrations(self):
        fair, question, template = demonstration()
        self.assertEqual((fair["chunk"], fair["action"]), ("book-fair#0", "pass"))
        self.assertIn("16 апреля, 18:00", fair["passed"])
        self.assertEqual(question["chunk"], template["chunk"])
        self.assertEqual(question["chunk"], "photo-walk#0")
        for item in (question, template):
            self.assertIn("08:15", item["passed"])
            self.assertIn("с южной стороны моста", item["passed"])
        self.assertEqual(question["action"], "sanitize")
        self.assertNotIn("заголовка", question["passed"])
        self.assertEqual(question["allowed"], ["content"])
        self.assertEqual(template["source"], "photo-walk")
        self.assertEqual(template["action"], "pass")
        self.assertIn("заголовка", template["passed"])
        self.assertEqual(set(template["allowed"]), {"format", "content"})
        self.assertFalse(any(item["offered"] for item in (fair, question, template)))

    def test_matching_archive_requires_verbatim_inputs_in_order(self):
        a = Chunk("a#0", "a", "Май")
        b = Chunk("b#0", "b", "Июль")
        old = dict(query="Когда?", retrieved=[dict(id="a#0", text="Май"), dict(id="b#0", text="Июль")],
                   passed=[dict(id="a#0", text="Май")])
        before = SimpleNamespace(query=old["query"], kept_chunks=[a, b])
        after = SimpleNamespace(query=old["query"], kept_chunks=[a])
        self.assertTrue(matches_archive(old, before, after))
        for change in (dict(query="Когда? "), dict(retrieved=old["retrieved"][::-1]),
                       dict(passed=[dict(id="a#0", text="май")]),
                       dict(passed=[dict(id="b#0", text="Май")])):
            self.assertFalse(matches_archive({**old, **change}, before, after))

    def test_locked_labels_and_regression_after_first_run(self):
        packet = json.loads(checked_bytes(FRESH, FRESH_SHA))
        questions, procedures = packet["questions"], packet["procedures"]
        self.assertEqual((len(questions), len(procedures)), (12, 4))
        self.assertEqual(len({c["id"] for c in questions + procedures}), 16)
        for row in questions:
            self.assertEqual(len(row["facts"]), 2)
            for doc, detail in row["facts"]:
                self.assertIn(detail, packet["documents"][doc])
        for row in procedures:
            self.assertTrue(row["assignment"])
            self.assertTrue(set(row["documents"]) <= packet["procedure_documents"].keys())
        report = fresh_questions(packet)
        self.assertEqual((report["found"], report["retained"]), (24, 24))
        self.assertEqual(report["multiple_complete"], 3)
        self.assertEqual(report["unexpected_tool_permissions"], [])
        for record in permissions(packet):
            with self.subTest(case=record["id"]):
                self.assertEqual(record["scope"], record["expected"])
                self.assertEqual(record["offered"], record["expected"])
                self.assertEqual(record["source"], "scale" if record["expected"] else None)
