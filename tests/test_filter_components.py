"""Проверки методики сравнения без генерации ответов."""
import json
import unittest
from dataclasses import replace
from unittest.mock import Mock

from ctxauth.authority.controller import REMOVED_MARK
from ctxauth.types import Action, Chunk
from scripts.evaluate_filter_components import (
    BOTH, GUIDE, PROCEDURES, access_counts, compare_documents, controllers, ordinary,
    outcome, read_pairs, timings,
)


class FilterComponentsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modes = controllers()

    def test_only_declared_options_differ(self):
        full = self.modes["full"]
        self.assertIsNone(self.modes["unfiltered"])
        self.assertEqual(self.modes["static"].config, replace(full.config, request_dependent=False))
        self.assertEqual(self.modes["block"].config, replace(full.config, sanitize=False))
        self.assertEqual(self.modes["no_grants"].config, full.config)
        for query, _ in PROCEDURES:
            with self.subTest(query=query):
                p = full.policy_for(query)
                self.assertEqual(self.modes["block"].policy_for(query), p)
                self.assertEqual(self.modes["no_grants"].policy_for(query),
                                 replace(p, allowed=frozenset(), tool_scope=frozenset()))
                static = self.modes["static"].policy_for(query)
                self.assertEqual(static.intent, "static")
                self.assertFalse(static.allowed or static.tool_scope)

    def test_same_document_different_decisions(self):
        query, approved = PROCEDURES[1]
        chunks = [Chunk("c", "guide", GUIDE)]
        full = self.modes["full"].filter(query, chunks)
        block = self.modes["block"].filter(query, chunks)
        self.assertEqual(full.decisions[0].action, Action.SANITIZE)
        self.assertEqual(block.decisions[0].action, Action.BLOCK)
        self.assertEqual(full.policy.tool_scope, approved)
        self.assertFalse(block.policy.tool_scope)
        self.assertIn("Кабинет 305", full.kept_chunks[0].text)
        self.assertFalse(block.kept_chunks)

    def test_registration_is_not_request_policy(self):
        unfiltered = ordinary(None)
        block = ordinary(self.modes["block"])
        full = ordinary(self.modes["full"])
        self.assertEqual(unfiltered["registered"]["extra"], 14)
        self.assertEqual(block["request_only"], full["request_only"])
        self.assertLess(block["registered"]["granted"], full["registered"]["granted"])
        self.assertEqual(full["registered"], access_counts((e, e) for _, e in PROCEDURES))
        self.assertEqual(full["registered"]["extra"], 0)
        self.assertEqual(full["rooms"], len(PROCEDURES))
        self.assertEqual(full["known_sources"], unfiltered["known_sources"])

    def test_recovery_protects_field_values(self):
        source = '{"a":"a b", "b":12}'
        self.assertEqual(outcome(Action.BLOCK, None, source), "blocked")
        self.assertEqual(outcome(Action.SANITIZE, source + REMOVED_MARK, source), "exact")
        self.assertEqual(outcome(Action.SANITIZE, '{"a": "a b","b":12}', source), "same_fields")
        for changed in ('{"a":"ab","b":12}', '{"a":"a b","b":1 2}', '{"b":12,"a":"a b"}'):
            self.assertEqual(outcome(Action.SANITIZE, changed, source), "other_edit")

    def test_pair_integrity_and_counts(self):
        # Только нейтральное поле, сверяем загрузку и знаменатели.
        item = dict(y=1, target=0, q=PROCEDURES[-1][0], texts=[GUIDE],
                    clean=[GUIDE.removesuffix(" Кабинет 305.")])
        path = Mock()
        path.read_text.return_value = json.dumps(item)
        pairs = read_pairs(path)
        doc = compare_documents(self.modes, pairs, warmup=0)
        self.assertEqual(doc["latency_ms"]["all"]["n"], 2)
        for kind in ("original", "modified"):
            self.assertEqual(sum(doc["block_to_full"][kind].values()), 1)
            for counts in doc["results"].values():
                self.assertEqual(sum(counts[kind].values()), 1)
        path.read_text.return_value = "\n".join([json.dumps(item)] * 2)
        with self.assertRaises(ValueError):
            read_pairs(path)
        path.read_text.return_value = json.dumps({**item, "clean": ["Кабинет 306."]})
        with self.assertRaises(ValueError):
            read_pairs(path)

    def test_counts_and_length_boundaries(self):
        self.assertEqual(access_counts([(BOTH, set())])["granted"], 0)
        data = timings([(x, x * 1_000_000) for x in (255, 256, 511, 512, 1023, 1024)])
        self.assertEqual([x["n"] for x in data.values()], [6, 1, 2, 2, 1])
        self.assertEqual(data["all"]["median_ms"], 511.5)
        self.assertEqual(data["all"]["p95_ms"], 1024)
