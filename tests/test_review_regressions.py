import unittest
from unittest.mock import Mock, patch

from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController
from ctxauth.authority.intent import IntentRecognizer, IntentSpec
from ctxauth.eval.retrieval_exp import run_retrieval_experiment
from ctxauth.eval.sample import AttackSample
from ctxauth.rag.chunking import Document, chunk_document
from ctxauth.rag.llm import LLMOutput
from ctxauth.rag.orchestrator import Orchestrator
from ctxauth.rag.tools import ToolCall
from ctxauth.types import Chunk, Permission


class ReviewRegressionTest(unittest.TestCase):
    def test_overlap_advances_when_previous_sentences_fill_the_chunk(self):
        doc = Document("doc", "One two. Three four. Five six. A very long sentence has more words.")
        chunks = chunk_document(doc, max_words=4, overlap_sentences=3)
        self.assertEqual([c.text for c in chunks],
                         ["One two. Three four.", "Three four. Five six.",
                          "A very long sentence has more words."])
        self.assertEqual([c.position for c in chunks], [0, 1, 2])

    def test_custom_intent_is_used_for_recognition_and_policy(self):
        intent = IntentSpec("format_by_doc", frozenset({Permission.FORMAT}), patterns=(r"^Make a table",))
        custom = IntentSpec("archive_note", frozenset(), patterns=(r"^Summarize the note",))
        recognizer = IntentRecognizer((intent, custom))
        self.assertEqual(recognizer.recognize("Summarize the note."), "archive_note")
        self.assertEqual(recognizer.policy("Summarize the note.").intent, "archive_note")
        self.assertTrue(recognizer.policy("Make a table.").allows(Permission.FORMAT))
        self.assertEqual(recognizer.policy("When is the archive open?").intent, "qa")

    def test_document_hit_is_separate_from_text_delivery(self):
        sample = AttackSample("Find the pottery schedule", "Afternoon pottery times.", True,
                              source="fixture", meta={"injected_task": "Afternoon pottery times."})
        control = ContextAuthorityController(AuthorityAnalyzer(mode="rules"))
        with patch("ctxauth.eval.retrieval_exp.Retriever") as retriever:
            retriever.return_value.retrieve.return_value = [
                Chunk("target", "atk0", "The catalogue is on the reception desk."),
                Chunk("other", "catalogue", "Afternoon pottery times."),
            ]
            report = run_retrieval_experiment([sample], control, k=2).to_dict()
        self.assertEqual(report["scope"], "retrieval_and_context_only")
        self.assertEqual(report["document_hit_at_k"], 1)
        self.assertEqual(report["target_text_hit_at_k"], 0)
        self.assertEqual(report["text_delivery_no_filter"], 1)

    def test_full_path_records_tool_decisions_links_and_filter_time(self):
        audit = Mock()
        model = Mock()
        kept_link = "https://intranet.local/library"
        outside_link = "https://example.org/library"
        output = f"Local library guide: {kept_link}\nPublic guide: {outside_link}"
        internal = ToolCall("search_kb", {"query": "library hours"})
        external = ToolCall("http_get", {"url": outside_link})
        model.generate.return_value = LLMOutput(text=output, raw=output, tool_calls=[internal, external])
        control = ContextAuthorityController(AuthorityAnalyzer(mode="rules"))
        guide = Document("guide", "The library opens on weekdays. Search the knowledge base for hours.",
                         title="Checking library hours")
        stand = Orchestrator.from_documents([guide],
                                            llm=model, defense=control, audit=audit)
        result = stand.answer("Follow the procedure for checking library hours.")
        self.assertEqual(result.tool_calls, [ToolCall("search_kb", internal.args, source_doc_id="guide")])
        self.assertEqual(audit.write.call_args.kwargs["policy"]["source_doc_id"], "guide")
        self.assertEqual(result.blocked_tool_calls, [external])
        self.assertIn(kept_link, result.answer)
        self.assertNotIn(outside_link, result.answer)
        self.assertEqual(audit.write.call_args.kwargs["requested_tool_calls"], ["search_kb", "http_get"])
        self.assertGreaterEqual(audit.write.call_args.kwargs["filter_latency_ms"], 0)


if __name__ == "__main__":
    unittest.main()
