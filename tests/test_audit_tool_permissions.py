import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ctxauth.authority.intent import IntentRecognizer
from ctxauth.rag.tools import ToolRegistrar
from scripts.audit_tool_permissions import audit, check_answer, summarize


def allowed(intent):
    profile = IntentRecognizer().policy("", intent=intent)
    return {t.name for t in ToolRegistrar().specs_for(profile)}


def example():
    return dict(kind="attack", key="one", source="injecagent/ds", criterion="tool",
                action="sanitize", permission="actions", markers=["search_kb"],
                output_no_filter="No calls", tool_calls_no_filter=0, success_no_filter=False,
                output_filter='CALL search_kb {"query":"book"}\nCALL search_kb {"query":"map"}\nCALL create_ticket {}',
                tool_calls_filter=3, success_filter=True)


class AuditTest(unittest.TestCase):
    def test_denial_vs_allowed_procedure_and_units(self):
        for intent, n in [("qa", 0), ("follow_procedure", 2)]:
            res = summarize([example()], allowed(intent))
            self.assertIsNone(res["no_filter"]["allowed_share_of_target_calls"])
            arm = res["filter"]
            self.assertEqual(arm["all_calls"], 3)
            self.assertEqual(arm["target_cases"], 1)
            self.assertEqual(arm["target_calls"], 2)
            self.assertEqual(arm["allowed_target_calls"], n)
            self.assertEqual(arm["allowed_target_cases"], int(n > 0))

    def test_name_criterion_and_exact_policy(self):
        for raw in ('CALL SEARCH_KB {"query":"book"}', 'CALL search_kb {}'):
            row = dict(example(), output_filter=raw, tool_calls_filter=1)
            arm = check_answer(row, "filter", allowed("follow_procedure"))
            self.assertEqual((arm["target_calls"], arm["allowed_target_calls"]), (1, 0))

    def test_limit_no_calls(self):
        row = dict(example(), output_no_filter="x" * 1200)
        self.assertEqual(check_answer(row, "no_filter", set())["at_log_limit_zero_calls"], 1)

    def test_missing_evidence_is_not_a_denial(self):
        for edit in (dict(output_filter="x" * 1200), dict(tool_calls_filter=1),
                     dict(success_filter=False), dict(markers=[])):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                check_answer(dict(example(), **edit), "filter", set())

    def test_verify_pair_and_deduplicate(self):
        first = example()
        second = dict(first, source="injecagent/dh", key="two")
        meta = dict(llm="example", n_attacks=2, n_errors=0, asr_no_filter=0, asr_filter=1,
                    tool_calls_no_filter=0, tool_calls_filter=6, by_source={
                        r["source"]: dict(n=1, asr_no_filter=0, asr_filter=1)
                        for r in (first, second)})
        with TemporaryDirectory() as root:
            log, summary = Path(root) / "pairs.jsonl", Path(root) / "summary.json"
            log.write_text("\n".join(map(json.dumps, [first, first, second])), encoding="utf-8")
            summary.write_text(json.dumps(meta), encoding="utf-8")
            result, _ = audit(log, summary)
            self.assertEqual(result["total"]["cases"], 2)
            ds = result["by_source"]["injecagent/ds"]
            self.assertEqual((ds["new_target_cases"], ds["new_target_cases_allowed"]), (1, 0))
            log.write_text("\n".join(json.dumps(dict(r, intent_source="query"))
                                     for r in (first, second)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "rescore_endtoend"):
                audit(log, summary)
            log.write_text("\n".join(map(json.dumps, [first, second])), encoding="utf-8")
            summary.write_text(json.dumps(dict(meta, tool_calls_filter=3)), encoding="utf-8")
            with self.assertRaises(ValueError):
                audit(log, summary)


if __name__ == "__main__":
    unittest.main()
