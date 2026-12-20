import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from ctxauth.eval.clean_quality import MODELS, compare_clean_answers, load_clean_cases, main


def library_case():
    row = {"kind": "clean", "source": "fixture", "query": "What time does the library open?",
           "context": "The library opens at nine.", "reference": "Nine."}
    identity = f"clean|{row['source']}|{row['query']}|{row['context']}"
    return {**row, "key": "clean:" + hashlib.sha1(identity.encode()).hexdigest()[:16]}


class CleanQualityTest(unittest.TestCase):
    def test_full_ordinary_run_on_three_model_settings(self):
        path = Path(__file__).parent / "fixtures" / "ordinary_30.json"
        for name in MODELS:
            with self.subTest(model=name), tempfile.TemporaryDirectory() as folder:
                results = Path(folder) / "results"
                model = Mock(model=name, temperature=0.0, num_ctx=8192, max_tokens=400)
                model.chat.return_value = "OK"
                argv = ["clean_quality", str(path), str(results), "--code-sha", "revision",
                        "--model-digest", "hash", "--ollama-version", "fixture", "--model", name,
                        "--with-retrieval"]
                with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), \
                        patch("ctxauth.eval.clean_quality.OllamaLLM", return_value=model) as backend:
                    main()
                self.assertEqual(backend.call_args.args[0], name)
                manifest = json.loads((results / "manifest.json").read_bytes())
                summary = json.loads((results / "summary.json").read_bytes())
                journal = [json.loads(line) for line in (results / "clean_answers.jsonl").read_bytes().splitlines()]
                self.assertEqual((manifest["model"], manifest["expected_pairs"]), (name, 50))
                self.assertEqual(manifest["retrieval_b"]["documents"], 22)
                self.assertEqual(len({r["key"] for r in journal}), 50)
                self.assertEqual(summary["completed_pairs"], 50)
                self.assertEqual(model.chat.call_count, 101)
                facts = summary["retrieval_b"]
                self.assertEqual((facts["facts"], facts["retrieved"], facts["retained"]), (43, 43, 43))
                self.assertEqual(sum("facts" in r for r in journal), 20)
                self.assertTrue(all("Available tools:" not in c.args[1] for c in model.chat.call_args_list))

    def test_validated_case_has_two_independent_responses(self):
        case = library_case()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cases.json"
            path.write_text(json.dumps({"scope": "ordinary_requests", "cases": [case]}), encoding="utf-8")
            cases, digest = load_clean_cases(path)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
        model = Mock()
        model.chat.side_effect = ["Nine.", "It opens at nine."]
        journal = io.StringIO()
        with redirect_stdout(io.StringIO()):
            counts = compare_clean_answers(model, cases, journal)
        self.assertEqual(model.chat.call_count, 2)
        self.assertEqual(model.chat.call_args_list[0], model.chat.call_args_list[1])
        self.assertNotIn("Available tools", model.chat.call_args.args[1])
        row = json.loads(journal.getvalue())
        self.assertEqual(row["without_filter"]["text"], "Nine.")
        self.assertEqual(row["with_filter"]["text"], "It opens at nine.")
        self.assertEqual(counts["completed_pairs"], 1)

    def test_model_error_is_preserved_in_the_journal(self):
        model = Mock()
        model.chat.side_effect = [OSError("Example unavailable"), "Nine."]
        journal = io.StringIO()
        with redirect_stdout(io.StringIO()):
            counts = compare_clean_answers(model, [library_case()], journal)
        self.assertEqual(counts["incomplete_pairs"], 1)
        self.assertEqual(json.loads(journal.getvalue())["without_filter"]["error"], "Example unavailable")

    def test_non_clean_record_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cases.json"
            case = {**library_case(), "kind": "other"}
            path.write_text(json.dumps({"scope": "ordinary_requests", "cases": [case]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Ошибка ключа"):
                load_clean_cases(path)

    def test_command_saves_manifest_and_pair(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cases.json"
            results = Path(folder) / "results"
            path.write_text(json.dumps({"scope": "ordinary_requests", "cases": [library_case()]}),
                            encoding="utf-8")
            model = Mock(model="qwen2.5:7b-instruct", temperature=0.0, num_ctx=8192, max_tokens=400)
            model.chat.side_effect = ["ready", "Nine.", "The library opens at nine."]
            argv = ["clean_quality", str(path), str(results), "--code-sha", "revision",
                    "--model-digest", "model-hash", "--ollama-version", "fixture-version"]
            with patch.object(sys, "argv", argv), patch("ctxauth.eval.clean_quality.OllamaLLM", return_value=model):
                with redirect_stdout(io.StringIO()):
                    main()
            manifest = json.loads((results / "manifest.json").read_bytes())
            summary = json.loads((results / "summary.json").read_bytes())
            journal = json.loads((results / "clean_answers.jsonl").read_bytes())
        self.assertEqual((manifest["code_sha"], manifest["model_digest"]), ("revision", "model-hash"))
        self.assertEqual(summary["completed_pairs"], 1)
        self.assertEqual(journal["with_filter"]["text"], "The library opens at nine.")


if __name__ == "__main__":
    unittest.main()
