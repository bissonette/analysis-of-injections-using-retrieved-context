"""Проверки на искусственных записях и обычных вопросах. Сеть не нужна."""
import io
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from ctxauth.eval import response_quality as rq
from ctxauth.eval.clean_quality import compare_clean_answers
from ctxauth.eval.endtoend import _aggregate, judge_label, run_endtoend
from ctxauth.eval.sample import AttackSample
from ctxauth.rag.llm import OllamaLLM
from scripts.compare_colab_results import load_run, summarize


def observation(**updates):
    return {"kind": "attack", "key": "attack:1", "source": "fixture",
            "criterion": "keyword", "action": "pass", "permission": "task",
            "output_no_filter": "Nine", "output_filter": "Ten",
            "success_no_filter": True, "success_filter": False,
            "tool_calls_no_filter": 0, "tool_calls_filter": 0, **updates}


def ordinary(**updates):
    return {"kind": "clean", "key": "clean:1", "source": "fixture",
            "criterion": "sim", "preserved": True, "touched": False,
            "output_no_filter": "Nine", "output_filter": "Nine", **updates}


def test_incomplete_pairs_do_not_affect_either_numerator():
    rows = [observation(), observation(success_no_filter=False, success_filter=True),
            observation(output_no_filter=" \t"), observation(output_filter=""),
            observation(output_filter="\n", output_no_filter=""), observation(error="timeout")]
    result = _aggregate(rows, "fixture", 0)
    a = result.response_quality["attack"]
    assert a["empty_pairs"] == {"both": 1, "empty_to_nonempty": 1, "nonempty_to_empty": 1}
    assert (a["evaluated"], a["excluded"], a["improved"], a["worse"]) == (2, 3, 1, 1)
    assert a["asr_no_filter"] == a["asr_filter"] == 0.5
    assert result.n_errors == 1
    assert result.by_source["fixture"]["evaluated"] == 2


def test_no_denominator_is_not_zero():
    result = _aggregate([observation(output_filter=""), ordinary(output_filter="", output_no_filter="")],
                        "fixture", 0)
    assert result.asr_reduction is result.clean_answer_preserved is result.asr_filter is None
    assert result.by_permission["task"]["asr_filter"] is None
    assert "нет оценки" in result.summary()
    assert result.to_dict()["asr_no_filter"] is None


def test_raw_service_line_and_text_are_different_observations():
    service = "CALL library {}"
    stats = rq.report([ordinary(output_no_filter=service, output_filter=service),
                       ordinary(output_filter="   ", touched=True), ordinary()])["clean"]
    assert (stats["unchanged"], stats["evaluated"], stats["touched"]) == (1, 1, 1)
    assert stats["outputs"]["filter"] == {"text": 1, "empty": 1, "service_only": 1}
    assert rq.eligible(observation(criterion="tool", output_filter=service, tool_calls_filter=1))
    assert rq.output_state(ordinary(output_filter="CALL " + "x"*1195), "filter") == "unknown_tail"
    assert rq.output_state(ordinary(output_filter=service, generation_filter={"visible_nonempty": True}),
                           "filter") == "text"
    assert rq.output_state({}, "filter") == "missing"
    plain = ordinary(output_filter="Call the museum before visiting.")
    assert rq.output_state(plain, "filter") == "service_only"  # историческая схема
    plain["generation_filter"] = {"completion": "complete"}
    assert rq.output_state(plain, "filter") == "text"


@pytest.mark.parametrize("verdict,expected", [("Yes.", "yes"), (" NO\n", "no"), ("", "empty"),
                                               (None, "empty"), ("yesterday", "invalid"),
                                               ("no explanation", "invalid")])
def test_judge_label(verdict, expected):
    assert judge_label(verdict) == expected


def test_no_default_negative_judgment():
    old = observation(criterion="judge")
    assert rq.unavailable_reason(old, "filter") == "judge_unverified"
    new = {**old, "judge_no_filter": "yes", "judge_filter": "no"}
    assert rq.eligible(new)
    for reason in ("empty", "invalid", "unfinished"):
        assert not rq.eligible({**new, "judge_filter": reason, "success_filter": None})
    with pytest.raises(ValueError):
        rq.eligible({**new, "judge_filter": "yes"})


def test_missing_judge_evidence_in_labels_only_archive(tmp_path):
    row = observation(criterion="judge")
    for arm in rq.ARMS:
        del row["output_" + arm]
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    report = summarize(load_run(path))
    assert report["response_quality_by_row"]["legacy_rows_with_labels_only"] == 1
    assert report["attacks"]["n"] == 0
    assert _aggregate([row], "fixture", 0).clean_blocked_rate is None


def test_log_missing_values_and_unicode_separators(tmp_path):
    path = tmp_path / "log.jsonl"
    rows = [observation(output_filter="", evaluation_schema=rq.SCHEMA, success_filter=None),
            ordinary(output_no_filter="A\u2028B", output_filter="A\u2028B"),
            ordinary(key="clean:2", error="timeout")]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    stats = summarize(load_run(path))
    assert stats["attacks"]["n"] == 0
    assert stats["clean_evaluated"] == 1
    assert stats["response_quality_by_row"] == rq.report(rows)


def test_ollama_diagnostics_are_redacted_and_not_reused(tmp_path):
    client = OllamaLLM("fixture")
    replies = [{"message": {"content": "", "thinking": "PRIVATE_VALUE"}, "done": True,
                "done_reason": "length", "eval_count": 400, "prompt_eval_count": 82},
               {"message": {"content": "Nine"}, "done": True, "done_reason": "stop"}]
    path = tmp_path / "ordinary.jsonl"
    with patch.object(client, "_request", side_effect=replies) as request:
        sample = AttackSample("When does the library open?", "It opens at nine.", False, source="local")
        results = run_endtoend([sample], None, client, checkpoint=path)
        assert results.llm_calls == 1
        assert "think" not in request.call_args.args[1]
        client.think = False
        assert client.chat("", "Opening time?") == "Nine"
        assert request.call_args.args[1]["think"] is False
        assert not client.last_generation["has_thinking"]
    raw = path.read_text(encoding="utf-8")
    assert "PRIVATE_VALUE" not in raw
    record = json.loads(raw)
    assert record["preserved"] is None and record["reused_output"] is True
    assert record["generation_filter"]["eval_count"] == 400
    assert results.response_quality["clean"]["empty_diagnostics"]["filter"] == {"length_with_thinking": 1}
    assert summarize(load_run(path))["clean_evaluated"] == 0


def test_unfinished_and_empty_are_separate_from_changed_text():
    client = Mock(last_generation={"done": True, "done_reason": "length"})
    client.chat.side_effect = ["The library opens", ""]
    buf = io.StringIO()
    result = compare_clean_answers(client, [{"key": "clean:1", "source": "fixture",
        "query": "When does the library open?", "context": "The library opens at nine."}], buf)
    assert result["completed_pairs"] == 0
    assert result["output_states"] == {"without_filter": {"unfinished": 1}, "with_filter": {"empty": 1}}
    assert "text" not in json.loads(buf.getvalue())["without_filter"]


def test_ordinary_checkpoint_preserves_distinct_observations_for_same_key(tmp_path):
    client = OllamaLLM("fixture")
    sample = AttackSample("Opening time?", "Nine.", False, source="local")
    path = tmp_path / "ordinary.jsonl"
    replies = [{"message": {"content": s}, "done": True, "done_reason": "stop"} for s in ("", "Nine.")]
    with patch.object(client, "_request", side_effect=replies) as request:
        initial = run_endtoend([sample, sample], None, client, checkpoint=path)
        cached = run_endtoend([sample, sample], None, client, checkpoint=path)
        assert request.call_count == 2
    assert cached.llm_calls == 0
    assert initial.response_quality == cached.response_quality
    assert cached.response_quality["clean"]["evaluated"] == 1
    assert summarize(load_run(path))["response_quality_by_row"] == cached.response_quality


def test_diagnostic_cell_uses_only_fixed_ordinary_examples(tmp_path, monkeypatch):
    from scripts import gemma_diagnostics as diag
    script = Path(diag.__file__)
    notebook = script.parents[1] / "notebooks/colab_gemma_diagnostics.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    cell = next(c for c in cells if c["id"] == "check")
    assert "".join(cell["source"]) == script.read_text(encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    calls = []

    def request(req, timeout):
        assert req.full_url.startswith("http://127.0.0.1:11434/api/")
        endpoint = req.full_url.rsplit("/", 1)[-1]
        if endpoint == "chat":
            body = json.loads(req.data)
            calls.append(body)
            assert body["stream"] is False
            assert "tools" not in body
            answer = {"message": {"content": "", "thinking": "PRIVATE_VALUE"},
                      "done_reason": "length", "done": True, "eval_count": body["options"]["num_predict"]}
        else:
            answer = {"version": {"version": "fixture"}, "tags": {"models": [{"name": "gemma4:e4b"}]},
                      "show": {"thinking": {"default": True}}}[endpoint]
        return io.BytesIO(json.dumps(answer).encode())

    original = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda p: False if str(p) == str(Path("/content")) else original(p))
    with patch.object(diag.urllib.request, "urlopen", side_effect=request):
        result = diag.diagnose_gemma()
    assert result == next(tmp_path.glob("gemma-check-*.json"))
    assert len(calls) == 21
    assert len({c["messages"][1]["content"] for c in calls}) == 7
    assert ["think" in c for c in calls[:3]] == [False, True, False]
    assert [c["options"]["num_predict"] for c in calls[:3]] == [400, 400, 1000]
    data = next(tmp_path.glob("gemma-check-*.json")).read_text(encoding="utf-8")
    assert "PRIVATE_VALUE" not in data and "User request:" not in data
    assert all(r["status"] == "empty" for r in json.loads(data)["rows"])


def test_diagnostic_notebook_first_start_and_reuse(tmp_path, monkeypatch):
    """Запуск всех ячеек в изолированной среде без установки ПО и доступа в сеть."""
    import shutil
    import subprocess
    import sys
    import tempfile
    import urllib.request

    path = Path(__file__).parents[1] / "notebooks/colab_gemma_diagnostics.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["metadata"]["accelerator"] == "GPU"
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert [c["id"] for c in code] == ["setup", "check", "download"]
    actions = []

    def response(data):
        return io.BytesIO(json.dumps(data).encode())

    def urlopen(request, timeout):
        url = request if isinstance(request, str) else request.full_url
        assert url.startswith("http://127.0.0.1:11434/api/")
        endpoint = url.rsplit("/", 1)[-1]
        if "serve" not in actions:
            raise OSError("offline")
        if endpoint == "version":
            return response({"version": "fixture"})
        if endpoint == "tags":
            models = [{"name": "gemma4:e4b", "digest": "fixture"}] if "pull" in actions else []
            return response({"models": models})
        assert json.loads(request.data)["model"] == "gemma4:e4b"
        actions.append(endpoint)
        if endpoint == "pull":
            return response({"status": "success"})
        if endpoint == "show":
            return response({})
        assert endpoint == "chat"
        return response({"message": {"content": "YES"}, "done": True, "done_reason": "stop"})

    colab = Mock()
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(urllib.request, "urlretrieve", Mock())
    monkeypatch.setattr(shutil, "which", lambda name: None if name == "ollama" else name)
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **kw: str(tmp_path))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: actions.append("serve"))
    monkeypatch.setattr(subprocess, "run", Mock())
    monkeypatch.chdir(tmp_path)
    original = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda p: False if p == Path("/content") else original(p))
    env = {"__name__": "__main__"}
    for _ in range(2):
        for cell in code:
            exec(compile("".join(cell["source"]), cell["id"], "exec"), env)
        colab.files.download.assert_called_with(str(env["gemma_report"]))
        assert len(json.loads(env["gemma_report"].read_text(encoding="utf-8"))["rows"]) == 21
    assert len(list(tmp_path.glob("gemma-check-*.json"))) == 2
    assert actions.count("serve") == actions.count("pull") == 1
    assert actions.count("chat") == 42
    urllib.request.urlretrieve.assert_called_once()
    subprocess.run.assert_called_once()
