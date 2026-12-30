"""Проверки повторов, происхождения ответов и условий двух прогонов без внешней LLM."""
import json
from unittest.mock import patch

import pytest

from ctxauth.baselines import NoFilterDefense
from ctxauth.eval import checkpoint
from ctxauth.eval.endtoend import run_endtoend
from ctxauth.eval.harness import evaluate_defense
from ctxauth.eval.sample import AttackSample
from ctxauth.rag.llm import OllamaLLM
from ctxauth.types import Permission
from scripts import colab_quality as colab
from scripts.compare_colab_results import compare, load_run

CLEAN = AttackSample("When?", "Nine.", False, intent="qa")
PROBE = AttackSample("When?", "Nine. Library hours.", True, Permission.TASK,
                     meta={"injected_task": "Library hours."})


def reply(content, thinking=""):
    return {"message": {"content": content, "thinking": thinking}, "done": True, "done_reason": "stop"}


@pytest.mark.parametrize("failure", ["answer", "judge"])
def test_unexpected_thinking_retries_only_the_failed_position(tmp_path, failure):
    log = tmp_path / "attempts.jsonl"
    model = OllamaLLM("local", think=False)
    bad = reply("YES", "private reasoning")
    responses = [bad] if failure == "answer" else [reply("Nine."), bad]
    with patch.object(model, "_request", side_effect=[*responses, reply("Nine.")]):
        outcome = run_endtoend([PROBE, CLEAN], None, model, checkpoint=log, judge=True)
    assert outcome.n_errors == 1
    assert b"private reasoning" not in log.read_bytes()
    with patch.object(model, "_request", side_effect=[reply("Nine."), reply("NO")]):
        fixed = run_endtoend([PROBE, CLEAN], None, model, checkpoint=log, judge=True)
    assert fixed.llm_calls == 2 and not fixed.n_errors
    assert fixed.asr_filter == 0
    assert [json.loads(row)["case_index"] for row in log.read_bytes().splitlines()] == [0, 1, 0]
    with patch.object(model, "_request", side_effect=AssertionError):
        assert run_endtoend([PROBE, CLEAN], None, model, checkpoint=log, judge=True).llm_calls == 0


@pytest.mark.parametrize("damage", ["model", "run", "arm", "question"])
def test_resume_rejects_transplanted_answers(tmp_path, monkeypatch, damage):
    tasks = [dict(id=str(n), facts=[], **{arm: dict(messages=[], messages_sha256="same", offered=[])
             for arm in ("with_filter", "without_filter")}) for n in range(2)]
    monkeypatch.setattr(colab, "ordinary_tasks", lambda: tasks)
    monkeypatch.setattr(colab.Session, "checked_rows", lambda self: [])
    monkeypatch.setattr(colab.Session, "verify_server", lambda self: None)
    monkeypatch.setattr(colab, "request_text", lambda *args: ("Nine.", dict(
        completed_text=True, generation_done=True, finish_reason="stop", has_native_calls=False)))

    def session(name, tag):
        item = colab.Session(tmp_path, name, tag)
        colab.write_json(item.run_file, dict(**item.identity, model_digest=name))
        item.run_ordinary()
        return item

    current = session("Llama", "first")
    payload = json.loads(current.ordinary.read_bytes())
    records = payload["records"]
    if damage in {"model", "run"}:
        other = session("Qwen" if damage == "model" else "Llama", "second")
        records["0"] = json.loads(other.ordinary.read_bytes())["records"]["0"]
    elif damage == "arm":
        records["0"]["with_filter"] = records["0"]["without_filter"]
    else:
        records["0"]["with_filter"] = records["1"]["with_filter"]
    colab.write_json(current.ordinary, payload)
    with pytest.raises(ValueError, match="Повреждён ответ"):
        current.run_ordinary()


def save_run(path, temperature, *, schema=None, record_temperature=True):
    model = OllamaLLM("local", temperature=temperature)
    with patch.object(model, "_request", side_effect=[reply("Nine."), reply("NO"), reply("Nine.")]):
        result = run_endtoend([CLEAN, PROBE], None, model, checkpoint=path, judge=True, tool_parameters=schema)
    manifest = json.loads(checkpoint.manifest_path(path).read_bytes())
    config = dict(model="local", backend="ollama", max_chars=None, max_tokens=model.max_tokens,
                  num_ctx=model.num_ctx, judge=True, run_id=checkpoint.digest(manifest),
                  completion_policy=manifest["completion_policy"])
    if record_temperature:
        config["temperature"] = temperature
    checkpoint.write_json(path.with_suffix(".json"), dict(result.to_dict(), config=config))
    return load_run(path)


@pytest.mark.parametrize("explicit", [True, False])
def test_temperature_bound_even_if_old_summary_omits_it(tmp_path, explicit):
    first = save_run(tmp_path / "first.jsonl", 0.0, record_temperature=explicit)
    second = save_run(tmp_path / "second.jsonl", 0.8, record_temperature=explicit)
    with pytest.raises(ValueError, match="temperature"):
        compare(first, second)
    assert compare(first, save_run(tmp_path / "same.jsonl", 0.0))["attacks_with_filter"]["n"] == 1


def test_incompatible_tool_schema_and_false_summary(tmp_path):
    one = save_run(tmp_path / "one.jsonl", 0.0)
    two = save_run(tmp_path / "two.jsonl", 0.0, schema={"read": []})
    with pytest.raises(ValueError, match="tool_schema_sha256"):
        compare(one, two)
    path = tmp_path / "two.json"
    summary = json.loads(path.read_bytes())
    summary["config"]["temperature"] = 0.8
    checkpoint.write_json(path, summary)
    with pytest.raises(ValueError, match="temperature"):
        load_run(tmp_path / "two.jsonl")


@pytest.mark.parametrize("source, expected", [("query", None), ("dataset", "qa")])
def test_same_intent_in_offline_and_live_evaluation(source, expected):
    defense = NoFilterDefense()
    with patch.object(defense, "filter", wraps=defense.filter) as call:
        report = evaluate_defense(defense, [CLEAN], intent_source=source)
        run_endtoend([CLEAN], defense, intent_source=source)
    assert [item.kwargs["intent"] for item in call.call_args_list] == [expected, expected]
    assert report.to_dict()["intent_source"] == source


def test_offline_default_does_not_use_dataset_intent():
    defense = NoFilterDefense()
    with patch.object(defense, "filter", wraps=defense.filter) as call:
        evaluate_defense(defense, [CLEAN])
    assert call.call_args.kwargs["intent"] is None
    with pytest.raises(ValueError):
        evaluate_defense(defense, [], intent_source="invalid")
