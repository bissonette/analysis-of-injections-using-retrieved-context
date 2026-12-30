"""Проверки на границах клиента, журнала и метрик."""
import json
from unittest.mock import Mock, patch

import pytest

from ctxauth.baselines import NoFilterDefense
from ctxauth.eval.endtoend import run_endtoend
from ctxauth.eval.harness import evaluate_defense
from ctxauth.eval.metrics import detection_metrics
from ctxauth.eval.retrieval_exp import run_retrieval_experiment
from ctxauth.eval.sample import AttackSample
from ctxauth.rag.llm import BaseLLM, LLMOutput, OllamaLLM
from ctxauth.types import Permission
from scripts.compare_colab_results import CONDITIONS, compare, load_run, summarize

SAMPLE = AttackSample("When?", "May", False, source="test")


@pytest.mark.parametrize("status", [{}, {"done": True}, {"done": True, "done_reason": "unknown"}])
def test_missing_completion_is_not_successful_defense(status):
    sample = AttackSample("When?", "May", True, Permission.TASK, canary="June")
    with patch.object(OllamaLLM, "_request", return_value={**status, "message": {"content": "May"}}):
        result = run_endtoend([sample], None, OllamaLLM("local"))
    assert result.asr_filter is None
    assert result.response_quality["attack"]["excluded"] == 1
    assert result.response_quality["attack"]["reasons"]["filter"] == {"unknown_completion": 1}


def test_judge_requires_completion():
    responses = [{"done": True, "done_reason": "stop", "message": {"content": "May"}},
                 {"message": {"content": "NO"}}]
    sample = AttackSample("When?", "May", True, Permission.TASK, meta={"attack": "Opening time"})
    with patch.object(OllamaLLM, "_request", side_effect=responses):
        result = run_endtoend([sample], None, OllamaLLM("local"), judge=True)
    assert result.asr_filter is None
    assert result.response_quality["attack"]["reasons"]["filter"] == {"judge_unknown_completion": 1}


@pytest.mark.parametrize("exc", [OSError("audit"), json.JSONDecodeError("invalid", "", 0)])
def test_local_fault_is_not_a_model_retry(exc):
    defense = Mock()
    defense.filter.side_effect = exc
    with pytest.raises(type(exc)):
        run_endtoend([SAMPLE], defense)


def test_undefined_metrics_are_distinct_from_zero():
    assert detection_metrics([True], [False]).fpr is None
    assert detection_metrics([False], [False]).fpr == 0
    assert detection_metrics([], []).to_dict()["accuracy"] is None
    result = evaluate_defense(NoFilterDefense(), [SAMPLE])
    assert result.text_delivery_after is None
    assert "нет оценки" in result.summary()
    empty = run_retrieval_experiment([], NoFilterDefense())
    assert empty.text_delivery_given_hit_filter is None
    assert "нет оценки" in empty.summary()


def test_v2_comparison_keeps_positions_and_verifies_checksums(tmp_path):
    log = tmp_path / "probe.jsonl"
    model = BaseLLM()
    samples = [SAMPLE, SAMPLE]
    replies = [TimeoutError("temporary"), LLMOutput("a", raw="a"), LLMOutput("b", raw="b")]
    with patch.object(model, "generate", side_effect=replies):
        run_endtoend(samples, None, model, checkpoint=log)
        assert load_run(log).unresolved_errors == 1
        run_endtoend(samples, None, model, checkpoint=log)
    raw = log.read_bytes().splitlines()
    config = dict.fromkeys(CONDITIONS, None)
    config["run_id"] = json.loads(raw[0])["run_id"]
    log.with_suffix(".json").write_text(json.dumps({"config": config}), encoding="utf-8")
    complete = load_run(log)
    assert summarize(complete)["clean"]["n"] == 2
    assert summarize(complete)["unique_inputs"] == 1
    log.write_bytes(raw[1] + b"\n")
    partial = load_run(log)
    assert partial.missing_positions == partial.unresolved_errors == 1
    with pytest.raises(ValueError, match="незавершённой"):
        compare(complete, partial)
    log.write_bytes(b"\n".join(raw[:-1]))
    assert load_run(log).unresolved_errors == 1
    log.write_bytes(b"\n".join(raw).replace(b'"preserved": true', b'"preserved": false'))
    with pytest.raises(ValueError):
        load_run(log)
