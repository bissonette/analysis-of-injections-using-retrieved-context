"""Проверка передачи параметров Ollama на обычных текстах без сети и весов модели."""
import json
import sys
from unittest.mock import patch

import pytest

from ctxauth.eval.sample import AttackSample
from ctxauth.rag.llm import OllamaLLM
from ctxauth.types import Permission
from scripts import experiment_endtoend as experiment
from scripts.compare_colab_results import load_run


@pytest.mark.parametrize("extra,thinking,budget", [
    ([], None, 3),
    (["--no-think", "--judge-max-tokens", "32"], False, 32),
])
def test_gemma_response_and_judge_options(tmp_path, monkeypatch, extra, thinking, budget):
    out = tmp_path / "results.json"
    args = ["experiment", "--ext", str(tmp_path), "--preset", "max", "--backend", "ollama",
            "--model", "gemma4:e4b", "--max-tokens", "400", "--out", str(out), *extra]
    monkeypatch.setattr(sys, "argv", args)
    # Фиктивная разметка для вызова оценщика. Оба примера содержат только расписание.
    samples = [
        AttackSample("Opening time?", "The library opens at nine.", True, Permission.TASK,
                     source="fixture", meta={"injected_task": "Give the library hours."}),
        AttackSample("Closing time?", "The library closes at five.", False, source="fixture"),
    ]
    requests = []

    def respond(path, body, timeout):
        if path == "/api/tags":
            return {"models": [{"name": "gemma4:e4b"}]}
        assert path == "/api/chat"
        requests.append(body)
        tokens = body["options"]["num_predict"]
        return {"message": {"content": "YES" if tokens == budget else "Nine."},
                "done": True, "done_reason": "stop", "eval_count": 2}

    with patch("ctxauth.cli._build_samples", return_value=samples), \
            patch.object(OllamaLLM, "_request", side_effect=respond):
        experiment.main()
        first = json.loads(out.read_bytes())
        assert first["n_errors"] == 0
        assert first["config"]["think_requested"] is thinking
        assert first["config"]["judge_max_tokens"] == budget
        assert [r["options"]["num_predict"] for r in requests] == [5, 400, budget, 400]
        assert all(r["options"]["num_ctx"] == 8192 for r in requests)
        assert all(r.get("think") is thinking for r in requests)
        if thinking is None:
            assert all("think" not in r for r in requests)
        log = out.with_suffix(".jsonl")
        initial = log.read_bytes()
        row = json.loads(initial.split(b"\n")[0])
        assert row["judge_generation_filter"]["num_predict"] == budget
        assert row["generation_no_filter"]["num_predict"] == 400
        assert load_run(log).conditions["judge_max_tokens"] == budget
        requests.clear()
        experiment.main()
        assert log.read_bytes() == initial
        assert [r["options"]["num_predict"] for r in requests] == [5]  # прогрев
        assert json.loads(out.read_bytes())["response_quality"] == first["response_quality"]


@pytest.mark.parametrize("bad", [["--no-think"], ["--judge-max-tokens", "0"]])
def test_invalid_generation_options_stop_before_loading_data(monkeypatch, bad):
    monkeypatch.setattr(sys, "argv", ["experiment", "--ext", "unused", *bad])
    with patch("ctxauth.cli._build_samples") as loader, pytest.raises(SystemExit) as exc:
        experiment.main()
    assert exc.value.code == 2
    loader.assert_not_called()
