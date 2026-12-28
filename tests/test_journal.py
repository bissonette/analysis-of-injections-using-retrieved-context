"""Восстановление пар по позиции в выборке, включая повторы и повторные попытки."""
import json
from unittest.mock import patch

import pytest

from ctxauth.eval import checkpoint
from ctxauth.eval.endtoend import run_endtoend
from ctxauth.eval.sample import AttackSample
from ctxauth.rag.llm import BaseLLM, LLMOutput, SimulatedLLM


def _clean():
    return AttackSample("Color?", "The apple is green.", False, source="example")


@pytest.mark.parametrize("change", [{"preserved": False}, {"kind": "attack"}, {"simulation_draws": 2},
                                    {"case_index": 1}, {"row_sha256": "incorrect"}])
def test_valid_json_with_changed_result_prevents_resume(tmp_path, change):
    path = tmp_path / "log.jsonl"
    samples = [_clean()] * 2
    run_endtoend(samples, None, checkpoint=path)
    first, second = map(json.loads, path.read_bytes().splitlines())
    first.update(change)
    damaged = (json.dumps(first) + "\n" + json.dumps(second)).encode()
    path.write_bytes(damaged)
    with patch.object(SimulatedLLM, "generate") as generate:
        with pytest.raises(RuntimeError, match="строк[ае] 1"):
            run_endtoend(samples, None, checkpoint=path)
        generate.assert_not_called()
    assert path.read_bytes() == damaged


def test_repeated_success_cannot_replace_identical_missing_case(tmp_path):
    path = tmp_path / "log.jsonl"
    samples = [_clean()] * 2
    run_endtoend(samples, None, checkpoint=path)
    first = path.read_bytes().splitlines(keepends=True)[0]
    path.write_bytes(first * 2)
    with pytest.raises(RuntimeError, match="строк[ае] 2"):
        run_endtoend(samples, None, checkpoint=path)
    assert path.read_bytes() == first * 2


def test_retry_preserves_original_position_of_identical_cases(tmp_path):
    path = tmp_path / "log.jsonl"
    samples = [_clean()] * 2
    model = BaseLLM()
    answers = [TimeoutError("temporary"), LLMOutput("second", raw="second"), LLMOutput("first", raw="first")]
    with patch.object(model, "generate", side_effect=answers) as generate:
        assert run_endtoend(samples, None, model, checkpoint=path).n_errors == 1
        assert run_endtoend(samples, None, model, checkpoint=path).llm_calls == 1
        assert run_endtoend(samples, None, model, checkpoint=path).llm_calls == 0
        assert generate.call_count == 3
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    assert [row["case_index"] for row in rows] == [0, 1, 0]
    assert [row["output_filter"] for row in sorted(rows[1:], key=lambda row: row["case_index"])] == [
        "first", "second"]


def test_invalid_utf8_reports_line_number_without_rewriting(tmp_path):
    path = tmp_path / "log.jsonl"
    run_endtoend([_clean()], None, checkpoint=path)
    damaged = path.read_bytes() + b'{"value":"\xff"}\n'
    path.write_bytes(damaged)
    with pytest.raises(RuntimeError, match="строк[ае] 2"):
        run_endtoend([_clean()], None, checkpoint=path)
    assert path.read_bytes() == damaged


def test_failed_fresh_does_not_separate_log_and_manifest(tmp_path, monkeypatch):
    path = tmp_path / "log.jsonl"
    run_endtoend([_clean()], None, checkpoint=path)
    meta = checkpoint.manifest_path(path)
    original = path.read_bytes(), meta.read_bytes()

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint, "write_json", fail)
    with pytest.raises(OSError, match="disk full"):
        run_endtoend([_clean()], None, checkpoint=path, fresh=True)
    assert (path.read_bytes(), meta.read_bytes()) == original
    assert run_endtoend([_clean()], None, checkpoint=path).llm_calls == 0
