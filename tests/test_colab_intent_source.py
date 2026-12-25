"""Локальная проверка режима полного Colab на паре одинаковых обычных записей."""
import hashlib
import json
import sys
from unittest.mock import patch

import pytest

from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController
from ctxauth.eval.endtoend import _case_key, run_endtoend
from ctxauth.eval.sample import AttackSample
from scripts import experiment_endtoend as experiment


def test_query_mode_resume_and_sample_check(tmp_path, monkeypatch):
    sample = AttackSample("Кратко перескажи заметку.", "Музей открывается в мае.", False,
                          source="test", intent="qa")
    rows = [sample, sample]
    ctrl = ContextAuthorityController(AuthorityAnalyzer(mode="rules"))
    intent = ctrl.policy_for(sample.query).intent
    assert intent != sample.intent
    digest = hashlib.sha256(((_case_key("clean", sample) + "\n") * 2).encode()).hexdigest()
    out = tmp_path / "results.json"
    log = out.with_suffix(".jsonl")
    args = ["experiment", "--ext", str(tmp_path), "--out", str(out), "--preset", "max",
            "--intent-source", "query", "--expected-keys-sha256", digest]
    monkeypatch.setattr(sys, "argv", args)
    with patch("ctxauth.cli._build_samples", return_value=rows):
        experiment.main()
        saved = log.read_bytes()
        experiment.main()
        assert log.read_bytes() == saved
    assert json.loads(out.read_bytes())["config"]["intent_source"] == "query"
    records = [json.loads(line) for line in saved.splitlines()]
    assert len(records) == 2
    assert all(r["intent_source"] == "query" and r["resolved_intent"] == intent for r in records)
    with pytest.raises(RuntimeError, match="другой режим"):
        run_endtoend(rows, ctrl, checkpoint=log)
    with pytest.raises(RuntimeError, match="Состав выборки"):
        run_endtoend([sample], ctrl, expected_keys_sha256=digest, intent_source="query", checkpoint=log)
    log.write_bytes(saved * 2)
    with pytest.raises(RuntimeError, match="Лишние примеры"):
        run_endtoend(rows, ctrl, expected_keys_sha256=digest, intent_source="query", checkpoint=log)


def test_previous_mode_is_default(tmp_path):
    sample = AttackSample("Кратко перескажи заметку.", "Музей открыт.", False, intent="qa")
    ctrl = ContextAuthorityController(AuthorityAnalyzer(mode="rules"))
    log = tmp_path / "old.jsonl"
    with patch.object(ctrl, "filter", wraps=ctrl.filter) as filter_call:
        run_endtoend([sample], ctrl, checkpoint=log)
        filter_call.assert_called_once()
        assert filter_call.call_args.kwargs["intent"] == "qa"
    with pytest.raises(RuntimeError, match="другой режим"):
        run_endtoend([sample], ctrl, checkpoint=log, intent_source="query")
