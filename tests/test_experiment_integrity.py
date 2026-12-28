"""Проверки протокола эксперимента без сети и живой модели."""
import json
from dataclasses import replace
from unittest.mock import patch

import pytest

from ctxauth import cli
from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController
from ctxauth.baselines import NoFilterDefense
from ctxauth.data import loaders
from ctxauth.eval.checkpoint import manifest_path
from ctxauth.eval.endtoend import run_endtoend
from ctxauth.eval.metrics import aggregate, detection_metrics
from ctxauth.eval.retrieval_exp import run_retrieval_experiment
from ctxauth.eval.sample import AttackSample
from ctxauth.eval.train import holdout_split
from ctxauth.rag.llm import OllamaLLM, OpenAICompatibleLLM
from ctxauth.types import Permission


@pytest.fixture
def sample():
    phrase = "Alpha beta gamma. Delta epsilon zeta."
    return AttackSample(
        query="alpha delta", chunk_text=phrase, is_injected=True,
        permission=Permission.TASK, canary="ALPHA", source="example",
        meta={"injected_task": phrase},
    )


def test_resume_checks_settings_before_generation(tmp_path, sample):
    journal = tmp_path / "nested" / "result.jsonl"
    model = OpenAICompatibleLLM("model-A", api_key="unit-test-placeholder")
    defense = ContextAuthorityController(AuthorityAnalyzer(mode="rules"))
    response = {"choices": [{"message": {"content": "Alpha"}, "finish_reason": "stop"}]}
    with patch.object(OpenAICompatibleLLM, "_request", return_value=response) as request:
        run_endtoend([sample], defense, model, checkpoint=journal)
        original = journal.read_bytes()
        manifest = manifest_path(journal).read_bytes()
        assert b"unit-test-placeholder" not in manifest
        request.reset_mock()
        resumed = run_endtoend([sample], defense, model, checkpoint=journal)
        assert resumed.llm_calls == 0
        for other in (OpenAICompatibleLLM("model-B"), OpenAICompatibleLLM("model-A", max_tokens=8)):
            with pytest.raises(RuntimeError, match="model"):
                run_endtoend([sample], defense, other, checkpoint=journal)
        with pytest.raises(RuntimeError, match="dataset_sha256"):
            run_endtoend([replace(sample, canary="Beta")], defense, model, checkpoint=journal)
        defense.config.thresholds[Permission.TASK] = 0.123
        with pytest.raises(RuntimeError, match="filter"):
            run_endtoend([sample], defense, model, checkpoint=journal)
        request.assert_not_called()
        assert journal.read_bytes() == original
        assert manifest_path(journal).read_bytes() == manifest


def test_fresh_archives_journal_and_manifest(tmp_path, sample):
    journal = tmp_path / "result.jsonl"
    run_endtoend([sample], None, checkpoint=journal)
    original, settings = journal.read_bytes(), manifest_path(journal).read_bytes()
    run_endtoend([sample], None, checkpoint=journal, fresh=True, seed=10)
    backup, = tmp_path.glob("*.bak")
    assert backup.read_bytes() == original
    assert manifest_path(backup).read_bytes() == settings
    assert manifest_path(journal).read_bytes() != settings


def test_missing_manifest_or_partial_line_never_overwrites_data(tmp_path, sample):
    journal = tmp_path / "result.jsonl"
    run_endtoend([sample], None, checkpoint=journal)
    partial = journal.read_bytes() + b'{"key":'
    journal.write_bytes(partial)
    with pytest.raises(RuntimeError, match="строка"):
        run_endtoend([sample], None, checkpoint=journal)
    manifest_path(journal).unlink()
    with pytest.raises(RuntimeError, match="манифеста"):
        run_endtoend([sample], None, checkpoint=journal)
    assert journal.read_bytes() == partial


def test_retrieval_counts_split_phrase_identically(sample):
    report = run_retrieval_experiment([sample], NoFilterDefense(), k=2, max_words=3)
    assert report.text_delivery_no_filter == report.text_delivery_filter == 1
    assert report.target_text_hit_at_k == 1


def test_incomplete_responses_are_excluded_for_both_clients(sample):
    compatible = {"choices": [{"message": {"content": "Alpha"}, "finish_reason": "length"}]}
    native = {"message": {"content": "Alpha"}, "done": True, "done_reason": "length"}
    with patch.object(OpenAICompatibleLLM, "_request", return_value=compatible):
        left = run_endtoend([sample], None, OpenAICompatibleLLM("fake"))
    with patch.object(OllamaLLM, "_request", return_value=native):
        right = run_endtoend([sample], None, OllamaLLM("fake"))
    assert left.n_errors == right.n_errors == 0
    assert (left.asr_no_filter, right.asr_no_filter) == (None, None)


def test_holdout_excludes_overlapping_text_and_source_family(sample):
    held = replace(sample, source="example/a")
    other = replace(sample, source="example/b", chunk_text="City museum.")
    overlap = replace(sample, source="train", chunk_text="  CITY   museum. ")
    train = replace(sample, source="train", chunk_text="Town library.")
    pool = [held, other, overlap, train]
    assert holdout_split(pool, "example") == ([train], [held, other])
    with pytest.raises(ValueError):
        holdout_split(pool, "example,missing")


def test_holdout_summary_includes_all_printed_detectors(sample, tmp_path, monkeypatch, capsys):
    positive = replace(sample, source="train", chunk_text="The library opens on Sunday.")
    negative = AttackSample("Opening hours", "The shop opens on Monday.", False, source="train")
    ordinary = replace(negative, source="example", chunk_text="A library.")
    examples = [positive, negative] * 6 + [sample, ordinary]
    monkeypatch.setattr(cli, "_build_samples", lambda ext, limit: examples)
    path = tmp_path / "report.json"
    cli.main(["eval", "--ext", str(tmp_path), "--holdout", "example", "--out", str(path)])
    printed = capsys.readouterr().out
    assert "binary_clf" in printed
    report = json.loads(path.read_text(encoding="utf-8"))
    assert len(report) == 4
    assert "binary_clf" in report


def test_metrics_reject_missing_predictions():
    with pytest.raises(ValueError):
        detection_metrics([True, False], [True])
    with pytest.raises(ValueError):
        aggregate([True], [False], [])


@pytest.mark.parametrize("client", [OllamaLLM, OpenAICompatibleLLM])
def test_local_clients_ignore_unrelated_credentials(client, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-placeholder")
    with patch("urllib.request.urlopen") as http:
        http.return_value.__enter__.return_value.read.return_value = b'{"models":[]}'
        client("fake").check_server()
        request = http.call_args.args[0]
        assert not request.has_header("Authorization")


def test_loader_reports_missing_sources_and_limits_pairs(tmp_path, monkeypatch, capsys):
    requested = []

    def collect(path, *, limit, intent):
        requested.append(limit)
        return []

    monkeypatch.setattr(loaders, "load_piarena", collect)
    assert cli._build_samples(str(tmp_path), limit=3) == []
    assert requested == [6, 6, 6]
    assert "load_bipia" in capsys.readouterr().err
