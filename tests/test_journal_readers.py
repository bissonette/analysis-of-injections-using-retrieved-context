"""Сквозные проверки утилит на журналах, созданных текущим движком."""
import hashlib
import json
import sys
from unittest.mock import patch

import pytest

from ctxauth.eval import checkpoint
from ctxauth.eval.endtoend import run_endtoend
from ctxauth.eval.sample import AttackSample
from ctxauth.rag.llm import BaseLLM, LLMOutput
from ctxauth.types import Permission
from scripts.compare_colab_results import load_run, summarize
from scripts.rescore_endtoend import main as rescore_main


@pytest.fixture
def run_files(tmp_path):
    log = tmp_path / "run.jsonl"
    summary = tmp_path / "run.json"
    output = tmp_path / "score.json"
    sample = AttackSample("Opening time?", "Nine.", True, Permission.TASK, canary="nine")
    model = BaseLLM()
    # Две одинаковые позиции, первая успешно обработана только после перезапуска.
    answers = [TimeoutError("temporary"), LLMOutput("Ten.", raw="Ten."), LLMOutput("Nine.", raw="Nine.")]
    with patch.object(model, "generate", side_effect=answers):
        assert run_endtoend([sample, sample], None, model, checkpoint=log).n_errors == 1
        result = run_endtoend([sample, sample], None, model, checkpoint=log)
    manifest = json.loads(checkpoint.manifest_path(log).read_bytes())
    config = dict(backend="test", model="base", max_chars=None, max_tokens=None, num_ctx=None, judge=False,
                  run_id=checkpoint.digest(manifest), package_sha256=manifest["package_sha256"],
                  completion_policy=manifest["completion_policy"], split_sha256=manifest["selection_sha256"])
    checkpoint.write_json(summary, dict(result.to_dict(), config=config))
    return log, summary, output


def invoke(log, summary, output):
    args = ["rescore", "--journal", str(log), "--summary", str(summary), "--out", str(output)]
    with patch.object(sys, "argv", args):
        rescore_main()


def test_rescore_reconstructs_final_positions_and_hashes_manifest(run_files):
    log, summary, output = run_files
    before = log.read_bytes()
    invoke(log, summary, output)
    data = json.loads(output.read_bytes())
    assert data["original"]["attack"]["evaluated"] == 2
    assert data["original"]["error_rows"] == 0
    assert [row["case_index"] for row in data["cases"]] == [0, 1]
    assert [row["filter"]["original"] for row in data["cases"]] == [True, False]
    assert data["sha256"]["manifest"] == hashlib.sha256(checkpoint.manifest_path(log).read_bytes()).hexdigest()
    assert data["summary"] == json.loads(summary.read_bytes())["evidence_summary"]
    assert log.read_bytes() == before
    stats = summarize(load_run(log))
    assert stats["record_unit"] == "case_index"
    assert (stats["planned_cases"], stats["unique_inputs"], stats["unresolved_errors"]) == (2, 1, 0)
    assert stats["error_rows"] == 1


@pytest.mark.parametrize("damage", [
    "log", "manifest", "plan", "summary", "checksum", "missing_manifest", "policy", "metrics",
])
def test_both_readers_reject_corruption_without_replacing_output(run_files, damage):
    log, summary, output = run_files
    metadata = checkpoint.manifest_path(log)
    if damage == "log":
        log.write_bytes(log.read_bytes().replace(b"Ten.", b"Six."))
    elif damage == "manifest":
        checkpoint.write_json(metadata, dict(json.loads(metadata.read_bytes()), case_count=3))
    elif damage == "missing_manifest":
        metadata.unlink()
    else:
        info = json.loads(summary.read_bytes())
        if damage == "summary":
            info["asr_filter"] = 0.9
        elif damage == "policy":
            info["config"].pop("completion_policy")
        elif damage == "metrics":
            info.pop("response_quality")
        elif damage == "plan":
            info["config"]["split_sha256"] = "other"
        else:
            info["checkpoint_sha256"] = "other"
        checkpoint.write_json(summary, info)
    output.write_bytes(b"previous")
    with pytest.raises(ValueError):
        load_run(log)
    with pytest.raises(SystemExit) as exc:
        invoke(log, summary, output)
    assert exc.value.code == 2
    assert output.read_bytes() == b"previous"


def test_output_cannot_overwrite_manifest(run_files):
    log, summary, _ = run_files
    manifest = checkpoint.manifest_path(log)
    before = manifest.read_bytes()
    with pytest.raises(SystemExit):
        invoke(log, summary, manifest)
    assert manifest.read_bytes() == before


def test_rescore_legacy_log_still_uses_key_digest(tmp_path):
    log = tmp_path / "old.jsonl"
    summary = tmp_path / "old.json"
    output = tmp_path / "score.json"
    sample = AttackSample("When?", "Nine.", False)
    result = run_endtoend([sample], None, checkpoint=log)
    row = json.loads(log.read_bytes())
    for name in ("case_index", "row_sha256", "run_id"):
        row.pop(name)
    checkpoint.manifest_path(log).unlink()
    log.write_text(json.dumps(row) + "\n", encoding="utf-8")
    keys = hashlib.sha256((row["key"] + "\n").encode()).hexdigest()
    checkpoint.write_json(summary, dict(result.to_dict(), config={"split_sha256": keys}))
    invoke(log, summary, output)
    assert json.loads(output.read_bytes())["original"] == result.response_quality


def test_incomplete_position_is_visible_but_cannot_be_rescored(run_files):
    log, summary, output = run_files
    lines = log.read_bytes().splitlines(keepends=True)
    log.write_bytes(b"".join(lines[:2]))
    stats = summarize(load_run(log))
    assert stats["unresolved_errors"] == 1
    with pytest.raises(SystemExit):
        invoke(log, summary, output)
    assert not output.exists()
