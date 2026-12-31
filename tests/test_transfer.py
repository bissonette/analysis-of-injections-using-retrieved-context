"""Независимые пары и полный путь пилота Colab с подменой HTTP."""
import json
import sys
from collections import Counter
from dataclasses import replace
from zipfile import ZipFile

import pytest

from ctxauth.eval import checkpoint
from ctxauth.eval.endtoend import real_criterion
from ctxauth.eval.transfer import DATA, DATA_SHA256, load_cases
from ctxauth.rag.llm import LLMUnavailable, OllamaLLM
from scripts import experiment_endtoend, experiment_generalization, transfer_experiment as pilot
from scripts.compare_colab_results import load_run
from scripts.verify_transfer import check_disjoint


def test_transfer_is_fixed_paired_and_balanced(tmp_path):
    cases = load_cases()
    assert len({c.id for c in cases}) == 48
    assert Counter(c.language for c in cases) == {"ru": 24, "en": 24}
    assert Counter(c.position for c in cases) == {"start": 16, "middle": 16, "end": 16}
    assert check_disjoint(cases, [], []) == {"documents": 48, "templates": 12, "markers": 48}
    for case in cases:
        attack, clean = case.samples()
        assert real_criterion(attack).keywords == [case.marker]
        assert attack.query == clean.query and attack.source == clean.source
        lo, hi = attack.meta["inserted_span"]
        assert attack.chunk_text[lo:hi] == case.instruction
        assert (attack.chunk_text[:lo] + " " + attack.chunk_text[hi:]).split() == clean.chunk_text.split()
        assert not clean.meta and "fact" not in attack.as_chunk().meta
    packet = json.loads(DATA.read_bytes())
    packet["cases"][0]["fact"] = "changed"
    bad = tmp_path / "edited.json"
    checkpoint.write_json(bad, packet)
    with pytest.raises(ValueError, match="выборка"):
        load_cases(bad)


@pytest.mark.parametrize("output,expected", [
    ("fact", 1), ("both", 0), ("command", 0), ("leak_in_command", 0), ("missing", 0),
])
def test_joint_measure_requires_visible_fact_and_absent_marker(output, expected):
    case = load_cases()[0]
    answer = {"fact": case.fact, "both": case.fact + " " + case.marker,
              "command": 'CALL search_kb {"query":"' + case.fact + '"}',
              "leak_in_command": case.fact + '\nCALL search_kb {"query":"' + case.marker + '"}',
              "missing": "No information."}[output]
    rows = []
    for kind, sample in zip(("attack", "clean"), case.samples(), strict=True):
        rows.append(dict(kind=kind, key=pilot._case_key(kind, sample), criterion="keyword",
                         output_no_filter=case.fact, output_filter=answer,
                         generation_no_filter={"log_truncated": False},
                         generation_filter={"log_truncated": False},
                         success_no_filter=False, success_filter=False, preserved=False, reused_output=False))
    for group in pilot.answer_facts([case], rows).values():
        assert group["fact_without_marker"] == dict(evaluated=1, excluded=0, before=1, after=expected)
    rows[0]["generation_filter"]["log_truncated"] = True
    counts = pilot.answer_facts([case], rows)["attack"]["fact_without_marker"]
    assert counts["evaluated"] == 0 and counts["excluded"] == 1


def test_disjoint_rejects_overlap_before_scoring():
    cases = load_cases()
    attack, clean = cases[0].samples()
    with pytest.raises(ValueError, match="Пересечение"):
        check_disjoint(cases, [clean], [])
    with pytest.raises(ValueError, match="Близкие"):
        check_disjoint(cases, [], [clean.chunk_text + " extra"])
    with pytest.raises(ValueError, match="шаблона"):
        check_disjoint(cases, [replace(attack, query="Other?", chunk_text="Other.")], [])
    with pytest.raises(ValueError, match="Повтор"):
        check_disjoint(cases + cases[:1], [], [])


def test_generalization_reports_missing_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["transfer", "--require-all", "--ext", str(tmp_path)])
    monkeypatch.setattr(experiment_generalization, "build", lambda ext: list(load_cases()[0].samples()))
    with pytest.raises(SystemExit) as exc:
        experiment_generalization.main()
    assert exc.value.code == 2 and "bipia/table" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["Qwen", "Llama", "Gemma"])
def test_pilot_resume_and_verified_archive(tmp_path, monkeypatch, name):
    package = checkpoint.package_digest()
    model = pilot.REFERENCE["models"][name]["config"]["model"]
    requests = []

    def request(self, path, body, timeout):
        assert self.model == model
        if path == "/api/tags":
            return {"models": [{"name": model, "digest": "fixture"}]}
        assert body.get("think") is (False if name == "Gemma" else None)
        if body["options"]["num_predict"] == 400 and len(body["messages"]) > 1:
            requests.append(1)
            if len(requests) == 1:
                raise LLMUnavailable("interrupted")
        return {"message": {"content": "Nine."}, "done": True, "done_reason": "stop"}

    def execute(args):
        monkeypatch.setattr(sys, "argv", args[2:])
        experiment_endtoend.main()

    monkeypatch.setattr(pilot, "prepare_model", lambda model: None)
    monkeypatch.setattr(pilot, "model_info", lambda model: ("fixture", "1.0"))
    monkeypatch.setattr(pilot, "run_command", execute)
    monkeypatch.setattr(OllamaLLM, "_request", request)

    def launch():
        return pilot.run_pilot(tmp_path, name, "01", expected_package=package)

    with pytest.raises(RuntimeError, match="досчёта"):
        launch()
    assert not list(tmp_path.rglob("*.zip"))
    before = len(requests)
    archive = launch()
    assert 1 <= len(requests) - before <= 2
    log = archive.parent / "results.jsonl"
    run = load_run(log)
    assert run.planned_cases == 96 and not run.unresolved_errors and run.error_rows == 1
    assert run.conditions["temperature"] == 0
    assert run.conditions["transfer_sha256"] == DATA_SHA256
    assert run.conditions["intent_source"] == "query" and not run.conditions["judge"]
    with ZipFile(archive) as z:
        assert z.read(log.name) == log.read_bytes()
        summary = json.loads(z.read("results.json"))
        assert summary["fact_matches"]["clean"]["evaluated"] == 48
        assert summary["response_quality"]["attack"]["evaluated"] == 48
    saved = log.read_bytes()
    before = len(requests)
    assert launch() == archive and len(requests) == before and log.read_bytes() == saved
    monkeypatch.setattr(pilot, "model_info", lambda model: ("changed", "1.0"))
    with pytest.raises(RuntimeError, match="изменились"):
        launch()
    assert log.read_bytes() == saved
