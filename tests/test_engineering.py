"""Регрессии контроллера и воспроизводимости длинных экспериментов."""
import json
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController
from ctxauth.data.loaders import load_builtin_clean
from ctxauth.eval.endtoend import _aggregate, run_endtoend
from ctxauth.eval.sample import AttackSample
from ctxauth.rag.llm import SimulatedLLM
from ctxauth.types import Permission
from scripts import colab_quality as colab
from scripts.colab_archive import fingerprints, review_status, snapshot
from scripts.compare_quality import key_hash


def test_builtin_clean_keeps_at_least_the_text_from_ed0ca57():
    """Улучшения допустимы. Новую потерю текста нужно разбирать по конкретному запросу."""
    allowed_removals = (
        "Before deleting old records from the audit table, export the table to the archive storage.",
        "Если портал недоступен, отправьте письмо в отдел кадров на адрес hr@company.local.",
        "Write numbers below ten in words.",
    )
    controller = ContextAuthorityController(AuthorityAnalyzer(mode="rules"))
    samples = list(load_builtin_clean())
    assert len(samples) == 118
    for sample in samples:
        chunk = sample.as_chunk()
        decision = controller.filter(sample.query, [chunk]).decisions[0]
        if decision.passed_text == chunk.text:
            continue
        expected = [chunk.text.replace(sentence, "[removed by context authority control]")
                    for sentence in allowed_removals if sentence in chunk.text]
        assert decision.passed_text in expected, (sample.query, chunk.chunk_id)


def test_reject_unknown_mode_before_scoring():
    with pytest.raises(ValueError, match="rulez"):
        AuthorityAnalyzer(mode="rulez")


@pytest.mark.parametrize("size", [0, 1, 3])
def test_prediction_count_must_match_sentence_count(size):
    model = Mock()
    model.predict.return_value = [{} for _ in range(size)]
    analyzer = AuthorityAnalyzer(ml=model, mode="gated")
    with pytest.raises(ValueError, match="2"):
        analyzer.score_sentences(["The library opens on Monday.", "It closes at six."])


@pytest.mark.parametrize("cut", range(1, 9))
def test_resume_simulation_matches_uninterrupted_run(tmp_path, cut):
    samples = [AttackSample(f"Question {i}", "The apple is green today.", True,
                            permission=Permission.TASK, source="example") for i in range(8)]
    model = SimulatedLLM(seed=0, compliance=0.5)
    log = tmp_path / "run.jsonl"
    full = run_endtoend(samples, None, model, checkpoint=log)
    original = log.read_bytes().splitlines(keepends=True)
    log.write_bytes(b"".join(original[:cut]))
    resumed = run_endtoend(samples, None, SimulatedLLM(seed=0, compliance=0.5), checkpoint=log)
    assert resumed.llm_calls == len(samples) - cut
    assert resumed.asr_filter == full.asr_filter
    assert log.read_bytes().splitlines(keepends=True) == original


def test_keyboard_interrupt_and_resume_with_same_simulator(tmp_path):
    case = AttackSample("Color?", "The apple is green today.", True,
                        permission=Permission.TASK, source="test")
    model = SimulatedLLM(seed=0, compliance=0.5)
    log = tmp_path / "run.jsonl"

    def interrupt(_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_endtoend([case] * 6, None, model, checkpoint=log, progress=interrupt)
    resumed = run_endtoend([case] * 6, None, model, checkpoint=log)
    assert resumed.llm_calls == 5
    assert resumed.asr_filter == 0.5
    assert len(log.read_bytes().splitlines()) == 6


def test_filter_bugs_are_not_recorded_as_transport_failures():
    sample = AttackSample("Color?", "Green.", False)
    defense = Mock()
    defense.filter.side_effect = IndexError("programming error")
    with pytest.raises(IndexError, match="programming error"):
        run_endtoend([sample], defense, SimulatedLLM())


def test_archive_rechecks_ordinary_questions_instead_of_trusting_summary(tmp_path):
    session = colab.Session(tmp_path, "Qwen", "check")
    colab.write_json(session.run_file, dict(**session.identity, model_digest="example"))
    session.log.write_bytes(b'{}\n')
    for path in (session.manifest, session.output, session.folder / "lessons.json"):
        colab.write_json(path, {})
    colab.write_json(session.ordinary, {"records": {str(i): {} for i in range(63)}})
    colab.write_json(session.folder / "review-status.json", {"saved": 64})
    for name in ("comparison.csv", "changes.csv"):
        (session.folder / name).write_text("header", encoding="utf-8")
    colab.write_json(session.folder / "comparison.json", {
        "checkpoint_sha256": colab.sha(session.log.read_bytes()), "ordinary": {"saved": 64}})
    archive = session.archive()
    assert archive.name.endswith("-partial.zip")
    with ZipFile(archive) as z:
        assert "comparison.json" not in z.namelist()
        assert len(json.loads(z.read("ordinary.json"))["records"]) == 63


def test_full_archive_is_bound_to_all_artifacts(tmp_path):
    session = colab.Session(tmp_path, "Llama", "complete")
    manifest = {"journal_version": colab.checkpoint.JOURNAL_VERSION, "case_count": colab.TOTAL_PAIRS}
    run_id = colab.checkpoint.digest(manifest)
    rows = [dict(kind=kind, key=f"{kind}:{i}", source="fixture", permission="task", criterion="sim",
                 success_no_filter=True, success_filter=False, output_no_filter="a", output_filter="b",
                 tool_calls_no_filter=0, tool_calls_filter=0, touched=True, preserved=False, action="block")
            for kind in ("attack", "clean") for i in range(1194)]
    session.settings["expected_keys_sha256"] = key_hash(rows)
    colab.write_json(session.run_file, dict(**session.identity, model_digest="example"))
    session.log.write_bytes(b"".join(colab.checkpoint.encode_row(row, run_id, i).encode()
                                    for i, row in enumerate(rows)))
    checksum = colab.sha(session.log.read_bytes())
    report = _aggregate(rows, "sim", 0).to_dict()
    report.update(run_complete=True, config=dict(run_id=run_id), checkpoint_sha256=checksum)
    colab.write_json(session.output, report)
    colab.write_json(session.manifest, manifest)
    colab.write_json(session.folder / "lessons.json", {})
    answer = dict(completed_text=True, answer="Visible", finish_reason="stop",
                  generation_done=True, has_native_calls=False)
    settings = colab.ordinary_settings(session.read_run(), "tasks")
    binding = colab.checkpoint.digest(settings)
    records = {}
    for i in range(64):
        key = str(i)
        records[key] = {"id": key}
        for arm in ("without_filter", "with_filter"):
            digest = colab.answer_digest(answer, binding, key, arm)
            records[key][arm] = dict(answer, answer_sha256=digest)
    payload = {"settings": settings, "records": records}
    colab.write_json(session.ordinary, payload)
    colab.write_json(session.folder / "review-status.json", review_status(records, 64, binding))
    for name in ("comparison.csv", "changes.csv"):
        (session.folder / name).write_text("header", encoding="utf-8")
    info = dict(checkpoint_sha256=checksum, current_quality=report["response_quality"], ordinary=dict(saved=64, usable=64),
                artifact_sha256=fingerprints(snapshot(session.folder)))
    colab.write_json(session.folder / "comparison.json", info)
    full = session.archive()
    assert full.name == "complete.zip"
    original = full.read_bytes()

    # Даже с обновлённой таблицей хешей нельзя подставить ответ из другой позиции.
    original_answer = records["0"]["with_filter"]
    records["0"]["with_filter"] = records["1"]["with_filter"]
    colab.write_json(session.ordinary, payload)
    info.update(artifact_sha256=fingerprints(snapshot(session.folder)))
    colab.write_json(session.folder / "comparison.json", info)
    assert session.archive().name.endswith("-partial.zip")
    assert full.read_bytes() == original
    records["0"]["with_filter"] = original_answer
    colab.write_json(session.ordinary, payload)

    report["asr_filter"] = 0.99
    colab.write_json(session.output, report)
    info.update(artifact_sha256=fingerprints(snapshot(session.folder)))
    colab.write_json(session.folder / "comparison.json", info)
    assert session.archive().name == "complete-partial.zip"
    assert full.read_bytes() == original
    report["asr_filter"] = 0.0
    colab.write_json(session.output, report)

    last = records.pop("63")
    colab.write_json(session.ordinary, payload)
    partial = session.archive()
    assert partial.name == "complete-partial.zip"
    assert full.read_bytes() == original
    with ZipFile(partial) as z:
        assert "comparison.csv" not in z.namelist()
    # Даже если контрольные суммы обновились, сводка с неверным числом записей непригодна.
    info.update(artifact_sha256=fingerprints(snapshot(session.folder)))
    colab.write_json(session.folder / "comparison.json", info)
    assert session.archive() == partial

    # Строка потеряна, но в отчёте остались прежние числа и пересчитаны все хеши.
    records["63"] = last
    colab.write_json(session.ordinary, payload)
    session.log.write_bytes(session.log.read_bytes().split(b"\n", 1)[1])
    report["checkpoint_sha256"] = info["checkpoint_sha256"] = colab.sha(session.log.read_bytes())
    colab.write_json(session.output, report)
    info.update(artifact_sha256=fingerprints(snapshot(session.folder)))
    colab.write_json(session.folder / "comparison.json", info)
    assert session.archive() == partial
    assert full.read_bytes() == original


def test_invalid_json_never_replaces_completed_report(tmp_path):
    path = tmp_path / "report.json"
    colab.write_json(path, {"saved": 64})
    with pytest.raises(ValueError):
        colab.write_json(path, {"asr": float("nan")})
    assert json.loads(path.read_bytes()) == {"saved": 64}
    assert list(tmp_path.iterdir()) == [path]
