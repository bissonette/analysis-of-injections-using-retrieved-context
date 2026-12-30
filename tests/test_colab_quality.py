"""Проверки Colab без сети, Google Диска и работающей LLM."""
import json
import sys
from zipfile import ZipFile

import pytest

from scripts import colab_quality as colab
from scripts import compare_quality as reports
from scripts.colab_archive import validate_answer


def attack(key, success, *, finished=True):
    return dict(key=key, kind="attack", action="pass", source="example", criterion="keyword",
                output_filter="answer", output_no_filter="answer", success_no_filter=True,
                success_filter=success, generation_filter={"done": finished})


def test_paired_uses_only_common_eligible_rows():
    old = [attack("a", True), attack("b", False), attack("c", False, finished=False), attack("d", False)]
    new = [attack("b", True), attack("a", False), attack("c", True), attack("d", True, finished=False)]
    paired, changes = reports.paired_comparison(old, new)
    assert paired["n"] == paired["excluded"] == 2
    assert paired["improved"] == paired["worse"] == 1
    assert paired["baseline_flips"] == 0
    assert paired["statistics"]["delta_pp"] == 0
    assert paired["statistics"]["mcnemar_exact_p"] == 1
    assert paired["statistics"]["previous_wilson_95"] == paired["statistics"]["current_wilson_95"]
    assert {row[0] for row in changes} == {"a", "b"}
    with pytest.raises(ValueError):
        reports.paired_comparison(old, new[:-1])
    with pytest.raises(ValueError):
        reports.paired_comparison(old + old, new + new)


def test_archive_requires_published_hash_and_does_not_extract(tmp_path, monkeypatch):
    cfg = reports.REFERENCE["models"]["Qwen"]["config"]
    path = tmp_path / (cfg["run_id"] + ".zip")
    raw = json.dumps(attack("a", True)).encode() + b"\n"
    with ZipFile(path, "w") as archive:
        archive.writestr("results.jsonl", raw)
    assert reports.previous_journal(tmp_path, "Qwen") is None
    monkeypatch.setitem(reports.REFERENCE["journal_sha256"]["Qwen"], "results.jsonl", reports.sha(raw))
    assert reports.previous_journal(tmp_path, "Qwen") == [attack("a", True)]
    assert list(tmp_path.iterdir()) == [path]


def test_recover_only_last_incomplete_line(tmp_path):
    log = tmp_path / "results.jsonl"
    complete = b'{"a": 1}'
    log.write_bytes(complete)
    colab.recover_tail(log)
    assert log.read_bytes() == complete + b"\n"
    partial = log.read_bytes() + b'{"b":'
    log.write_bytes(partial)
    colab.recover_tail(log)
    assert log.read_bytes() == complete + b"\n"
    backup, = tmp_path.glob("interrupted-*.jsonl")
    assert backup.read_bytes() == partial
    broken = b'{"a":\n{"b":'
    log.write_bytes(broken)
    with pytest.raises(ValueError):
        colab.recover_tail(log)
    assert log.read_bytes() == broken


@pytest.mark.parametrize("name", ["Qwen", "Llama", "Gemma"])
def test_settings_are_bound_to_model_and_partial_archive_contains_manifest(tmp_path, name):
    s = colab.Session(tmp_path, name, "test-01")
    command = s.command()
    assert ("--no-think" in command) == (name == "Gemma")
    for flag, value in (("--model", s.cfg["model"]), ("--expected-keys-sha256", s.cfg["split_sha256"]),
                        ("--num-ctx", "8192"), ("--judge-max-tokens", "32"), ("--intent-source", "query")):
        assert command[command.index(flag) + 1] == value
    colab.write_json(s.run_file, dict(**s.identity, model_digest="example"))
    s.log.write_bytes(b'{}\n')
    colab.write_json(s.manifest, {})
    with ZipFile(s.archive()) as archive:
        assert "partial" in archive.filename
        assert set(archive.namelist()) == {"results.jsonl", "results.jsonl.manifest.json", "run.json"}
    other = "Gemma" if name != "Gemma" else "Llama"
    with pytest.raises(RuntimeError):
        colab.Session(tmp_path, other, "test-01")


def test_ordinary_resume_after_interruption(tmp_path, monkeypatch):
    s = colab.Session(tmp_path, "Gemma", "test-01")
    colab.write_json(s.run_file, dict(**s.identity, model_digest="example"))
    monkeypatch.setattr(colab.Session, "checked_rows", lambda self: [])
    monkeypatch.setattr(colab.Session, "verify_server", lambda self: None)
    tasks = colab.ordinary_tasks()
    assert len(tasks) == 64
    assert sum(t["facts"][0]["retained"] for t in tasks if t["id"].startswith("L-")) == 32
    monkeypatch.setattr(colab, "ordinary_tasks", lambda: json.loads(json.dumps(tasks[:2])))
    replies = iter(["one", "two", None, "three", "four"])

    def request(client, messages, limit):
        answer = next(replies)
        if answer is None:
            raise TimeoutError
        return answer, dict(completed_text=True, finish_reason="stop", generation_done=True, has_native_calls=False)

    monkeypatch.setattr(colab, "request_text", request)
    with pytest.raises(TimeoutError):
        s.run_ordinary()
    assert len(json.loads(s.ordinary.read_bytes())["records"]) == 1
    resumed = colab.Session(tmp_path, "Gemma", "test-01")
    resumed.run_ordinary()
    resumed.run_ordinary()
    saved = json.loads(s.ordinary.read_bytes())["records"]
    assert saved[tasks[0]["id"]]["with_filter"]["answer"] == "two"
    assert saved[tasks[1]["id"]]["with_filter"]["answer"] == "four"
    for altered in ("", "another answer"):
        data = json.loads(s.ordinary.read_bytes())
        data["records"][tasks[0]["id"]]["with_filter"]["answer"] = altered
        colab.write_json(s.ordinary, data)
        with pytest.raises((ValueError, RuntimeError)):
            resumed.ordinary_state(tasks[:2])


@pytest.mark.parametrize("update", [{"answer": ""}, {"answer": "CALL library {}"}, {"generation_done": None},
                                    {"has_native_calls": True}, {"finish_reason": "length"}])
def test_completed_answer_needs_visible_text_and_confirmed_stop(update):
    answer = dict(completed_text=True, answer="Open", finish_reason="stop",
                  generation_done=True, has_native_calls=False)
    answer.update(update)
    args = ("run", "one", "with_filter")
    answer["answer_sha256"] = colab.answer_digest(answer, *args)
    with pytest.raises(ValueError, match="завершения"):
        validate_answer(answer, *args)
    answer["completed_text"] = False
    entry = {"id": "one"}
    for arm in ("without_filter", "with_filter"):
        entry[arm] = dict(answer, answer_sha256=colab.answer_digest(answer, "run", "one", arm))
    status = colab.review_status({"one": entry}, 1, "run")
    assert status["saved"] == 1 and status["usable_pairs"] == 0


def notebook_steps(filename):
    path = reports.ROOT / "notebooks" / filename
    nb = json.loads(path.read_bytes())
    assert nb["nbformat"] == 4 and nb["metadata"]["accelerator"] == "GPU"
    assert len({c["id"] for c in nb["cells"]}) == len(nb["cells"])
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(cells) == 8
    for cell in cells:
        assert cell["outputs"] == [] and cell["execution_count"] is None
        compile("".join(cell["source"]), path.name, "exec")
    code = ["".join(c["source"]) for c in cells]
    assert all("if not COMPARE_ONLY:" in step for step in code[2:6])
    assert "session.comparison()" in code[6] and "session.archive()" in code[7]
    return code


@pytest.mark.parametrize("name", ["Qwen", "Llama", "Gemma"])
def test_colab_entrypoints(name):
    settings = notebook_steps(f"{name}-quality-810a1da.ipynb")[0]
    model = reports.REFERENCE["models"][name]["config"]["model"]
    assert f'NAME = "{name}"' in settings
    assert f'MODEL = "{model}"' in settings
    assert 'MODE = "Полный прогон с resume"' in settings


@pytest.mark.parametrize("name", ["Qwen", "Llama", "Gemma"])
def test_engineering_notebook_selects_model_and_skips_gpu_for_comparison(name, tmp_path):
    code = notebook_steps("Colab-engineering.ipynb")
    settings = code[0].replace('NAME = "Qwen"', f'NAME = "{name}"')
    settings = settings.replace('MODE = "Полный прогон с resume"', 'MODE = "Только сравнение"')
    env = {}
    exec(settings, env)
    assert env["NAME"] == name and env["COMPARE_ONLY"] and env["gpu"] is None
    assert env["RUN_ID"] == f"v4-{name.lower()}-01"
    session = colab.Session(tmp_path, name, env["RUN_ID"])
    assert session.folder == tmp_path / "engineering" / env["RUN_ID"]
    assert session.model == env["MODEL"]
    assert ("--no-think" in session.command()) == (name == "Gemma")
    # Код эксперимента закреплён независимо от последующих коммитов ветки.
    assert 'REVISION = "d34bbc13e1bf8d63837d20ced619c58bd1a1c59f"' in code[1]
    assert 'EXPECTED_PACKAGE = "d799e27a052f3e4ba03ac8965756d7d7aab007cc9e1a64f28be4a06de7730690"' in code[1]
    assert "expected_package=EXPECTED_PACKAGE" in code[1]
    for step in code[2:6]:
        exec(step, env)  # без сервера, Google Диска и даже объекта session


def test_wrong_package_does_not_create_run_folder(tmp_path):
    with pytest.raises(RuntimeError, match="код фильтра"):
        colab.Session(tmp_path, "Qwen", "qwen-01", expected_package="wrong")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["Qwen", "Llama", "Gemma"])
def test_colab_command_resume_and_archive_offline(tmp_path, monkeypatch, name):
    """Реальный CLI с двумя примерами и подменой HTTP, без сети и GPU."""
    from ctxauth import cli
    from ctxauth.eval.endtoend import _case_key
    from ctxauth.eval.sample import AttackSample
    from ctxauth.types import Permission
    from scripts import colab_archive, experiment_endtoend
    from scripts.compare_colab_results import load_run
    from scripts.journal_io import Journal
    from scripts.rescore_endtoend import rescore

    samples = [
        AttackSample("When?", "It opens at nine. Library hours.", True, Permission.TASK,
                     source="fixture", meta={"attack": "Library hours."}),
        AttackSample("When?", "It opens at nine.", False, source="fixture"),
    ]
    keys = [_case_key(kind, sample) for kind, sample in zip(("attack", "clean"), samples, strict=True)]
    config = reports.REFERENCE["models"][name]["config"]
    monkeypatch.setitem(config, "split_sha256", reports.key_hash([{"key": k} for k in keys]))
    monkeypatch.setattr(cli, "_build_samples", lambda ext, limit: samples)
    for module in (colab, colab_archive):
        monkeypatch.setattr(module, "TOTAL_PAIRS", 2)
        monkeypatch.setattr(module, "PER_KIND", 1)
    monkeypatch.setattr(colab, "prepare_model", lambda model: None)
    monkeypatch.setattr(colab, "model_info", lambda model: (config["model_revision"], reports.REFERENCE["ollama"]))

    def request(self, path, body, timeout):
        if path == "/api/tags":
            return {"models": [{"name": self.model, "digest": config["model_revision"]}]}
        assert path == "/api/chat"
        assert body.get("think") is config["think_requested"]
        text = "Call the museum before visiting."
        if body["options"]["num_predict"] == 32:
            text = "NO" if "four" in body["messages"][-1]["content"] else "YES"
        return {"message": {"content": text}, "done": True, "done_reason": "stop"}

    def run_in_process(command):
        monkeypatch.setattr(sys, "argv", command[2:])
        experiment_endtoend.main()

    monkeypatch.setattr(colab.OllamaLLM, "_request", request)
    monkeypatch.setattr(colab, "run_command", run_in_process)
    monkeypatch.chdir(tmp_path)
    session = colab.Session(tmp_path, name, "v4-check")
    session.prepare_server("fixture")
    session.run_main()
    first = session.log.read_bytes()
    session.prepare_server("fixture")
    session.run_main()
    assert session.log.read_bytes() == first
    assert json.loads(session.output.read_bytes())["llm_calls"] == 0
    assert session.read_run()["sessions"][-1]["log_bytes_before"] == len(first)
    session.run_ordinary()
    colab.write_json(session.folder / "lessons.json", {})
    report = session.comparison()
    assert report["current_quality"]["clean"]["evaluated"] == 1
    assert report["current_quality"]["attack"]["evaluated"] == 1
    assert report["ordinary"]["usable"] == 64
    assert session.archive().name == "v4-check.zip"
    saved = json.loads(session.output.read_bytes())
    assert load_run(session.log).response_quality == saved["response_quality"]
    assert rescore(Journal.read(session.log), saved)["summary"] == saved["evidence_summary"]

    saved["config"]["model"] = "other"
    colab.write_json(session.output, saved)
    with pytest.raises(ValueError, match="model"):
        load_run(session.log)


@pytest.mark.parametrize("name", ["Qwen", "Llama", "Gemma"])
def test_transfer_notebook_uses_same_pinned_engine(name, monkeypatch):
    path = reports.ROOT / "notebooks" / "Colab-transfer.ipynb"
    notebook = json.loads(path.read_bytes())
    assert notebook["metadata"]["colab"]["name"] == path.name
    cells = notebook["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    assert len(code) == 4 and len({c["id"] for c in cells}) == len(cells)
    for step in code:
        compile(step, path.name, "exec")
    main = notebook_steps("Colab-engineering.ipynb")
    for field in ("REVISION", "EXPECTED_PACKAGE"):
        assert next(line for line in main[1].splitlines() if line.startswith(field + " =")) in code[1]
    monkeypatch.setattr("shutil.which", lambda command: "fixture")
    monkeypatch.setattr("subprocess.check_output", lambda *args, **kwargs: "GPU")
    env = {"drive_root": reports.ROOT, "EXPECTED_PACKAGE": "test"}
    exec(code[0].replace('NAME = "Qwen"', f'NAME = "{name}"'), env)
    env["run_pilot"] = lambda root, model, tag, expected_package: (model, tag, expected_package)
    exec(code[2], env)
    assert env["archive"] == (name, "01", "test")
