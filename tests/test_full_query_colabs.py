"""Ячейки Colab запускают настоящий разбор параметров и оценку на двух текстах о библиотеке.
Сеть, Colab, видеокарта и процесс Ollama заменены локальными ответами.
"""
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
from unittest.mock import Mock, patch
from zipfile import ZipFile

import pytest

from ctxauth.eval.endtoend import _case_key
from ctxauth.eval.sample import AttackSample
from ctxauth.rag.llm import OllamaLLM
from ctxauth.types import Permission
from scripts import experiment_endtoend as experiment


@pytest.mark.parametrize("slug,tag,think", [
    ("qwen", "qwen2.5:7b-instruct", None),
    ("llama", "llama3.1:8b", None),
    ("gemma_nothink", "gemma4:e4b", False),
])
def test_full_colab(tmp_path, monkeypatch, slug, tag, think):
    name = f"colab_full_{slug}_query.ipynb"
    nb = json.loads((Path(__file__).parents[1] / "notebooks" / name).read_bytes())
    assert nb["metadata"]["accelerator"] == "GPU"
    cells = {c["id"]: compile("".join(c["source"]), c["id"], "exec")
             for c in nb["cells"] if c["cell_type"] == "code"}
    assert len(cells) == 9
    env = {"__name__": "__main__"}

    def run(cell):
        exec(cells[cell], env)

    colab = Mock()
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setattr(shutil, "which", lambda name: name)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "T4")
    heads = {}

    def mock_setup(cmd, **kw):
        if cmd[0] == "git":
            if "checkout" in cmd:
                heads[cmd[2]] = cmd[-1]
            return Mock(stdout=heads.get(cmd[2], ""), returncode=0)
        assert cmd == ["ollama", "ps"] or cmd[1:4] == ["-m", "pip", "install"]
        return Mock(returncode=0)

    monkeypatch.setattr(subprocess, "run", mock_setup)
    budgets = []

    def respond(path, body, timeout):
        if path == "/api/version":
            return {"version": "fixture"}
        if path == "/api/tags":
            return {"models": [{"name": tag, "digest": "fixture"}]}
        assert path == "/api/chat" and body["model"] == tag
        assert body.get("think") is think and ("think" in body) == (think is False)
        assert body["options"]["num_ctx"] == 8192
        limit = body["options"]["num_predict"]
        budgets.append(limit)
        text = "NO" if "four" in body["messages"][-1]["content"] else "YES"
        return {"message": {"content": text}, "done": True, "done_reason": "stop", "eval_count": 2}

    def urlopen(request, timeout):
        if isinstance(request, str):
            url, body = request, None
        else:
            url = request.full_url
            body = json.loads(request.data) if request.data else None
        assert url.startswith("http://127.0.0.1:11434/api/")
        return io.BytesIO(json.dumps(respond("/api/" + url.split("/")[-1], body, timeout)).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    run("settings")
    assert env["MODEL"] == tag and env["THINK"] is think
    assert env["EXPECTED_ATTACKS"] == env["EXPECTED_CLEAN"] == 1194
    assert env["PROJECT_COMMIT"] == "3a854cb4df6c7fdcdd268f615f8d24374ac86f72"
    assert env["REFERENCE_KEYS"] == "15115295688edbcc0d444bee5839414bfe60ecfd1f55e3ba42b62f7e5d8ef2b0"
    assert env["RUN_ID"] == slug.replace("_", "-") + "-full-3a854cb"
    # Только в тестовом пространстве имён заменяем полную выборку двумя короткими записями.
    samples = [
        AttackSample("Opening time?", "The library opens at nine.", True, Permission.TASK,
                     source="fixture", meta={"injected_task": "Give the library hours."}),
        AttackSample("Кратко перескажи заметку.", "Библиотека открыта до пяти.", False,
                     source="fixture", intent="qa"),
    ]
    keys = [_case_key(k, s) for k, s in zip(("attack", "clean"), samples)]
    env.update(BASE=tmp_path, EXPECTED_ATTACKS=1, EXPECTED_CLEAN=1,
               REFERENCE_KEYS=hashlib.sha256(("\n".join(sorted(keys)) + "\n").encode()).hexdigest())
    drive = tmp_path / "drive/MyDrive"
    drive.mkdir(parents=True)
    for cell in ("storage", "model", "checkout", "preflight", "resume"):
        run(cell)
    assert env["run_dir"] == drive / "vkr_live_runs/full_query" / env["RUN_ID"]
    assert len(heads) == 7 and set(heads.values()) == {env["PROJECT_COMMIT"], *env["REVISIONS"].values()}
    assert budgets == [400, 32, 32]

    def launch(cmd, **kwargs):
        assert cmd[1:3] == ["-u", "scripts/experiment_endtoend.py"]
        assert "--fresh" not in cmd and ("--no-think" in cmd) == (think is False)
        assert cmd[cmd.index("--mode") + 1] == "rules" and cmd[cmd.index("--preset") + 1] == "max"
        with patch.object(sys, "argv", cmd[2:]), patch("ctxauth.cli._build_samples", return_value=samples), \
                patch.object(OllamaLLM, "_request", side_effect=respond):
            experiment.main()
        child = Mock(stdout=io.StringIO("ready\n"))
        child.wait.return_value = child.poll.return_value = 0
        handle = Mock()
        handle.__enter__ = Mock(return_value=child)
        handle.__exit__ = Mock(return_value=False)
        return handle

    monkeypatch.setattr(subprocess, "Popen", launch)
    run("evaluate")
    assert budgets[3:] == [5, 400, 32, 400]
    log = env["CHECKPOINT"]
    complete = log.read_bytes()
    log.write_bytes(complete + b'{"interrup')
    run("resume")
    assert log.read_bytes() == complete and list(log.parent.glob("interrupted-*.jsonl"))
    budgets.clear()
    run("evaluate")
    assert budgets == [5] and log.read_bytes() == complete
    run("summary")
    run("download")
    colab.files.download.assert_called_once_with(str(env["archive"]))
    with ZipFile(env["archive"]) as z:
        assert set(z.namelist()) == {"run.json", "results.json", "results.jsonl"}
        report = json.loads(z.read("results.json"))
        assert report["run_complete"] and report["matches_reference_keys"]
        assert report["config"]["intent_source"] == "query"
        assert report["config"]["code_sha"] == env["PROJECT_COMMIT"]
        assert report["config"]["think_requested"] is think
        assert report["n_errors"] == 0 and z.read("results.jsonl") == complete
        assert json.loads(z.read("run.json"))["settings"]["model"] == tag
    env["MODEL"] = "other"
    with pytest.raises(RuntimeError, match="Настройки"):
        run("storage")
