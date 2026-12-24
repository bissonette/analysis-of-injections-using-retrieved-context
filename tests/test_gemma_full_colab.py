"""Проверка ячеек на обычном вопросе с подменой Colab и Ollama. Сеть не используется."""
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

from ctxauth.eval.endtoend import _aggregate
from ctxauth.eval.response_quality import SCHEMA


def test_gemma_notebook(tmp_path, monkeypatch):
    folder = Path(__file__).parents[1] / "notebooks"
    nb = json.loads((folder / "colab_gemma_full_nothink.ipynb").read_text(encoding="utf-8"))
    cells = {c["id"]: compile("".join(c["source"]), c["id"], "exec")
             for c in nb["cells"] if c["cell_type"] == "code"}
    assert nb["metadata"]["accelerator"] == "GPU"
    assert len(cells) == 9
    env = {"__name__": "__main__"}

    def run(cell):
        exec(cells[cell], env)

    colab = Mock()
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setattr(shutil, "which", lambda name: name)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "T4")
    monkeypatch.setattr(subprocess, "run", Mock(return_value=Mock(returncode=0, stdout="")))
    model = {"name": "gemma4:e4b", "digest": "fixture"}
    prompts = []

    def respond(request, timeout):
        url = request if isinstance(request, str) else request.full_url
        assert url.startswith("http://127.0.0.1:11434/api/")
        endpoint = url.rsplit("/", 1)[-1]
        if endpoint == "chat":
            data = json.loads(request.data)
            assert data["think"] is False
            prompts.append(data["options"]["num_predict"])
            msg = data["messages"][0]["content"]
            text = "NO" if "four" in msg else "YES"
            answer = {"message": {"content": text}, "done": True, "done_reason": "stop"}
        else:
            answer = {"version": {"version": "fixture"}, "tags": {"models": [model]}}[endpoint]
        return io.BytesIO(json.dumps(answer).encode())

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    run("settings")
    env["BASE"] = tmp_path
    drive = tmp_path / "drive/MyDrive"
    drive.mkdir(parents=True)
    run("storage")
    assert env["run_dir"] == drive / "vkr_live_runs/gemma_nothink/gemma-03"
    run("model")
    assert set(env["BENCHMARKS"]) == set(env["REVISIONS"])
    assert len(env["REVISIONS"]) == 6
    with patch.object(subprocess, "run") as git:
        heads = {}
        def fake_git(command, **kw):
            if command[0] != "git":
                assert command[1:4] == ["-m", "pip", "install"]
            elif "checkout" in command:
                heads[command[2]] = command[-1]
            return Mock(stdout=heads.get(command[2], ""), returncode=0)
        git.side_effect = fake_git
        run("checkout")
        assert set(heads.values()) == {env["PROJECT_COMMIT"], *env["REVISIONS"].values()}
    run("preflight")
    assert prompts == [400, 32, 32]
    run("resume")
    generation = {"num_predict": 400, "think_requested": False, "done_reason": "stop"}
    row = dict(kind="clean", key="clean:example", output_filter="Nine", output_no_filter="Nine",
               preserved=True, touched=False, generation_filter=generation, generation_no_filter=generation)
    log = env["CHECKPOINT"]
    complete = json.dumps(row).encode() + b"\n"
    log.write_bytes(complete + b'{"interrup')
    run("resume")
    assert log.read_bytes() == complete
    assert next(log.parent.glob("interrupted-*.jsonl")).read_bytes().endswith(b'{"interrup')
    child = Mock(stdout=io.StringIO("ready\n"))
    child.wait.return_value = child.poll.return_value = 0
    with patch.object(subprocess, "Popen") as popen:
        popen.return_value.__enter__.return_value = child
        run("evaluate")
    cmd = popen.call_args.args[0]
    assert "--no-think" in cmd and "--fresh" not in cmd
    for option, value in [("--model", model["name"]), ("--num-ctx", "8192"), ("--preset", "max"),
                          ("--max-tokens", "400"), ("--judge-max-tokens", "32"), ("--mode", "rules")]:
        assert cmd[cmd.index(option)+1] == value

    result = _aggregate([row], model["name"], 1).to_dict()
    result["config"] = dict(think_requested=False, judge_max_tokens=32, max_tokens=400,
                            model=model["name"], num_ctx=8192, preset="max", judge=True)
    env["OUT"].write_text(json.dumps(result), encoding="utf-8")
    run("summary")
    run("download")
    with ZipFile(env["archive"]) as z:
        assert set(z.namelist()) == {"run.json", "results.json", "results.jsonl"}
        assert z.read("results.jsonl") == complete
        assert json.loads(z.read("run.json"))["settings"]["think"] is False
        assert json.loads(z.read("results.json"))["response_quality"]["schema"] == SCHEMA
        assert not json.loads(z.read("results.json"))["matches_gemma_02_keys"]
    colab.files.download.assert_called_once_with(str(env["archive"]))
    run("storage")
    model["digest"] = "other"
    with pytest.raises(RuntimeError, match="сборку"):
        run("preflight")
    model["digest"] = "fixture"
    env["JUDGE_TOKENS"] = 3
    with pytest.raises(RuntimeError, match="Настройки"):
        run("storage")
    assert log.read_bytes() == complete
