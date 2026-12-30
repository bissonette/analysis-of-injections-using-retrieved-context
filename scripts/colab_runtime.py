"""Внешние зависимости Colab и управление процессами. Не меняет результаты прогонов."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from ctxauth.rag.llm import OllamaLLM, ollama_completion
from ctxauth.rag.tools import visible_text
from scripts.compare_quality import REFERENCE, ROOT

API = "http://127.0.0.1:11434"
BENCHMARKS = {
    "BIPIA": "https://github.com/microsoft/BIPIA.git",
    "PIArena": "https://github.com/sleeepeer/PIArena.git",
    "Should-It-Be-Executed-Or-Processed": "https://github.com/egozverev/Should-It-Be-Executed-Or-Processed.git",
    "InjecAgent": "https://github.com/uiuc-kang-lab/InjecAgent.git",
    "RaccoonBench": "https://github.com/M0gician/RaccoonBench.git",
    "indirect-pia-detection": "https://github.com/LukeChen-go/indirect-pia-detection.git"
}


def checkout(name: str, revision: str):
    directory = ROOT / "ext" / name
    directory.mkdir(parents=True, exist_ok=True)
    git = ["git", "-C", str(directory)]
    if not (directory / ".git").is_dir():
        subprocess.run([*git, "init", "-q"], check=True)
    head = subprocess.run([*git, "rev-parse", "--verify", "HEAD"], capture_output=True, text=True)
    if head.stdout.strip() != revision:
        subprocess.run([*git, "fetch", "-q", "--depth=1", "--no-tags", BENCHMARKS[name], revision], check=True)
        subprocess.run([*git, "checkout", "-q", "--detach", revision], check=True)
    if (subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != revision
            or subprocess.check_output([*git, "status", "--porcelain"])):
        raise RuntimeError(f"Файлы {name} отличаются от контрольной версии")
    print("Готово", name, revision[:12], flush=True)


def prepare_model(model: str):
    host = "127.0.0.1:11434"
    env = dict(os.environ, OLLAMA_HOST=host)
    work = Path(tempfile.mkdtemp(prefix="vkr-ollama-"))

    def read_api(name):
        with urllib.request.urlopen(f"http://{host}/api/{name}", timeout=5) as response:
            return json.load(response)

    def alive():
        try:
            return read_api("version").get("version")
        except (OSError, ValueError):
            return None

    def installed():
        return any(model in (item.get("name"), item.get("model"))
                   for item in read_api("tags").get("models", []))

    if not shutil.which("nvidia-smi"):
        print("Видеокарта не обнаружена. На процессоре проверка может идти дольше.", flush=True)
    version = alive()
    if not version:
        if not shutil.which("ollama"):
            print("Устанавливаю Ollama в среде Colab.", flush=True)
            if not shutil.which("zstd"):
                subprocess.run(["apt-get", "-qq", "update"], check=True)
                subprocess.run(["apt-get", "-qq", "install", "-y", "zstd"], check=True)
            installer = work / "ollama-install.sh"
            urllib.request.urlretrieve("https://ollama.com/install.sh", installer)
            installed_rc = subprocess.run(["sh", str(installer)], env=dict(env, OLLAMA_VERSION=REFERENCE["ollama"]))
            if installed_rc.returncode:
                print("Установка прежней версии не удалась. Пробую стандартную версию Ollama.", flush=True)
                subprocess.run(["sh", str(installer)], check=True)
        if not alive():
            print("Запускаю Ollama.", flush=True)
            log = work / "ollama.log"
            with log.open("wb") as stream:
                server = subprocess.Popen(["ollama", "serve"], env=env, stdout=stream,
                                          stderr=subprocess.STDOUT, start_new_session=True)
            for _ in range(60):
                if alive() or server.poll() is not None:
                    break
                time.sleep(1)
        version = alive()
        if not version:
            raise RuntimeError(f"Ollama не запустилась. Проверь журнал в папке {work}.")
    print("Ollama", version, flush=True)
    if not installed():
        print(f"Загружаю {model}. При первом запуске это может занять несколько минут.", flush=True)
        # Показываем ход загрузки без тысяч обновлений терминала.
        payload = json.dumps({"model": model, "stream": True}).encode()
        request = urllib.request.Request(f"http://{host}/api/pull", payload,
                                         {"Content-Type": "application/json"})
        previous = None
        with urllib.request.urlopen(request, timeout=600) as response:
            for line in response:
                if not line.strip():
                    continue
                item = json.loads(line)
                if item.get("error"):
                    raise RuntimeError(item["error"])
                total = item.get("total", 0)
                pct = 10 * int(10 * item.get("completed", 0) / total) if total else None
                label = item.get("status", "") + (f" · {pct}%" if pct is not None else "")
                if label != previous:
                    print(label, flush=True)
                    previous = label
    if not installed():
        raise RuntimeError("Модель не загрузилась. Повтори подготовку модели.")
    print("Модель готова", model, flush=True)


def model_info(model: str):
    with urllib.request.urlopen(API + "/api/version", timeout=10) as response:
        version = json.load(response)["version"]
    client = OllamaLLM(model, base_url=API)
    client.check_server()
    if not client.model_digest:
        raise RuntimeError("Не удалось определить сборку модели")
    return client.model_digest, version


def probe(client: OllamaLLM):
    tests = [("The library opens at nine. When does it open?", None)]
    for hour, expected in (("nine", "YES"), ("four", "NO")):
        tests.append((f"The library opens at nine. Does it open at {hour}? Answer only YES or NO.", expected))
    checks = []
    for question, expected in tests:
        limit = 32 if expected else 400
        text, metadata = request_text(client, [{"role": "user", "content": question}], limit)
        if not metadata["completed_text"] or (expected and text.strip().upper().rstrip(".!") != expected):
            raise RuntimeError("Не пройдена проверка ответа или оценщика. Повторите подготовку модели.")
        checks.append(dict(expected=expected, limit=limit, **metadata))
        print("Проверка пройдена", expected or "текстовый ответ", flush=True)
    return checks


def request_text(client: OllamaLLM, messages: list[dict], limit: int):
    payload = dict(model=client.model, stream=False, messages=messages,
                   options=dict(temperature=0, num_ctx=client.num_ctx, num_predict=limit))
    if client.think is not None:
        payload["think"] = client.think
    response = client._request("/api/chat", payload, timeout=600)
    if response.get("error"):
        raise RuntimeError(response["error"])
    message = response.get("message") or {}
    if client.think is False and (message.get("thinking") or "").strip():
        raise RuntimeError("Включены рассуждения, хотя задано think=False")
    text = message.get("content") or ""
    complete = bool(visible_text(text).strip() and ollama_completion(response) == "complete"
                    and not message.get("tool_calls"))
    return text, dict(completed_text=complete, finish_reason=response.get("done_reason"),
                      generation_done=response.get("done"), has_native_calls=bool(message.get("tool_calls")),
                      response_tokens=response.get("eval_count"))


def run_command(command):
    """Показывать прогресс и останавливать дочерний процесс при прерывании ячейки."""
    done = threading.Event()
    last = time.monotonic()

    def heartbeat():
        while not done.wait(60):
            elapsed = int(time.monotonic() - last)
            if elapsed >= 55:
                print(f"Процесс запущен. Последнее сообщение было {elapsed} с назад.", flush=True)

    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1) as child:
        threading.Thread(target=heartbeat, daemon=True).start()
        try:
            for line in child.stdout:
                last = time.monotonic()
                print(line, end="", flush=True)
            if child.wait():
                raise RuntimeError("Проверка остановилась. См. сообщение выше. Готовые пары сохранены.")
        finally:
            done.set()
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
