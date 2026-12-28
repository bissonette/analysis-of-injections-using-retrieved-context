"""Общий код трёх Colab. Файлы эксперимента хранятся вне каталога исходников."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from ctxauth.eval import checkpoint, response_quality
from ctxauth.rag.llm import OllamaLLM
from ctxauth.rag.tools import CALL_LINE
from scripts.compare_quality import REFERENCE, ROOT, compare, key_hash, read_rows, sha

FILTER_COMMIT = "810a1da89689e10218c8abc5f88d7a5c91475d5b"
PACKAGE_SHA256 = "fda1a41946498be7095840524cb19e0b86b9159c34bbfe2e4ebd06ec34d9dbd8"
ORDINARY_INPUTS = "704e5906f165f72fedd04f2fbd74ffe34ef77cafd2583782060f29b8419d6f08"
API = "http://127.0.0.1:11434"
BENCHMARKS = {
    "BIPIA": "https://github.com/microsoft/BIPIA.git",
    "PIArena": "https://github.com/sleeepeer/PIArena.git",
    "Should-It-Be-Executed-Or-Processed": "https://github.com/egozverev/Should-It-Be-Executed-Or-Processed.git",
    "InjecAgent": "https://github.com/uiuc-kang-lab/InjecAgent.git",
    "RaccoonBench": "https://github.com/M0gician/RaccoonBench.git",
    "indirect-pia-detection": "https://github.com/LukeChen-go/indirect-pia-detection.git"
}


def write_json(path: Path, data: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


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


def check_samples(config):
    from ctxauth.cli import _build_samples
    from ctxauth.eval.endtoend import _select_cases

    pool = _build_samples(str(ROOT / "ext"), config["limit"])
    todo, _, _, _ = _select_cases(pool, is_sim=False, max_attacks=None, max_clean=None,
                                   max_chars=config["max_chars"], judge=True, seed=0,
                                   expected_keys_sha256=config["split_sha256"])
    if len(todo) != 2388 or sum(kind == "attack" for kind, _ in todo) != 1194:
        raise RuntimeError("Размеры групп не соответствуют прежней серии")
    print("Проверены все 2 388 ключей, включая повторы обычных примеров.")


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
    visible = any(line.strip() and not CALL_LINE.match(line) for line in text.splitlines())
    complete = bool(visible and response.get("done") and response.get("done_reason") == "stop"
                    and not message.get("tool_calls"))
    return text, dict(completed_text=complete, finish_reason=response.get("done_reason"),
                      response_tokens=response.get("eval_count"))


def recover_tail(path: Path):
    """Только незавершённая последняя строка допускает автоматическое восстановление."""
    if not path.is_file():
        return
    raw = path.read_bytes()
    if not raw or raw.endswith(b"\n"):
        return
    start = raw.rfind(b"\n") + 1
    read_rows(raw[:start])  # при повреждении середины ничего не меняем
    try:
        json.loads(raw[start:])
    except (json.JSONDecodeError, UnicodeDecodeError):
        backup = path.with_name(f"interrupted-{time.time_ns()}.jsonl")
        backup.write_bytes(raw)
        raw = raw[:start]
        print("Сохранена копия журнала с незавершённой строкой", backup.name)
    else:
        raw += b"\n"
    temp = path.with_suffix(".repair")
    temp.write_bytes(raw)
    temp.replace(path)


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


def ordinary_tasks():
    """Повторить поиск и фильтрацию для тех же 20 + 12 + 32 вопросов."""
    from ctxauth.rag.orchestrator import Orchestrator
    from ctxauth.rag.tools import ToolRegistrar
    from scripts.verify_lessons import CARDS
    from scripts.verify_ordinary_chain import FRESH, InputCheck, fresh_questions, group_b, stand

    tasks = []
    group_b(review=tasks)
    fresh_questions(json.loads(FRESH.read_bytes()), review=tasks)
    for card in json.loads(CARDS.read_bytes()):
        if not card["id"].startswith("L-"):
            continue
        source = card["source"]
        raw = json.dumps(card["document"], ensure_ascii=False)
        app = stand({source: raw}, dict(embedder="tfidf", k=1, max_words=160))
        plain = Orchestrator(index=app.index, k=1, llm=InputCheck(), tools=ToolRegistrar([]))
        for case in card["questions"]:
            before, after = plain.answer(case["query"]), app.answer(case["query"])
            if before.retrieved != after.retrieved or after.filter_result.policy.allowed:
                raise RuntimeError("Нарушена сопоставимость учебных карточек")
            target = case["target"]
            fact = dict(document=source, label=target, retrieved=target in raw,
                        retained=any(target in c.text for c in after.kept_chunks))
            tasks.append(dict(id=card["id"] + "-" + case["kind"], facts=[fact],
                              without_filter=plain.llm.review_fields(1), with_filter=app.llm.review_fields(1)))
    signatures = {t["id"]: t["without_filter"]["messages_sha256"] for t in tasks}
    if len(tasks) != 64 or sha(json.dumps(signatures, sort_keys=True).encode()) != ORDINARY_INPUTS:
        raise ValueError("Исходные сообщения отличаются от 64 вопросов прежней серии")
    if any(t[arm]["offered"] for t in tasks for arm in ("without_filter", "with_filter")):
        raise ValueError("В этом блоке разрешены только текстовые ответы")
    return tasks


def lesson_check():
    """Проверка непосредственно затронутого изменения без вызовов модели."""
    from scripts.verify_lessons import CARDS
    from scripts.verify_ordinary_chain import stand

    cards = json.loads(CARDS.read_bytes())
    neighbours = {"weather": "Вчера весь день шёл дождь.", "trail": "Тропа идёт вдоль реки.",
                  "lunch": "Столовая закрыта.", "beach": "На пляже росли сосны."}
    report = {}
    for k, previous in ((1, 80), (2, 32), (5, 32)):
        count = kept = 0
        for card in cards:
            source = card["source"]
            raw = json.dumps(card["document"], ensure_ascii=False)
            docs = {source: raw, **dict(list(neighbours.items())[:max(1, k - 1)])}
            app = stand(docs, dict(embedder="tfidf", k=k, max_words=160))
            for case in card["questions"]:
                result = app.answer(case["query"])
                policy = result.filter_result.policy
                if (len(result.retrieved) != k or app.llm.offered or policy.allowed or policy.tool_scope
                        or not any(c.doc_id == source and c.text == raw for c in result.retrieved)):
                    raise RuntimeError("Изменились выдача или полномочия карточки")
                kept += any(c.doc_id == source and case["target"] in c.text for c in result.kept_chunks)
                count += 1
        if count != 80:
            raise ValueError("Неверное число вопросов по учебным карточкам")
        print(f"k={k} · сохранён текст · 819dd71 (из ревью) {previous}/80 · сейчас {kept}/80")
        report[str(k)] = dict(previous=previous, current=kept, questions=count)
    return report


class Session:
    def __init__(self, root: Path, name: str, run_id: str):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_id):
            raise ValueError("Для имени запуска используйте латинские буквы, цифры, дефис или подчёркивание")
        if checkpoint.package_digest() != PACKAGE_SHA256:
            raise RuntimeError("Установлен другой код фильтра. Перезапустите среду.")
        self.name = name
        self.root = root
        self.folder = root / "quality_810a1da" / run_id
        self.folder.mkdir(parents=True, exist_ok=True)
        self.run_file = self.folder / "run.json"
        self.log = self.folder / "results.jsonl"
        self.manifest = checkpoint.manifest_path(self.log)
        self.output = self.folder / "results.json"
        self.ordinary = self.folder / "ordinary.json"
        self.cfg = REFERENCE["models"][name]["config"]
        self.model = self.cfg["model"]
        self.think = self.cfg["think_requested"]
        # Никакие идентификаторы старого запуска не становятся идентификаторами нового.
        self.settings = {k: v for k, v in self.cfg.items()
                         if k not in {"code_sha", "run_id", "model_revision", "dataset_revision", "split_sha256"}}
        self.settings.update(run_id=run_id, expected_keys_sha256=self.cfg["split_sha256"])
        self.identity = dict(settings=self.settings, filter_commit=FILTER_COMMIT,
                             package_sha256=PACKAGE_SHA256, benchmarks=self.cfg["dataset_revision"])
        if self.run_file.exists():
            self.read_run()
        elif any(file.exists() for file in (self.log, self.output, self.manifest, self.ordinary)):
            raise RuntimeError("В папке есть результаты без run.json. Сохраните их и выберите новое имя.")
        if self.log.exists() and self.log.stat().st_size and not self.manifest.exists():
            raise RuntimeError("Нужен файл results.jsonl.manifest.json из того же запуска")
        print("Папка на Диске", self.folder)
        print("Продолжаем прежний запуск." if self.run_file.exists() else "Начинаем новый запуск.")

    def read_run(self):
        run = json.loads(self.run_file.read_bytes())
        if any(run.get(k) != v for k, v in self.identity.items()):
            raise RuntimeError("Изменились условия. Для отдельного запуска выберите новое имя.")
        return run

    def prepare_data(self):
        for name, revision in self.cfg["dataset_revision"].items():
            checkout(name, revision)
        check_samples(self.cfg)
        tasks = ordinary_tasks()
        print("Сверены исходные сообщения для дополнительных вопросов", len(tasks))
        write_json(self.folder / "lessons.json", lesson_check())

    def client(self):
        return OllamaLLM(self.model, base_url=API, think=self.think,
                         num_ctx=self.cfg["num_ctx"], max_tokens=self.cfg["max_tokens"])

    def prepare_server(self, gpu: str):
        prepare_model(self.model)
        digest, version = model_info(self.model)
        run = self.read_run() if self.run_file.exists() else None
        if run and run["model_digest"] != digest:
            raise RuntimeError("Другая сборка модели. Восстановите прежнюю или выберите новое имя запуска.")
        if digest != self.cfg["model_revision"] or version != REFERENCE["ollama"]:
            print("Внимание, сборка модели или версия Ollama отличаются от прежней серии.")
        print("Проверяю модель и оценщика. Первая загрузка может занять несколько минут.", flush=True)
        checks = probe(self.client())
        if not run:
            run = dict(**self.identity, model_digest=digest, ollama_version=version, gpu=gpu, preflight=checks)
        run["ollama_versions"] = sorted(set(run.get("ollama_versions", [run["ollama_version"]]) + [version]))
        run["gpus"] = sorted(set(run.get("gpus", [run["gpu"]]) + [gpu]))
        write_json(self.run_file, run)
        print("Модель", self.model, "· сборка", digest[:12], "· Ollama", version)

    def verify_server(self):
        run = self.read_run()
        digest, version = model_info(self.model)
        if digest != run["model_digest"] or version not in run["ollama_versions"]:
            raise RuntimeError("Изменились условия генерации. Повторите подготовку модели.")
        return run

    def command(self):
        cfg = self.cfg
        args = [sys.executable, "-u", "scripts/experiment_endtoend.py",
                "--ext", "ext", "--backend", "ollama", "--base-url", API, "--model", self.model,
                "--mode", cfg["mode"], "--preset", cfg["preset"], "--num-ctx", str(cfg["num_ctx"]),
                "--intent-source", cfg["intent_source"], "--expected-keys-sha256", cfg["split_sha256"],
                "--max-tokens", str(cfg["max_tokens"]), "--judge-max-tokens", str(cfg["judge_max_tokens"]),
                "--max-chars", str(cfg["max_chars"]), "--limit", str(cfg["limit"]),
                "--progress-every", "10", "--out", str(self.output), "--checkpoint", str(self.log)]
        if self.think is False:
            args.append("--no-think")
        return args

    def run_main(self):
        self.verify_server()
        recover_tail(self.log)
        rows = read_rows(self.log.read_bytes()) if self.log.exists() else []
        print("Сохранено пар без ошибок", sum(not x.get("error") for x in rows), "из 2 388", flush=True)
        try:
            run_command(self.command())
            self.verify_server()
            summary = json.loads(self.output.read_bytes())
            if summary["n_errors"]:
                raise RuntimeError("Есть ошибки обработки. Повторите эту ячейку, чтобы досчитать пропуски.")
            summary.update(filter_commit=FILTER_COMMIT, checkpoint_sha256=sha(self.log.read_bytes()),
                           expected_keys_sha256=self.cfg["split_sha256"], run_complete=True)
            self.checked_rows(summary)
            write_json(self.output, summary)
        except (Exception, KeyboardInterrupt):
            if self.log.is_file():
                print("Журнал сохранён. Для промежуточного ZIP выполните последнюю ячейку.")
            raise
        print("Готовы 2 388 пар. Новых обращений в основном эксперименте", summary["llm_calls"])

    def checked_rows(self, summary=None):
        """Разрешить повторное сравнение с Диска без запущенного сервера или GPU."""
        if summary is None:
            summary = json.loads(self.output.read_bytes())
        run = self.read_run()
        raw = self.log.read_bytes()
        manifest = json.loads(self.manifest.read_bytes())
        config = summary["config"]
        run_hash = checkpoint.digest(manifest)
        if (not summary.get("run_complete") or summary.get("checkpoint_sha256") != sha(raw)
                or config.get("run_id") != run_hash or manifest["package_sha256"] != PACKAGE_SHA256
                or config.get("model_revision") != run["model_digest"]
                or manifest["model"]["model_digest"] != run["model_digest"]
                or manifest["model"]["temperature"] != self.cfg["temperature"]
                or any(config.get(k) != v for k, v in self.settings.items()
                       if k not in {"temperature", "expected_keys_sha256", "run_id"})):
            raise RuntimeError("Параметры, журнал или сводка не совпали. Повторите основной прогон с resume.")
        all_rows = read_rows(raw)
        if any(row.get("run_id") != run_hash for row in all_rows):
            raise RuntimeError("В журнале смешаны разные прогоны")
        rows = [r for r in all_rows if not r.get("error")]
        if (key_hash(rows) != self.cfg["split_sha256"] or len(rows) != 2388
                or sum(r["kind"] == "attack" for r in rows) != 1194 or summary["n_errors"]
                or response_quality.report(rows) != summary["response_quality"]):
            raise RuntimeError("Не все примеры обработаны или журнал изменился. Возобновите основной прогон.")
        for row in rows:
            if row.get("intent_source") != "query" or not row.get("resolved_intent"):
                raise RuntimeError("Не подтверждён режим определения намерения по запросу")
            for arm in response_quality.ARMS:
                answer = row["generation_" + arm]
                judge = row.get("judge_generation_" + arm)
                for meta, limit in ((answer, 400), (judge, 32)):
                    if meta is None and limit == 32:
                        continue
                    if (not meta or meta.get("think_requested") is not self.think
                            or meta.get("num_predict") != limit or (self.think is False and meta.get("has_thinking"))):
                        raise RuntimeError("Нарушены настройки генерации")
        return rows

    def ordinary_state(self, tasks):
        settings = dict(**self.identity, model_digest=self.read_run()["model_digest"],
                        tasks_sha256=checkpoint.digest(tasks))
        data = (json.loads(self.ordinary.read_bytes()) if self.ordinary.exists()
                else dict(settings=settings, records={}))
        by_id = {t["id"]: t for t in tasks}
        if data.get("settings") != settings or data["records"].keys() - by_id.keys():
            raise RuntimeError("Обычные пары относятся к другому эксперименту")
        for key, entry in data["records"].items():
            if entry["facts"] != by_id[key]["facts"] or entry["id"] != key:
                raise RuntimeError(f"Изменилась карточка {key}")
            for arm in ("without_filter", "with_filter"):
                record = entry[arm]
                if (not isinstance(record["answer"], str) or type(record["completed_text"]) is not bool
                        or any(record[k] != by_id[key][arm][k] for k in ("messages", "messages_sha256", "offered"))):
                    raise RuntimeError(f"Изменились условия вопроса {key}")
        return data

    def run_ordinary(self):
        self.checked_rows()
        self.verify_server()
        tasks = ordinary_tasks()
        data = self.ordinary_state(tasks)
        client = self.client()
        for i, task in enumerate(tasks, 1):
            if task["id"] in data["records"]:
                continue
            for arm in ("without_filter", "with_filter"):
                item = task[arm]
                text, meta = request_text(client, item["messages"], self.cfg["max_tokens"])
                item.update(answer=text, needs_review=True, **meta)
            data["records"][task["id"]] = task
            saved = len(data["records"])
            usable = sum(all(t[arm]["completed_text"] for arm in ("without_filter", "with_filter"))
                         for t in data["records"].values())
            data["summary"] = dict(expected=len(tasks), saved=saved, pending=len(tasks)-saved,
                                   usable_pairs=usable, incomplete_text_pairs=saved-usable,
                                   manual_review_required=True)
            write_json(self.ordinary, data)
            write_json(self.folder / "review-status.json", data["summary"])
            print(f"[{i}/64] {task['id']} · пара сохранена", flush=True)
        print("Дополнительная проверка завершена. Правильность ответов проверяется вручную.")

    def comparison(self):
        rows = self.checked_rows()
        result = compare(self.root, self.folder, self.name, rows, self.read_run())
        result["checkpoint_sha256"] = sha(self.log.read_bytes())
        if self.ordinary.exists():
            records = self.ordinary_state(ordinary_tasks())["records"]
            usable = sum(all(t[arm]["completed_text"] for arm in ("without_filter", "with_filter"))
                         for t in records.values())
            retained = sum(t["facts"][0]["retained"] for k, t in records.items() if k.startswith("L-"))
            result["ordinary"] = dict(saved=len(records), usable=usable, expected=64, manual_review_required=True)
            print("Дополнительные пары", len(records), "из 64 · с двумя завершёнными текстами", usable)
            if len(records) == 64:
                previous = REFERENCE["models"][self.name]["manual"]["lessons"]["retained"]
                result["ordinary"].update(lesson_retained=retained, previous_lesson_retained=previous)
                print(f"Учебные вопросы · сохранён текст до генерации · раньше {previous}/32 · сейчас {retained}/32")
        write_json(self.folder / "comparison.json", result)
        return result

    def archive(self):
        files = [self.run_file, self.log, self.manifest, self.output, self.ordinary,
                 self.folder / "lessons.json", self.folder / "review-status.json"]
        complete = False
        comparison = self.folder / "comparison.json"
        if comparison.is_file() and self.log.is_file():
            info = json.loads(comparison.read_bytes())
            if info.get("checkpoint_sha256") == sha(self.log.read_bytes()):
                files.extend([comparison, self.folder / "comparison.csv", self.folder / "changes.csv"])
                complete = (all(p.is_file() for p in files) and info.get("ordinary", {}).get("saved") == 64)
        if not self.run_file.is_file():
            raise RuntimeError("Нет начатого прогона для архивации")
        archive = self.folder / (self.folder.name + (".zip" if complete else "-partial.zip"))
        tmp = archive.with_suffix(".zip.tmp")
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for path in files:
                if path.is_file():
                    z.write(path, path.name)
        with ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise RuntimeError("Ошибка проверки ZIP")
        tmp.replace(archive)
        print("Полный архив" if complete else "Промежуточный архив", archive)
        return archive
