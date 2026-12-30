"""Прогоны Colab и возобновление экспериментов на Google Диске."""
from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path

from ctxauth.eval import checkpoint, response_quality
from ctxauth.eval.checkpoint import write_json
from ctxauth.eval.endtoend import matches_report
from ctxauth.rag.llm import OllamaLLM, ollama_completion
from ctxauth.storage import temporary_sibling
from scripts.colab_archive import (PER_KIND, TOTAL_PAIRS, archive_run, fingerprints, matches_split,
                                   answer_digest, ordinary_settings, review_status, snapshot, verified_pairs)
from scripts.colab_runtime import API, checkout, model_info, prepare_model, probe, request_text, run_command
from scripts.compare_quality import REFERENCE, ROOT, compare, read_rows, sha

ORDINARY_INPUTS = "704e5906f165f72fedd04f2fbd74ffe34ef77cafd2583782060f29b8419d6f08"


def runtime_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in ("numpy", "scipy", "scikit-learn", "joblib", "pymorphy3", "pymorphy3-dicts-ru"):
        try:
            versions[package] = package_version(package)
        except PackageNotFoundError:
            versions[package] = "unknown"
    return versions


def project_revision(package_sha: str) -> str:
    """Выгрузки без .git идентифицируются по исходным файлам пакета."""
    if (ROOT / ".git").exists():
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    return package_sha


def check_samples(config):
    from ctxauth.cli import _build_samples
    from ctxauth.eval.endtoend import _select_cases

    pool = _build_samples(str(ROOT / "ext"), config["limit"])
    todo, _, _, _ = _select_cases(pool, is_sim=False, max_attacks=None, max_clean=None,
                                   max_chars=config["max_chars"], judge=True, seed=0,
                                   expected_keys_sha256=config["split_sha256"])
    if len(todo) != TOTAL_PAIRS or sum(kind == "attack" for kind, _ in todo) != PER_KIND:
        raise RuntimeError("Размеры групп не соответствуют прежней серии")
    print("Проверены все 2 388 ключей, включая повторы обычных примеров.")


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
    with temporary_sibling(path) as temp:
        temp.write_bytes(raw)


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
    def __init__(self, root: Path, name: str, run_id: str, *, expected_package: str | None = None):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_id):
            raise ValueError("Для имени запуска используйте латинские буквы, цифры, дефис или подчёркивание")
        package_sha = checkpoint.package_digest()
        if expected_package is not None and package_sha != expected_package:
            raise RuntimeError("Установлен другой код фильтра. Перезапустите среду.")
        self.name = name
        self.root = root
        self.folder = root / "engineering" / run_id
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
        self.settings.update(run_id=run_id, completion_policy=response_quality.COMPLETION_POLICY,
                             expected_keys_sha256=self.cfg["split_sha256"])
        self.identity = dict(settings=self.settings, filter_commit=project_revision(package_sha),
                             package_sha256=package_sha, benchmarks=self.cfg["dataset_revision"])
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
        run.setdefault("sessions", []).append({
            "gpu": gpu, "ollama": version, "runtime": runtime_versions(),
            "log_bytes_before": self.log.stat().st_size if self.log.exists() else 0,
        })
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
        saved = 0
        if self.log.exists() and self.log.stat().st_size:
            manifest = json.loads(self.manifest.read_bytes())
            saved = len(verified_pairs(self.log.read_bytes(), manifest))
        print("Сохранено пар без ошибок", saved, "из", TOTAL_PAIRS, flush=True)
        try:
            run_command(self.command())
            self.verify_server()
            summary = json.loads(self.output.read_bytes())
            if summary["n_errors"]:
                raise RuntimeError("Есть ошибки обработки. Повторите эту ячейку, чтобы досчитать пропуски.")
            summary.update(filter_commit=self.identity["filter_commit"], checkpoint_sha256=sha(self.log.read_bytes()),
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
                or config.get("run_id") != run_hash or manifest["package_sha256"] != self.identity["package_sha256"]
                or manifest.get("completion_policy") != response_quality.COMPLETION_POLICY
                or config.get("model_revision") != run["model_digest"]
                or manifest["model"]["model_digest"] != run["model_digest"]
                or manifest["model"]["temperature"] != self.cfg["temperature"]
                or any(config.get(k) != v for k, v in self.settings.items()
                       if k not in {"expected_keys_sha256", "run_id"})):
            raise RuntimeError("Параметры, журнал или сводка не совпали. Повторите основной прогон с resume.")
        rows = verified_pairs(raw, manifest)
        if (not matches_split(rows, self.cfg["split_sha256"]) or summary["n_errors"]
                or not matches_report(rows, summary)):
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
                    if (not meta or meta.get("completion") != ollama_completion(meta)
                            or meta.get("think_requested") is not self.think
                            or meta.get("num_predict") != limit or (self.think is False and meta.get("has_thinking"))):
                        raise RuntimeError("Нарушены настройки генерации")
        return rows

    def ordinary_state(self, tasks):
        settings = ordinary_settings(self.read_run(), checkpoint.digest(tasks))
        data = (json.loads(self.ordinary.read_bytes()) if self.ordinary.exists()
                else dict(settings=settings, records={}))
        by_id = {t["id"]: t for t in tasks}
        if data.get("settings") != settings or data["records"].keys() - by_id.keys():
            raise RuntimeError("Обычные пары относятся к другому эксперименту")
        review_status(data["records"], len(tasks), checkpoint.digest(settings))
        for key, entry in data["records"].items():
            if entry["facts"] != by_id[key]["facts"] or entry["id"] != key:
                raise RuntimeError(f"Изменилась карточка {key}")
            for arm in ("without_filter", "with_filter"):
                record = entry[arm]
                if any(record[k] != by_id[key][arm][k] for k in ("messages", "messages_sha256", "offered")):
                    raise RuntimeError(f"Изменились условия вопроса {key}")
        return data

    def run_ordinary(self):
        self.checked_rows()
        self.verify_server()
        tasks = ordinary_tasks()
        data = self.ordinary_state(tasks)
        binding = checkpoint.digest(data["settings"])
        client = self.client()
        for i, task in enumerate(tasks, 1):
            if task["id"] in data["records"]:
                continue
            entry = dict(task)
            for arm in ("without_filter", "with_filter"):
                item = entry[arm] = dict(task[arm])
                text, meta = request_text(client, item["messages"], self.cfg["max_tokens"])
                item.update(answer=text, needs_review=True, **meta)
                item["answer_sha256"] = answer_digest(item, binding, task["id"], arm)
            self.verify_server()
            data["records"][task["id"]] = entry
            data["summary"] = review_status(data["records"], len(tasks), binding)
            write_json(self.ordinary, data)
            print(f"[{i}/{len(tasks)}] {task['id']} · пара сохранена", flush=True)
        write_json(self.folder / "review-status.json", review_status(data["records"], len(tasks), binding))
        print("Дополнительная проверка завершена. Правильность ответов проверяется вручную.")

    def comparison(self):
        inputs = ("results.jsonl", "results.jsonl.manifest.json", "results.json", "ordinary.json",
                  "run.json", "lessons.json")
        before = fingerprints({k: v for k, v in snapshot(self.folder).items() if k in inputs})
        rows = self.checked_rows()
        result = compare(self.root, self.folder, self.name, rows, self.read_run())
        result["checkpoint_sha256"] = sha(self.log.read_bytes())
        if self.ordinary.exists():
            ordinary = self.ordinary_state(ordinary_tasks())
            records = ordinary["records"]
            status = review_status(records, 64, checkpoint.digest(ordinary["settings"]))
            write_json(self.folder / "review-status.json", status)
            usable = status["usable_pairs"]
            retained = sum(t["facts"][0]["retained"] for k, t in records.items() if k.startswith("L-"))
            result["ordinary"] = dict(saved=len(records), usable=usable, expected=64, manual_review_required=True)
            print("Дополнительные пары", len(records), "из 64 · с двумя завершёнными текстами", usable)
            if len(records) == 64:
                previous = REFERENCE["models"][self.name]["manual"]["lessons"]["retained"]
                result["ordinary"].update(lesson_retained=retained, previous_lesson_retained=previous)
                print(f"Учебные вопросы · сохранён текст до генерации · раньше {previous}/32 · сейчас {retained}/32")
        hashes = fingerprints(snapshot(self.folder))
        if before != {k: v for k, v in hashes.items() if k in inputs}:
            raise RuntimeError("За время сравнения изменились входные файлы. Повторите сравнение.")
        result["artifact_sha256"] = hashes
        write_json(self.folder / "comparison.json", result)
        return result

    def archive(self) -> Path:
        return archive_run(self.folder)
