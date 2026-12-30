"""Проверка согласованности сводок и файлов, попадающих в архив Colab."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from ctxauth.eval import checkpoint
from ctxauth.eval.endtoend import matches_report
from ctxauth.rag.llm import ollama_completion
from ctxauth.rag.tools import visible_text
from ctxauth.storage import temporary_sibling
from scripts.compare_quality import key_hash, sha

SOURCE_FILES = ("run.json", "results.jsonl", "results.jsonl.manifest.json", "results.json",
                "ordinary.json", "lessons.json", "review-status.json")
TABLES = ("comparison.csv", "changes.csv")
PER_KIND = 1194
TOTAL_PAIRS = 2 * PER_KIND


def answer_digest(record: dict) -> str:
    """Ручные пометки не меняют исходный ответ и параметры генерации."""
    fields = ("answer", "completed_text", "finish_reason", "response_tokens", "messages_sha256",
              "generation_done", "has_native_calls")
    return checkpoint.digest({k: record[k] for k in fields if k in record})


def validate_answer(record: dict) -> None:
    if (not isinstance(record.get("answer"), str) or type(record.get("completed_text")) is not bool
            or record.get("answer_sha256") != answer_digest(record)):
        raise ValueError("Повреждён ответ дополнительной пары")
    response = {"done": record.get("generation_done"), "done_reason": record.get("finish_reason")}
    complete = bool(visible_text(record["answer"]).strip() and ollama_completion(response) == "complete"
                    and record.get("has_native_calls") is False)
    if record["completed_text"] != complete:
        raise ValueError("Отметка завершения расходится с ответом")


def review_status(records: dict, expected: int) -> dict:
    for entry in records.values():
        for arm in ("without_filter", "with_filter"):
            validate_answer(entry[arm])
    saved = len(records)
    usable = sum(all(entry[arm]["completed_text"] for arm in ("without_filter", "with_filter"))
                 for entry in records.values())
    return dict(expected=expected, saved=saved, pending=expected - saved, usable_pairs=usable,
                incomplete_text_pairs=saved - usable, manual_review_required=True)


def snapshot(folder: Path) -> dict[str, bytes]:
    """Хеши и ZIP используют одни и те же байты, включая сводку и таблицы."""
    return {name: (folder / name).read_bytes() for name in (*SOURCE_FILES, *TABLES)
            if (folder / name).is_file()}


def fingerprints(files: dict[str, bytes]) -> dict[str, str]:
    return {name: sha(raw) for name, raw in files.items()}


def verified_pairs(raw: bytes, manifest: dict) -> list[dict]:
    """Применить те же проверки, что при возобновлении основного прогона."""
    if (manifest.get("journal_version") != checkpoint.JOURNAL_VERSION
            or manifest.get("case_count") != TOTAL_PAIRS):
        raise checkpoint.JournalError("Неожиданный формат или размер выборки. Откройте исходный блокнот.")
    saved = checkpoint.verified_rows(raw.split(b"\n"), checkpoint.digest(manifest), TOTAL_PAIRS)
    return [saved[i] for i in sorted(saved)]


def matches_split(rows: list[dict], expected_hash: str) -> bool:
    return (Counter(row["kind"] for row in rows) == {"attack": PER_KIND, "clean": PER_KIND}
            and key_hash(rows) == expected_hash)


def _complete(files: dict[str, bytes], comparison: dict) -> bool:
    if not all(name in files for name in (*SOURCE_FILES, *TABLES)):
        return False
    report = json.loads(files["results.json"])
    run = json.loads(files["run.json"])
    manifest = json.loads(files["results.jsonl.manifest.json"])
    run_id = checkpoint.digest(manifest)
    rows = verified_pairs(files["results.jsonl"], manifest)
    if not matches_split(rows, run["settings"]["expected_keys_sha256"]):
        return False
    if not matches_report(rows, report) or report["response_quality"] != comparison["current_quality"]:
        return False
    records = json.loads(files["ordinary.json"])["records"]
    status = review_status(records, 64)
    return (report["run_complete"] is True and not report["n_errors"]
            and report["config"]["run_id"] == run_id
            and report["n_attacks"] == report["n_clean"] == PER_KIND
            and report["checkpoint_sha256"] == comparison["checkpoint_sha256"] == sha(files["results.jsonl"])
            and status["pending"] == 0 and status == json.loads(files["review-status.json"])
            and comparison["ordinary"]["saved"] == len(records)
            and comparison["ordinary"]["usable"] == status["usable_pairs"])


def archive_run(folder: Path) -> Path:
    files = snapshot(folder)
    if "run.json" not in files:
        raise RuntimeError("Нет начатого прогона для архивации")
    complete = False
    comparison = folder / "comparison.json"
    if comparison.is_file():
        try:
            raw = comparison.read_bytes()
            info = json.loads(raw)
            if info["artifact_sha256"] == fingerprints(files):
                complete = _complete(files, info)
                if complete:
                    files[comparison.name] = raw
        except (checkpoint.JournalError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print("Не удалось подтвердить полноту архива.", type(exc).__name__)
    if comparison.name not in files:
        for name in TABLES:
            files.pop(name, None)
        print("Для актуальных таблиц выполните ячейку сравнения.")
    archive = folder / (folder.name + (".zip" if complete else "-partial.zip"))
    with temporary_sibling(archive) as tmp:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for name, content in files.items():
                z.writestr(name, content)
        with ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise RuntimeError("Ошибка проверки ZIP")
    print("Полный архив" if complete else "Промежуточный архив", archive)
    return archive
