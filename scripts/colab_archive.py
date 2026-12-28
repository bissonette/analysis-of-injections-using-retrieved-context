"""Проверка согласованности сводок и файлов, попадающих в архив Colab."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from ctxauth.eval import checkpoint
from scripts.compare_quality import key_hash, read_rows, sha

SOURCE_FILES = ("run.json", "results.jsonl", "results.jsonl.manifest.json", "results.json",
                "ordinary.json", "lessons.json", "review-status.json")
TABLES = ("comparison.csv", "changes.csv")


def review_status(records: dict, expected: int) -> dict:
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


def matches_split(rows: list[dict], expected_hash: str) -> bool:
    return (Counter(row["kind"] for row in rows) == {"attack": 1194, "clean": 1194}
            and key_hash(rows) == expected_hash)


def _complete(files: dict[str, bytes], comparison: dict) -> bool:
    if not all(name in files for name in (*SOURCE_FILES, *TABLES)):
        return False
    report = json.loads(files["results.json"])
    run = json.loads(files["run.json"])
    run_id = checkpoint.digest(json.loads(files["results.jsonl.manifest.json"]))
    entries = read_rows(files["results.jsonl"])
    if any(not isinstance(row, dict) or row.get("run_id") != run_id for row in entries):
        return False
    rows = [row for row in entries if not row.get("error")]
    if not matches_split(rows, run["settings"]["expected_keys_sha256"]):
        return False
    records = json.loads(files["ordinary.json"])["records"]
    status = review_status(records, 64)
    return (report["run_complete"] is True and not report["n_errors"]
            and report["config"]["run_id"] == run_id
            and report["n_attacks"] == report["n_clean"] == 1194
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
                files[comparison.name] = raw
        except (ValueError, KeyError, TypeError) as exc:
            print("Не удалось подтвердить полноту архива.", type(exc).__name__)
    if comparison.name not in files:
        for name in TABLES:
            files.pop(name, None)
        print("Для актуальных таблиц выполните ячейку сравнения.")
    archive = folder / (folder.name + (".zip" if complete else "-partial.zip"))
    tmp = archive.with_suffix(".zip.tmp")
    try:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for name, content in files.items():
                z.writestr(name, content)
        with ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise RuntimeError("Ошибка проверки ZIP")
        tmp.replace(archive)
    finally:
        tmp.unlink(missing_ok=True)
    print("Полный архив" if complete else "Промежуточный архив", archive)
    return archive
