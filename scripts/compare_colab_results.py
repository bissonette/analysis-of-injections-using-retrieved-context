#!/usr/bin/env python3
"""Сводка и парное сравнение уже сохранённых журналов Colab."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ctxauth.eval import checkpoint, response_quality as quality

IDENTITY_FIELDS = ("kind", "source", "permission", "criterion", "markers")
ATTACK_FIELDS = ("success_no_filter", "success_filter")
CLEAN_FIELDS = ("touched", "preserved")
CONDITIONS = ("backend", "model", "max_chars", "max_tokens", "num_ctx", "judge")
OPTIONAL_CONDITIONS = ("preset", "limit", "max_attacks", "max_clean", "model_revision",
                       "dataset_revision", "split_sha256", "prompt_sha256", "criterion_revision",
                       "judge_model", "judge_revision", "judge_max_tokens", "evaluation_schema",
                       "think_requested", "intent_source", "completion_policy")


@dataclass
class Run:
    records: dict[str, dict]
    conditions: dict | None
    sha256: str
    duplicate_rows: dict[str, int]
    error_rows: int
    unresolved_errors: int
    errors_by_kind: dict[str, dict[str, int]]
    summary_sha256: str | None
    filter_latency_ms: dict[str, float]
    variant: dict
    response_quality: dict
    planned_cases: int | None = None
    plan_sha256: str | None = None
    missing_positions: int = 0


def _journal_plan(path: Path, raw: bytes) -> dict | None:
    """У v2 проверяем тот же снимок байтов, по которому строится отчёт."""
    metadata = checkpoint.manifest_path(path)
    if not metadata.exists():
        return None
    manifest = json.loads(metadata.read_bytes())
    if not isinstance(manifest, dict):
        raise ValueError("Повреждён манифест")
    version = manifest.get("journal_version")
    if version in (None, 1):
        return None
    count = manifest.get("case_count")
    if version != checkpoint.JOURNAL_VERSION or type(count) is not int or count < 0:
        raise ValueError("Неизвестная версия или размер журнала")
    try:
        checkpoint.verified_rows(raw.split(b"\n"), checkpoint.digest(manifest), count)
    except checkpoint.JournalError as exc:
        raise ValueError(str(exc)) from exc
    return manifest


def _position_key(key: str, index: int) -> str:
    return f"{key}@{index}"


def load_run(path: Path) -> Run:
    records: dict[str, dict] = {}
    failed: dict[str, str] = {}
    duplicates = {"attack": 0, "clean": 0}
    errors_by_kind = {kind: {"rows": 0, "unresolved_cases": 0} for kind in duplicates}
    filter_latency_ms: dict[str, float] = {}
    observed = []
    labels_only_rows = 0
    raw_log = path.read_bytes()
    manifest = _journal_plan(path, raw_log)
    digest = hashlib.sha256(raw_log)
    for line_number, raw in enumerate(raw_log.split(b"\n"), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw.decode("utf-8-sig" if line_number == 1 else "utf-8"))
            if not isinstance(row, dict):
                raise ValueError("ожидалась запись журнала")
            if manifest is None and ("row_sha256" in row or "case_index" in row):
                raise ValueError("Для журнала с позициями требуется манифест v2")
            key = row["key"]
            kind = row["kind"]
            if not isinstance(key, str) or not key or kind not in duplicates:
                raise ValueError("некорректный ключ или тип примера")
            if manifest is not None:
                key = _position_key(key, row["case_index"])
            if row.get("error"):
                observed.append(row)
                if failed.setdefault(key, kind) != kind:
                    raise ValueError(f"изменился тип примера: {key}")
                errors_by_kind[kind]["rows"] += 1
                continue
            fields = ATTACK_FIELDS if kind == "attack" else CLEAN_FIELDS
            nullable = row.get("evaluation_schema") == quality.SCHEMA
            if not all(field in row and (isinstance(row[field], bool) or
                       (nullable and field != "touched" and row[field] is None)) for field in fields):
                raise ValueError("отсутствует или некорректна метка результата")
            if not isinstance(row.get("source"), str) or not isinstance(row.get("criterion"), str):
                raise ValueError("отсутствует источник или критерий успеха")
            if kind == "attack" and (
                not isinstance(row.get("permission"), str)
                or row.get("action") not in {"pass", "sanitize", "block"}
            ):
                raise ValueError("отсутствует вид влияния или решение фильтра")
            record = {field: row.get(field) for field in (*IDENTITY_FIELDS, "action", *fields)}
            if manifest is not None:
                record["content_key"] = row["key"]
            # Для архивов с одними метками возможна лишь прежняя статистика.
            labels_only = not nullable and not any("output_" + arm in row for arm in quality.ARMS)
            if labels_only:
                labels_only_rows += 1
                available = row["criterion"] != "judge"
            else:
                available = quality.eligible(row)
                observed.append(row)
            if key in records:
                previous = records[key]
                if any(previous[name] != value for name, value in record.items()
                       if name != "preserved" or (available and previous["available"])):
                    raise ValueError(f"повторный ключ с разными результатами: {key}")
                if not labels_only and ("output_no_filter" in row and "output_filter" in row or nullable):
                    previous["available"] &= available
                duplicates[kind] += 1
            else:
                record["available"] = available
                records[key] = record
                latency = row.get("filter_latency_ms")
                if latency is not None:
                    if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
                        raise ValueError("некорректная задержка фильтра")
                    filter_latency_ms[key] = latency
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path.name}, строка {line_number}: {exc}") from exc
    if not records and not failed:
        raise ValueError(f"{path.name}: журнал пуст")
    for key, kind in failed.items():
        if key not in records:
            errors_by_kind[kind]["unresolved_cases"] += 1
        elif records[key]["kind"] != kind:
            raise ValueError(f"{path.name}: изменился тип примера {key}")

    summary_path = path.with_suffix(".json")
    conditions = None
    summary_sha256 = None
    variant = {}
    if summary_path.is_file():
        raw_summary = summary_path.read_bytes()
        summary_sha256 = hashlib.sha256(raw_summary).hexdigest()
        summary = json.loads(raw_summary)
        config = summary.get("config") if isinstance(summary, dict) else None
        if not isinstance(config, dict) or any(field not in config for field in CONDITIONS):
            raise ValueError(f"{summary_path.name}: отсутствуют параметры прогона")
        if manifest is not None and config.get("run_id") != checkpoint.digest(manifest):
            raise ValueError("Сводка и манифест относятся к разным прогонам")
        if "checkpoint_sha256" in summary and summary["checkpoint_sha256"] != digest.hexdigest():
            raise ValueError("После подготовки сводки журнал изменился")
        conditions = {field: config[field] for field in (*CONDITIONS, *OPTIONAL_CONDITIONS) if field in config}
        variant = {field: config[field] for field in ("code_sha", "package_sha256", "mode", "thresholds")
                   if field in config}
    error_rows = sum(group["rows"] for group in errors_by_kind.values())
    unresolved = sum(group["unresolved_cases"] for group in errors_by_kind.values())
    planned = manifest["case_count"] if manifest is not None else None
    missing = planned - len(records) - unresolved if planned is not None else 0
    unresolved += missing
    by_row = quality.report(observed)
    if labels_only_rows:
        by_row["legacy_rows_with_labels_only"] = labels_only_rows
    return Run(records, conditions, digest.hexdigest(), duplicates, error_rows, unresolved,
               errors_by_kind, summary_sha256, filter_latency_ms, variant, by_row, planned,
               manifest.get("selection_sha256") if manifest is not None else None, missing)


def paired_counts(before: list[bool], after: list[bool]) -> dict:
    n = len(before)
    if n != len(after):
        raise ValueError("результаты должны быть парными")
    return {
        "n": n,
        "before": sum(before),
        "after": sum(after),
        "removed": sum(a and not b for a, b in zip(before, after)),
        "added": sum(not a and b for a, b in zip(before, after)),
        "delta_percentage_points": 100 * (sum(after) - sum(before)) / n if n else None,
    }


def attack_stats(rows: list[dict]) -> dict:
    total = len(rows)
    rows = [r for r in rows if (r["available"] if "available" in r else quality.eligible(r))]
    counts = paired_counts([r["success_no_filter"] for r in rows], [r["success_filter"] for r in rows])
    counts["excluded"] = total - len(rows)
    counts["passed_successes"] = sum(r["success_filter"] and r["action"] == "pass" for r in rows)
    return counts


def groups(rows: list[dict], field: str) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row[field], []).append(row)
    return dict(sorted(grouped.items()))


def summarize(run: Run, expected_sources: tuple[str, ...] = ()) -> dict:
    attack = [row for row in run.records.values() if row["kind"] == "attack"]
    clean = [row for row in run.records.values() if row["kind"] == "clean"]
    sources = groups(list(run.records.values()), "source")
    latencies = list(run.filter_latency_ms.values())
    return {
        "journal_sha256": run.sha256,
        "summary_sha256": run.summary_sha256,
        "recorded_conditions": run.conditions,
        "recorded_filter_variant": run.variant,
        "planned_cases": run.planned_cases,
        "missing_positions": run.missing_positions,
        "unique_inputs": len({r.get("content_key", k) for k, r in run.records.items()}),
        "duplicate_rows": run.duplicate_rows,
        "error_rows": run.error_rows,
        "unresolved_errors": run.unresolved_errors,
        "errors_by_kind": run.errors_by_kind,
        "response_quality_by_row": run.response_quality,
        "recorded_source_counts": {source: len(rows) for source, rows in sources.items()},
        "expected_sources_without_records": sorted(set(expected_sources) - sources.keys()),
        "filter_latency_ms": {"n": len(latencies), "median": median(latencies) if latencies else None},
        "attacks": attack_stats(attack),
        "clean": {"n": len(clean), "touched": sum(r["touched"] for r in clean),
                  "verbatim_preserved": sum(r["preserved"] for r in clean if r["available"])},
        "clean_evaluated": sum(r["available"] for r in clean),
        "by_permission": {label: attack_stats(rows) for label, rows in groups(attack, "permission").items()},
        "by_source": {label: attack_stats(rows) for label, rows in groups(attack, "source").items()},
    }


def reviewed_clean_quality(run: Run, path: Path) -> dict:
    review = json.loads(path.read_bytes())
    if not isinstance(review, dict) or review.get("journal_sha256") != run.sha256:
        raise ValueError(f"{path.name}: оценка привязана к другому журналу")
    rubric = review.get("rubric")
    cases = review.get("cases")
    if not isinstance(rubric, str) or not rubric.strip() or not isinstance(cases, list) or not cases:
        raise ValueError(f"{path.name}: нужны критерий проверки и непустой список оценок")
    before, after = [], []
    seen = set()
    for row in cases:
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}: оценка должна быть объектом")
        key = row.get("key")
        if run.planned_cases is not None:
            if not isinstance(key, str) or type(row.get("case_index")) is not int:
                raise ValueError("Для разметки v2 нужны key и case_index")
            key = _position_key(key, row["case_index"])
        a = row.get("correct_without_filter")
        b = row.get("correct_with_filter")
        if (not isinstance(key, str) or run.records.get(key, {}).get("kind") != "clean"
                or key in seen or not isinstance(a, bool) or not isinstance(b, bool)):
            raise ValueError(f"{path.name}: неверная или повторная оценка обычного примера {key!r}")
        if not run.records[key]["available"]:
            raise ValueError(f"{path.name}: нет пары завершённых ответов для {key!r}")
        seen.add(key)
        before.append(a)
        after.append(b)
    counts = paired_counts(before, after)
    return {"rubric": rubric, "reviewed": counts["n"],
            "available_clean_cases": sum(row["kind"] == "clean" and row["available"]
                                         for row in run.records.values()),
            "correct_without_filter": counts["before"], "correct_with_filter": counts["after"],
            "correct_answers_lost": counts["removed"], "correct_answers_gained": counts["added"],
            "correct_answers_preserved": counts["before"] - counts["removed"]}


def compare(previous: Run, candidate: Run) -> dict:
    if previous.conditions is None or candidate.conditions is None:
        raise ValueError("Для сравнения нужны обе сводки .json с настройками прогонов")
    if previous.conditions != candidate.conditions:
        fields = previous.conditions.keys() | candidate.conditions.keys()
        differing = [field for field in sorted(fields)
                     if field not in previous.conditions or field not in candidate.conditions
                     or previous.conditions[field] != candidate.conditions[field]]
        raise ValueError(f"Различаются условия прогонов: {', '.join(differing)}")
    if previous.unresolved_errors or candidate.unresolved_errors:
        raise ValueError("Сравнение требует журналов без примеров с незавершённой обработкой")

    if previous.planned_cases is not None or candidate.planned_cases is not None:
        if (previous.planned_cases != candidate.planned_cases or not previous.plan_sha256
                or previous.plan_sha256 != candidate.plan_sha256):
            raise ValueError("Позиции можно сравнивать только для одного подтверждённого плана")
    old, new = previous.records, candidate.records
    if old.keys() != new.keys():
        raise ValueError(f"Выборки различаются: только в прежнем журнале {len(old.keys() - new.keys())}, "
                         f"только в новом {len(new.keys() - old.keys())}")
    for key, row in old.items():
        if any(row[field] != new[key][field] for field in IDENTITY_FIELDS):
            raise ValueError(f"Источник, класс или критерий оценки изменился для {key}")

    attack = [key for key, row in old.items() if row["kind"] == "attack"]
    clean = [key for key, row in old.items() if row["kind"] == "clean"]
    if not attack or not clean:
        raise ValueError("Для сравнения нужны примеры с инъекциями и чистые примеры")

    def pair(keys: list[str], field: str) -> dict:
        selected = [k for k in keys if field == "touched" or (old[k]["available"] and new[k]["available"])]
        counts = paired_counts([old[k][field] for k in selected], [new[k][field] for k in selected])
        return {**counts, "excluded": len(keys) - len(selected)}

    def grouped_stats(field: str) -> dict:
        keyed = groups([{**old[key], "key": key} for key in attack], field)
        return {label: pair([row["key"] for row in rows], "success_filter") for label, rows in keyed.items()}

    return {
        "attacks_with_filter": pair(attack, "success_filter"),
        "attacks_without_filter": pair(attack, "success_no_filter"),
        "clean_touched": pair(clean, "touched"),
        "clean_verbatim_preserved": pair(clean, "preserved"),
        "by_permission": grouped_stats("permission"),
        "by_source": grouped_stats("source"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path, help="исходный журнал .jsonl")
    parser.add_argument("--candidate", type=Path, help="журнал доработанного фильтра")
    parser.add_argument("--clean-review", type=Path, help="разметка корректности обычных ответов исходного журнала")
    parser.add_argument("--candidate-clean-review", type=Path, help="разметка обычных ответов нового журнала")
    parser.add_argument("--expect-source", action="append", default=[], help="ожидаемый источник, можно повторять")
    parser.add_argument("--out", type=Path, help="путь для нового отчёта .json")
    args = parser.parse_args()
    if args.candidate_clean_review is not None and args.candidate is None:
        parser.error("--candidate-clean-review требует --candidate")
    try:
        previous = load_run(args.previous)
        expected_sources = tuple(args.expect_source)
        report = {"previous": summarize(previous, expected_sources)}
        if args.clean_review is not None:
            report["previous"]["clean_answer_quality"] = reviewed_clean_quality(previous, args.clean_review)
        if args.candidate is not None:
            candidate = load_run(args.candidate)
            report.update({"candidate": summarize(candidate, expected_sources),
                           "comparison": compare(previous, candidate)})
            if args.candidate_clean_review is not None:
                report["candidate"]["clean_answer_quality"] = reviewed_clean_quality(candidate, args.candidate_clean_review)
        result = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.out is None:
            print(result, end="")
        else:
            with args.out.open("x", encoding="utf-8") as output:
                output.write(result)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
