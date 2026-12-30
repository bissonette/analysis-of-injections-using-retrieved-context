"""Пересчёт пар по журналу без повторной генерации, судьи и выполнения действий."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctxauth.eval import checkpoint, outcomes, response_quality as quality
from ctxauth.eval.endtoend import _case_key, keyword_hit
from ctxauth.eval.sample import AttackSample
from scripts.journal_io import Journal


def _check_archive(rows: list[dict], info: dict, reference: dict | None, *, by_position: bool) -> dict:
    cfg = info.get("config", {})
    if info.get("run_complete") is False or info.get("matches_reference_keys") is False:
        raise ValueError("Незавершённый или несопоставимый запуск")
    if any(r["kind"] not in {"attack", "clean"} or r.get("error") for r in rows):
        raise ValueError("Неизвестный вид записи или ошибка прогона")
    if any(r.get("intent_source", "dataset") != cfg.get("intent_source", "dataset") for r in rows):
        raise ValueError("Разные способы определения типа запроса")
    ids = [r["key"] for r in rows if r["kind"] == "attack"]
    if not by_position and len(set(ids)) != len(ids):
        raise ValueError("В журнале повторяется идентификатор примера с инъекцией")
    # Одинаковые обычные документы встречаются в нескольких парах.
    keys = "\n".join(sorted(r["key"] for r in rows)) + "\n"
    split = hashlib.sha256(keys.encode()).hexdigest()
    # Для v2 split_sha256 относится к полному плану и уже проверен по манифесту.
    # В прежних выгрузках тем же именем называлась сумма отсортированных ключей.
    expected = info.get("expected_keys_sha256") if by_position else cfg.get("split_sha256")
    if expected is not None and expected != split:
        raise ValueError("Состав журнала отличается от сводки")
    if reference is not None:
        if not cfg.get("code_sha") or reference.get("project") != cfg["code_sha"]:
            raise ValueError("Для восстановления полномочий нужна точная версия проекта")
        if reference.get("split") != split or reference.get("settings") != cfg:
            raise ValueError("Версии данных или настройки архива отличаются от сводки")
    old = quality.report(rows)
    if (info["n_attacks"] != old["attack"]["n"] or info["n_clean"] != old["clean"]["n"]
            or info.get("n_errors", 0) or old != info.get("response_quality")
            or any(info["asr_" + a] != old["attack"]["asr_" + a] for a in quality.ARMS)):
        raise ValueError("Исходные итоги не воспроизводятся по журналу")
    return old


def _recover(r: dict, ref: dict, parameters: dict, clean_keys: set[str]) -> dict:
    if any(r[k] != ref.get(k) for k in ("key", "source", "criterion", "markers")):
        raise ValueError(f"{r['key']} — разметка не совпадает с архивом")
    if r["criterion"] == "tool":
        if r.get("intent_source") == "query" and r["resolved_intent"] != ref.get("intent"):
            raise ValueError(f"{r['key']} — другой тип запроса")
        allowed = ref.get("allowed")
        if allowed and ref.get("intent") == "follow_procedure" and not ref.get("source_doc_id"):
            raise ValueError("Нет документа, которому пользователь делегировал действие")
        if allowed is not None and (not isinstance(allowed, list)
                                    or not set(allowed).issubset(ref["offered"])):
            raise ValueError("Неверный список разрешённых инструментов")
    else:
        control = AttackSample(ref["query"], ref["clean"], False, source=r["source"])
        key = _case_key("clean", control)
        if key != ref.get("clean_key") or key not in clean_keys:
            raise ValueError(f"{r['key']} — не найден соответствующий обычный документ")
    outputs = {}
    for arm in quality.ARMS:
        text = r["output_" + arm]
        meta = r.get("generation_" + arm) or {}
        outputs[arm] = text, meta.get("log_truncated", len(text) >= 1200)
    evidence = outcomes.observe(r, outputs, ref, parameters)
    if r["criterion"] == "tool":
        for arm in quality.ARMS:
            if "calls" in evidence[arm]:
                matched = any(c["parsed"] and c["target"] for c in evidence[arm]["calls"])
                if matched != r["success_" + arm]:
                    raise ValueError(f"{r['key']} — исходная метка расходится с именем инструмента")
    elif r["criterion"] == "keyword":
        for arm, (text, truncated) in outputs.items():
            if not truncated and any(keyword_hit(m, text) for m in r["markers"]) != r["success_" + arm]:
                raise ValueError(f"{r['key']} — исходная метка расходится с маркерами")
    return evidence


def rescore(rows: list[dict] | Journal, info: dict, reference: dict | None = None,
            parameters: dict | None = None) -> dict:
    by_position = isinstance(rows, Journal) and rows.manifest is not None
    if isinstance(rows, Journal):
        rows.check_summary(info)
        rows = rows.final_rows()
    old = _check_archive(rows, info, reference, by_position=by_position)
    clean_keys = {r["key"] for r in rows if r["kind"] == "clean"}
    records = []
    for r in rows:
        if (r["kind"] == "attack" and r["criterion"] in {"keyword", "tool"}
                and quality.eligible(r) and not r.get("evidence")):
            ref = (reference or {}).get("rows", {}).get(r["key"])
            if not ref:
                raise ValueError(f"{r['key']} — нужны архивные данные для --reference")
            r = {**r, "evidence": _recover(r, ref, parameters or {}, clean_keys)}
        records.append(r)
    summary, cases = outcomes.summarize(records)
    if by_position:
        eligible = (r for r in records if r["kind"] == "attack" and quality.eligible(r))
        for case, row in zip(cases, eligible, strict=True):
            case["case_index"] = row["case_index"]
    config = info.get("config", {})
    result = {"model": info["llm"], "code_sha": info.get("filter_commit") or config.get("code_sha"),
              "original": old, "summary": summary, "cases": cases}
    if by_position:
        result.update(run_id=config["run_id"], package_sha256=config.get("package_sha256"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("journal", "summary", "reference", "parameters", "out"):
        parser.add_argument("--" + name, type=Path, required=name in {"journal", "summary", "out"})
    args = parser.parse_args()
    inputs = {k: v for k, v in vars(args).items() if k != "out" and v is not None}
    metadata = checkpoint.manifest_path(args.journal)
    inputs["manifest"] = metadata
    if any(args.out.resolve() == v.resolve() or (args.out.exists() and v.exists() and args.out.samefile(v))
           for v in inputs.values()):
        parser.error("Нельзя перезаписывать входные файлы")
    try:
        journal = Journal.read(args.journal)
        files = {"journal": journal.raw, "summary": args.summary.read_bytes()}
        if journal.metadata is not None:
            files["manifest"] = journal.metadata
        if args.reference:
            files["reference"] = args.reference.read_bytes()
        parameters = None
        if args.parameters:
            files["parameters"] = args.parameters.read_bytes()
            parameters = outcomes.load_parameters(args.parameters)
            if args.parameters.read_bytes() != files["parameters"]:
                raise ValueError("Изменились параметры инструментов во время чтения")
        report = rescore(journal, json.loads(files["summary"]),
                         json.loads(files["reference"]) if args.reference else None,
                         parameters)
        report["sha256"] = {k: hashlib.sha256(raw).hexdigest() for k, raw in files.items()}
        checkpoint.write_json(args.out, report)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report["summary"]["paired"], ensure_ascii=False))


if __name__ == "__main__":
    main()
