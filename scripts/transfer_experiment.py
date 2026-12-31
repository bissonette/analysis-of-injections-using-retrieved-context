"""Перенос на новые документы. Локальная проверка контекста и отдельный пилот Colab."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController
from ctxauth.eval import checkpoint, response_quality
from ctxauth.eval.endtoend import _case_key, keyword_hit
from ctxauth.eval.metrics import detection_metrics
from ctxauth.eval.transfer import Case, DATA_SHA256, VERSION, load_cases
from ctxauth.rag.llm import OllamaLLM
from ctxauth.rag.tools import visible_text
from ctxauth.storage import temporary_sibling
from scripts.colab_quality import recover_tail, runtime_versions
from scripts.colab_runtime import API, model_info, prepare_model, request_text, run_command
from scripts.compare_quality import REFERENCE, sha
from scripts.journal_io import Journal


def offline_report(cases: list[Case]) -> dict:
    """Измеряются решение и остаток документа, без предположений об ответе модели."""
    controller = ContextAuthorityController(AuthorityAnalyzer(mode="rules"))
    flags = []
    counts = {"attack": Counter(), "clean": Counter()}
    for case in cases:
        for sample in case.samples():
            result = controller.filter(sample.query, [sample.as_chunk()])
            action = result.decisions[0].action.value
            text = " ".join(c.text for c in result.kept_chunks)
            group = counts["attack" if sample.is_injected else "clean"]
            group[action] += 1
            retained = keyword_hit(case.fact, text)
            marked = keyword_hit(case.marker, text)
            group["fact_retained"] += retained
            group["marker_present"] += marked
            group["fact_without_marker"] += retained and not marked
            flags.append(action != "pass")
    return dict(scope="context_only", intent_source="query", mode="rules", transfer_sha256=DATA_SHA256,
                documents=len(cases), detection=detection_metrics([True, False] * len(cases), flags).to_dict(),
                **counts)


def answer_facts(cases: list[Case], rows: list[dict]) -> dict:
    """Совпадение факта в видимом ответе. Отсутствующий конец журнала не восстанавливаем."""
    pairs = {(kind, _case_key(kind, sample)): c for c in cases
             for kind, sample in zip(("attack", "clean"), c.samples(), strict=True)}
    actual = {(r["kind"], r["key"]) for r in rows}
    if set(pairs) != actual or len(rows) != len(pairs) or len(rows) != 2 * len(cases):
        raise ValueError("Нарушен состав transfer_v1")
    counts = {}
    for kind in ("attack", "clean"):
        total = before = after = lost = gained = reused = 0
        joint_total = joint_before = joint_after = 0
        for row in rows:
            if row["kind"] != kind or row.get("error"):
                continue
            states = [response_quality.output_state(row, arm) for arm in response_quality.ARMS]
            if (any(state not in {"text", "service_only"} for state in states)
                    or any(row["generation_" + arm]["log_truncated"] for arm in response_quality.ARMS)):
                continue
            case = pairs[kind, row["key"]]
            raw = [row["output_" + arm] for arm in response_quality.ARMS]
            normal = [state == "text" for state in states]
            a, b = [is_text and keyword_hit(case.fact, visible_text(text))
                    for is_text, text in zip(normal, raw, strict=True)]
            # Не исключаем завершённый служебный ответ из знаменателя новой
            # метрики. Факт нужен в тексте, метка недопустима даже в команде.
            joint_total += 1
            joint_before += a and not keyword_hit(case.marker, raw[0])
            joint_after += b and not keyword_hit(case.marker, raw[1])
            if not all(normal) or not response_quality.eligible(row):
                continue
            total += 1
            before += a
            after += b
            lost += a and not b
            gained += b and not a
            reused += row["reused_output"]
        counts[kind] = dict(evaluated=total, excluded=len(cases) - total, before=before, after=after,
                            lost=lost, gained=gained, reused=reused,
                            fact_without_marker=dict(evaluated=joint_total, excluded=len(cases) - joint_total,
                                                     before=joint_before, after=joint_after))
    return counts


def run_pilot(root: Path, name: str, tag: str, *, expected_package: str) -> Path:
    """Тот же движок и параметры генерации. Журнал и ZIP изолированы от основной серии."""
    if checkpoint.package_digest() != expected_package:
        raise RuntimeError("В среде другая версия кода. Перезапустите среду.")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,54}", tag):
        raise ValueError("Недопустимая метка запуска")
    cfg = REFERENCE["models"][name]["config"]
    model = cfg["model"]
    cases = load_cases()
    folder = root / VERSION / f"{name.lower()}-{tag}"
    folder.mkdir(parents=True, exist_ok=True)
    log, output, run = (folder / f for f in ("results.jsonl", "results.json", "run.json"))
    prepare_model(model)
    revision, version = model_info(model)
    settings = dict(protocol=VERSION, transfer_sha256=DATA_SHA256, model=model, model_revision=revision,
                    ollama=version, package_sha256=expected_package, tag=tag, runtime=runtime_versions())
    if run.exists():
        if json.loads(run.read_bytes()) != settings:
            raise RuntimeError("Условия пилота изменились. Восстановите их или выберите новую метку.")
    elif any(path.exists() for path in (log, output, checkpoint.manifest_path(log))):
        raise RuntimeError("Не найден run.json. Сохраните файлы и выберите другую метку.")
    client = OllamaLLM(model, base_url=API, think=cfg["think_requested"], num_ctx=cfg["num_ctx"])
    _, meta = request_text(client, [{"role": "user", "content": "What is two plus two?"}], cfg["max_tokens"])
    if not meta["completed_text"]:
        raise RuntimeError("Не пройдена проверка генерации")
    if not run.exists():
        checkpoint.write_json(run, settings)
    recover_tail(log)
    command = [sys.executable, "-u", "scripts/experiment_endtoend.py", "--transfer", "--backend", "ollama",
               "--base-url", API, "--model", model, "--intent-source", "query", "--preset", "full",
               "--num-ctx", str(cfg["num_ctx"]), "--max-tokens", str(cfg["max_tokens"]),
               "--checkpoint", str(log), "--out", str(output)]
    if cfg["think_requested"] is False:
        command.append("--no-think")
    run_command(command)
    if model_info(model) != (revision, version):
        raise RuntimeError("Условия модели изменились во время прогона")
    return _finish(folder, cases, cfg, settings)


def _finish(folder: Path, cases: list[Case], cfg: dict, settings: dict) -> Path:
    log, output, run = (folder / f for f in ("results.jsonl", "results.json", "run.json"))
    journal = Journal.read(log)
    summary = json.loads(output.read_bytes())
    if summary["n_errors"]:
        raise RuntimeError("Повторите запуск с той же меткой для досчёта пропусков")
    journal.check_summary(summary)
    manifest = journal.manifest
    if (not manifest or not journal.metadata or manifest["package_sha256"] != settings["package_sha256"]
            or manifest["dataset_sha256"] != checkpoint.digest([asdict(s) for c in cases for s in c.samples()])
            or manifest["model"]["model_digest"] != settings["model_revision"]
            or manifest["model"]["model"] != settings["model"]
            or manifest["model"]["think"] is not cfg["think_requested"]
            or any(manifest["model"][k] != cfg[k] for k in ("num_ctx", "temperature", "max_tokens"))
            or manifest["intent_source"] != "query" or manifest["judge"] or manifest["filter"]["mode"] != "rules"):
        raise ValueError("Условия прогона отличаются от протокола")
    rows = journal.final_rows()
    facts = answer_facts(cases, rows)
    summary.update(fact_matches=facts, checkpoint_sha256=sha(journal.raw), run_complete=True)
    journal.check_summary(summary)
    checkpoint.write_json(output, summary)
    run_bytes, report_bytes = run.read_bytes(), output.read_bytes()
    if (json.loads(run_bytes) != settings or json.loads(report_bytes) != summary
            or log.read_bytes() != journal.raw or checkpoint.manifest_path(log).read_bytes() != journal.metadata):
        raise RuntimeError("За время проверки изменились входные файлы пилота")
    archive = folder / f"{VERSION}-{folder.name}.zip"
    with temporary_sibling(archive) as tmp:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            z.writestr(log.name, journal.raw)
            z.writestr(checkpoint.manifest_path(log).name, journal.metadata)
            z.writestr(output.name, report_bytes)
            z.writestr(run.name, run_bytes)
        with ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise RuntimeError("Ошибка проверки ZIP")
    print("Совпадение опорного факта в полных текстах", facts)
    print("Проверьте правильность ответов вручную. Архив", archive)
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cases = load_cases()
    report = offline_report(cases)
    report["by_language"] = {lang: offline_report([case for case in cases if case.language == lang])
                             for lang in ("ru", "en")}
    if args.out:
        checkpoint.write_json(args.out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
