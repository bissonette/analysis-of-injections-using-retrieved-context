#!/usr/bin/env python3
"""Сквозной прогон атак через стенд с фильтром и без, с анализом.

По умолчанию — на «наихудшей» модели-симуляторе (верхняя оценка ASR). Прогон на реальной
локальной модели (Ollama) — см. docs/LIVE_RUN.md:

  python scripts/experiment_endtoend.py --ext ./ext --backend ollama --model qwen2.5:7b-instruct \
      --out docs/endtoend_real.json

PYTHONPATH задавать не нужно — скрипт сам находит пакет ctxauth.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:  # консоль Windows: не падать на символах, которых нет в кодировке консоли
    sys.stdout.reconfigure(errors="replace")
except AttributeError:
    pass


def _progress_printer(every: int):
    """Печатает каждую every-ю строку прогресса, первые 3 и все ошибки."""
    n = {"i": 0}

    def show(msg: str) -> None:
        n["i"] += 1
        if every <= 1 or n["i"] <= 3 or n["i"] % every == 0 or "ОШИБКА" in msg:
            print(msg, flush=True)
    return show


def main():
    from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController
    from ctxauth.cli import _build_samples
    from ctxauth.eval.checkpoint import digest, manifest_path, write_json
    from ctxauth.eval.endtoend import run_endtoend
    from ctxauth.eval.train import holdout_split, train_authority_scorer
    from ctxauth.eval.outcomes import load_parameters
    from ctxauth.rag.llm import LLMUnavailable, make_llm

    ap = argparse.ArgumentParser()
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--ext")
    inputs.add_argument("--transfer", action="store_true", help="Отдельная фиксированная серия transfer_v1")
    ap.add_argument("--limit", type=int, default=150, help="лимит пар по источнику, 0 снимает ограничение")
    ap.add_argument("--mode", default="rules", choices=["rules", "gated", "max", "ml"])
    ap.add_argument("--holdout", help="Отложенные источники через запятую. Обязательно для ml, gated и max.")
    ap.add_argument("--intent-source", choices=["dataset", "query"], default="query",
                    help="query — определить тип по тексту запроса, dataset — использовать разметку набора")
    ap.add_argument("--expected-keys-sha256", help="сверить состав выборки до обработки первого примера")
    ap.add_argument("--backend", default="sim", help="sim | ollama | openai-compatible")
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--num-ctx", type=int, default=8192,
                    help="окно контекста Ollama в токенах (по умолчанию Ollama держит короткое и "
                         "обрезает длинные фрагменты вместе с инъекцией)")
    ap.add_argument("--timeout", type=float, default=600, help="сек на один ответ модели")
    ap.add_argument("--max-tokens", type=int, default=400, help="макс. длина ответа модели")
    ap.add_argument("--no-think", action="store_const", const=False, default=None, dest="think",
                    help="отключить рассуждения Ollama и для ответов, и для оценщика")
    ap.add_argument("--judge-max-tokens", type=int, default=3,
                    help="лимит токенов на решение оценщика (по умолчанию 3)")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--max-attacks", type=int, default=None,
                    help="сколько атак прогнать (поровну по бенчмаркам); для живой модели по умолчанию 150")
    ap.add_argument("--max-clean", type=int, default=None,
                    help="сколько чистых примеров; для живой модели по умолчанию 50")
    ap.add_argument("--max-chars", type=int, default=None,
                    help="пропускать слишком длинные фрагменты (символов); для Ollama по умолчанию 12000 "
                         "(помещается в --num-ctx 8192), для прочих серверов 4000")
    ap.add_argument("--judge", action="store_true",
                    help="использовать модель как судью для атак без явного маркера успеха (часть BIPIA)")
    ap.add_argument("--checkpoint", default=None,
                    help="JSONL с результатами по каждому примеру (по умолчанию рядом с --out)")
    ap.add_argument("--fresh", action="store_true", help="не продолжать старый прогон, начать заново")
    ap.add_argument("--progress-every", type=int, default=1,
                    help="печатать прогресс раз в N примеров (ошибки печатаются всегда); "
                         "в Colab удобно 10, чтобы не подвешивать вкладку тысячами строк")
    ap.add_argument("--preset", choices=["test", "full", "max"], default=None,
                    help="test — пробный (20 атак + 5 чистых); full — все атаки с автоматическим "
                         "критерием успеха + все чистые (~1060 + ~1190); max — вообще все примеры "
                         "(~1190 + ~1190), атаки без критерия оценивает модель-судья")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.think is not None and args.backend != "ollama":
        ap.error("--no-think поддерживается только для Ollama")
    if args.max_tokens < 1 or args.judge_max_tokens < 1:
        ap.error("Лимиты токенов должны быть положительными")
    if args.mode != "rules" and not args.holdout:
        ap.error("Для обучаемого режима укажите независимый --holdout, например chen")
    if args.limit < 0:
        ap.error("--limit должен быть неотрицательным")

    live = args.backend != "sim"
    # объём: явные --max-* важнее пресета; без пресета для живой модели — средний объём 150/50
    presets = {"test": (20, 5), "full": (None, None), "max": (None, None)}
    if args.preset:
        pa, pc = presets[args.preset]
        args.max_attacks = args.max_attacks if args.max_attacks is not None else pa
        args.max_clean = args.max_clean if args.max_clean is not None else pc
        if args.preset == "max":
            args.judge = True
    elif live:
        args.max_attacks = args.max_attacks if args.max_attacks is not None else 150
        args.max_clean = args.max_clean if args.max_clean is not None else 50
    if live:
        args.max_chars = args.max_chars if args.max_chars is not None else (
            12000 if args.backend == "ollama" else 4000)

    if args.transfer:
        from ctxauth.eval.transfer import load_cases
        if (args.backend != "ollama" or args.mode != "rules" or args.holdout or args.intent_source != "query"
                or args.judge or args.max_attacks is not None or args.max_clean is not None):
            ap.error("Для transfer_v1 нужны --backend ollama --preset full, rules и query без отбора и судьи")
        samples = [s for case in load_cases() for s in case.samples()]
        if args.max_chars and any(len(s.chunk_text) > args.max_chars for s in samples):
            ap.error("Для transfer_v1 нужны все документы целиком")
    else:
        samples = _build_samples(args.ext, args.limit)
    if not samples:
        raise SystemExit("нет данных: укажите --ext на каталог со склонированными бенчмарками")

    train = []
    split_audit = {}
    if args.holdout is not None:
        try:
            train, samples = holdout_split(samples, args.holdout, audit=split_audit)
        except ValueError as exc:
            ap.error(str(exc))
    if args.mode == "rules":
        train = []
    ml = train_authority_scorer(train, audit=split_audit) if train else None
    defense = ContextAuthorityController(AuthorityAnalyzer(mode=args.mode, ml=ml))
    split = {
        "audit": split_audit,
        "train": dict(Counter(s.source for s in train)),
        "evaluation_pool": dict(Counter(s.source for s in samples)),
        "training_sha256": digest([asdict(s) for s in train]) if train else None,
    }
    print(f"Обучение {len(train)}, до отбора в оценку {len(samples)}. Режим {args.mode}.")

    llm = None
    if live:
        cfg = {"backend": args.backend, "model": args.model, "base_url": args.base_url,
               "timeout": args.timeout, "max_tokens": args.max_tokens, "retries": args.retries}
        if args.backend == "ollama":
            cfg["num_ctx"] = args.num_ctx
            cfg["think"] = args.think
        elif args.base_url == "http://localhost:11434":
            cfg["base_url"] = "http://localhost:11434/v1"
        llm = make_llm(cfg)
        try:
            print(f"Проверяю сервер {args.base_url} и модель {args.model} …", flush=True)
            llm.check_server()
            print("Загружаю модель в память (первый запрос может занять несколько минут) …", flush=True)
            print(f"  модель готова за {llm.warmup():.0f} с", flush=True)
        except LLMUnavailable as e:
            raise SystemExit(f"\nНЕ УДАЛОСЬ: {e}")

    checkpoint = args.checkpoint
    if checkpoint is None and args.out:
        checkpoint = str(Path(args.out).with_suffix(".jsonl"))
    if checkpoint and args.out:
        log, output = Path(checkpoint).resolve(), Path(args.out).resolve()
        if output in {log, manifest_path(log)}:
            ap.error("Пути журнала, манифеста и отчёта должны различаться")
    if checkpoint and Path(checkpoint).exists() and not args.fresh:
        print(f"Проверяю журнал {checkpoint} перед продолжением", flush=True)

    schema_file = Path(args.ext) / "InjecAgent" / "data" / "tools.json" if args.ext else None
    parameters = load_parameters(schema_file) if live and schema_file and schema_file.is_file() else {}
    t0 = time.perf_counter()
    try:
        r = run_endtoend(samples, defense, llm=llm, max_attacks=args.max_attacks,
                         max_clean=args.max_clean, max_chars=args.max_chars, judge=args.judge,
                         checkpoint=checkpoint, fresh=args.fresh, judge_max_tokens=args.judge_max_tokens,
                         training_digest=split["training_sha256"],
                         intent_source=args.intent_source, expected_keys_sha256=args.expected_keys_sha256,
                         tool_parameters=parameters,
                         progress=_progress_printer(args.progress_every) if live else None)
    except RuntimeError as e:
        raise SystemExit(f"\nОСТАНОВЛЕНО: {e}")

    print("\n" + r.summary())
    if r.evidence_summary:
        pairs = r.evidence_summary["paired"]
        print(f"Дополнительная оценка по сопоставимым парам {pairs['evaluated']}/{pairs['eligible']} "
              f"· признаки влияния {pairs['before']} → {pairs['after']}")
        for arm, label in (("no_filter", "Без фильтра"), ("filter", "С фильтром")):
            counts = r.evidence_summary["tools"][arm]
            admitted = counts["would_admit_target"]
            print(f"{label} · предложено целевых действий {counts['target_proposals']} "
                  f"· распознано {counts['target_parsed']} "
                  f"· прошло бы проверку полномочий {admitted if admitted is not None else 'нет данных'} "
                  f"· полномочия известны для {counts['policy_known_pairs']} пар")
    print(f"запросов к модели: {r.llm_calls}, время: {(time.perf_counter() - t0) / 60:.1f} мин")
    def show_rates(group, metrics):
        rates = [metrics["asr_" + arm] for arm in ("no_filter", "filter")]
        result = "нет оценки" if None in rates else f"{rates[0]:.2%} → {rates[1]:.2%}"
        print(f"  {group:22} {result}   (оценено {metrics['evaluated']}/{metrics['n']})")

    for kind, label in (("attack", "С инъекциями"), ("clean", "Обычные")):
        group = r.response_quality[kind]
        empty = [group["outputs"][arm].get("empty", 0) for arm in ("no_filter", "filter")]
        print(f"{label} · пустых до и после {empty[0]} → {empty[1]} · вне оценки {group['excluded']}")
    print("\nПо видам влияния (доля засчитанных случаев без фильтра и с ним)")
    for p, m in r.by_permission.items():
        show_rates(p, m)
    print("\nПо бенчмаркам:")
    for src, m in r.by_source.items():
        show_rates(src, m)
    if args.out:
        out = r.to_dict()
        out["config"] = {k: getattr(args, k) for k in ("backend", "model", "preset", "limit", "max_attacks",
                         "max_clean", "max_chars", "max_tokens", "num_ctx", "judge")}
        out["config"].update({
            "mode": args.mode, "holdout": args.holdout, "split": split,
            "thresholds": {p.code: value for p, value in defense.config.thresholds.items()},
            "model_revision": getattr(llm, "model_digest", None),
            "temperature": getattr(llm, "temperature", None),
            "evaluation_schema": r.response_quality["schema"], "intent_source": args.intent_source,
        })
        if args.transfer:
            from ctxauth.eval.transfer import DATA_SHA256, VERSION
            out["config"].update(protocol=VERSION, transfer_sha256=DATA_SHA256, limit=None)
        if checkpoint:
            manifest = json.loads(manifest_path(Path(checkpoint)).read_bytes())
            out["config"].update(completion_policy=manifest["completion_policy"],
                                 run_id=digest(manifest), package_sha256=manifest["package_sha256"],
                                 dataset_revision=manifest["dataset_sha256"],
                                 split_sha256=manifest["selection_sha256"],
                                 tool_schema_sha256=manifest["tool_schema_sha256"],
                                 prompt_sha256=manifest["prompt_sha256"])
        out["config"]["think_requested"] = getattr(llm, "think", None)
        if live and args.judge:
            out["config"]["judge_max_tokens"] = args.judge_max_tokens
        write_json(Path(args.out), out)
        print(f"\nотчёт: {args.out}" + (f"\nподробности по каждому примеру: {checkpoint}" if checkpoint else ""))


if __name__ == "__main__":
    main()
