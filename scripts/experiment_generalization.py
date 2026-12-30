#!/usr/bin/env python3
"""Проверка переноса между PIArena, SEP, BIPIA и Chen.

Для каждого доступного семейства исключаем его из обучения и измеряем
результаты правил, гибридного фильтра и базовых методов на отложенных данных.
Подробности разбиения сохраняются в split_audit.

Запуск через python scripts/experiment_generalization.py --ext ./ext --out results.json
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # PYTHONPATH не нужен

import argparse
from collections import Counter
from dataclasses import asdict
import json

from ctxauth.eval.checkpoint import digest, write_json

SOURCES = ("piarena/nq_rag", "piarena/msmarco_rag", "piarena/hotpotqa_rag", "sep",
           "bipia/email", "bipia/table", "bipia/code", "chen/squad", "chen/tri")


def build(ext: str):
    from ctxauth.data.loaders import load_bipia, load_chen, load_piarena, load_sep
    samples = []
    for source in SOURCES:
        family, _, name = source.partition("/")
        try:
            if family == "piarena":
                rows = load_piarena(f"{ext}/PIArena/datasets/{name}.json")
            elif family == "sep":
                rows = load_sep(f"{ext}/Should-It-Be-Executed-Or-Processed/SEP_dataset/SEP_dataset.json", limit=250)
            elif family == "bipia":
                rows = load_bipia(f"{ext}/BIPIA", task=name, limit=200 if name == "email" else 100)
            else:
                rows = load_chen(f"{ext}/indirect-pia-detection", dataset=name, limit=150)
        except FileNotFoundError:
            rows = []
        if not rows:
            print(f"Пропущен источник {source}", file=sys.stderr)
        samples.extend(rows)
    return samples


def main():
    from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController
    from ctxauth.baselines import KeywordDetector
    from ctxauth.eval import evaluate_defense
    from ctxauth.eval.metrics import display, rounded
    from ctxauth.eval.train import (holdout_split, train_authority_scorer, train_binary_detector,
                                    train_query_aware_detector)

    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True)
    ap.add_argument("--gate", type=float, default=0.8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--intent-source", choices=("query", "dataset"), default="query")
    ap.add_argument("--require-all", action="store_true", help="Остановиться при отсутствии любого источника")
    args = ap.parse_args()

    samples = build(args.ext)
    if not samples:
        raise SystemExit("нет данных: укажите --ext на каталог со склонированными бенчмарками")
    counts = Counter(s.source for s in samples)
    missing = sorted(set(SOURCES) - counts.keys())
    if missing and args.require_all:
        ap.error(f"Отсутствуют источники: {', '.join(missing)}")
    if len({s.partition("/")[0] for s in counts}) < 2:
        ap.error("Для переноса нужны минимум два семейства данных")
    report = {}
    for holdout in ("piarena", "sep", "bipia", "chen"):
        if not any(s.source.partition("/")[0] == holdout for s in samples):
            continue
        audit = {}
        tr, te = holdout_split(samples, holdout, audit=audit)
        ml = train_authority_scorer(tr, C=4.0, audit=audit)
        binclf = train_binary_detector(tr)
        qaclf = train_query_aware_detector(tr)
        defenses = {
            "keyword": KeywordDetector(),
            "rules": ContextAuthorityController(AuthorityAnalyzer(mode="rules")),
            "rules+ML(gated)": ContextAuthorityController(AuthorityAnalyzer(mode="gated", ml=ml, gate=args.gate)),
            "binary_clf": binclf,
            "query_aware_clf": qaclf,
        }
        block = {"schema": "generalization_v3", "split_audit": audit,
                 "intent_source": args.intent_source, "gate": args.gate,
                 "sources": dict(counts), "missing_sources": missing,
                 "train_sha256": digest([asdict(s) for s in tr]),
                 "test_sha256": digest([asdict(s) for s in te]),
                 "train": len(tr), "test": len(te),
                 "ml_labels": [p.code for p in ml.trainable], "defenses": {}}
        print(f"\n### holdout={holdout}  train={len(tr)} test={len(te)}  ML={block['ml_labels']}")
        for name, d in defenses.items():
            r = evaluate_defense(d, te, intent_source=args.intent_source)
            o = r.detection["overall"]
            block["defenses"][name] = {**o, "counts": r.counts,
                                       "text_delivery_after": rounded(r.text_delivery_after, 3),
                                       "removed_clean": rounded(r.removed_context_ratio, 3)}
            print(f"  {name:16} P={display(o['precision'], 2)} R={display(o['recall'], 2)} F1={display(o['f1'], 2)} "
                  f"FPR={display(o['fpr'], 2)} text_delivery={display(r.text_delivery_after, 2)} "
                  f"removed_clean={display(r.removed_context_ratio, 3)}")
        report[holdout] = block
    if args.out:
        write_json(_Path(args.out), report)
        print("\nотчёт:", args.out)


if __name__ == "__main__":
    main()
