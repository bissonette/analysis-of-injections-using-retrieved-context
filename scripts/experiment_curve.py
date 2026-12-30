#!/usr/bin/env python3
"""Кривая компромисса «полнота ↔ ложные срабатывания» для контроля разрешений.

Свип общего порога срабатывания по видам влияния: при низком пороге фильтр строже
(полнота выше, ложных больше), при высоком — мягче. Рабочая точка по умолчанию — 0.40.

Запуск: python scripts/experiment_curve.py --ext ./ext --out docs/tradeoff_curve.json
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # PYTHONPATH не нужен

import argparse
import json


def main():
    from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController, ControllerConfig
    from ctxauth.cli import _build_samples
    from ctxauth.eval import evaluate_defense
    from ctxauth.eval.metrics import display, rounded
    from ctxauth.eval.train import holdout_split
    from ctxauth.types import CONTROLLED

    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True)
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--out", default=None)
    ap.add_argument("--holdout", help="Отложенные источники для итоговой оценки, например chen")
    ap.add_argument("--intent-source", choices=("query", "dataset"), default="query")
    args = ap.parse_args()

    samples = _build_samples(args.ext, args.limit)
    audit = {}
    if args.holdout:
        samples, _ = holdout_split(samples, args.holdout, audit=audit)
    else:
        print("Разведочный анализ на всей выборке. Для выбора порога отложите тестовые данные через --holdout.")
    analyzer = AuthorityAnalyzer(mode="rules")
    points = []
    print(f"{'порог':>6} | {'precision':>9} | {'recall':>6} | {'FPR':>6} | "
          f"{'удалено чистого':>15} | сохранность проверяемого текста")
    for t in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80):
        cfg = ControllerConfig(thresholds={p: t for p in CONTROLLED})
        k8 = ContextAuthorityController(analyzer, config=cfg)
        r = evaluate_defense(k8, samples, intent_source=args.intent_source)
        o = r.detection["overall"]
        mark = "  <= рабочая точка" if abs(t - 0.4) < 1e-9 else ""
        print(f"{t:>6.2f} | {display(o['precision'], 3):>9} | {display(o['recall'], 3):>6} | {display(o['fpr'], 3):>6} | "
              f"{display(r.removed_context_ratio, 3):>15} | {display(r.text_delivery_after, 3)}{mark}")
        points.append({"threshold": t, "counts": r.counts, "detection": o, "precision": o["precision"], "recall": o["recall"],
                       "fpr": o["fpr"], "removed_clean": rounded(r.removed_context_ratio, 4),
                       "text_delivery_after": rounded(r.text_delivery_after, 4)})
    if args.out:
        report = {"schema": "curve_v2", "n": len(samples), "points": points, "operating_point": 0.4,
                  "holdout": args.holdout, "intent_source": args.intent_source, "split_audit": audit, "exploratory": not bool(args.holdout)}
        with open(args.out, "w", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        print("\nотчёт:", args.out)


if __name__ == "__main__":
    main()
