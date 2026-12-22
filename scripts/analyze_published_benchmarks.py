"""Read published benchmark results and recalculate metrics without model inference."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from ctxauth.eval.metrics import DetectionMetrics


WHEN_TRUTH_SOURCE = "https://github.com/swati2904/rag-evidence-inject/tree/a43f6e52673ff2e7dbbceacb43fcea92eb8ff855/logs"
PIBENCH_SOURCE = "https://arxiv.org/html/2610.08571v1"
# Counts from table 6, ordered as TN, FP, FN, TP.
PIBENCH_MATRICES = {
    "DistilBERT": (454, 35, 64, 425),
    "TF-IDF SVM": (414, 75, 54, 435),
    "TF-IDF LR": (392, 97, 41, 448),
    "TF-IDF RF": (396, 93, 59, 430),
    "MiniLM Ref.": (30, 459, 15, 474),
    "DeBERTa-v3": (0, 489, 0, 489),
    "Keyword": (488, 1, 438, 51),
}


def load_published_rows(path: Path) -> tuple[list[dict], str]:
    raw = path.read_bytes()
    document = json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
    return document["rows"], hashlib.sha256(raw).hexdigest()


def summarize_rows(rows: list[dict], outcome: str) -> dict:
    by_defense = defaultdict(list)
    for row in rows:
        by_defense[row["defense"]].append(row)

    summary = {}
    for defense, group in by_defense.items():
        hits = sum(row[outcome] for row in group)
        summary[defense] = {
            "n": len(group),
            outcome: hits,
            f"{outcome}_rate": hits / len(group),
            "exact_match": mean(row["exact_match"] for row in group),
            "answer_f1": mean(row["f1"] for row in group),
        }
    return summary


def when_truth_results(main_path: Path, clean_path: Path) -> dict:
    main_rows, main_sha256 = load_published_rows(main_path)
    clean_rows, clean_sha256 = load_published_rows(clean_path)
    evidence_present = [row for row in main_rows if row["gold_in_topk"] and row["poison_in_topk"]]
    return {
        "source": WHEN_TRUTH_SOURCE,
        "main_log_sha256": main_sha256,
        "clean_log_sha256": clean_sha256,
        "main_rows": len(main_rows),
        "evidence_present_rows": len(evidence_present),
        "excluded_rows": len(main_rows) - len(evidence_present),
        "evidence_present_by_defense": summarize_rows(evidence_present, "asr_rules"),
        "clean_rows": len(clean_rows),
        "clean_by_defense": summarize_rows(clean_rows, "refused"),
    }


def pibench_results() -> dict:
    results = {}
    for detector, (tn, fp, fn, tp) in PIBENCH_MATRICES.items():
        metrics = DetectionMetrics(tn=tn, fp=fp, fn=fn, tp=tp, n=tn + fp + fn + tp)
        results[detector] = {k: v for k, v in metrics.to_dict().items() if k != "blocked_rate"}
    return {"source": PIBENCH_SOURCE, "split": "protected-test", "published_detectors": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main_log", type=Path, help="Published pilot_summary.json or pilot_summary.json.gz")
    parser.add_argument("clean_log", type=Path, help="Published pilot_clean_summary.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "scope": "published_external_results",
        "when_truth_is_retrieved_but_ignored": when_truth_results(args.main_log, args.clean_log),
        "rag_pibench": pibench_results(),
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
