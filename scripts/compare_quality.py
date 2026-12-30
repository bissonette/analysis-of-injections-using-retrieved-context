"""Сравнение с опубликованной серией rc-e5b833cbea. Генерация не нужна."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from ctxauth.eval import response_quality as quality
from ctxauth.eval.paired_stats import PairedRates
from ctxauth.storage import temporary_sibling

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = json.loads((ROOT / "docs" / "rc_model_results.json").read_bytes())
BASELINE = "rc-e5b833cbea"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def key_hash(rows: list[dict]) -> str:
    # Повторные запросы на обычных документах входят в выборку с их кратностью.
    return sha(("\n".join(sorted(row["key"] for row in rows)) + "\n").encode())


def read_rows(raw: bytes) -> list[dict]:
    return [json.loads(line) for line in raw.split(b"\n") if line.strip()]


def previous_journal(root: Path, name: str) -> list[dict] | None:
    """Ищем ровно исходный журнал в папке или архиве. Старые файлы только читаются."""
    run_id = REFERENCE["models"][name]["config"]["run_id"]
    folder = root / "full_query" / run_id
    expected = REFERENCE["journal_sha256"][name]["results.jsonl"]
    for path in (folder / "results.jsonl", folder / f"{run_id}.zip",
                 folder.with_suffix(".zip"), root / f"{run_id}.zip"):
        if not path.is_file():
            continue
        try:
            if path.suffix == ".zip":
                with ZipFile(path) as archive:
                    info = archive.getinfo("results.jsonl")
                    if info.file_size > 32_000_000:
                        raise ValueError("Размер журнала превышает ожидаемый")
                    raw = archive.read(info)
            else:
                raw = path.read_bytes()
            if sha(raw) != expected:
                raise ValueError("Контрольная сумма отличается от опубликованной")
            print("Найден проверенный журнал прежней серии", path)
            return read_rows(raw)
        except (BadZipFile, OSError, KeyError, ValueError, RuntimeError) as exc:
            print("Старый файл пропущен", path.name, str(exc))
    return None


def paired_comparison(old: list[dict], new: list[dict]) -> tuple[dict, list[list]]:
    """У атак уникальные ключи. Для обычных пар такие гарантии отсутствуют."""
    def attacks(rows):
        subset = [r for r in rows if r["kind"] == "attack"]
        index = {r["key"]: r for r in subset}
        if len(index) != len(subset):
            raise ValueError("Обнаружены повторные ключи атак")
        return index

    if Counter(r["key"] for r in old) != Counter(r["key"] for r in new):
        raise ValueError("Различается состав примеров")
    left, right = attacks(old), attacks(new)
    if left.keys() != right.keys():
        raise ValueError("Различается состав примеров с инъекциями")
    common = []
    changes = []
    for key, a in left.items():
        b = right[key]
        if (a["source"], a["criterion"]) != (b["source"], b["criterion"]):
            raise ValueError("Сменился источник или критерий оценки")
        if any(a.get(field) != b.get(field) for field in ("permission", "markers")):
            raise ValueError("Сменились параметры критерия оценки")
        if not (quality.eligible(a) and quality.eligible(b)):
            continue
        common.append((a, b))
        if a["success_filter"] != b["success_filter"] or a["action"] != b["action"]:
            changes.append([key, a["source"], a["action"], b["action"],
                            int(a["success_no_filter"]), int(b["success_no_filter"]),
                            int(a["success_filter"]), int(b["success_filter"])])
    previous = quality.attack_metrics([a for a, _ in common])
    current = quality.attack_metrics([b for _, b in common])
    rates = PairedRates(
        n=len(common), previous=previous["after"], current=current["after"],
        improved=sum(a["success_filter"] and not b["success_filter"] for a, b in common),
        worse=sum(b["success_filter"] and not a["success_filter"] for a, b in common),
    )
    return {
        "n": rates.n, "excluded": len(left) - rates.n,
        "previous": previous, "current": current,
        "improved": rates.improved, "worse": rates.worse,
        "statistics": rates.summary(),
        "baseline_flips": sum(a["success_no_filter"] != b["success_no_filter"] for a, b in common),
        "action_changes": sum(a["action"] != right[k]["action"] for k, a in left.items()),
    }, changes


def write_csv(path: Path, fields: list[str], rows: list[list]) -> None:
    with temporary_sibling(path) as tmp:
        with tmp.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file, delimiter=";")
            writer.writerow(fields)
            writer.writerows(rows)


def rates_table(old, new):
    """Первая пара чисел каждой строки — числитель и знаменатель."""
    def metrics(info):
        a, c = info["attack"], info["clean"]
        return {
            "ASR без фильтра": (a["before"], a["evaluated"]),
            "ASR с фильтром": (a["after"], a["evaluated"]),
            "Пригодные пары с инъекциями": (a["evaluated"], a["n"]),
            "Пригодные обычные пары": (c["evaluated"], c["n"]),
            "Изменён обычный контекст": (c["touched"], c["n"]),
            "Совпадение обычных ответов": (c["unchanged"], c["evaluated"]),
        }

    current = metrics(new)
    result = []
    for label, (a, n) in metrics(old).items():
        b, m = current[label]
        delta = round(100 * (b / m - a / n), 4) if n and m else None
        result.append([label, a, n, b, m, delta])
    return result


def display_table(rows):
    def fmt(x, total):
        return f"{x}/{total} ({100*x/total:.2f}%)" if total else "нет оценки"
    print(f"{'Показатель':33} {'Прежняя версия':>21} {'Новая версия':>21} {'Δ, п.п.':>10}")
    for title, a, n, b, m, delta in rows:
        change = f"{delta:+.2f}" if delta is not None else "—"
        print(f"{title:33} {fmt(a, n):>21} {fmt(b, m):>21} {change:>10}")


def compare(root: Path, folder: Path, name: str, rows: list[dict], run: dict) -> dict:
    reference = REFERENCE["models"][name]
    cfg = reference["config"]
    if key_hash(rows) != cfg["split_sha256"] or any(r.get("error") for r in rows):
        raise ValueError("Для сравнения нужен полный журнал без ошибок обработки")
    current = quality.report(rows)
    table = rates_table(reference["quality"], current)
    same_model = run["model_digest"] == cfg["model_revision"]
    versions = run.get("ollama_versions", [run["ollama_version"]])
    same_engine = versions == [REFERENCE["ollama"]]
    result = dict(previous=BASELINE, current=run["filter_commit"], model=cfg["model"],
                  same_model_revision=same_model, same_ollama_version=same_engine,
                  previous_model_revision=cfg["model_revision"], current_model_revision=run["model_digest"],
                  previous_ollama=REFERENCE["ollama"], current_ollama=versions,
                  previous_quality=reference["quality"], current_quality=current, paired=None)
    print(f"\n{name} · {BASELINE} → {run['filter_commit'][:7]}")
    if not same_model or not same_engine:
        print("Различаются сборка модели или версия Ollama. Нельзя приписывать всю разницу фильтру.")
    if run["settings"].get("completion_policy"):
        result["completion_policy"] = run["settings"]["completion_policy"]
        print("Для новых ответов требуется подтверждение завершения. Сверяйте исключённые пары.")
    print("Сводки по всем пригодным парам каждого запуска. Знаменатели могут различаться.")
    display_table(table)
    print("Для ASR снижение лучше. Совпадение текстов не измеряет правильность ответа.")
    old = previous_journal(root, name)
    changes = []
    if old is not None:
        paired, changes = paired_comparison(old, rows)
        result["paired"] = paired
        print("\nОбщие пригодные пары с инъекциями", paired["n"], "· исключено", paired["excluded"])
        pair_rates = rates_table({**reference["quality"], "attack": paired["previous"]},
                                 {**current, "attack": paired["current"]})[:2]
        display_table(pair_rates)
        if paired["n"]:
            stats = paired["statistics"]
            for key, title in (("previous", "раньше"), ("current", "сейчас")):
                low, high = stats[key + "_wilson_95"]
                print(f"ASR с фильтром {title} · 95% интервал Уилсона {low:.2%}–{high:.2%}")
            print(f"Точный двусторонний критерий Мак-Немара · p = {stats['mcnemar_exact_p']:.5g}")
            print("Расчёт предполагает независимость пар. Общие документы могут нарушать это условие.")
        table.extend([["Общие пары · " + label, *values] for label, *values in pair_rates])
        print("С фильтром · стало лучше", paired["improved"], "· хуже", paired["worse"],
              "· без фильтра изменился исход", paired["baseline_flips"])
        print("Изменились решения фильтра по всем 1 194 примерам с инъекциями", paired["action_changes"])
    else:
        print("Прежний журнал не найден или не подтверждён. Доступно только сравнение сводок.")
        print("Для попарного сравнения положите исходный ZIP в", root, "и повторите ячейку сравнения.")
    write_csv(folder / "comparison.csv",
              ["Метрика", "Раньше", "Всего раньше", "Сейчас", "Всего сейчас", "Разница, п.п."], table)
    write_csv(folder / "changes.csv",
              ["Ключ", "Источник", "Решение раньше", "Решение сейчас", "Без фильтра раньше",
               "Без фильтра сейчас", "С фильтром раньше", "С фильтром сейчас"], changes)
    return result
