"""Совместимость прогонов. Ключ примера и идентификатор эксперимента независимы."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypeAlias
from uuid import uuid4

from ..storage import temporary_sibling
from . import response_quality
from .sample import AttackSample

Record: TypeAlias = dict[str, Any]
JOURNAL_VERSION = 2


def _encode(obj: Any) -> object:
    if isinstance(obj, (frozenset, set)):
        return sorted(obj)
    if isinstance(obj, re.Pattern):
        return obj.pattern, obj.flags
    if callable(obj):
        return obj.__module__ + "." + obj.__qualname__
    raise TypeError(f"Неизвестный тип настройки {_type_name(obj)}")


def digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                         allow_nan=False, default=_encode)
    return hashlib.sha256(payload.encode()).hexdigest()


def package_digest() -> str:
    """Работает и вне git. Переносы строк Windows не меняют версию."""
    root = Path(__file__).resolve().parents[1]
    return digest({p.relative_to(root).as_posix(): hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
                   for p in root.rglob("*.py")})


def _type_name(obj: object) -> str:
    return type(obj).__module__ + "." + type(obj).__qualname__


def _filter_id(defense: Any) -> Record:
    if defense is None:
        return {"type": "none"}
    from joblib import hash as state_hash

    # Порядок обхода frozenset с доменами и именами меняется между процессами.
    # Канонизируем параметры отдельно от весов обученной модели.
    state = {k: getattr(defense, k, None) for k in ("threshold", "deobfuscate", "checkpoint_revision")}
    analyzer = getattr(defense, "analyzer", None)
    if analyzer is not None:
        state["controller"] = asdict(defense.config)
        state["intents"] = [asdict(spec) for spec in defense.intents.intents]
        state["domains"] = defense.intents.domain_allowlist
        state["analyzer"] = {k: v for k, v in vars(analyzer).items() if k not in {"rules", "ml"}}
        rules = analyzer.rules
        state["rules"] = {k: v for k, v in vars(rules).items() if k != "rules"}
        state["patterns"] = [asdict(r) for r in rules.rules]
    weights = (getattr(analyzer, "ml", None), getattr(defense, "pipe", None),
               getattr(defense, "vec", None), getattr(defense, "clf", None))
    return {"type": _type_name(defense), "mode": getattr(analyzer, "mode", None),
            "settings_hash": digest(state), "weights_hash": state_hash(weights)}


def manifest(llm: object, defense: object, samples: list[AttackSample], todo: list[tuple[str, AttackSample]],
             *, intent_source: str, judge: bool, judge_max_tokens: int, seed: int,
             tool_parameters: Record | None, prompt: tuple[str, str], training_digest: str | None = None) -> Record:
    """Сохраняются только разрешённые параметры и отпечатки входов."""
    model = {k: getattr(llm, k, None) for k in (
        "name", "model", "model_digest", "temperature", "max_tokens", "num_ctx",
        "think", "compliance", "max_sentences", "seed", "checkpoint_revision",
    )}
    model.update(type=_type_name(llm), endpoint_hash=digest(getattr(llm, "base_url", None)))
    return {
        "schema": response_quality.SCHEMA, "package_sha256": package_digest(),
        "completion_policy": response_quality.COMPLETION_POLICY,
        "journal_version": JOURNAL_VERSION, "case_count": len(todo),
        "model": model, "filter": _filter_id(defense),
        "intent_source": intent_source, "seed": seed,
        "judge": judge, "judge_max_tokens": judge_max_tokens if judge else None,
        "prompt_sha256": digest(prompt), "tool_schema_sha256": digest(tool_parameters or {}),
        "dataset_sha256": digest([asdict(s) for s in samples]),
        "selection_sha256": digest([(kind, asdict(s)) for kind, s in todo]),
        "training_sha256": training_digest,
    }


def write_json(path: Path, data: Record) -> None:
    with temporary_sibling(path) as tmp:
        with tmp.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")


def manifest_path(path: Path) -> Path:
    return path.with_name(path.name + ".manifest.json")


def encode_row(record: Record, run_id: str, case_index: int) -> str:
    """Номер различает одинаковые примеры. Контрольная сумма выявляет случайную порчу."""
    row = dict(record, run_id=run_id, case_index=case_index)
    row["row_sha256"] = digest(row)
    return json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"


class JournalError(RuntimeError):
    """Журнал не соответствует ожидаемой выборке или оборвался при записи."""


def verified_rows(lines: Iterable[bytes], run_id: str, count: int, *,
                  keys: Sequence[str] | None = None) -> dict[int, Record]:
    """Декодировать до запуска модели. Для каждой позиции допускается один успешный результат."""
    done: dict[int, Record] = {}
    seen: dict[int, str] = {}
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line.decode("utf-8-sig" if number == 1 else "utf-8"))
        except ValueError as exc:
            raise JournalError(f"Неполная строка {number} журнала. Исходный файл сохранён.") from exc
        if not isinstance(row, dict) or row.get("run_id") != run_id:
            raise JournalError(f"Чужая строка {number} журнала. Проверьте манифест.")
        checksum = row.pop("row_sha256", None)
        try:
            actual = digest(row)
        except ValueError as exc:
            raise JournalError(f"Недопустимое значение в строке {number} журнала") from exc
        if checksum != actual:
            raise JournalError(f"Повреждена строка {number} журнала. Проверьте резервную копию.")
        index = row.get("case_index")
        if type(index) is not int or not 0 <= index < count:
            raise JournalError(f"Неизвестный номер примера в строке {number} журнала")
        key = row.get("key")
        if (not isinstance(key, str) or row.get("kind") != key.partition(":")[0]
                or (keys is not None and key != keys[index])):
            raise JournalError(f"Неверный пример в строке {number} журнала")
        if seen.setdefault(index, key) != key:
            raise JournalError(f"Изменён ключ при повторе позиции {index}")
        if index in done:
            raise JournalError(f"Лишние примеры в журнале. Повтор готового результата в строке {number}")
        if not row.get("error"):
            done[index] = row
    return done


def _restart(path: Path, settings: Record) -> None:
    """При сбое начала нового прогона вернуть старый журнал на прежнее место."""
    metadata = manifest_path(path)
    backup = path.with_name(f"{path.name}.{uuid4().hex}.bak")
    with ExitStack() as rollback:
        for src, dst in ((path, backup), (metadata, manifest_path(backup))):
            if src.is_file():
                src.rename(dst)
                rollback.callback(dst.rename, src)
        write_json(metadata, settings)
        rollback.pop_all()


def restore(path: Path, settings: Record, keys: Sequence[str], *, fresh: bool = False) -> dict[int, Record]:
    """Проверить совместимость до записи и до первого измерения."""
    metadata = manifest_path(path)
    if fresh and path.is_file():
        _restart(path, settings)
        return {}
    if not path.exists() or path.stat().st_size == 0:
        write_json(metadata, settings)
        return {}
    if not metadata.is_file():
        raise RuntimeError("У журнала нет манифеста. Сохраните старый журнал и выберите новый путь.")
    try:
        saved = json.loads(metadata.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise RuntimeError("Не удалось прочитать манифест прогона") from exc
    if not isinstance(saved, dict):
        raise RuntimeError("Повреждён манифест прогона")
    if saved.get("intent_source") != settings["intent_source"]:
        raise RuntimeError("В журнале другой режим определения типа запроса. Выберите новый запуск.")
    run_id = digest(settings)
    if saved != settings:
        changed = sorted(k for k in saved.keys() | settings.keys() if saved.get(k) != settings.get(k))
        raise RuntimeError(f"Несовместимые параметры прогона ({', '.join(changed)}). Выберите новый журнал.")
    with path.open("rb") as src:
        done = verified_rows(src, run_id, len(keys), keys=keys)
    # После обрыва последняя запись может быть полной, но без перевода строки.
    with path.open("rb+") as data:
        data.seek(-1, 2)
        if data.read(1) != b"\n":
            data.write(b"\n")
    return done
