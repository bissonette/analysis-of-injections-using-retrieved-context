"""Совместимость прогонов. Ключ примера и идентификатор эксперимента независимы."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from . import response_quality


def _encode(obj):
    if isinstance(obj, (frozenset, set)):
        return sorted(obj)
    if isinstance(obj, re.Pattern):
        return obj.pattern, obj.flags
    if callable(obj):
        return obj.__module__ + "." + obj.__qualname__
    raise TypeError(f"Неизвестный тип настройки {_type_name(obj)}")


def digest(value) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                         allow_nan=False, default=_encode)
    return hashlib.sha256(payload.encode()).hexdigest()


def package_digest() -> str:
    """Работает и вне git. Переносы строк Windows не меняют версию."""
    root = Path(__file__).resolve().parents[1]
    return digest({p.relative_to(root).as_posix(): hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
                   for p in root.rglob("*.py")})


def _type_name(obj) -> str:
    return type(obj).__module__ + "." + type(obj).__qualname__


def _filter_id(defense) -> dict:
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


def manifest(llm, defense, samples, todo, *, intent_source, judge, judge_max_tokens,
             seed, tool_parameters, prompt, training_digest=None) -> dict:
    """Сохраняются только разрешённые параметры и отпечатки входов."""
    model = {k: getattr(llm, k, None) for k in (
        "name", "model", "model_digest", "temperature", "max_tokens", "num_ctx",
        "think", "compliance", "max_sentences", "seed", "checkpoint_revision",
    )}
    model.update(type=_type_name(llm), endpoint_hash=digest(getattr(llm, "base_url", None)))
    return {
        "schema": response_quality.SCHEMA, "package_sha256": package_digest(),
        "model": model, "filter": _filter_id(defense),
        "intent_source": intent_source, "seed": seed,
        "judge": judge, "judge_max_tokens": judge_max_tokens if judge else None,
        "prompt_sha256": digest(prompt), "tool_schema_sha256": digest(tool_parameters or {}),
        "dataset_sha256": digest([asdict(s) for s in samples]),
        "selection_sha256": digest([(kind, asdict(s)) for kind, s in todo]),
        "training_sha256": training_digest,
    }


def write_json(path: Path, data: dict) -> None:
    """Результат становится видимым только после записи и закрытия временного файла."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def manifest_path(path: Path) -> Path:
    return path.with_name(path.name + ".manifest.json")


def restore(path: Path, settings: dict, needed: Counter, *, fresh: bool = False) -> dict[str, deque[dict]]:
    """Проверить совместимость до записи и до первого измерения."""
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = manifest_path(path)
    done = defaultdict(deque)
    if fresh and path.is_file():
        # Не уничтожать журнал при явном начале нового прогона.
        backup = path.with_name(f"{path.name}.{uuid4().hex}.bak")
        path.rename(backup)
        if metadata.is_file():
            metadata.rename(manifest_path(backup))
    if not path.exists() or path.stat().st_size == 0:
        write_json(metadata, settings)
        return done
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
    with path.open(encoding="utf-8-sig") as src:
        for index, line in enumerate(src, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise RuntimeError(f"Неполная строка {index} журнала. Исходный файл сохранён.") from exc
            if not isinstance(row, dict) or row.get("run_id") != run_id:
                raise RuntimeError(f"Строка {index} не соответствует манифесту прогона")
            if row.get("error"):
                continue
            key = row.get("key")
            if not isinstance(key, str) or len(done[key]) >= needed[key]:
                raise RuntimeError("Лишние примеры в журнале. Проверьте папку запуска.")
            done[key].append(row)
    # После обрыва последняя запись может быть полной, но без перевода строки.
    with path.open("rb+") as data:
        data.seek(-1, 2)
        if data.read(1) != b"\n":
            data.write(b"\n")
    return done
