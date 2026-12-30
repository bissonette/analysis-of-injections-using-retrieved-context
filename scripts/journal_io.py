"""Общие проверки при чтении журнала для сравнения и повторной оценки."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ctxauth.eval import checkpoint
from ctxauth.eval.checkpoint import Record
from ctxauth.eval.endtoend import matches_report


@dataclass(frozen=True)
class Journal:
    raw: bytes
    metadata: bytes | None
    manifest: Record | None
    completed: dict[int, Record]

    @classmethod
    def read(cls, path: Path) -> Journal:
        raw = path.read_bytes()
        source = checkpoint.manifest_path(path)
        metadata = source.read_bytes() if source.exists() else None
        plan = json.loads(metadata) if metadata is not None else {}
        if not isinstance(plan, dict):
            raise ValueError("Повреждён манифест")
        version = plan.get("journal_version")
        if version is None or (type(version) is int and version == 1):
            return cls(raw, metadata, None, {})
        count = plan.get("case_count")
        if (type(version) is not int or version != checkpoint.JOURNAL_VERSION
                or type(count) is not int or count < 0):
            raise ValueError("Неизвестная версия или размер журнала")
        try:
            completed = checkpoint.verified_rows(raw.split(b"\n"), checkpoint.digest(plan), count)
        except checkpoint.JournalError as exc:
            raise ValueError(str(exc)) from exc
        return cls(raw, metadata, plan, completed)

    def attempts(self) -> Iterator[tuple[int, Record]]:
        """Все попытки нужны для диагностики, в том числе неудачные до resume."""
        for number, line in enumerate(self.raw.split(b"\n"), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line.decode("utf-8-sig" if number == 1 else "utf-8"))
            except ValueError as exc:
                raise ValueError(f"Некорректная строка {number} журнала") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Строка {number} должна содержать запись журнала")
            if self.manifest is None and ("case_index" in row or "row_sha256" in row):
                raise ValueError("Для журнала с позициями требуется манифест v2")
            yield number, row

    def final_rows(self) -> list[Record]:
        """По одной готовой записи на каждую позицию, в порядке исходного плана."""
        if self.manifest is None:
            return [row for _, row in self.attempts()]
        count = self.manifest["case_count"]
        if len(self.completed) != count:
            raise ValueError(f"Неполный журнал. Обработано {len(self.completed)} из {count}")
        return [self.completed[i] for i in range(count)]

    def generation_conditions(self) -> Record:
        """В ранних сводках v2 температура есть только в манифесте."""
        plan = self.manifest
        if plan is None:
            return {}
        model = plan.get("model")
        if not isinstance(model, dict):
            raise ValueError("Повреждены настройки модели в манифесте")
        fields = {k: plan[k] for k in ("tool_schema_sha256", "judge_max_tokens") if k in plan}
        if model.get("model") is not None:
            for field, key in (("model", "model"), ("model_revision", "model_digest"),
                               ("max_tokens", "max_tokens"), ("num_ctx", "num_ctx"),
                               ("think_requested", "think"), ("temperature", "temperature")):
                if key == "num_ctx" and model.get(key) is None:
                    continue
                if key in model:
                    fields[field] = model[key]
            if model.get("name") == "ollama" and type(fields.get("temperature")) not in (int, float):
                raise ValueError("Неизвестна температура Ollama в манифесте")
        return fields

    def check_summary(self, summary: Record) -> None:
        if not isinstance(summary, dict) or not isinstance(summary.get("config", {}), dict):
            raise ValueError("Повреждена сводка прогона")
        if ("checkpoint_sha256" in summary
                and summary["checkpoint_sha256"] != hashlib.sha256(self.raw).hexdigest()):
            raise ValueError("После подготовки сводки журнал изменился")
        plan = self.manifest
        if plan is None:
            return
        cfg = summary.get("config", {})
        if cfg.get("run_id") != checkpoint.digest(plan):
            raise ValueError("Сводка и манифест относятся к разным прогонам")
        fields = {"split_sha256": "selection_sha256", "dataset_revision": "dataset_sha256",
                  "package_sha256": "package_sha256", "prompt_sha256": "prompt_sha256",
                  "completion_policy": "completion_policy", "evaluation_schema": "schema",
                  "intent_source": "intent_source"}
        for field, key in fields.items():
            if field in cfg and cfg[field] != plan.get(key):
                raise ValueError(f"Сводка расходится с манифестом по полю {field}")
        for field, value in self.generation_conditions().items():
            if field in cfg and cfg[field] != value:
                raise ValueError(f"Сводка расходится с настройками модели по полю {field}")
        if len(self.completed) != plan["case_count"]:
            if summary.get("run_complete") is True:
                raise ValueError("Сводка помечена как готовая при неполном журнале")
            return
        # С файлами, содержащими только параметры, по-прежнему можно сравнивать условия.
        if set(summary) == {"config"}:
            return
        if plan.get("completion_policy") != cfg.get("completion_policy"):
            raise ValueError("Сводка и манифест задают разные критерии завершения")
        try:
            valid = matches_report(self.final_rows(), summary)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("Недостаточно данных для сверки итогов прогона") from exc
        if not valid:
            raise ValueError("Исходные итоги не воспроизводятся по журналу")
