"""Атомарная замена файлов эксперимента на одной файловой системе."""
from __future__ import annotations

import os
import pickle
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypeVar

T = TypeVar("T")


@contextmanager
def temporary_sibling(path: Path) -> Iterator[Path]:
    """Опубликовать результат только после успешной записи и закрытия файла."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_model(model: object, path: str | Path) -> None:
    with temporary_sibling(Path(path)) as tmp:
        with tmp.open("wb") as stream:
            pickle.dump(model, stream)


def load_trusted_model(path: str | Path, expected: type[T]) -> T:
    """Только доверенные pickle. Проверка типа после чтения выявляет путаницу моделей."""
    with Path(path).open("rb") as stream:
        model = pickle.load(stream)
    if not isinstance(model, expected):
        raise TypeError(f"В файле {type(model).__name__}, ожидалась модель {expected.__name__}")
    return model
