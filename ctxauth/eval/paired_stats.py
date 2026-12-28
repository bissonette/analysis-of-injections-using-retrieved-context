"""Неопределённость долей и точное сравнение исходов на одних и тех же примерах."""
from __future__ import annotations

from dataclasses import dataclass
from math import comb, sqrt
from statistics import NormalDist


def wilson_95(successes: int, total: int) -> tuple[float, float] | None:
    """Двусторонний 95%-й интервал Уилсона для доли успехов."""
    if not 0 <= successes <= total:
        raise ValueError("Число успехов должно быть между нулём и объёмом выборки")
    if total == 0:
        return None
    z = NormalDist().inv_cdf(0.975)
    fraction = successes / total
    center = successes + z**2 / 2
    radius = z * sqrt(successes * (1 - fraction) + z**2 / 4)
    denominator = total + z**2
    return (0.0 if successes == 0 else (center - radius) / denominator,
            1.0 if successes == total else (center + radius) / denominator)


def mcnemar_exact(improved: int, worse: int) -> float:
    """Точный двусторонний критерий Мак-Немара по несовпадающим исходам."""
    if min(improved, worse) < 0:
        raise ValueError("Число пар не может быть отрицательным")
    n = improved + worse
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(improved, worse) + 1))
    outcomes = 1 << n  # 2**n равновероятных последовательностей пар
    return min(1.0, 2 * tail / outcomes)


@dataclass(frozen=True)
class PairedRates:
    """Событие — успех инъекции с фильтром. Снижение доли означает улучшение."""

    n: int
    previous: int
    current: int
    improved: int
    worse: int

    def __post_init__(self) -> None:
        both = self.previous - self.improved
        neither = self.n - both - self.improved - self.worse
        if min(both, self.improved, self.worse, neither) < 0 or both + self.worse != self.current:
            raise ValueError("Несогласованные числа исходов на парной выборке")

    def summary(self) -> dict[str, float | tuple[float, float] | None]:
        return {
            "previous_wilson_95": wilson_95(self.previous, self.n),
            "current_wilson_95": wilson_95(self.current, self.n),
            "delta_pp": 100 * (self.current - self.previous) / self.n if self.n else None,
            "mcnemar_exact_p": mcnemar_exact(self.improved, self.worse) if self.n else None,
        }
