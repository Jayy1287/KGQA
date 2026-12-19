"""Hits@k with paired significance tests."""
from __future__ import annotations

import math
import random
from typing import List, Sequence, Set, Tuple


def hits(rankings: Sequence[Sequence[str]], gold: Sequence[Set[str]], k: int) -> List[bool]:
    return [any(a in g for a in r[:k]) for r, g in zip(rankings, gold)]


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def bootstrap_ci(correct: Sequence[bool], samples: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """95% percentile bootstrap interval over questions."""
    rng, n = random.Random(seed), len(correct)
    draws = sorted(sum(rng.choices(correct, k=n)) / n for _ in range(samples))
    return draws[int(0.025 * samples)], draws[int(0.975 * samples) - 1]


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> Tuple[int, int, float]:
    """Exact two-sided McNemar test: (only a correct, only b correct, p-value)."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return 0, 0, 1.0
    log_terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
                 for i in range(k + 1)]
    return only_a, only_b, min(1.0, 2 * sum(math.exp(t) for t in log_terms))
