"""Combine path, entity and semantic scores into a ranking of answers."""
from __future__ import annotations

from typing import Dict, List, NamedTuple, Sequence


class PathEvidence(NamedTuple):
    entity: int              # answer proposed by this path
    path_score: float        # confidence of the path generator
    entity_score: float      # confidence of the beam executor
    similarity: float = 0.0  # question/path semantic similarity
    kind: int = 0            # weakest edge used: 0 observed, 1 inferred by a rule, 2 predicted


def final_score(e: PathEvidence, alpha: float = 1.0) -> float:
    """alpha * (path_score * entity_score) + (1 - alpha) * similarity, in [0, 1]."""
    score = alpha * e.path_score * e.entity_score + (1 - alpha) * max(e.similarity, 0.0)
    return min(max(score, 0.0), 1.0)


def noisy_or(scores: Sequence[float]) -> float:
    """1 - prod(1 - s): high when several paths support the same entity."""
    remaining = 1.0
    for s in scores:
        remaining *= 1.0 - s
    return 1.0 - remaining


def rank_answers(evidence: Sequence[PathEvidence], alpha: float = 1.0,
                 aggregate: str = "noisy_or") -> List[int]:
    """Entities ordered best first. Equal scores keep path-generator order."""
    if aggregate not in ("noisy_or", "max"):
        raise ValueError(f"unknown aggregation: {aggregate}")
    scores: Dict[int, List[float]] = {}
    for e in evidence:
        scores.setdefault(e.entity, []).append(final_score(e, alpha))
    combine = noisy_or if aggregate == "noisy_or" else max
    return sorted(scores, key=lambda entity: -combine(scores[entity]))
