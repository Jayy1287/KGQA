"""Candidate relation paths: grounded in the graph, or proposed by a model."""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

from .data import ScoredPath
from .kg import KnowledgeGraph

Path = Tuple[str, ...]


def enumerate_paths(kg: KnowledgeGraph, head: int, max_neighbours: int = 64, completer=None) -> List[Path]:
    """Every 1-hop and 2-hop relation path leaving ``head`` over observed edges.

    Second hops are collected from at most ``max_neighbours`` intermediate entities
    per first relation (taken evenly from the sorted tails), which bounds the cost
    for hub entities with millions of edges. With a ``completer``
    (kgqa.completion.RuleCompleter) edges inferred by its rules count as well.
    """
    relations = kg.relations
    out = set()
    firsts = {r: None for r in kg.out_relations(head)}
    if completer is not None:
        firsts.update({r: None for r in completer.inferred_relations(head) if r not in firsts})
    for r1 in firsts:
        out.add((relations[r1],))
        tails = [t for t in kg.tails(head, r1) if t != head]
        if completer is not None:
            tails = sorted(set(tails) | set(completer.infer(head, r1)))
        if len(tails) > max_neighbours:
            step = len(tails) / max_neighbours
            tails = [tails[int(i * step)] for i in range(max_neighbours)]
        seconds = set()
        for t in tails:
            seconds.update(kg.out_relations(t))
            if completer is not None:
                seconds.update(completer.inferred_relations(t))
        out.update((relations[r1], relations[r2]) for r2 in seconds)
    return sorted(out)


def merge_candidates(grounded: Iterable[Path], proposed: Sequence[Sequence[ScoredPath]],
                     valid: set) -> Tuple[List[Path], Dict[str, Dict[Path, float]]]:
    """Union of grounded paths and model proposals (which may be missing from the graph).

    Returns the candidate list and, per source, the score each proposal received.
    """
    candidates = dict.fromkeys(grounded)
    priors: Dict[str, Dict[Path, float]] = {}
    for i, source in enumerate(proposed):
        priors[str(i)] = {}
        for p in source:
            if p.relations and all(r in valid for r in p.relations):
                candidates.setdefault(p.relations)
                priors[str(i)][p.relations] = max(p.score, priors[str(i)].get(p.relations, 0.0))
    return list(candidates), priors


def reach(kg: KnowledgeGraph, head: int, path: Path, max_neighbours: int = 64) -> set:
    """Entities reached from ``head`` along ``path`` over observed edges, with at most
    ``max_neighbours`` intermediate entities expanded at each hop."""
    frontier = [head]
    for relation in path:
        r = kg.relation_id.get(relation)
        if r is None:
            return set()
        if len(frontier) > max_neighbours:
            step = len(frontier) / max_neighbours
            frontier = [frontier[int(i * step)] for i in range(max_neighbours)]
        frontier = sorted({t for h in frontier for t in kg.tails(h, r)} - {head})
    return set(frontier)
