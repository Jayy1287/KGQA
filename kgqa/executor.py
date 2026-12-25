"""Beam search execution of relation paths over graph edges and embeddings."""
from __future__ import annotations

import random
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch

from .kg import KnowledgeGraph


class Candidate(NamedTuple):
    entity: int
    score: float     # product of hop scores; an observed edge scores 1
    link_prob: float  # product of ComplEx probabilities, used to order ties


class BeamExecutor:
    """Follow a relation path from a topic entity, keeping ``beam`` entities per hop.

    An observed edge scores 1. Unobserved tails score their ComplEx probability,
    which lets a path continue across edges missing from the graph.

    A (head, relation) pair often has several observed tails, and these all score
    exactly 1. ``ties`` sets the order among them:

    * ``"link"``   - by ComplEx probability (default; deterministic)
    * ``"index"``  - by entity id (deterministic, but depends on how ids were assigned)
    * ``"random"`` - shuffled with ``seed`` (measures sensitivity to tie order)

    With ``predict_missing=False`` only observed edges are followed: the ablation
    without link prediction. ComplEx probabilities still order ties. With
    ``predict_missing="fallback"`` predictions are used only for an (entity,
    relation) pair that has no observed edge at all.
    """

    def __init__(self, kg: KnowledgeGraph, beam: int = 20, ties: str = "link",
                 seed: int = 0, batch_size: int = 64, predict_missing: Union[bool, str] = True):
        if ties not in ("link", "index", "random"):
            raise ValueError(f"unknown tie policy: {ties}")
        self.kg, self.beam, self.ties, self.batch_size = kg, beam, ties, batch_size
        self.predict_missing = predict_missing
        self.rng = random.Random(seed)
        # (head, relation) -> ([(observed tail, prob)], [(unobserved tail, prob)])
        self.cache: Dict[Tuple[int, int], Tuple[list, list]] = {}

    def _precompute(self, pairs: Iterable[Tuple[int, int]]) -> None:
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        # enough to leave ``beam`` predictions after dropping the head and observed tails
        width = min(2 * self.beam + 1, len(self.kg.entities))
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start:start + self.batch_size]
            probs = self.kg.tail_probabilities([h for h, _ in batch], [r for _, r in batch])
            observed = [[t for t in self.kg.tails(h, r) if t != h] for h, r in batch]
            rows = torch.tensor([i for i, tails in enumerate(observed) for _ in tails], dtype=torch.long)
            cols = torch.tensor([t for tails in observed for t in tails], dtype=torch.long)
            edge_probs = iter(probs[rows.to(probs.device), cols.to(probs.device)].tolist())
            values, indices = torch.topk(probs, width, dim=1)
            for pair, tails, ids, scores in zip(batch, observed, indices.tolist(), values.tolist()):
                skip = {pair[0], *tails}
                predicted = [(e, p) for e, p in zip(ids, scores) if e not in skip]
                self.cache[pair] = (list(zip(tails, edge_probs)), predicted[:self.beam])

    def _expand(self, head: int, relation: int) -> List[Candidate]:
        observed, predicted = self.cache[(head, relation)]
        if self.ties == "link":
            observed = sorted(observed, key=lambda x: -x[1])
        elif self.ties == "random":
            observed = list(observed)
            self.rng.shuffle(observed)
        out = [Candidate(e, 1.0, p) for e, p in observed[:self.beam]]
        if self.predict_missing is True or (self.predict_missing == "fallback" and not out):
            out += [Candidate(e, p, p) for e, p in predicted[:self.beam - len(out)]]
        return out

    def run(self, queries: Sequence[Tuple[int, Sequence[str]]]) -> List[Optional[List[Candidate]]]:
        """Execute many ``(topic entity, relation path)`` queries hop by hop.

        Returns one ranked candidate list per query, or ``None`` when the path is
        empty or uses a relation that is not in the graph.
        """
        frontier: List[Optional[List[Candidate]]] = []
        paths: List[List[int]] = []
        for head, path in queries:
            ids = [self.kg.relation_id.get(r, -1) for r in path]
            valid = bool(ids) and -1 not in ids
            paths.append(ids)
            frontier.append([Candidate(head, 1.0, 1.0)] if valid else None)
        for hop in range(max((len(p) for p in paths), default=0)):
            active = [i for i, p in enumerate(paths) if frontier[i] is not None and hop < len(p)]
            self._precompute((c.entity, paths[i][hop]) for i in active for c in frontier[i])
            for i in active:
                expanded = [
                    Candidate(n.entity, c.score * n.score, c.link_prob * n.link_prob)
                    for c in frontier[i]
                    for n in self._expand(c.entity, paths[i][hop])
                    if n.entity != queries[i][0]
                ]
                if self.ties == "link":
                    expanded.sort(key=lambda c: (-c.score, -c.link_prob))
                else:
                    expanded.sort(key=lambda c: -c.score)
                frontier[i] = expanded[:self.beam]
        return frontier
