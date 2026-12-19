"""Beam search execution of relation paths over graph edges and embeddings."""
from __future__ import annotations

import random
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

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

    * ``"link"``   - by ComplEx probability (default; deterministic and informed)
    * ``"index"``  - by entity id (deterministic, uninformed)
    * ``"random"`` - shuffled with ``seed`` (measures sensitivity to tie order)
    """

    def __init__(self, kg: KnowledgeGraph, beam: int = 20, ties: str = "link",
                 seed: int = 0, batch_size: int = 64):
        if ties not in ("link", "index", "random"):
            raise ValueError(f"unknown tie policy: {ties}")
        self.kg, self.beam, self.ties, self.batch_size = kg, beam, ties, batch_size
        self.rng = random.Random(seed)
        # (head, relation) -> ([(observed tail, prob)], [(unobserved tail, prob)])
        self.cache: Dict[Tuple[int, int], Tuple[list, list]] = {}

    def _precompute(self, pairs: Iterable[Tuple[int, int]]) -> None:
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        n_entities = len(self.kg.entities)
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start:start + self.batch_size]
            probs = self.kg.tail_probabilities([h for h, _ in batch], [r for _, r in batch])
            observed = [sorted({t for t in self.kg.tails(h, r) if t != h}) for h, r in batch]
            rows = torch.tensor([i for i, o in enumerate(observed) for _ in o], dtype=torch.long)
            cols = torch.tensor([t for o in observed for t in o], dtype=torch.long)
            edge_probs = probs[rows.to(probs.device), cols.to(probs.device)].cpu().tolist()
            # exclude observed tails and the head itself, then keep the best of the rest
            probs[rows.to(probs.device), cols.to(probs.device)] = -1.0
            probs[torch.arange(len(batch)), torch.tensor([h for h, _ in batch])] = -1.0
            values, indices = torch.topk(probs, min(self.beam, n_entities), dim=1)
            values, indices = values.cpu().tolist(), indices.cpu().tolist()
            pos = 0
            for i, pair in enumerate(batch):
                n = len(observed[i])
                self.cache[pair] = (
                    list(zip(observed[i], edge_probs[pos:pos + n])),
                    [(e, p) for e, p in zip(indices[i], values[i]) if p >= 0],
                )
                pos += n

    def _expand(self, head: int, relation: int) -> List[Candidate]:
        observed, predicted = self.cache[(head, relation)]
        if self.ties == "link":
            observed = sorted(observed, key=lambda x: -x[1])
        elif self.ties == "random":
            observed = list(observed)
            self.rng.shuffle(observed)
        out = [Candidate(e, 1.0, p) for e, p in observed[:self.beam]]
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
