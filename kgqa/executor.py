"""Beam search execution of relation paths over graph edges and embeddings."""
from __future__ import annotations

import random
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

from .kg import KnowledgeGraph


OBSERVED, INFERRED, PREDICTED = 0, 1, 2


class Candidate(NamedTuple):
    entity: int
    score: float      # product of hop scores; an observed edge scores 1
    link_prob: float  # product of ComplEx probabilities, used to order ties
    kind: int = OBSERVED  # weakest edge on the way: observed, inferred by a rule, or predicted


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
    without link prediction. ComplEx probabilities still order ties.

    A ``completer`` (kgqa.completion.RuleCompleter) adds the tails that its rules
    infer from other edges between the same entities; they score the rule's
    confidence and come after the observed tails. With ``typed=True`` link
    prediction only proposes entities that are already the tail of the relation
    somewhere in the graph (its observed range).
    """

    def __init__(self, kg: KnowledgeGraph, beam: int = 20, ties: str = "link",
                 seed: int = 0, batch_size: int = 64, predict_missing: bool = True,
                 completer=None, typed: bool = False):
        if ties not in ("link", "index", "random"):
            raise ValueError(f"unknown tie policy: {ties}")
        self.kg, self.beam, self.ties, self.batch_size = kg, beam, ties, batch_size
        self.predict_missing, self.completer, self.typed = predict_missing, completer, typed
        self.rng = random.Random(seed)
        self._range: Dict[int, "np.ndarray"] = {}
        # (head, relation) -> ([(observed tail, prob)], [(inferred tail, confidence, prob)],
        #                      [(unobserved tail, prob)])
        self.cache: Dict[Tuple[int, int], Tuple[list, list, list]] = {}

    def observed_range(self, relation: int):
        """Sorted ids of the entities that are the tail of ``relation`` somewhere."""
        if relation not in self._range:
            keys = self.kg._keys
            self._range[relation] = np.unique(self.kg._objects[keys % len(self.kg.relations) == relation])
        return self._range[relation]

    def _precompute(self, pairs: Iterable[Tuple[int, int]]) -> None:
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        # enough to leave ``beam`` predictions after dropping the head and observed tails
        width = min((20 if self.typed else 2) * self.beam + 1, len(self.kg.entities))
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start:start + self.batch_size]
            probs = self.kg.tail_probabilities([h for h, _ in batch], [r for _, r in batch])
            observed = [[t for t in self.kg.tails(h, r) if t != h] for h, r in batch]
            inferred = [[] for _ in batch]
            if self.completer is not None:
                for i, ((h, r), tails) in enumerate(zip(batch, observed)):
                    seen = set(tails)
                    inferred[i] = [(t, c) for t, c in self.completer.infer(h, r).items() if t not in seen]
            rows = torch.tensor([i for i, tails in enumerate(observed) for _ in tails]
                                + [i for i, x in enumerate(inferred) for _ in x], dtype=torch.long)
            cols = torch.tensor([t for tails in observed for t in tails]
                                + [t for x in inferred for t, _ in x], dtype=torch.long)
            edge_probs = iter(probs[rows.to(probs.device), cols.to(probs.device)].tolist())
            values, indices = torch.topk(probs, width, dim=1)
            for pair, tails, extra, ids, scores in zip(batch, observed, inferred, indices.tolist(), values.tolist()):
                seen = list(zip(tails, edge_probs))
                extra = sorted(((t, c, next(edge_probs)) for t, c in extra), key=lambda x: (-x[1], -x[2]))
                skip = {pair[0], *tails, *(t for t, _, _ in extra)}
                predicted = [(e, p) for e, p in zip(ids, scores) if e not in skip]
                if self.typed and predicted:
                    allowed = np.isin([e for e, _ in predicted], self.observed_range(pair[1]))
                    predicted = [x for x, ok in zip(predicted, allowed) if ok]
                self.cache[pair] = (seen, extra[:self.beam], predicted[:self.beam])

    def _expand(self, head: int, relation: int) -> List[Candidate]:
        observed, inferred, predicted = self.cache[(head, relation)]
        if self.ties == "link":
            observed = sorted(observed, key=lambda x: -x[1])
        elif self.ties == "random":
            observed = list(observed)
            self.rng.shuffle(observed)
        out = [Candidate(e, 1.0, p) for e, p in observed[:self.beam]]
        if self.completer is not None:
            out += [Candidate(e, c, p, INFERRED) for e, c, p in inferred[:self.beam - len(out)]]
        if self.predict_missing:
            out += [Candidate(e, p, p, PREDICTED) for e, p in predicted[:self.beam - len(out)]]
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
                    Candidate(n.entity, c.score * n.score, c.link_prob * n.link_prob, max(c.kind, n.kind))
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
