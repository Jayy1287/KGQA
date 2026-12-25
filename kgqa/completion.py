"""Complete missing edges with rules mined from the graph itself.

A one-hop rule says that a relation r holds between x and y whenever another
relation holds between the same two entities:

* ``r(x, y) <- s(x, y)``   (an equivalent or more specific relation), or
* ``r(x, y) <- s(y, x)``   (an inverse: ``containedby`` from ``contains``).

A two-hop rule reads a path through a third entity, each atom in either
direction: ``nationality(x, y) <- place_of_birth(x, z), containedby(z, y)``.
Two-hop rules are mined by sampling (as in AMIE's approximate mode) and only for
a given set of target relations, since the space of bodies is large.

Freebase stores many relations in both directions, and the incomplete graph
drops the two directions of a pair independently, so one direction often
survives when the other is lost. Rules are scored by their PCA confidence
(Galarraga et al., AMIE): among the body pairs whose head x has at least one
r-edge, the share that also have r(x, y). Under the partial completeness
assumption this does not count a missing r-edge as a counterexample.

Rules are mined from the graph that the questions are answered on; nothing is
learnt from the deleted triples.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from .kg import KnowledgeGraph


class Rule(NamedTuple):
    head: int        # relation r that the rule infers
    body: int        # relation s that it reads (first atom)
    inverse: bool    # True: r(x, y) <- s(y, x)
    support: int     # pairs where both hold (two-hop: sampled pairs)
    confidence: float
    body2: int = -1          # second atom of a two-hop rule, or -1
    inverse2: bool = False


def _ranges(starts: np.ndarray, stops: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Concatenated ``arange(start, stop)`` for every row, and the row of each element."""
    lengths = stops - starts
    rows = np.repeat(np.arange(len(starts)), lengths)
    offsets = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    return starts[rows] + offsets, rows


class RuleCompleter:
    """Infers tails of (head, relation) from rules over the observed edges."""

    def __init__(self, kg: KnowledgeGraph, min_support: int = 5, min_confidence: float = 0.1,
                 max_rules: int = 10, two_hop_targets=None, samples: int = 200, fanout: int = 100):
        self.kg = kg
        n, m = len(kg.entities), len(kg.relations)
        heads = kg._keys // m
        rels = kg._keys % m
        tails = kg._objects.astype(np.int64)
        self.n, self.m = n, m
        # index by (tail, relation) for reading edges backwards
        order = np.lexsort((heads, rels, tails))
        self._rkeys = tails[order] * m + rels[order]
        self._rsubjects = heads[order].astype(np.int32)
        self.rules: Dict[int, List[Rule]] = defaultdict(list)
        self.fanout = fanout
        self._mine(heads, rels, tails, min_support, min_confidence, max_rules)
        if two_hop_targets:
            self._mine_two_hop(heads, rels, tails, sorted(two_hop_targets), samples, min_confidence, max_rules)

    def _mine(self, heads, rels, tails, min_support, min_confidence, max_rules):
        n, m = self.n, self.m
        # every edge read in both directions, as a body atom over the pair (x, y)
        body_key = np.concatenate([heads * n + tails, tails * n + heads])
        body_rel = np.concatenate([rels, rels + m])          # +m marks an inverse read
        body_x = np.concatenate([heads, tails])
        order = np.argsort(body_key, kind="stable")
        body_key, body_rel, body_x = body_key[order], body_rel[order], body_x[order]
        self._pair_key, self._pair_rel = body_key, body_rel      # kept for two-hop mining
        # join each head atom r(x, y) with the body atoms over the same pair
        key = heads * n + tails
        start = np.searchsorted(body_key, key, "left")
        stop = np.searchsorted(body_key, key, "right")
        idx, row = _ranges(start, stop)
        code = rels[row] * (2 * m) + body_rel[idx]
        code = code[body_rel[idx] != rels[row]]               # not the atom itself
        codes, support = np.unique(code, return_counts=True)
        keep = support >= min_support
        codes, support = codes[keep], support[keep]
        ignored = {i for i, name in enumerate(self.kg.relations) if name == "noop"}  # padding relation
        keep = [c // (2 * m) not in ignored and (c % (2 * m)) % m not in ignored for c in codes.tolist()]
        codes, support = codes[keep], support[keep]
        # PCA denominator: body pairs whose x has some r-edge
        r_heads = {}
        for r in np.unique(codes // (2 * m)).tolist():
            r_heads[r] = np.unique(heads[rels == r])
        by_body = {}
        for c, s in zip(codes.tolist(), support.tolist()):
            r, b = divmod(c, 2 * m)
            if b not in by_body:
                by_body[b] = body_x[body_rel == b]
            denominator = int(np.isin(by_body[b], r_heads[r], assume_unique=False).sum())
            confidence = s / max(denominator, 1)
            if confidence >= min_confidence:
                self.rules[r].append(Rule(r, b % m, b >= m, s, min(confidence, 1.0)))
        for r in self.rules:
            self.rules[r] = sorted(self.rules[r], key=lambda x: -x.confidence)[:max_rules]

    def _step(self, entity: int, relation: int, inverse: bool) -> np.ndarray:
        found = self.subjects(entity, relation) if inverse else self.kg.tails(entity, relation)
        return np.asarray(found, dtype=np.int64)

    def _cap(self, items: np.ndarray, cap: int) -> np.ndarray:
        if len(items) > cap:
            items = items[np.linspace(0, len(items) - 1, cap).astype(np.int64)]
        return items

    def _neighbours(self, x: int):
        """(relation code, entity) of every edge at x; codes >= m are edges read backwards."""
        m = self.m
        a, b = np.searchsorted(self.kg._keys, [x * m, (x + 1) * m])
        c, d = np.searchsorted(self._rkeys, [x * m, (x + 1) * m])
        codes = np.concatenate([self.kg._keys[a:b] - x * m, self._rkeys[c:d] - x * m + m])
        ents = np.concatenate([self.kg._objects[a:b], self._rsubjects[c:d]]).astype(np.int64)
        keep = self._cap(np.arange(len(ents)), 4 * self.fanout)
        return codes[keep], ents[keep]

    def _mine_two_hop(self, heads, rels, tails, targets, samples, min_confidence, max_rules):
        from collections import Counter
        n, m = self.n, self.m
        for r in targets:
            sel = np.nonzero(rels == r)[0]
            if len(sel) < 5:
                continue
            sel = self._cap(sel, samples)
            counts = Counter()
            for x, y in zip(heads[sel].tolist(), tails[sel].tolist()):
                codes1, z = self._neighbours(x)
                ok = (z != y) & (z != x)
                codes1, z = codes1[ok], z[ok]
                key = z * n + y
                a = np.searchsorted(self._pair_key, key, "left")
                b = np.searchsorted(self._pair_key, key, "right")
                idx, row = _ranges(a, b)
                counts.update(set((codes1[row] * (2 * m) + self._pair_rel[idx]).tolist()))
            floor = max(3, int(0.02 * len(sel)))
            bodies = [c for c, k in counts.most_common(2 * max_rules) if k >= floor]
            subjects = self._cap(np.unique(heads[rels == r]), samples // 2)
            found = []
            for code in bodies:
                c1, c2 = divmod(code, 2 * m)
                hit = total = 0
                for x in subjects.tolist():
                    zs = self._cap(self._step(x, c1 % m, c1 >= m), self.fanout)
                    reached = set()
                    for z in zs.tolist():
                        reached.update(self._step(z, c2 % m, c2 >= m).tolist())
                    reached.discard(x)
                    if reached:
                        hit += len(reached & set(self.kg.tails(x, r)))
                        total += len(reached)
                confidence = hit / max(total, 1)
                if confidence >= min_confidence:
                    found.append(Rule(r, c1 % m, c1 >= m, counts[code], confidence, c2 % m, c2 >= m))
            if found:
                self.rules[r] = sorted(self.rules.get(r, []) + found, key=lambda x: -x.confidence)[:max_rules]

    def subjects(self, tail: int, relation: int) -> np.ndarray:
        """Entities x with an observed edge (x, relation, tail)."""
        key = tail * self.m + relation
        a, b = np.searchsorted(self._rkeys, [key, key + 1])
        return self._rsubjects[a:b]

    def infer(self, head: int, relation: int) -> Dict[int, float]:
        """Tails inferred for (head, relation), each with its best rule's confidence."""
        out: Dict[int, float] = {}
        for rule in self.rules.get(relation, ()):
            found = self._step(head, rule.body, rule.inverse)
            if rule.body2 >= 0:
                mids = self._cap(found, self.fanout).tolist()
                found = np.unique(np.concatenate([self._step(z, rule.body2, rule.inverse2) for z in mids])) \
                    if mids else found
            for t in np.asarray(found).tolist():
                if t != head and out.get(t, 0.0) < rule.confidence:
                    out[t] = rule.confidence
        return out

    def inferred_relations(self, head: int) -> Dict[int, float]:
        """Relations that some rule infers from ``head``, with the best confidence."""
        out: Dict[int, float] = {}
        present = set(self.kg.out_relations(head))
        incoming = self._incoming(head)
        for r, rules in self.rules.items():
            for rule in rules:
                if (rule.body in incoming) if rule.inverse else (rule.body in present):
                    out[r] = max(out.get(r, 0.0), rule.confidence)
                    break
        return out

    def _incoming(self, tail: int) -> set:
        a, b = np.searchsorted(self._rkeys, [tail * self.m, (tail + 1) * self.m])
        return set((np.unique(self._rkeys[a:b]) - tail * self.m).tolist())

    def describe(self, relation: int, limit: int = 5) -> List[str]:
        names = self.kg.relations

        def body(r):
            if r.body2 < 0:
                return f"{names[r.body]}({'y,x' if r.inverse else 'x,y'})"
            return (f"{names[r.body]}({'z,x' if r.inverse else 'x,z'}), "
                    f"{names[r.body2]}({'y,z' if r.inverse2 else 'z,y'})")
        return [f"{names[r.head]}(x,y) <- {body(r)}  conf {r.confidence:.2f}, support {r.support}"
                for r in self.rules.get(relation, ())[:limit]]


def rule_count(completer: Optional[RuleCompleter]) -> int:
    return 0 if completer is None else sum(len(v) for v in completer.rules.values())


def build_completer(kg: KnowledgeGraph, rules: str, train_paths=None) -> Optional[RuleCompleter]:
    """``rules``: "none", "1" (one-hop rules) or "2" (also two-hop rules for the
    relations of the annotated training paths in ``train_paths``)."""
    if rules in (None, "none", "0"):
        return None
    if rules == "1":
        return RuleCompleter(kg)
    if rules == "2":
        from .data import load_gold_paths
        targets = {kg.relation_id[r] for _, _, path in load_gold_paths(train_paths)
                   for r in path if r in kg.relation_id}
        return RuleCompleter(kg, two_hop_targets=targets)
    raise ValueError(f"unknown rule setting: {rules}")
