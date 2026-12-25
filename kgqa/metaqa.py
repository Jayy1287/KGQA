"""MetaQA (Zhang et al., 2018): movie questions of 1 to 3 hops over a small KB.

The KB stores every fact once (``subject|relation|object``); questions follow
edges in both directions, so each relation gets an inverse ``relation__inv``.
Two incomplete graphs keep a fixed random half (seed 0):

* ``half``: half of the facts, both directions of a fact together;
* ``half_edges``: half of the directed edges, the two directions of a fact
  independently, as when a graph that stores both directions (Freebase) loses
  triples at random. A fact then survives in at least one direction 75% of
  the time.

EmbedKGQA's half-KB split, used by later papers, is described as half of the
triples; which of the two it corresponds to is not stated.
"""
from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .data import Question

INVERSE = "__inv"


def load_kb(path: str | Path) -> List[Tuple[str, str, str]]:
    facts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            if len(parts) == 3 and all(parts):
                facts.append(tuple(parts))
    return sorted(set(facts))


def half_kb(facts: Sequence[Tuple[str, str, str]], seed: int = 0) -> List[Tuple[str, str, str]]:
    rng = random.Random(seed)
    return sorted(f for f in facts if rng.random() < 0.5)


def half_edges(facts: Sequence[Tuple[str, str, str]], seed: int = 0) -> List[Tuple[str, str, str, bool]]:
    """Half of the directed edges: (subject, relation, object, forward?) for each kept direction."""
    rng = random.Random(seed)
    return [(s, r, o, forward) for s, r, o in facts for forward in (True, False) if rng.random() < 0.5]


def load_questions(path: str | Path) -> List[Question]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            text, answers = line.rstrip("\n").split("\t")
            topic = re.search(r"\[(.*?)\]", text).group(1)
            out.append(Question(text.replace("[", "").replace("]", ""), topic, set(answers.split("|"))))
    return out


def index(facts: Sequence[Tuple], entities: Sequence[str] = None):
    """Entity and relation tables (with inverses) and id triples. A fact (s, r, o)
    gives both directions; an edge (s, r, o, forward) gives only the one named."""
    if entities is None:
        entities = sorted({f[0] for f in facts} | {f[2] for f in facts})
    base = sorted({f[1] for f in facts})
    relations = base + [r + INVERSE for r in base]
    eid = {e: i for i, e in enumerate(entities)}
    rid = {r: i for i, r in enumerate(relations)}
    triples = []
    for f in facts:
        s, r, o = f[:3]
        if len(f) == 3 or f[3]:
            triples.append((eid[s], rid[r], eid[o]))
        if len(f) == 3 or not f[3]:
            triples.append((eid[o], rid[r + INVERSE], eid[s]))
    return list(entities), relations, np.asarray(triples, dtype=np.int64)


class ComplEx(torch.nn.Module):
    """ComplEx with the LibKGE layout (real half, then imaginary half of each row)."""

    def __init__(self, n_entities: int, n_relations: int, dim: int = 200, dropout: float = 0.2):
        super().__init__()
        self.E = torch.nn.Embedding(n_entities, dim)
        self.R = torch.nn.Embedding(n_relations, dim)
        torch.nn.init.normal_(self.E.weight, std=0.05)
        torch.nn.init.normal_(self.R.weight, std=0.05)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, heads: torch.Tensor, relations: torch.Tensor) -> torch.Tensor:
        h, r = self.dropout(self.E(heads)), self.R(relations)
        h_re, h_im = h.chunk(2, dim=1)
        r_re, r_im = r.chunk(2, dim=1)
        query = torch.cat([h_re * r_re - h_im * r_im, h_re * r_im + h_im * r_re], dim=1)
        return query @ self.E.weight.T


def train_complex(n_entities: int, n_relations: int, triples: np.ndarray, dim: int = 200, epochs: int = 30,
                  batch_size: int = 512, lr: float = 0.003, smoothing: float = 0.1, l2: float = 1e-6,
                  seed: int = 0, log=print) -> Tuple[torch.Tensor, torch.Tensor]:
    """1-N training with a softmax over all entities (the executor reads ComplEx
    through the same softmax); a query with several true tails spreads its target
    over them, smoothed towards uniform. Returns the entity and relation tables."""
    torch.manual_seed(seed)
    model = ComplEx(n_entities, n_relations, dim)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    targets: Dict[Tuple[int, int], List[int]] = {}
    for h, r, t in triples.tolist():
        targets.setdefault((h, r), []).append(t)
    queries = list(targets)
    rng = random.Random(seed)
    for epoch in range(epochs):
        rng.shuffle(queries)
        total = 0.0
        model.train()
        for start in range(0, len(queries), batch_size):
            batch = queries[start:start + batch_size]
            heads = torch.tensor([h for h, _ in batch])
            rels = torch.tensor([r for _, r in batch])
            labels = torch.zeros(len(batch), n_entities)
            for i, q in enumerate(batch):
                labels[i, targets[q]] = 1.0 / len(targets[q])
            labels = labels * (1 - smoothing) + smoothing / n_entities
            scores = model(heads, rels)
            loss = -(labels * F.log_softmax(scores, dim=1)).sum(1).mean()
            loss = loss + l2 * (model.E(heads).pow(2).sum() + model.R(rels).pow(2).sum()) / len(batch)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)
        log(f"epoch {epoch + 1}/{epochs}: loss {total / len(queries):.4f}")
    return model.E.weight.detach().clone(), model.R.weight.detach().clone()


def enumerate_paths_k(kg, head: int, hops: int = 3, max_neighbours: int = 32) -> List[Tuple[str, ...]]:
    """Every relation path of 1 to ``hops`` edges leaving ``head`` over observed edges,
    expanding at most ``max_neighbours`` entities per partial path."""
    names = kg.relations
    out: Set[Tuple[str, ...]] = set()
    frontier = {(): [head]}
    for _ in range(hops):
        nxt: Dict[Tuple[str, ...], List[int]] = {}
        for path, nodes in frontier.items():
            if len(nodes) > max_neighbours:
                step = len(nodes) / max_neighbours
                nodes = [nodes[int(i * step)] for i in range(max_neighbours)]
            for node in nodes:
                for r in kg.out_relations(node):
                    p = path + (names[r],)
                    nxt.setdefault(p, []).extend(t for t in kg.tails(node, r) if t != head)
        out.update(nxt)
        frontier = {p: sorted(set(v)) for p, v in nxt.items() if v}
    return sorted(out)


def verbalise(path: Sequence[str]) -> str:
    """MetaQA relation names in words, an inverse read as 'is ... of'."""
    words = []
    for r in path:
        if r.endswith(INVERSE):
            words.append("is " + r[:-len(INVERSE)].replace("_", " ") + " of")
        else:
            words.append(r.replace("_", " "))
    return " , then ".join(words)
