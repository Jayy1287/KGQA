"""Knowledge graph storage and ComplEx link prediction."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

Triple = Tuple[str, str, str]


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class KnowledgeGraph:
    """Observed triples plus ComplEx embeddings for scoring unobserved ones.

    Embeddings store the real part in the first half of each row and the
    imaginary part in the second half (the LibKGE layout).
    """

    def __init__(
        self,
        entities: Sequence[str],
        relations: Sequence[str],
        triples: Iterable[Tuple[int, int, int]],
        entity_emb: torch.Tensor,
        relation_emb: torch.Tensor,
        device: Optional[str] = None,
    ):
        if len(entities) != entity_emb.shape[0] or len(relations) != relation_emb.shape[0]:
            raise ValueError("embedding tables must have one row per entity / relation")
        self.entities = list(entities)
        self.relations = list(relations)
        self.entity_id = {e: i for i, e in enumerate(self.entities)}
        self.relation_id = {r: i for i, r in enumerate(self.relations)}
        self.device = device or default_device()
        self.E = entity_emb.to(self.device)
        self.R = relation_emb.to(self.device)
        self._tails: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        self._out_relations: Dict[int, set] = defaultdict(set)
        for h, r, t in triples:
            self._tails[(h, r)].append(t)
            self._out_relations[h].add(r)

    @classmethod
    def load(cls, path: str | Path, device: Optional[str] = None) -> "KnowledgeGraph":
        """Load the artifact written by ``scripts/prepare_data.py``."""
        d = torch.load(path, weights_only=True)
        return cls(d["entities"], d["relations"], d["triples"].tolist(), d["E"], d["R"], device)

    def tails(self, head: int, relation: int) -> List[int]:
        return self._tails.get((head, relation), [])

    def out_relations(self, head: int) -> List[int]:
        """Ids of the relations leaving ``head`` (its 1-hop relations)."""
        return sorted(self._out_relations.get(head, ()))

    @torch.no_grad()
    def tail_probabilities(self, heads: Sequence[int], relations: Sequence[int]) -> torch.Tensor:
        """Softmax over every entity of the ComplEx score of (h, r, ?)."""
        h = self.E[torch.as_tensor(heads, device=self.device)]
        r = self.R[torch.as_tensor(relations, device=self.device)]
        h_re, h_im = h.chunk(2, dim=1)
        r_re, r_im = r.chunk(2, dim=1)
        query = torch.cat([h_re * r_re - h_im * r_im, h_re * r_im + h_im * r_re], dim=1)
        return torch.softmax(query @ self.E.T, dim=1)
