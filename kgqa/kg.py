"""Knowledge graph storage and ComplEx link prediction."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch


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
        triples: Sequence[Tuple[int, int, int]],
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
        # lookups are small and irregular: a CPU beats an Apple GPU here
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.E = entity_emb.to(self.device)
        self.R = relation_emb.to(self.device)
        # triples sorted by (head, relation, tail): compact, and lookups are binary searches
        table = np.asarray(triples, dtype=np.int64).reshape(-1, 3)
        table = table[np.lexsort((table[:, 2], table[:, 1], table[:, 0]))]
        self._keys = table[:, 0] * len(self.relations) + table[:, 1]
        self._objects = table[:, 2].astype(np.int32)

    @classmethod
    def load(cls, path: str | Path, device: Optional[str] = None) -> "KnowledgeGraph":
        """Load the artifact written by ``scripts/prepare_data.py``."""
        # memory-mapped: the embedding tables stay in the (reclaimable) file cache
        d = torch.load(path, weights_only=True, mmap=True)
        return cls(d["entities"], d["relations"], d["triples"].numpy(), d["E"], d["R"], device)

    def tails(self, head: int, relation: int) -> List[int]:
        """Distinct observed tails of (head, relation), by entity id."""
        key = head * len(self.relations) + relation
        start, stop = np.searchsorted(self._keys, [key, key + 1])
        return np.unique(self._objects[start:stop]).tolist()

    def out_relations(self, head: int) -> List[int]:
        """Ids of the relations leaving ``head`` (its 1-hop relations)."""
        n = len(self.relations)
        start, stop = np.searchsorted(self._keys, [head * n, (head + 1) * n])
        return (np.unique(self._keys[start:stop]) - head * n).tolist()

    @torch.no_grad()
    def tail_probabilities(self, heads: Sequence[int], relations: Sequence[int]) -> torch.Tensor:
        """Softmax over every entity of the ComplEx score of (h, r, ?)."""
        h = self.E[torch.as_tensor(heads, device=self.device)]
        r = self.R[torch.as_tensor(relations, device=self.device)]
        h_re, h_im = h.chunk(2, dim=1)
        r_re, r_im = r.chunk(2, dim=1)
        query = torch.cat([h_re * r_re - h_im * r_im, h_re * r_im + h_im * r_re], dim=1)
        return torch.softmax(query @ self.E.T, dim=1)
