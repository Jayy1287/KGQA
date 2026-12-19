"""Cross-attention relation selector: question (Q) over 1-hop relations (K, V)."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class RelationSelector(nn.Module):
    """Score a question's candidate relations.

    The question attends over the candidates, and the attended vector is compared
    with each candidate. Returns logits for cross-entropy against the gold relation.
    """

    def __init__(self, question_dim: int, relation_dim: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.q = nn.Linear(question_dim, hidden)
        self.k = nn.Linear(relation_dim, hidden)
        self.v = nn.Linear(relation_dim, hidden)
        self.dropout = nn.Dropout(dropout)
        self.scale = hidden ** 0.5

    def forward(self, question: Tensor, relations: Tensor, mask: Tensor) -> Tensor:
        """question: (B, Dq); relations: (B, N, Dr); mask: (B, N), True where valid."""
        q = self.q(self.dropout(question)).unsqueeze(1)
        k, v = self.k(self.dropout(relations)), self.v(relations)
        attention = (q @ k.transpose(1, 2)) / self.scale
        attention = attention.masked_fill(~mask.unsqueeze(1), float("-inf"))
        attended = torch.softmax(attention, dim=-1) @ v
        logits = ((attended + q) @ k.transpose(1, 2)).squeeze(1) / self.scale
        return logits.masked_fill(~mask, float("-inf"))
