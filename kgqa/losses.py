"""Losses for aligning the path-prediction and Text2SPARQL branches."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def contrastive_loss(a: Tensor, b: Tensor, similar: Tensor, margin: float = 1.0) -> Tensor:
    """0.5 * (y * D^2 + (1 - y) * max(0, m - D)^2), with D the Euclidean distance."""
    distance = F.pairwise_distance(a, b)
    y = similar.to(distance.dtype)
    return 0.5 * (y * distance.pow(2) + (1 - y) * F.relu(margin - distance).pow(2)).mean()


def triplet_loss(preferred: Tensor, other: Tensor, reference: Tensor, margin: float = 1.0) -> Tensor:
    """max(0, ||f1 - g|| - ||f2 - g|| + margin), averaged over the batch.

    Pulls the preferred model's output closer to the reference than the other's.
    """
    return F.relu(
        F.pairwise_distance(preferred, reference)
        - F.pairwise_distance(other, reference)
        + margin
    ).mean()
