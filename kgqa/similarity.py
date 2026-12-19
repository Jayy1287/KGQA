"""Sentence embeddings from a pre-trained BERT encoder."""
from __future__ import annotations

from typing import Dict, Iterable, Sequence

import torch

from .kg import default_device


def verbalise(path: Sequence[str]) -> str:
    """'people.person.place_of_birth' -> 'people person place of birth'"""
    return " ".join(path).replace(".", " ").replace("_", " ")


class BertEncoder:
    """Mean-pooled, L2-normalised BERT embeddings, so a dot product is cosine similarity."""

    def __init__(self, model: str = "bert-base-uncased", device: str | None = None):
        from transformers import AutoModel, AutoTokenizer

        self.device = device or default_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).to(self.device).eval()

    @torch.no_grad()
    def encode(self, texts: Iterable[str], batch_size: int = 128) -> Dict[str, torch.Tensor]:
        texts = sorted(set(texts))
        out = {}
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            batch = self.tokenizer(chunk, padding=True, truncation=True, return_tensors="pt").to(self.device)
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            out.update(zip(chunk, torch.nn.functional.normalize(pooled, dim=1).cpu()))
        return out
