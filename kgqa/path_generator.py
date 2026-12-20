"""BART sequence-to-sequence model mapping a question to relation paths."""
from __future__ import annotations

import random
from typing import Callable, List, Optional, Sequence, Set, Tuple

import torch

from .data import ScoredPath, normalise
from .kg import default_device


class PathGenerator:
    def __init__(self, model: str = "facebook/bart-base", device: Optional[str] = None):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.device = device or default_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model).to(self.device)

    def fit(self, pairs: Sequence[Tuple[str, Sequence[str]]], epochs: int = 10,
            batch_size: int = 16, lr: float = 5e-5, seed: int = 0,
            log: Callable[[str], None] = print) -> None:
        """Fine-tune on (question, relation path) pairs with a linear decay schedule."""
        torch.manual_seed(seed)
        rng, pairs = random.Random(seed), list(pairs)
        steps = epochs * ((len(pairs) + batch_size - 1) // batch_size)
        optimiser = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: max(0.0, 1 - s / steps))
        self.model.train()
        for epoch in range(epochs):
            rng.shuffle(pairs)
            total = 0.0
            for i in range(0, len(pairs), batch_size):
                batch = pairs[i:i + batch_size]
                # few distinct shapes: avoids repeated kernel compilation on Apple GPUs
                inputs = self.tokenizer([normalise(q) for q, _ in batch], padding=True,
                                        truncation=True, max_length=64, pad_to_multiple_of=32, return_tensors="pt")
                labels = self.tokenizer([" ".join(p) for _, p in batch], padding=True,
                                        truncation=True, max_length=96, pad_to_multiple_of=48, return_tensors="pt").input_ids
                labels[labels == self.tokenizer.pad_token_id] = -100
                loss = self.model(**inputs.to(self.device), labels=labels.to(self.device)).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimiser.step()
                schedule.step()
                optimiser.zero_grad()
                total += loss.item() * len(batch)
            log(f"epoch {epoch + 1}/{epochs} loss {total / len(pairs):.4f}")

    @torch.no_grad()
    def predict(self, questions: Sequence[str], valid_relations: Set[str], beams: int = 10,
                keep: int = 3, batch_size: int = 32) -> List[List[ScoredPath]]:
        """Best ``keep`` distinct paths made of known relations, scores summing to 1."""
        # decoding grows the sequence each step, which Apple GPUs handle slowly
        device = "cpu" if self.device == "mps" else self.device
        self.model.eval().to(device)
        results: List[List[ScoredPath]] = []
        for i in range(0, len(questions), batch_size):
            batch = self.tokenizer([normalise(q) for q in questions[i:i + batch_size]], padding=True,
                                   truncation=True, max_length=64, return_tensors="pt").to(device)
            out = self.model.generate(**batch, num_beams=beams, num_return_sequences=beams,
                                      max_new_tokens=96, no_repeat_ngram_size=0, early_stopping=True,
                                      return_dict_in_generate=True, output_scores=True)
            texts = self.tokenizer.batch_decode(out.sequences, skip_special_tokens=True)
            scores = out.sequences_scores.cpu()
            for j in range(0, len(texts), beams):
                found = {}
                for text, score in zip(texts[j:j + beams], scores[j:j + beams].tolist()):
                    path = tuple(text.split())
                    if path and all(r in valid_relations for r in path):
                        found.setdefault(path, score)
                top = sorted(found.items(), key=lambda x: -x[1])[:keep]
                weights = torch.softmax(torch.tensor([s for _, s in top]), dim=0).tolist() if top else []
                results.append([ScoredPath(p, w) for (p, _), w in zip(top, weights)])
        self.model.to(self.device)
        return results

    def save(self, path: str) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
