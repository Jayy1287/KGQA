"""Cross-encoder that scores a (question, relation path) pair."""
from __future__ import annotations

import random
from typing import Callable, List, Optional, Sequence, Tuple

import torch

from .data import normalise
from .similarity import verbalise

Path = Tuple[str, ...]


class PathReranker:
    """A small cross-encoder trained with a listwise loss: for each question, one gold
    path is scored against sampled negatives and the softmax over them is trained to
    pick the gold one."""

    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str = "cpu",
                 max_length: int = 64, verbaliser: Callable[[Path], str] = verbalise):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device, self.max_length, self.verbalise = device, max_length, verbaliser
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model, num_labels=1).to(device)

    def _logits(self, question: str, paths: Sequence[Path]) -> torch.Tensor:
        batch = self.tokenizer([normalise(question)] * len(paths), [self.verbalise(p) for p in paths],
                               padding=True, truncation=True, max_length=self.max_length,
                               return_tensors="pt").to(self.device)
        return self.model(**batch).logits.squeeze(-1)

    def fit(self, groups: Sequence[Tuple[str, Sequence[Path], Sequence[Path]]], epochs: int = 2,
            negatives: int = 15, questions_per_step: int = 8, lr: float = 3e-5, seed: int = 0,
            log: Callable[[str], None] = print) -> None:
        """``groups`` holds (question, gold paths, negative paths) or, to mix in hard
        negatives, (question, gold paths, negative paths, hard negative paths): then up
        to half of each sample is drawn from the hard ones."""
        rng = random.Random(seed)
        torch.manual_seed(seed)
        groups = [g for g in groups if g[1] and g[2]]
        steps = epochs * ((len(groups) + questions_per_step - 1) // questions_per_step)
        optimiser = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        warmup = max(1, steps // 10)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimiser, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, 1 - s / steps))
        self.model.train()
        step = 0
        for epoch in range(epochs):
            order = list(range(len(groups)))
            rng.shuffle(order)
            total = 0.0
            for i in range(0, len(order), questions_per_step):
                loss = torch.zeros((), device=self.device)
                chunk = order[i:i + questions_per_step]
                for j in chunk:
                    question, gold, negs, *hard = groups[j]
                    hard = [h for h in (hard[0] if hard else []) if h not in gold]
                    sample = rng.sample(hard, min(negatives // 2, len(hard)))
                    chosen = set(sample)
                    rest = [n for n in negs if n not in chosen]
                    sample += rng.sample(rest, min(negatives - len(sample), len(rest)))
                    logits = self._logits(question, [rng.choice(list(gold))] + sample)
                    loss = loss + torch.nn.functional.cross_entropy(logits.unsqueeze(0),
                                                                    torch.zeros(1, dtype=torch.long, device=self.device))
                (loss / len(chunk)).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimiser.step()
                schedule.step()
                optimiser.zero_grad()
                total += loss.item()
                step += 1
                if step % 50 == 0:
                    log(f"epoch {epoch + 1} step {step}/{steps} loss {total / (i + len(chunk)):.4f}")
            log(f"epoch {epoch + 1}/{epochs} loss {total / len(order):.4f}")

    @torch.no_grad()
    def score(self, question: str, paths: Sequence[Path], batch_size: int = 256) -> List[float]:
        self.model.eval()
        out: List[float] = []
        for i in range(0, len(paths), batch_size):
            out.extend(self._logits(question, paths[i:i + batch_size]).float().cpu().tolist())
        return out

    def save(self, path: str) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
