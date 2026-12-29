"""Pick the next token from a row of logits: greedy, or temperature / top-k / top-p sampling."""
from __future__ import annotations
import numpy as np


def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


class Sampler:
    """temperature 0 means always take the most likely token. `seed` makes a run repeatable."""
    def __init__(self, temperature: float = 0.8, top_k: int = 0, top_p: float = 1.0, seed: int | None = None):
        if temperature < 0 or not 0 < top_p <= 1 or top_k < 0:
            raise ValueError("need temperature >= 0, 0 < top_p <= 1, top_k >= 0")
        self.temperature, self.top_k, self.top_p = temperature, top_k, top_p
        self.rng = np.random.default_rng(seed)

    def __call__(self, logits) -> int:
        logits = np.asarray(logits, dtype=np.float64)
        if self.temperature == 0:
            return int(np.argmax(logits))
        logits = logits / self.temperature
        if self.top_k and self.top_k < logits.size:
            cut = np.partition(logits, -self.top_k)[-self.top_k]
            logits = np.where(logits < cut, -np.inf, logits)
        p = softmax(logits)
        if self.top_p < 1.0:
            order = np.argsort(-p)
            keep = np.cumsum(p[order]) - p[order] < self.top_p      # keep tokens until the mass reaches top_p
            drop = order[~keep]
            p[drop] = 0.0
            p /= p.sum()
        return int(self.rng.choice(p.size, p=p))
