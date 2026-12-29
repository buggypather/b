"""Turn a model into text: feed the prompt in one go, then one new token at a time using the key/value cache."""
from __future__ import annotations
from typing import Iterable, Iterator
from .sampling import Sampler


def generate_ids(model, prompt_ids: list[int], max_new: int = 64, sampler: Sampler | None = None,
                 eos_ids: Iterable[int] = (), max_context: int | None = None) -> Iterator[int]:
    """Yield new token ids until max_new, an end-of-text id, or the context is full."""
    if not len(prompt_ids):
        raise ValueError("the prompt must have at least one token")
    sampler = sampler or Sampler(0.0)
    eos = set(eos_ids)
    cache = model.new_cache()
    logits = model.forward(prompt_ids, cache)[-1]
    used = len(prompt_ids)
    for _ in range(max_new):
        if max_context is not None and used >= max_context:
            return
        nxt = sampler(logits)
        if nxt in eos:
            return
        yield nxt
        used += 1
        logits = model.forward([nxt], cache)[-1]


def stream_text(tokenizer, ids: Iterator[int]) -> Iterator[str]:
    """Yield pieces of text as ids arrive. Decodes the whole reply each time and prints only what is new,
    holding back a trailing U+FFFD because a character may be split across tokens."""
    got: list[int] = []
    shown = 0
    for t in ids:
        got.append(t)
        text = tokenizer.decode(got)
        if text.endswith("\ufffd"):
            continue
        if len(text) > shown:
            yield text[shown:]
            shown = len(text)
    text = tokenizer.decode(got)
    if len(text) > shown:
        yield text[shown:]
