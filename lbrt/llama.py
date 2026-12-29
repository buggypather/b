"""A Llama-style model (Llama, and the many models built the same way) in plain NumPy.

Everything except the embedding table, the norms and `lm_head` is a LittleBit layer. Slow but simple: this
is the answer key the fast C version is checked against. Works on one token or a whole prompt at a time,
with a key/value cache so a reply can be generated one token at a time.
"""
from __future__ import annotations
import numpy as np
from .layer import LittleBitLayer


class Dense:
    """An ordinary (unquantized) linear layer: y = x @ W^T + b."""
    def __init__(self, weight: np.ndarray, bias: np.ndarray | None = None):
        self.w = np.asarray(weight, dtype=np.float32)
        self.b = None if bias is None else np.asarray(bias, dtype=np.float32)

    def __call__(self, x):
        y = x @ self.w.T
        return y if self.b is None else y + self.b


def load_linear(state: dict, prefix: str, fast: bool = False):
    """prefix like 'model.layers.0.mlp.up_proj.' -> LittleBitLayer if packed, else Dense."""
    bias = state.get(prefix + "bias")
    bias = None if bias is None else np.asarray(bias, dtype=np.float32)
    if prefix + "U_packed" in state:
        return LittleBitLayer.from_state(state, prefix, bias, fast=fast)
    return Dense(state[prefix + "weight"], bias)


def rms_norm(x, w, eps):
    x = x.astype(np.float32)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope_inv_freq(head_dim, theta, scaling=None):
    """The rotation speed of each pair of dimensions. `scaling` is the config's rope_scaling (or rope_parameters) dict.

    Supported: none/"default", "linear" (positions squeezed by `factor`), and "llama3" (Llama 3.1+: slow the low
    frequencies by `factor`, keep the high ones, blend in between). Written to match Hugging Face's formulas.
    """
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    kind = (scaling or {}).get("rope_type", (scaling or {}).get("type"))
    if kind in (None, "default"):
        return inv
    factor = float(scaling["factor"])
    if kind == "linear":
        return inv / factor
    if kind == "llama3":
        low, high = float(scaling["low_freq_factor"]), float(scaling["high_freq_factor"])
        old = float(scaling["original_max_position_embeddings"])
        wavelen = 2 * np.pi / inv
        scaled = np.where(wavelen > old / low, inv / factor, inv)
        smooth = (old / wavelen - low) / (high - low)
        blended = (1 - smooth) * scaled / factor + smooth * scaled
        medium = ~(wavelen < old / high) & ~(wavelen > old / low)
        return np.where(medium, blended, scaled).astype(np.float32)
    raise NotImplementedError(f"rope scaling type {kind!r} is not supported (supported: default, linear, llama3)")


def rope_tables(head_dim, positions, theta, scaling=None):
    inv = rope_inv_freq(head_dim, theta, scaling)
    f = positions[:, None].astype(np.float32) * inv[None, :]
    emb = np.concatenate([f, f], axis=-1)
    return np.cos(emb), np.sin(emb)


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


class LlamaModel:
    def __init__(self, config: dict, state: dict, fast: bool = False):
        c = config
        # newer transformers write rope_parameters (with rope_theta inside); older ones write rope_scaling + rope_theta
        self.rope = c.get("rope_scaling") or c.get("rope_parameters") or {}
        rope_inv_freq(2, 10000.0, self.rope)                     # fail now, not on the first token, if unsupported
        self.n_layers = c["num_hidden_layers"]
        self.n_heads = c["num_attention_heads"]
        self.n_kv = c.get("num_key_value_heads", self.n_heads)
        self.hidden = c["hidden_size"]
        self.head_dim = c.get("head_dim") or self.hidden // self.n_heads
        self.eps = c.get("rms_norm_eps", 1e-5)
        self.theta = c.get("rope_theta", self.rope.get("rope_theta", 10000.0))
        f32 = lambda k: np.asarray(state[k], dtype=np.float32)
        self.embed = f32("model.embed_tokens.weight")
        self.norm = f32("model.norm.weight")
        head = state.get("lm_head.weight")
        self.lm_head = self.embed if head is None else np.asarray(head, dtype=np.float32)   # tied weights
        self.layers = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            self.layers.append({
                "in_norm": f32(p + "input_layernorm.weight"),
                "post_norm": f32(p + "post_attention_layernorm.weight"),
                **{n: load_linear(state, p + f"self_attn.{n}.", fast) for n in ("q_proj", "k_proj", "v_proj", "o_proj")},
                **{n: load_linear(state, p + f"mlp.{n}.", fast) for n in ("gate_proj", "up_proj", "down_proj")},
            })

    def new_cache(self):
        return [None] * self.n_layers

    def forward(self, ids, cache=None):
        """ids: list/array of token ids (the new ones). Returns logits (len(ids), vocab). Updates `cache` in place."""
        ids = np.asarray(ids)
        cache = self.new_cache() if cache is None else cache
        past = 0 if cache[0] is None else cache[0][0].shape[0]
        n = len(ids)
        x = self.embed[ids]
        cos, sin = rope_tables(self.head_dim, np.arange(past, past + n), self.theta, self.rope)
        for li, L in enumerate(self.layers):
            h = rms_norm(x, L["in_norm"], self.eps)
            q = L["q_proj"](h).reshape(n, self.n_heads, self.head_dim)
            k = L["k_proj"](h).reshape(n, self.n_kv, self.head_dim)
            v = L["v_proj"](h).reshape(n, self.n_kv, self.head_dim)
            c, s = cos[:, None, :], sin[:, None, :]
            q = q * c + rotate_half(q) * s
            k = k * c + rotate_half(k) * s
            if cache[li] is not None:
                k = np.concatenate([cache[li][0], k], axis=0)
                v = np.concatenate([cache[li][1], v], axis=0)
            cache[li] = (k, v)
            rep = self.n_heads // self.n_kv
            kk, vv = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)          # (T, heads, d)
            scores = np.einsum("nhd,thd->hnt", q, kk) / np.sqrt(self.head_dim)
            T = kk.shape[0]
            mask = np.arange(T)[None, :] > (np.arange(n)[:, None] + past)          # a token cannot see later ones
            scores = np.where(mask[None], -np.inf, scores)
            scores = scores - scores.max(-1, keepdims=True)
            w = np.exp(scores)
            w /= w.sum(-1, keepdims=True)
            att = np.einsum("hnt,thd->nhd", w, vv).reshape(n, self.n_heads * self.head_dim)
            x = x + L["o_proj"](att)
            h = rms_norm(x, L["post_norm"], self.eps)
            x = x + L["down_proj"](silu(L["gate_proj"](h)) * L["up_proj"](h))
        return rms_norm(x, self.norm, self.eps) @ self.lm_head.T
