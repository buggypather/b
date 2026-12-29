"""One LittleBit linear layer, in plain NumPy (the reference version: simple, not fast).

A layer replaces a weight matrix W (out x in) by  W ~= diag(u1) U diag(u2 * v1) V diag(v2)
where U (out x s) and V (s x in) hold only +1 and -1, and u1, u2, v1, v2 are small scale vectors.
With the "residual" option there is a second such set (suffix _R) whose result is added.
So y = W x is worked out right to left:  x * v2  ->  V  ->  * (v1 * u2)  ->  U  ->  * u1.
"""
from dataclasses import dataclass
import numpy as np
from .bits import unpack_pm1
from . import fast as _fast


@dataclass
class _Path:
    V: np.ndarray    # (s, in)  +-1
    U: np.ndarray    # (out, s) +-1
    v2: np.ndarray   # (in,)
    v1u2: np.ndarray  # (s,)    v1 * u2, which is how they are always used
    u1: np.ndarray   # (out,)

    def apply(self, x: np.ndarray) -> np.ndarray:
        h = (x * self.v2) @ self.V.T
        h = h * self.v1u2
        return (h @ self.U.T) * self.u1


@dataclass
class _FastPath:
    """Same maths as _Path, but the +-1 matrices stay packed (32 to a word) and the C kernel multiplies by them.
    About 32 times less memory than float32 matrices, and no multiplications in the big products."""
    Vp: np.ndarray   # (s, words(in)) uint32
    Up: np.ndarray   # (out, words(s)) uint32
    in_features: int
    split: int
    v2: np.ndarray
    v1u2: np.ndarray
    u1: np.ndarray

    def apply(self, x: np.ndarray) -> np.ndarray:
        h = _fast.pm1_matmat(self.Vp, self.in_features, x * self.v2)
        h *= self.v1u2
        return _fast.pm1_matmat(self.Up, self.split, h) * self.u1


class LittleBitLayer:
    def __init__(self, paths: list, bias: np.ndarray | None = None):
        self.paths = paths
        self.bias = bias
        p = paths[0]
        if isinstance(p, _FastPath):
            self.in_features, self.out_features = p.in_features, p.Up.shape[0]
        else:
            self.in_features, self.out_features = p.V.shape[1], p.U.shape[0]

    @classmethod
    def from_state(cls, state: dict, prefix: str = "", bias: np.ndarray | None = None, fast: bool = False) -> "LittleBitLayer":
        """Build from a checkpoint's tensors (as NumPy arrays), where `prefix` is e.g. 'model.layers.0.self_attn.q_proj.'.

        Expected keys, per path (suffix '' and, if present, '_R'):
          U{sfx}_packed, U{sfx}_shape, V{sfx}_packed, V{sfx}_shape, u1{sfx}, u2{sfx}, v1{sfx}, v2{sfx}

        fast=True keeps the matrices packed and uses the C kernel (raises if it cannot be built).
        """
        if fast and not _fast.available():
            raise RuntimeError("fast=True but the C kernel is not available: " + _fast.why_not())
        paths = []
        for sfx in ("", "_R"):
            if prefix + f"U{sfx}_packed" not in state:
                continue
            get = lambda k: np.asarray(state[prefix + k])
            vshape = tuple(int(i) for i in get(f"V{sfx}_shape"))
            ushape = tuple(int(i) for i in get(f"U{sfx}_shape"))
            f = lambda k: get(k).astype(np.float32).reshape(-1)
            if fast:
                paths.append(_FastPath(np.ascontiguousarray(get(f"V{sfx}_packed")).view(np.uint32),
                                       np.ascontiguousarray(get(f"U{sfx}_packed")).view(np.uint32),
                                       vshape[1], vshape[0], f(f"v2{sfx}"), f(f"v1{sfx}") * f(f"u2{sfx}"), f(f"u1{sfx}")))
                continue
            V = unpack_pm1(get(f"V{sfx}_packed"), vshape)
            U = unpack_pm1(get(f"U{sfx}_packed"), ushape)
            paths.append(_Path(V, U, f(f"v2{sfx}"), f(f"v1{sfx}") * f(f"u2{sfx}"), f(f"u1{sfx}")))
        if not paths:
            raise KeyError(f"no LittleBit weights under prefix {prefix!r}")
        return cls(paths, bias)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        y = self.paths[0].apply(x)
        for p in self.paths[1:]:
            y = y + p.apply(x)
        return y if self.bias is None else y + self.bias
