"""Read a checkpoint folder (config.json + model.safetensors, or shards) with no PyTorch.

A .safetensors file is: 8 bytes (header length), a JSON header saying where each tensor is, then the raw data.
NumPy has no bfloat16, so those tensors are widened to float32 (bfloat16 is the top half of a float32).
"""
from __future__ import annotations
import json
import struct
from pathlib import Path
import numpy as np

_DTYPES = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
           "U8": np.uint8, "BOOL": np.bool_, "F64": np.float64}


def read_safetensors(path) -> dict[str, np.ndarray]:
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    (n,) = struct.unpack("<Q", raw[:8].tobytes())
    header = json.loads(raw[8:8 + n].tobytes())
    base = 8 + n
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        buf = raw[base + a:base + b]
        shape = tuple(info["shape"])
        if info["dtype"] == "BF16":
            u16 = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
            arr = u16.view(np.float32)
        elif info["dtype"] in _DTYPES:
            arr = np.frombuffer(buf, dtype=_DTYPES[info["dtype"]])
        else:
            raise NotImplementedError(f"tensor type {info['dtype']} in {path}")
        out[name] = arr.reshape(shape)
    return out


def load_state(folder) -> dict[str, np.ndarray]:
    folder = Path(folder)
    index = folder / "model.safetensors.index.json"
    files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    state = {}
    for f in files:
        state.update(read_safetensors(folder / f))
    return state


def load_config(folder) -> dict:
    return json.loads((Path(folder) / "config.json").read_text())


def load_model(folder, fast: bool = False):
    """Folder -> LlamaModel. fast=True uses the C kernel and keeps the +-1 matrices packed."""
    from .llama import LlamaModel
    return LlamaModel(load_config(folder), load_state(folder), fast=fast)
