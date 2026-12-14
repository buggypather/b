"""The packed weight format LittleBit checkpoints use.

A matrix of +1 and -1 is stored 32 entries to one 32-bit word, row by row. Inside a word the first
entry is the lowest bit. -1 is stored as bit 1 and +1 as bit 0. A row whose length is not a multiple
of 32 is padded with +1 (bit 0). This mirrors `quantization/utils/binary_packer.py` in Samsung's
LittleBit repo.
"""
import numpy as np


def words_per_row(n_cols: int) -> int:
    return (n_cols + 31) // 32


def pack_pm1(m: np.ndarray) -> np.ndarray:
    """(rows, cols) matrix of +-1 -> (rows, words) int32."""
    m = np.asarray(m)
    if not np.isin(m, (-1, 1)).all():
        raise ValueError("matrix must contain only -1 and +1")
    rows, cols = m.shape
    w = words_per_row(cols)
    bits = np.zeros((rows, w * 32), dtype=np.uint32)
    bits[:, :cols] = (m < 0)
    bits = bits.reshape(rows, w, 32)
    weights = (np.uint32(1) << np.arange(32, dtype=np.uint32))
    packed = (bits * weights).sum(axis=2, dtype=np.uint64).astype(np.uint32)
    return packed.view(np.int32)


def unpack_pm1(packed: np.ndarray, shape: tuple[int, int], dtype=np.float32) -> np.ndarray:
    """(rows, words) int32 -> (rows, cols) matrix of +-1 as `dtype`."""
    rows, cols = shape
    packed = np.ascontiguousarray(packed).view(np.uint32)
    if packed.shape != (rows, words_per_row(cols)):
        raise ValueError(f"packed shape {packed.shape} does not match {shape}")
    shifts = np.arange(32, dtype=np.uint32)
    bits = (packed[:, :, None] >> shifts) & 1
    bits = bits.reshape(rows, -1)[:, :cols]
    return (1 - 2 * bits.astype(np.int8)).astype(dtype)
