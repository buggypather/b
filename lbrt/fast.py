"""Load the C kernel (built on first use with the system C compiler) and call it from NumPy.

If there is no compiler, or LBRT_NO_C=1, `available()` is False and everything runs in the NumPy reference code.
The built library is cached in ~/.cache/lbrt, named by a hash of the source and the compiler flags.
"""
from __future__ import annotations
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

_SRC = Path(__file__).with_name("_kernel.c")
_lib = None
_tried = False
_error = ""


def _build() -> ctypes.CDLL:
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("no C compiler found (set CC, or install gcc or clang)")
    ext = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    cache = Path(os.environ.get("LBRT_CACHE", Path.home() / ".cache" / "lbrt"))
    cache.mkdir(parents=True, exist_ok=True)
    base = ["-O3", "-ffast-math", "-shared", "-fPIC"]
    arch = [] if os.environ.get("LBRT_PORTABLE") else ["-march=native"]
    gb = os.environ.get("LBRT_TABLE_BITS", "8")          # 8 or 4: see _kernel.c
    if gb not in ("4", "8"):
        raise RuntimeError("LBRT_TABLE_BITS must be 4 or 8")
    base.append(f"-DLB_GB={gb}")
    last = ""
    for extra in (arch + ["-fopenmp"], arch, ["-fopenmp"], []):      # take the best flags this compiler accepts
        flags = base + extra
        key = hashlib.sha256(_SRC.read_bytes() + cc.encode() + " ".join(flags).encode()).hexdigest()[:16]
        out = cache / f"kernel-{key}{ext}"
        if not out.exists():
            tmp = Path(tempfile.mkdtemp(dir=cache)) / out.name
            r = subprocess.run([cc, *flags, "-o", str(tmp), str(_SRC)], capture_output=True, text=True)
            if r.returncode:
                last = r.stderr.strip()[-300:]
                continue
            os.replace(tmp, out)
        try:
            return ctypes.CDLL(str(out))
        except OSError as e:
            last = str(e)
    raise RuntimeError("could not build the C kernel: " + last)


def _load():
    global _lib, _tried, _error
    if not _tried:
        _tried = True
        if os.environ.get("LBRT_NO_C"):
            _error = "disabled by LBRT_NO_C"
        else:
            try:
                lib = _build()
                lib.lb_pm1_matmat.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                              ctypes.c_int, ctypes.c_void_p]
                lib.lb_pm1_matmat.restype = ctypes.c_int
                _lib = lib
            except Exception as e:                      # no compiler, bad flags, ...: fall back to NumPy
                _error = str(e)
    return _lib


def available() -> bool:
    return _load() is not None


def why_not() -> str:
    _load()
    return _error


def pm1_matmat(packed: np.ndarray, cols: int, x: np.ndarray) -> np.ndarray:
    """packed: (rows, words) int32/uint32 of +-1 bits. x: (n, cols) float32. Returns (n, rows) float32 = x @ M^T."""
    lib = _load()
    if lib is None:
        raise RuntimeError("C kernel not available: " + _error)
    packed = np.ascontiguousarray(packed).view(np.uint32)
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, words = packed.shape
    n = x.shape[0]
    if x.shape[1] != cols or words != (cols + 31) // 32:
        raise ValueError("shape mismatch between the packed matrix and the input")
    y = np.empty((n, rows), dtype=np.float32)
    if lib.lb_pm1_matmat(packed.ctypes.data, rows, cols, x.ctypes.data, n, y.ctypes.data):
        raise MemoryError("the C kernel could not allocate its lookup tables")
    return y
