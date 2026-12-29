"""python -m lbrt chat FOLDER   (FOLDER has config.json, model.safetensors and tokenizer.json)"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from . import fast
from .checkpoint import load_config, load_model
from .generate import generate_ids, stream_text
from .sampling import Sampler


def load_tokenizer(folder):
    try:
        from tokenizers import Tokenizer      # Hugging Face's Rust tokenizer; needs no PyTorch
    except ImportError:
        sys.exit("This command needs the tokenizers package: pip install tokenizers")
    path = Path(folder) / "tokenizer.json"
    if not path.exists():
        sys.exit(f"No tokenizer.json in {folder}")
    return Tokenizer.from_file(str(path))


class HFTokenizer:
    """Wraps tokenizers.Tokenizer: text -> ids (with the model's start token), ids -> text."""
    def __init__(self, tok, config):
        # tokenizers 1.x splits loading from use: a loaded Tokenizer must be compile()d before it can encode.
        self.tok = tok.compile() if hasattr(tok, "compile") and not hasattr(tok, "encode") else tok
        self.bos = config.get("bos_token_id")
        eos = config.get("eos_token_id")
        self.eos = [eos] if isinstance(eos, int) else list(eos or [])

    def encode(self, text, add_bos=True):
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return ([self.bos] if add_bos and self.bos is not None else []) + ids

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=True)


def run(args):
    config = load_config(args.folder)
    tok = HFTokenizer(load_tokenizer(args.folder), config)
    use_fast = fast.available() and not args.no_fast
    if not use_fast:
        print("(using the slow NumPy version" + ("" if args.no_fast else ": " + fast.why_not()) + ")", file=sys.stderr)
    model = load_model(args.folder, fast=use_fast)
    sampler = Sampler(args.temperature, args.top_k, args.top_p, args.seed)
    limit = config.get("max_position_embeddings")

    def reply(prompt):
        ids = generate_ids(model, tok.encode(prompt), args.max_new, sampler, tok.eos, limit)
        for piece in stream_text(tok, ids):
            print(piece, end="", flush=True)
        print()

    if args.prompt is not None:
        reply(args.prompt)
        return
    print("Type a prompt and press Enter (empty line or Ctrl-D to quit). Each prompt starts fresh.")
    while True:
        try:
            line = input("> ")
        except EOFError:
            break
        if not line.strip():
            break
        reply(line)


def _cpu_lines():
    """A few facts from /proc (Linux and Android) that decide which build and settings to use."""
    out = {}
    try:
        text = Path("/proc/cpuinfo").read_text()
        feats = next((l.split(":", 1)[1].split() for l in text.splitlines() if l.startswith(("Features", "flags"))), [])
        out["cpu features"] = " ".join(f for f in feats if f in ("asimd", "neon", "asimddp", "fphp", "asimdhp", "sve", "avx2", "avx512f", "fma"))
        parts = sorted({l.split(":", 1)[1].strip() for l in text.splitlines() if l.startswith("CPU part")})
        if parts:
            out["cpu part"] = " ".join(parts) + "  (0xd03 = Cortex-A53, 0xd05 = A55, 0xd08 = A72, 0xd0a = A75)"
    except OSError:
        pass
    try:
        for l in Path("/proc/meminfo").read_text().splitlines():
            if l.startswith("MemTotal"):
                out["memory"] = f"{int(l.split()[1]) / 1048576:.1f} GB"
    except OSError:
        pass
    return out


def info(_args):
    import os
    import platform
    import shutil
    import struct
    rows = {"machine": platform.machine(), "python": f"{platform.python_version()}, {struct.calcsize('P') * 8}-bit",
            "kernel": platform.release(), "cores": os.cpu_count(),
            "C compiler": os.environ.get("CC") or shutil.which("cc") or shutil.which("clang") or shutil.which("gcc") or "NOT FOUND"}
    rows.update(_cpu_lines())
    abi = None
    if shutil.which("getprop"):
        import subprocess
        abi = subprocess.run(["getprop", "ro.product.cpu.abilist"], capture_output=True, text=True).stdout.strip()
        rows["android abis"] = abi
    ok = fast.available()
    rows["C kernel"] = "ready" if ok else "NOT available: " + fast.why_not()
    for k, v in rows.items():
        print(f"{k:14} {v}")
    if abi is not None and "arm64" not in abi:
        print("\nNote: this phone does not list arm64-v8a; Termux will be 32-bit. The code still works but NEON 64-bit tricks won't apply.")


def bench_one(_args):
    import time
    import numpy as np
    from .bits import pack_pm1
    rng = np.random.default_rng(0)
    rows = cols = _args.size
    M = np.where(rng.random((rows, cols)) < 0.5, -1, 1).astype(np.int8)
    P, F = pack_pm1(M), M.astype(np.float32)
    res = {}
    for n in (1, 16):
        x = rng.normal(size=(n, cols)).astype(np.float32)
        def t(f, k=5):
            f()
            s = time.perf_counter()
            for _ in range(k):
                f()
            return (time.perf_counter() - s) / k * 1000
        res[n] = (t(lambda: x @ F.T), t(lambda: fast.pm1_matmat(P, cols, x)) if fast.available() else float("nan"))
    print(f"{res[1][0]:.1f} {res[1][1]:.1f} {res[16][0]:.1f} {res[16][1]:.1f}")


def bench(args):
    import os
    import subprocess
    print(f"{args.size}x{args.size} matrix, milliseconds per product (lower is better)")
    print(f"{'':28}{'1 token':>16}{'16 tokens':>16}")
    base = None
    for gb in ("8", "4"):
        env = dict(os.environ, LBRT_TABLE_BITS=gb)
        r = subprocess.run([sys.executable, "-m", "lbrt", "bench-one", "--size", str(args.size)], env=env,
                           capture_output=True, text=True)
        if r.returncode:
            print(f"table bits {gb}: failed: {r.stderr.strip()[-200:]}")
            continue
        a1, c1, a16, c16 = map(float, r.stdout.split())
        if base is None:
            print(f"{'NumPy float32':28}{a1:>13.1f} ms{a16:>13.1f} ms")
            base = True
        print(f"{'C kernel, ' + gb + '-bit tables':28}{c1:>13.1f} ms{c16:>13.1f} ms")
    print("\nIf 4-bit tables are faster, run with LBRT_TABLE_BITS=4 (e.g. export it in ~/.bashrc).")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lbrt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chat", help="talk to a LittleBit checkpoint folder")
    c.add_argument("folder")
    c.add_argument("--prompt", help="answer this one prompt and exit")
    c.add_argument("--max-new", type=int, default=128)
    c.add_argument("--temperature", type=float, default=0.8, help="0 = always the most likely token")
    c.add_argument("--top-k", type=int, default=0)
    c.add_argument("--top-p", type=float, default=1.0)
    c.add_argument("--seed", type=int)
    c.add_argument("--no-fast", action="store_true", help="use the slow NumPy reference instead of the C kernel")
    c.set_defaults(func=run)
    i = sub.add_parser("info", help="show this machine's CPU, memory and whether the C kernel works")
    i.set_defaults(func=info)
    b = sub.add_parser("bench", help="time the C kernel against NumPy (8-bit and 4-bit tables)")
    b.add_argument("--size", type=int, default=2048)
    b.set_defaults(func=bench)
    b1 = sub.add_parser("bench-one")
    b1.add_argument("--size", type=int, default=2048)
    b1.set_defaults(func=bench_one)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
