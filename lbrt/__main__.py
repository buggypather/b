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
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
