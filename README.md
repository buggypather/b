# b: a runtime for LittleBit models

Samsung's [LittleBit](https://github.com/SamsungLabs/LittleBit) and LittleBit-2 squeeze a language model
below one bit per weight. Their repo trains and evaluates such models with PyTorch on a GPU. This project is
a small, separate **runtime**: a program that loads a LittleBit checkpoint and runs it on an ordinary
computer, with no PyTorch and no GPU.

Status: **steps 1 to 4 of 5 done; step 5 (phone) is set up but not yet run on a real phone** (see [PLAN.md](PLAN.md)). A whole Llama-style model, loaded from a checkpoint folder and run in
NumPy, gives the same logits as Samsung's PyTorch model (checked on tiny random models).

## What is here

- `lbrt/bits.py`: reads and writes the packed weight format (+1/-1 matrices, 32 to a word).
- `lbrt/layer.py`: one LittleBit layer in plain NumPy, `y = ((((x * v2) @ V^T) * (v1 * u2)) @ U^T) * u1`, plus the optional residual path.
- `lbrt/llama.py`: the whole model (embeddings, RMSNorm, rotary positions, grouped-query attention, gated MLP, key/value cache).
- `lbrt/checkpoint.py`: reads `config.json` and `model.safetensors` (single or sharded, float32/float16/bfloat16) without PyTorch.
- `lbrt/sampling.py`, `lbrt/generate.py`: greedy / temperature / top-k / top-p sampling, and a generate loop that reads the prompt once and then one token at a time through the key/value cache.
- `python -m lbrt chat FOLDER`: talk to a checkpoint folder (needs `pip install tokenizers` and a `tokenizer.json`; no PyTorch). `--prompt TEXT` answers one prompt; `--temperature 0` is greedy.
- `lbrt/_kernel.c`, `lbrt/fast.py`: the fast C kernel (built on first use with your C compiler; falls back to NumPy if there is none, or with `LBRT_NO_C=1`). It keeps the +1/-1 matrices packed (32 times less memory than float32) and multiplies with no multiplications: lookup tables of every sign pattern for each 8 inputs, then one lookup and add per 8 columns per row. Use `load_model(folder, fast=True)`; `chat` does this by default (`--no-fast` to turn off). On a 2-core test machine a 4096x4096 product took 1.0 ms against 2.9 ms for NumPy float32 for one token, but only about 1.2x faster for a 16-token prompt, where NumPy's matrix code catches up.
- `rope_scaling` (also `rope_parameters`): default, `linear` and `llama3` supported (checked against Meta's loop); `yarn`, `dynamic` and `longrope` raise an error when the model loads.
- `tests/`: checks that our layer, packer and whole model give the same numbers as Samsung's code, on random weights, odd sizes, bias, residual, grouped-query attention, tied embeddings and saved folders.

## Run the tests

```
pip install numpy pytest            # tests/test_bits.py
pip install torch transformers      # also needed for tests/test_matches_reference.py
git clone https://github.com/SamsungLabs/LittleBit ../LittleBit
python -m pytest
```

Set `LITTLEBIT_REPO` if the clone is somewhere else. Without it, the comparison tests skip themselves.

## Not here yet

No real model has been run (the chat command is only tested on tiny random models). Samsung's repo is training code and links no finished checkpoints (as of December 2026), so a
checkpoint has to be trained first or published later. See the plan.

## Licence

The code in this repo is MIT (see LICENSE). Samsung's LittleBit repo is CC BY-NC 4.0, which allows non-commercial use only; this
project reads its published format and does not copy its code, but anything built from their trained weights may carry their terms.

## On a phone (Termux)

The kernel is plain C and builds with the phone's own compiler, so there is no separate Android build:

```
pkg install git
git clone https://github.com/buggypather/b && cd b
sh termux-setup.sh
```

If `pkg install libomp` says the package does not exist, skip it: OpenMP only adds more cores, and without it the kernel still works on one.

`python -m lbrt info` shows the CPU, memory and whether the kernel built. `python -m lbrt bench` times the kernel against NumPy with 8-bit and
4-bit lookup tables; set `LBRT_TABLE_BITS=4` if that is faster on your phone (small caches may prefer it). `OMP_NUM_THREADS=n` sets the thread count.
