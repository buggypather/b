# Plan

1. **Reference layer in NumPy, checked against Samsung's.** Done. Bit format, one layer, tests.
2. **Whole-model loader.** Done (Llama-style; `rope_scaling` default, linear and llama3 supported). Read a checkpoint (`model.safetensors` + `config.json` + `littlebit_config.json`), find every LittleBit layer by
   its key prefix, and run a full Llama-style forward pass in NumPy (embeddings, attention with RoPE, RMSNorm, MLP) for ONE token at a time.
   Check the logits against Samsung's `LittleBitModel` on a tiny random model.
3. **Text out.** Done (prompts are plain text; chat templates are not applied yet). Tokenizer, KV cache, sampling, a `python -m lbrt chat` command.
4. **Fast C kernel for the desktop.** Done (lookup-table version, OpenMP threads, no SIMD intrinsics yet). Pack bits, add and subtract inputs by the sign bits (no multiplies in the big matrices), use SIMD
   and several cores. Keep the NumPy version as the answer key; the C version must match it.
5. **Phone.** Set up (`termux-setup.sh`, `info`, `bench`, 4-bit tables), NOT yet run on a real phone: the C code has only been built on x86 here, no ARM compiler was available. Build the same C code for Android with the NDK and run it from Termux.

## What is still unknown

- A real checkpoint to test with. Options: Samsung publishes some; or we train a small one (needs a rented GPU, a few dollars).
- Which model families the checkpoints cover (the training code names Llama, Qwen and Gemma).
- Speed. The idea is that sub-1-bit weights mean far less memory traffic, but we only know after step 4.
