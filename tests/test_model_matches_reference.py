"""A whole tiny Llama, made LittleBit by Samsung's code, must give the same logits in our NumPy model."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
REPO = Path(os.environ.get("LITTLEBIT_REPO", Path(__file__).resolve().parents[2] / "LittleBit"))
if not (REPO / "quantization").is_dir():
    pytest.skip(f"Samsung's LittleBit repo not found at {REPO}; set LITTLEBIT_REPO", allow_module_level=True)
sys.path.insert(0, str(REPO))

import quantization.utils                                          # noqa: E402,F401  (import order matters, see the other test)
from quantization.utils.quant_util import apply_littlebit_patch    # noqa: E402
from quantization.modules import LittleBitLinear                   # noqa: E402
from lbrt import LlamaModel                                        # noqa: E402


def tiny_littlebit_llama(residual, kv_heads, tie=False, seed=0):
    torch.manual_seed(seed)
    cfg = transformers.LlamaConfig(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=kv_heads, rms_norm_eps=1e-5,
                                   rope_theta=10000.0, tie_word_embeddings=tie, max_position_embeddings=128)
    model = transformers.LlamaForCausalLM(cfg).eval()
    for p in model.parameters():                       # make the norms and embeddings non-trivial
        p.data.normal_(0, 0.2)
    for n, p in model.named_parameters():
        if n.endswith("norm.weight"):
            p.data.fill_(1.0).add_(torch.randn_like(p) * 0.1)
    args = SimpleNamespace(quant_func="STEBinary", quant_mod="LittleBitLinear", residual=residual, split_dim=16,
                           eff_bit=None, min_split_dim=8, use_itq=False, itq_n_iter=1, kv_factor=1.0, model_id="tiny")
    apply_littlebit_patch(model, args, do_train=False)
    P = torch.nn.Parameter
    for m in model.modules():
        if isinstance(m, LittleBitLinear):
            s = m.split_dim
            for sfx in ("", "_R") if m.residual else ("",):
                setattr(m, "U" + sfx, P(torch.randn(m.out_features, s)))
                setattr(m, "V" + sfx, P(torch.randn(s, m.in_features)))
                setattr(m, "u1" + sfx, P(torch.rand(1, m.out_features) * 0.3 + 0.1))
                setattr(m, "u2" + sfx, P(torch.rand(1, s) * 0.3 + 0.1))
                setattr(m, "v1" + sfx, P(torch.rand(1, s) * 0.3 + 0.1))
                setattr(m, "v2" + sfx, P(torch.rand(1, m.in_features) * 0.3 + 0.1))
    return model, cfg


def numpy_state(model):
    return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}


@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("kv_heads", [4, 2])                      # 2 = grouped-query attention
def test_logits_match(residual, kv_heads):
    model, cfg = tiny_littlebit_llama(residual, kv_heads)
    ids = torch.tensor([[5, 17, 3, 88, 41, 9, 60]])
    with torch.no_grad():
        want = model(ids).logits[0].numpy()
    ours = LlamaModel(cfg.to_dict(), numpy_state(model))
    got = ours.forward(ids[0].numpy())
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-3)


def test_one_token_at_a_time_gives_the_same_answer_as_the_whole_prompt():
    model, cfg = tiny_littlebit_llama(True, 2, seed=3)
    ours = LlamaModel(cfg.to_dict(), numpy_state(model))
    ids = [5, 17, 3, 88, 41, 9]
    whole = ours.forward(ids)
    cache = ours.new_cache()
    steps = [ours.forward([t], cache)[0] for t in ids]
    np.testing.assert_allclose(np.stack(steps), whole, rtol=1e-4, atol=1e-4)
    # prompt first, then continue token by token
    cache = ours.new_cache()
    head = ours.forward(ids[:4], cache)
    tail = [ours.forward([t], cache)[0] for t in ids[4:]]
    np.testing.assert_allclose(np.concatenate([head, np.stack(tail)]), whole, rtol=1e-4, atol=1e-4)


def test_tied_embeddings():
    model, cfg = tiny_littlebit_llama(False, 4, tie=True, seed=5)
    state = numpy_state(model)
    state.pop("lm_head.weight", None)
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        want = model(ids).logits[0].numpy()
    got = LlamaModel(cfg.to_dict(), state).forward(ids[0].numpy())
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("bf16", [False, True])
def test_load_from_a_saved_folder(tmp_path, bf16):
    """Save like Samsung's code does (safetensors + config.json), then load with our own reader."""
    from safetensors.torch import save_file
    from lbrt import load_model
    model, cfg = tiny_littlebit_llama(True, 2, seed=11)
    state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    if bf16:                                           # real checkpoints keep floats in bfloat16
        state = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in state.items()}
        for p in model.parameters():
            p.data = p.data.to(torch.bfloat16).to(torch.float32)
        for m in model.modules():
            if isinstance(m, LittleBitLinear):
                for n in ("u1", "u2", "v1", "v2", "u1_R", "u2_R", "v1_R", "v2_R"):
                    t = getattr(m, n)
                    t.data = t.data.to(torch.bfloat16).to(torch.float32)
    save_file(state, str(tmp_path / "model.safetensors"))
    cfg.save_pretrained(str(tmp_path))
    ids = torch.tensor([[5, 17, 3, 88, 41]])
    with torch.no_grad():
        want = model(ids).logits[0].numpy()
    got = load_model(tmp_path).forward(ids[0].numpy())
    np.testing.assert_allclose(got, want, rtol=3e-2 if bf16 else 2e-3, atol=3e-2 if bf16 else 2e-3)
