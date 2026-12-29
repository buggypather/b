"""rope_scaling: default, linear and llama3 (written out the long way as an independent check)."""
import math
import numpy as np
import pytest
from lbrt.llama import LlamaModel, rope_inv_freq
from tests.test_fast_kernel import tiny_state


def meta_llama3(freqs, factor, low_f, high_f, old):
    """The loop from Meta's Llama 3.1 reference code."""
    out = []
    for f in freqs:
        wavelen = 2 * math.pi / f
        if wavelen < old / high_f:
            out.append(f)
        elif wavelen > old / low_f:
            out.append(f / factor)
        else:
            smooth = (old / wavelen - low_f) / (high_f - low_f)
            out.append((1 - smooth) * f / factor + smooth * f)
    return np.array(out, dtype=np.float32)


def test_default_is_plain_rope():
    inv = rope_inv_freq(8, 10000.0)
    np.testing.assert_allclose(inv, 10000.0 ** (-np.arange(0, 8, 2) / 8), rtol=1e-6)
    np.testing.assert_array_equal(rope_inv_freq(8, 10000.0, {"rope_type": "default"}), inv)
    np.testing.assert_array_equal(rope_inv_freq(8, 10000.0, {}), inv)


def test_linear_divides_every_frequency():
    inv = rope_inv_freq(16, 500000.0)
    np.testing.assert_allclose(rope_inv_freq(16, 500000.0, {"rope_type": "linear", "factor": 4.0}), inv / 4, rtol=1e-6)
    np.testing.assert_allclose(rope_inv_freq(16, 500000.0, {"type": "linear", "factor": 4.0}), inv / 4, rtol=1e-6)


@pytest.mark.parametrize("head_dim,theta", [(64, 500000.0), (128, 500000.0), (32, 10000.0)])
def test_llama3_matches_metas_loop(head_dim, theta):
    sc = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
          "original_max_position_embeddings": 8192}
    inv = rope_inv_freq(head_dim, theta)
    want = meta_llama3(inv.astype(np.float64), 8.0, 1.0, 4.0, 8192)
    np.testing.assert_allclose(rope_inv_freq(head_dim, theta, sc), want, rtol=2e-5)
    got = rope_inv_freq(head_dim, theta, sc)
    assert got[0] == inv[0] and got[-1] == pytest.approx(inv[-1] / 8, rel=1e-5)      # fast ones kept, slow ones slowed


def test_unsupported_type_fails_when_the_model_loads():
    cfg, st = tiny_state(np.random.default_rng(0))
    cfg["rope_scaling"] = {"rope_type": "yarn", "factor": 4.0}
    with pytest.raises(NotImplementedError, match="yarn"):
        LlamaModel(cfg, st)


def test_model_reads_rope_parameters_and_changes_its_output():
    rng = np.random.default_rng(0)
    cfg, st = tiny_state(rng)
    base = LlamaModel(cfg, st).forward([1, 2, 3, 4, 5, 6, 7, 8])
    cfg2 = {k: v for k, v in cfg.items() if k != "rope_theta"}
    cfg2["rope_parameters"] = {"rope_type": "default", "rope_theta": 10000.0}
    np.testing.assert_allclose(LlamaModel(cfg2, st).forward([1, 2, 3, 4, 5, 6, 7, 8]), base, rtol=1e-6)
    cfg3 = dict(cfg, rope_scaling={"rope_type": "linear", "factor": 4.0})
    assert not np.allclose(LlamaModel(cfg3, st).forward([1, 2, 3, 4, 5, 6, 7, 8]), base)
