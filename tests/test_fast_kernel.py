"""Step 4: the C kernel and the fast layer / model must agree with the NumPy reference (no PyTorch needed)."""
import numpy as np
import pytest
from lbrt import LlamaModel, LittleBitLayer, fast, pack_pm1

pytestmark = pytest.mark.skipif(not fast.available(), reason="no C compiler: " + fast.why_not())


def pm1(rng, shape):
    return np.where(rng.random(shape) < 0.5, -1, 1).astype(np.int8)


@pytest.mark.parametrize("rows,cols,n", [(1, 1, 1), (7, 5, 3), (16, 32, 2), (9, 100, 4), (64, 257, 1), (33, 4096, 2)])
def test_kernel_matches_numpy(rows, cols, n):
    rng = np.random.default_rng(rows * 1000 + cols)
    M = pm1(rng, (rows, cols))
    x = rng.normal(size=(n, cols)).astype(np.float32)
    ref = x.astype(np.float64) @ M.T.astype(np.float64)
    got = fast.pm1_matmat(pack_pm1(M), cols, x)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4 * np.sqrt(cols))


def test_padding_bits_are_ignored():
    rng = np.random.default_rng(1)
    M = pm1(rng, (4, 40))
    P = pack_pm1(M).copy().view(np.uint32)
    P[:, 1] |= np.uint32(0xFFFFFF00)                     # scribble on the unused padding bits of the last word
    x = rng.normal(size=(1, 40)).astype(np.float32)
    np.testing.assert_allclose(fast.pm1_matmat(P, 40, x), x @ M.T.astype(np.float32), atol=1e-4)


def test_shape_mismatch_rejected():
    with pytest.raises(ValueError):
        fast.pm1_matmat(pack_pm1(np.ones((2, 64), dtype=np.int8)), 100, np.zeros((1, 100), dtype=np.float32))


def layer_state(rng, prefix, d_in, d_out, s, residual):
    st = {}
    for sfx in ("", "_R") if residual else ("",):
        for name, shape in (("V", (s, d_in)), ("U", (d_out, s))):
            st[prefix + f"{name}{sfx}_packed"] = pack_pm1(pm1(rng, shape))
            st[prefix + f"{name}{sfx}_shape"] = np.array(shape, dtype=np.int64)
        st[prefix + f"u1{sfx}"] = rng.random((1, d_out), dtype=np.float32) * 0.3 + 0.1
        st[prefix + f"u2{sfx}"] = rng.random((1, s), dtype=np.float32) * 0.3 + 0.1
        st[prefix + f"v1{sfx}"] = rng.random((1, s), dtype=np.float32) * 0.3 + 0.1
        st[prefix + f"v2{sfx}"] = rng.random((1, d_in), dtype=np.float32) * 0.3 + 0.1
    return st


@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("d_in,d_out,s", [(64, 48, 16), (37, 21, 8), (100, 100, 24)])
def test_fast_layer_matches_reference_layer(residual, d_in, d_out, s):
    rng = np.random.default_rng(5)
    st = layer_state(rng, "L.", d_in, d_out, s, residual)
    bias = rng.normal(size=d_out).astype(np.float32)
    x = rng.normal(size=(5, d_in)).astype(np.float32)
    ref = LittleBitLayer.from_state(st, "L.", bias)(x)
    got = LittleBitLayer.from_state(st, "L.", bias, fast=True)(x)
    np.testing.assert_allclose(got, ref, rtol=2e-4, atol=2e-4)


def tiny_state(rng, vocab=40, d=32, ff=48, L=2, residual=True, s=16):
    kvd = d // 4 * 2
    st = {"model.embed_tokens.weight": rng.normal(0, .5, (vocab, d)).astype(np.float32),
          "model.norm.weight": np.ones(d, dtype=np.float32),
          "lm_head.weight": rng.normal(0, .5, (vocab, d)).astype(np.float32)}
    shapes = {"self_attn.q_proj": (d, d), "self_attn.k_proj": (kvd, d), "self_attn.v_proj": (kvd, d),
              "self_attn.o_proj": (d, d), "mlp.gate_proj": (ff, d), "mlp.up_proj": (ff, d), "mlp.down_proj": (d, ff)}
    for i in range(L):
        p = f"model.layers.{i}."
        st[p + "input_layernorm.weight"] = np.ones(d, dtype=np.float32)
        st[p + "post_attention_layernorm.weight"] = np.ones(d, dtype=np.float32)
        for n, (out, inn) in shapes.items():
            st.update(layer_state(rng, p + n + ".", inn, out, s, residual))
    cfg = {"vocab_size": vocab, "hidden_size": d, "intermediate_size": ff, "num_hidden_layers": L,
           "num_attention_heads": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-5, "rope_theta": 10000.0}
    return cfg, st


def test_fast_model_gives_same_logits_and_same_words():
    cfg, st = tiny_state(np.random.default_rng(3))
    slow, quick = LlamaModel(cfg, st), LlamaModel(cfg, st, fast=True)
    ids = [3, 14, 15, 9, 2, 6]
    np.testing.assert_allclose(quick.forward(ids), slow.forward(ids), rtol=1e-3, atol=1e-3)
    from lbrt.generate import generate_ids
    assert list(generate_ids(quick, ids, 10)) == list(generate_ids(slow, ids, 10))


def test_fast_model_uses_far_less_memory():
    cfg, st = tiny_state(np.random.default_rng(3), d=128, ff=256, s=64)
    def held(m):
        total = 0
        for L in m.layers:
            for k, v in L.items():
                if hasattr(v, "paths"):
                    for p in v.paths:
                        total += sum(a.nbytes for a in vars(p).values() if isinstance(a, np.ndarray))
        return total
    assert held(LlamaModel(cfg, st, fast=True)) * 8 < held(LlamaModel(cfg, st))


def test_info_command_runs(capsys):
    from lbrt.__main__ import main
    main(["info"])
    out = capsys.readouterr().out
    assert "C kernel" in out and "machine" in out


@pytest.mark.parametrize("bits", ["4", "8"])
def test_both_table_sizes_build_and_agree(bits, tmp_path, monkeypatch):
    import subprocess, sys, textwrap
    code = textwrap.dedent("""
        import numpy as np
        from lbrt import fast, pack_pm1
        rng = np.random.default_rng(0)
        M = np.where(rng.random((9, 77)) < .5, -1, 1).astype(np.int8)
        x = rng.normal(size=(3, 77)).astype(np.float32)
        assert abs(fast.pm1_matmat(pack_pm1(M), 77, x) - x @ M.T.astype(np.float32)).max() < 1e-3
        print("ok")
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**__import__("os").environ, "LBRT_TABLE_BITS": bits, "PYTHONPATH": str(__import__("pathlib").Path(__file__).parents[1])})
    assert r.stdout.strip() == "ok", r.stderr
