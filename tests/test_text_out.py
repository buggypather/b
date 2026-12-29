"""Step 3: sampling, the generate loop and streaming text. Needs only NumPy (no PyTorch, no tokenizers)."""
import numpy as np
import pytest
from lbrt import LlamaModel
from lbrt.generate import generate_ids, stream_text
from lbrt.sampling import Sampler


def test_greedy_picks_largest():
    assert Sampler(0.0)([0.1, 3.0, -1.0, 2.9]) == 1


def test_top_k_one_is_greedy():
    s = Sampler(1.5, top_k=1, seed=0)
    assert {s([0.1, 3.0, -1.0, 2.9]) for _ in range(20)} == {1}


def test_top_p_keeps_only_the_top_token_when_it_dominates():
    s = Sampler(1.0, top_p=0.5, seed=0)
    assert {s([10.0, 0.0, 0.0, 0.0]) for _ in range(20)} == {0}


def test_seed_repeats_and_spread_is_real():
    logits = np.zeros(10)
    a = [Sampler(1.0, seed=7)(logits) for _ in range(1)]
    s1, s2 = Sampler(1.0, seed=3), Sampler(1.0, seed=3)
    assert [s1(logits) for _ in range(30)] == [s2(logits) for _ in range(30)]
    assert len({Sampler(1.0, seed=i)(logits) for i in range(40)}) > 3 and a


def test_bad_settings_rejected():
    for kw in ({"temperature": -1}, {"top_p": 0}, {"top_p": 1.5}, {"top_k": -1}):
        with pytest.raises(ValueError):
            Sampler(**kw)


def tiny_model(seed=0, vocab=50):
    rng = np.random.default_rng(seed)
    d, ff, L = 32, 48, 2
    cfg = {"vocab_size": vocab, "hidden_size": d, "intermediate_size": ff, "num_hidden_layers": L,
           "num_attention_heads": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-5, "rope_theta": 10000.0}
    st = {"model.embed_tokens.weight": rng.normal(0, 0.5, (vocab, d)), "model.norm.weight": np.ones(d),
          "lm_head.weight": rng.normal(0, 0.5, (vocab, d))}
    kvd = d // 4 * 2
    for i in range(L):
        p = f"model.layers.{i}."
        st[p + "input_layernorm.weight"] = np.ones(d)
        st[p + "post_attention_layernorm.weight"] = np.ones(d)
        for n, shape in {"self_attn.q_proj": (d, d), "self_attn.k_proj": (kvd, d), "self_attn.v_proj": (kvd, d),
                         "self_attn.o_proj": (d, d), "mlp.gate_proj": (ff, d), "mlp.up_proj": (ff, d),
                         "mlp.down_proj": (d, ff)}.items():
            st[p + n + ".weight"] = rng.normal(0, 0.2, shape)
    return LlamaModel(cfg, st)


def test_cached_generation_equals_recomputing_everything():
    m = tiny_model()
    prompt = [3, 14, 15, 9]
    got = list(generate_ids(m, prompt, max_new=8))
    seq = list(prompt)
    for _ in range(8):                                   # no cache: run the whole sequence every step
        seq.append(int(np.argmax(m.forward(seq)[-1])))
    assert prompt + got == seq


def test_stops_at_eos_and_at_context_limit():
    m = tiny_model()
    first = next(iter(generate_ids(m, [1, 2, 3], max_new=1)))
    assert list(generate_ids(m, [1, 2, 3], max_new=5, eos_ids=[first])) == []
    assert len(list(generate_ids(m, [1, 2, 3], max_new=50, max_context=6))) == 3


def test_empty_prompt_rejected():
    with pytest.raises(ValueError):
        list(generate_ids(tiny_model(), [], max_new=2))


class ByteTok:
    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")


def test_streaming_waits_for_whole_characters():
    ids = list("héllo ✓".encode("utf-8"))               # é and ✓ take more than one byte
    pieces = list(stream_text(ByteTok(), iter(ids)))
    assert "".join(pieces) == "héllo ✓" and "\ufffd" not in "".join(pieces)
    assert all(p for p in pieces)
