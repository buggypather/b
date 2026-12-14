"""Our NumPy layer must give the same numbers as Samsung's PyTorch layer.

Needs torch and a clone of https://github.com/SamsungLabs/LittleBit. Point LITTLEBIT_REPO at the
clone (default: a folder called LittleBit next to this repo).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
REPO = Path(os.environ.get("LITTLEBIT_REPO", Path(__file__).resolve().parents[2] / "LittleBit"))
if not (REPO / "quantization").is_dir():
    pytest.skip(f"Samsung's LittleBit repo not found at {REPO}; set LITTLEBIT_REPO", allow_module_level=True)
sys.path.insert(0, str(REPO))

# Samsung's package has an import cycle, so this order (utils first) matters.
import quantization.utils                                      # noqa: E402,F401
from quantization.functions.binary import STEBinary          # noqa: E402
from quantization.modules import LittleBitLinear              # noqa: E402
from lbrt import LittleBitLayer, pack_pm1, unpack_pm1         # noqa: E402


def reference_layer(in_f, out_f, s, residual, seed, bias=False):
    """A real LittleBitLinear from Samsung's code, filled with random weights."""
    g = torch.Generator().manual_seed(seed)
    lin = torch.nn.Linear(in_f, out_f, bias=bias)
    lin.__class__ = LittleBitLinear
    lin.__quant_convert__(do_train=False, quant_func=STEBinary, split_dim=s, residual=residual, eff_bit=None, min_split_dim=8)
    P = torch.nn.Parameter
    r = lambda *shape: torch.randn(*shape, generator=g)
    sc = lambda *shape: torch.rand(*shape, generator=g) + 0.5
    for sfx in ("", "_R") if residual else ("",):
        setattr(lin, "U" + sfx, P(r(out_f, lin.split_dim)))
        setattr(lin, "V" + sfx, P(r(lin.split_dim, in_f)))
        setattr(lin, "u1" + sfx, P(sc(1, out_f)))
        setattr(lin, "u2" + sfx, P(sc(1, lin.split_dim)))
        setattr(lin, "v1" + sfx, P(sc(1, lin.split_dim)))
        setattr(lin, "v2" + sfx, P(sc(1, in_f)))
    if bias:
        lin.bias = P(r(out_f))
    return lin


def tensors(lin):
    """What the checkpoint would hold for this layer, as NumPy."""
    st = {k: v.detach().cpu().numpy() for k, v in lin.state_dict().items()}
    return st


@pytest.mark.parametrize("in_f,out_f,s", [(64, 48, 16), (70, 33, 24), (200, 130, 40)])   # includes sizes that are not multiples of 32
@pytest.mark.parametrize("residual", [False, True])
def test_layer_matches_samsung(in_f, out_f, s, residual):
    lin = reference_layer(in_f, out_f, s, residual, seed=in_f + out_f)
    x = torch.randn(5, in_f, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        want = lin(x).numpy()
    ours = LittleBitLayer.from_state(tensors(lin))
    got = ours(x.numpy())
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def test_bias_is_added():
    lin = reference_layer(64, 40, 16, False, seed=3, bias=True)
    x = torch.randn(3, 64, generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        want = lin(x).numpy()
    st = tensors(lin)
    ours = LittleBitLayer.from_state(st, bias=st["bias"])
    np.testing.assert_allclose(ours(x.numpy()), want, rtol=1e-4, atol=1e-4)


def test_pack_matches_samsungs_packer():
    from quantization.utils.binary_packer import binary_packer, binary_unpacker
    m = np.where(np.random.default_rng(1).random((9, 77)) < 0.5, -1, 1).astype(np.int8)
    theirs = binary_packer(torch.from_numpy(m)).numpy()
    np.testing.assert_array_equal(pack_pm1(m), theirs)
    np.testing.assert_array_equal(unpack_pm1(theirs, m.shape, dtype=np.int8), m)
    np.testing.assert_array_equal(binary_unpacker(torch.from_numpy(theirs), m.shape).numpy(), m)
