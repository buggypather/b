import numpy as np
import pytest
from lbrt import pack_pm1, unpack_pm1


def test_round_trip_any_width():
    rng = np.random.default_rng(0)
    for cols in (1, 5, 31, 32, 33, 64, 100):
        m = np.where(rng.random((6, cols)) < 0.5, -1, 1).astype(np.int8)
        np.testing.assert_array_equal(unpack_pm1(pack_pm1(m), m.shape, dtype=np.int8), m)


def test_bit_order_is_lowest_bit_first_and_minus_one_is_a_one_bit():
    m = np.ones((1, 32), dtype=np.int8)
    m[0, 0] = -1
    assert int(pack_pm1(m)[0, 0]) == 1
    m = np.ones((1, 32), dtype=np.int8)
    m[0, 31] = -1
    assert int(pack_pm1(m)[0, 0]) == -2**31          # the top bit of an int32


def test_padding_is_plus_one():
    m = -np.ones((1, 3), dtype=np.int8)
    assert int(pack_pm1(m)[0, 0]) == 0b111


def test_rejects_other_values():
    with pytest.raises(ValueError):
        pack_pm1(np.array([[0, 1]]))
