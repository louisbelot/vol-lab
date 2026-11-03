import numpy as np
import pytest

from vollab import bs, scalp


def test_windows_and_realized_vol():
    W = scalp.windows(np.arange(6.0), 2)
    assert W.shape == (3, 4)
    np.testing.assert_array_equal(W[:, 1], [1.0, 2.0, 3.0])
    S = 100.0 * np.exp(0.01 * np.cumsum(np.r_[0.0, np.tile([1.0, -1.0], 10)]))
    assert scalp.realized_vol(S[:, None])[0] == pytest.approx(0.01 * np.sqrt(252.0))


def test_straddle_is_call_plus_put():
    v, d, g, vega = scalp.straddle(105.0, 100.0, 0.1, 0.25)
    c = bs.greeks(105.0, 100.0, 0.1, 0.0, 0.25, kind="call")
    p = bs.greeks(105.0, 100.0, 0.1, 0.0, 0.25, kind="put")
    put = bs.price(105.0, 100.0, 0.1, 0.0, 0.25, kind="put")
    assert v == pytest.approx(bs.price(105.0, 100.0, 0.1, 0.0, 0.25) + put, rel=1e-13)
    assert d == pytest.approx(c.delta + p.delta, abs=1e-14)
    assert g == pytest.approx(c.gamma + p.gamma, rel=1e-14)
    assert vega == pytest.approx(c.vega + p.vega, rel=1e-14)
