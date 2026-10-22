import numpy as np
import pytest

from vollab import bs, fourier

F, T, SIGMA, D = 100.0, 0.75, 0.3, np.exp(-0.03 * 0.75)
K = np.array([40.0, 70.0, 90.0, 100.0, 110.0, 140.0, 200.0])


def black(K, kind):
    return D * bs.price(F, K, T, 0.0, SIGMA, kind=kind)


def bs_interval():
    return fourier.cos_interval(-0.5 * SIGMA**2 * T, SIGMA**2 * T)


def test_bs_cf_is_a_martingale_density():
    cf = fourier.bs_cf(SIGMA, T)
    assert cf(np.array(0.0)) == pytest.approx(1.0)
    assert cf(np.array(-1j)) == pytest.approx(1.0)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_lewis_matches_black_scholes(kind):
    got = fourier.lewis(fourier.bs_cf(SIGMA, T), F, K, D, kind)
    np.testing.assert_allclose(got, black(K, kind), atol=1e-10)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_cos_matches_black_scholes(kind):
    got = fourier.cos(fourier.bs_cf(SIGMA, T), F, K, bs_interval(), D, kind, N=256)
    np.testing.assert_allclose(got, black(K, kind), atol=1e-12)


def test_cos_converges_exponentially():
    cf = fourier.bs_cf(SIGMA, T)
    errs = [
        np.abs(fourier.cos(cf, F, K, bs_interval(), D, N=n) - black(K, "call")).max()
        for n in (16, 32, 64)
    ]
    assert errs[0] > 1e-2
    assert errs[1] < 1e-2 * errs[0]
    assert errs[2] < 1e-12


def test_cos_strikes_outside_the_interval():
    cf = fourier.bs_cf(SIGMA, T)
    far = np.array([1.0, 1e5])
    put = fourier.cos(cf, F, far, bs_interval(), D, "put")
    np.testing.assert_allclose(put, [0.0, D * (1e5 - F)], atol=1e-9)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_carr_madan_matches_black_scholes(kind):
    got = fourier.carr_madan(fourier.bs_cf(SIGMA, T), F, K, D, kind)
    np.testing.assert_allclose(got, black(K, kind), atol=1e-6)


def test_put_call_parity_for_every_method():
    cf = fourier.bs_cf(SIGMA, T)
    for price in (
        lambda kind: fourier.lewis(cf, F, K, D, kind),
        lambda kind: fourier.cos(cf, F, K, bs_interval(), D, kind),
        lambda kind: fourier.carr_madan(cf, F, K, D, kind),
    ):
        np.testing.assert_allclose(price("call") - price("put"), D * (F - K), atol=1e-11)


def test_unknown_kind_is_rejected():
    cf = fourier.bs_cf(SIGMA, T)
    with pytest.raises(ValueError):
        fourier.cos(cf, F, K, bs_interval(), D, "Call")
    with pytest.raises(ValueError):
        fourier.carr_madan(cf, F, K, D, "straddle")
