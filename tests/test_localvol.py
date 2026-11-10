import numpy as np
import pytest

from vollab import bs, localvol, ssvi
from vollab.iv import implied_vol

T_KNOTS = np.linspace(0.02, 2.5, 125)
SURF = ssvi.SSVI(T_KNOTS, 0.03 * T_KNOTS + 0.01 * T_KNOTS**1.5, rho=-0.6, eta=1.0, gamma=0.4)


def test_flat_surface_gives_flat_local_vol():
    k, T = np.meshgrid(np.linspace(-1, 1, 21), [0.1, 0.5, 2.0])
    v = localvol.local_variance(lambda k, T: 0.04 * T + 0 * k, k, T)
    np.testing.assert_allclose(v, 0.04, rtol=1e-7)


def test_term_structure_only():
    k, T = np.meshgrid(np.linspace(-1, 1, 21), [0.1, 0.5, 2.0])
    v = localvol.local_variance(lambda k, T: 0.03 * T + 0.02 * T**2 + 0 * k, k, T)
    np.testing.assert_allclose(v, 0.03 + 0.04 * T, rtol=1e-7)


def test_matches_dupire_in_call_prices():
    def call(K, T):
        return bs.price(1.0, K, T, 0.0, np.sqrt(SURF.w(np.log(K), T) / T))

    for k, T in [(-0.4, 0.3), (-0.1, 0.7), (0.0, 1.1), (0.15, 1.9)]:
        K, hK, hT = np.exp(k), 1e-3, 1e-4
        dT = (call(K, T + hT) - call(K, T - hT)) / (2 * hT)
        dKK = (call(K + hK, T) - 2 * call(K, T) + call(K - hK, T)) / hK**2
        dupire = 2 * dT / (K**2 * dKK)
        assert localvol.local_variance(SURF.w, k, T) == pytest.approx(dupire, rel=1e-4)


def test_monte_carlo_reprices_the_smile():
    T = 0.5
    y = localvol.simulate(SURF.w, T, n_pairs=50_000, n_steps=100, seed=7)
    assert len(y) == 100_000
    pairs = np.exp(y).reshape(2, -1).mean(axis=0)
    assert abs(pairs.mean() - 1.0) < 4 * pairs.std() / np.sqrt(len(pairs))
    for k in (-0.25, -0.1, 0.0, 0.1):
        pay = np.maximum(np.exp(y) - np.exp(k), 0.0)
        pair = pay.reshape(2, -1).mean(axis=0)
        c, se = pair.mean(), pair.std() / np.sqrt(len(pair))
        vol = implied_vol(c, 1.0, np.exp(k), T, 0.0)
        band = implied_vol(c + 4 * se, 1.0, np.exp(k), T, 0.0) - vol
        assert abs(vol - np.sqrt(SURF.w(k, T) / T)) < band


def test_price_local_variance_flat():
    def call(k, T):
        return bs.price(1.0, np.exp(k), T, 0.0, 0.25)

    v = localvol.price_local_variance(call, np.linspace(-0.5, 0.4, 10), 0.6)
    np.testing.assert_allclose(v, 0.0625, rtol=1e-4)


def test_price_local_variance_matches_total_variance_form():
    def call(k, T):
        return bs.price(1.0, np.exp(k), T, 0.0, np.sqrt(SURF.w(k, T) / T))

    k = np.linspace(-0.4, 0.3, 8)
    for T in (0.2, 0.9):
        v = localvol.price_local_variance(call, k, T)
        np.testing.assert_allclose(v, localvol.local_variance(SURF.w, k, T), rtol=1e-3)
