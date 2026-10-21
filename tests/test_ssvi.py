from dataclasses import replace

import numpy as np
import pytest

from vollab import ssvi, surface

T_KNOTS = np.array([0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
THETA = np.array([0.0012, 0.0025, 0.006, 0.0125, 0.026, 0.055])


def test_isotonic_pools_violators():
    np.testing.assert_allclose(ssvi.isotonic([1.0, 3.0, 2.0, 4.0]), [1.0, 2.5, 2.5, 4.0])
    np.testing.assert_allclose(
        ssvi.isotonic([1.0, 3.0, 2.0, 4.0], [1.0, 1.0, 3.0, 1.0]), [1.0, 2.25, 2.25, 4.0]
    )
    np.testing.assert_allclose(ssvi.isotonic([5.0, 4.0, 3.0]), [4.0, 4.0, 4.0])
    up = np.array([0.1, 0.2, 0.2, 0.7])
    np.testing.assert_array_equal(ssvi.isotonic(up), up)


def test_isotonic_is_monotone_and_keeps_the_mean():
    rng = np.random.default_rng(3)
    y, wt = rng.normal(size=200).cumsum(), rng.uniform(0.5, 2.0, 200)
    fit = ssvi.isotonic(y, wt)
    assert np.all(np.diff(fit) >= -1e-12)
    assert np.sum(wt * fit) == pytest.approx(np.sum(wt * y))


def test_slice_is_the_same_curve():
    s = ssvi.SSVI(T_KNOTS, THETA, rho=-0.7, eta=1.1, gamma=0.4)
    k = np.linspace(-1, 0.5, 31)
    for T in (0.03, 0.3, 1.0, 3.0):
        np.testing.assert_allclose(s.slice(T).w(k), s.w(k, T), rtol=1e-13)
    np.testing.assert_allclose(s.w(0.0, T_KNOTS), THETA, rtol=1e-13)


@pytest.mark.parametrize("rho", [-0.9, -0.5, 0.0, 0.6])
@pytest.mark.parametrize("gamma", [0.1, 0.3, 0.5])
def test_power_law_at_the_bound_is_free_of_static_arbitrage(rho, gamma):
    s = ssvi.SSVI(T_KNOTS, THETA, rho=rho, eta=2.0 / (1.0 + abs(rho)), gamma=gamma)
    k = np.linspace(-4, 4, 4001)
    T = np.linspace(0.01, 3.0, 300)
    for t in T:
        assert s.slice(t).g(k).min() > -1e-10
    w = s.w(k[None, :], T[:, None])
    assert np.diff(w, axis=0).min() >= -1e-15


def synthetic_smiles(surf, half_spread=0.005):
    out = []
    for T in surf.T:
        k = np.linspace(-0.4 - 0.4 * np.sqrt(T), 0.15 + 0.2 * np.sqrt(T), 40)
        iv = np.sqrt(surf.w(k, T) / T)
        K = 100.0 * np.exp(k)
        out.append(
            surface.Smile(
                np.datetime64("2027-01-01"),
                T,
                100.0,
                1.0,
                K,
                iv,
                iv - half_spread,
                iv + half_spread,
                K,
                K,
            )
        )
    return out


def test_fit_recovers_parameters():
    truth = ssvi.SSVI(T_KNOTS, THETA, rho=-0.65, eta=0.9, gamma=0.35)
    got = ssvi.fit(synthetic_smiles(truth))
    np.testing.assert_allclose(got.theta, THETA, rtol=1e-5)
    assert got.rho == pytest.approx(-0.65, abs=1e-4)
    assert got.eta == pytest.approx(0.9, rel=1e-3)
    assert got.gamma == pytest.approx(0.35, abs=1e-3)


def test_fit_sorts_by_expiry():
    truth = ssvi.SSVI(T_KNOTS, THETA, rho=-0.65, eta=0.9, gamma=0.35)
    got = ssvi.fit(synthetic_smiles(truth)[::-1])
    np.testing.assert_array_equal(got.T, T_KNOTS)
    np.testing.assert_allclose(got.theta, THETA, rtol=1e-5)


def test_fit_pools_decreasing_atm_variance():
    truth = ssvi.SSVI(T_KNOTS, THETA, rho=-0.65, eta=0.9, gamma=0.35)
    smiles = synthetic_smiles(truth)
    smiles[3] = replace(smiles[3], iv=0.6 * smiles[3].iv)
    got = ssvi.fit(smiles)
    pooled = 0.5 * (THETA[2] + 0.36 * THETA[3])
    np.testing.assert_allclose(got.theta[2:4], pooled, rtol=1e-5)
    assert np.all(np.diff(got.theta) >= 0)
