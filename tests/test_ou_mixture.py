from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ndtri
from scipy.stats import qmc

from vollab import bergomi2f as bf
from vollab import varswap
from vollab import vixmodel as vm

CURVE = varswap.ForwardVariance(np.array([0.05, 0.12, 0.3]), np.array([0.003, 0.0072, 0.0162]))
M = bf.OUMixture(CURVE, nu=4.0, eta=3.0, rho=-0.9, chi=0.4, k1=6.0, k2=0.8, rho1=-0.7, rho2=-0.2)
GRAD = dict(n_steps=32, n_paths=20_000, seed=5)
STRIKES = np.array([0.9, 1.0, 1.05])


def test_rejects_bad_parameters():
    with pytest.raises(ValueError, match="chi"):
        replace(M, chi=-0.1)
    with pytest.raises(ValueError, match="rho must"):
        replace(M, rho=1.5)
    with pytest.raises(ValueError, match="k1 and k2"):
        replace(M, k2=0.0)
    with pytest.raises(ValueError, match="rho1"):
        replace(M, rho1=-0.9, rho2=-0.5)


@pytest.mark.parametrize(("chi", "rho", "omega"), [(1.0, -0.9, 4.0), (0.0, 1.0, 3.0)])
def test_one_live_component_is_one_factor_bergomi(chi, rho, omega):
    m = replace(M, chi=chi, rho=rho)
    ref = bf.TwoFactorBergomi(CURVE, omega, 0.0, M.k1, M.k2, 0.0, M.rho1, M.rho2)
    K = np.linspace(0.18, 0.45, 6)
    assert bf.vix_law(m, 0.1).call(K) == pytest.approx(bf.vix_law(ref, 0.1).call(K), abs=1e-14)
    assert bf.smooth_iv(m, STRIKES, 0.1, **GRAD) == pytest.approx(
        bf.smooth_iv(ref, STRIKES, 0.1, **GRAD), abs=1e-13
    )


def test_instantaneous_variance_is_a_martingale_in_the_mean():
    rng = np.random.default_rng(7)
    (X1, X2), _, _ = bf.factors(M, 0.3, 30, 400_000, rng)
    t = np.arange(30) * 0.01
    assert M.variance(t, X1, X2).mean(axis=0) == pytest.approx(CURVE(t), rel=0.01)


def test_vix_squared_is_the_mean_forward_variance():
    law = bf.vix_law(M, 0.1)
    u, wu = vm.window_nodes(0.1, bf.WINDOW, 16, CURVE.T)
    assert law.A @ np.exp(0.5 * (law.B1**2 + law.B2**2)) == pytest.approx(
        wu @ CURVE(u) / bf.WINDOW, rel=1e-13
    )


def test_vix_future_matches_simulated_factors():
    T = 0.1
    law = bf.vix_law(M, T)
    rng = np.random.default_rng(2)
    _, (X1, X2), _ = bf.factors(M, T, 40, 400_000, rng)
    u, wu = vm.window_nodes(T, bf.WINDOW, 16, CURVE.T)
    vix2 = sum(
        (wu * CURVE(u) * a / bf.WINDOW) @ np.exp(np.outer(b1, X1) + np.outer(b2, X2))
        for a, b1, b2 in M.vix_terms(T, u - T)
    )
    v = np.sqrt(vix2)
    assert law.future == pytest.approx(v.mean(), abs=3 * v.std() / np.sqrt(len(v)))


@pytest.mark.parametrize("rho", [-1.0, -0.9, 0.5])
def test_vix_quadrature_matches_qmc(rho):
    law = bf.vix_law(replace(M, rho=rho), 0.1)
    z = ndtri(qmc.Sobol(2, scramble=True, seed=1).random(2**18))
    v = law.vix(z[:, 0], z[:, 1])
    K = law.future * np.linspace(0.6, 2.0, 8)
    assert law.call(K) == pytest.approx(np.maximum(v[:, None] - K, 0.0).mean(axis=0), abs=1e-6)


def test_vix_quadrature_converges_without_a_shared_direction():
    K = np.linspace(0.14, 0.45, 8)
    fine = bf.vix_law(M, 0.1, n_outer=200, n_inner=200)
    assert bf.vix_law(M, 0.1).call(K) == pytest.approx(fine.call(K), abs=1e-8)


def test_mixed_estimator_agrees_with_plain_mc():
    K = np.array([0.92, 1.0, 1.04])
    mixed = bf.smile(M, K, 0.08, 32, 100_000, seed=2)
    base = bf.smile(M, K, 0.08, 32, 100_000, seed=2, estimator="base")
    assert np.all(np.abs(mixed.iv - base.iv) < 4 * np.hypot(mixed.iv_stderr, base.iv_stderr))


def test_atm_skew_is_first_order_in_the_vols_of_vol():
    m = replace(M, xi=0.04, nu=0.3, eta=0.2, rho=-0.6, chi=0.4, rho1=-0.6, rho2=-0.4)
    K, h = np.exp([-0.01, 0.01]), 0.02

    def skew(m):
        iv = bf.smooth_iv(m, K, 0.5, 128, 200_000, seed=1)
        return (iv[1] - iv[0]) / h

    flat = replace(m, nu=0.0, eta=0.0)
    assert skew(m) - skew(flat) == pytest.approx(bf.atm_skew(m, 0.5), rel=0.05)


def test_gradient_prices_match_smooth_iv():
    g = bf.smooth_grad(M, STRIKES, 0.1, **GRAD)
    assert g.iv == pytest.approx(bf.smooth_iv(M, STRIKES, 0.1, **GRAD), abs=1e-13)


@pytest.mark.parametrize("name", bf.OU_PARAMS)
def test_pathwise_gradient_matches_differences(name):
    g = bf.smooth_grad(M, STRIKES, 0.1, **GRAD)
    h = 1e-5
    field = "rho2" if name == "side" else name
    v = getattr(M, field)
    up = bf.smooth_iv(replace(M, **{field: v + h}), STRIKES, 0.1, **GRAD)
    dn = bf.smooth_iv(replace(M, **{field: v - h}), STRIKES, 0.1, **GRAD)
    i = bf.OU_PARAMS.index(name)
    assert g.dparams[:, i] == pytest.approx((up - dn) / (2 * h), rel=1e-6)
