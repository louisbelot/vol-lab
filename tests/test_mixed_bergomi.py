from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ndtri
from scipy.stats import qmc

from vollab import bergomi2f as bf
from vollab import varswap
from vollab import vixmodel as vm

CURVE = varswap.ForwardVariance(np.array([0.05, 0.12, 0.3]), np.array([0.003, 0.0072, 0.0162]))
M = bf.MixedBergomi(
    CURVE,
    omega=5.0,
    omega2=1.2,
    gamma=0.6,
    theta=0.3,
    k1=8.0,
    k2=0.5,
    rho12=0.2,
    rho1=-0.8,
    rho2=-0.4,
)
GRAD = dict(n_steps=32, n_paths=20_000, seed=5)
STRIKES = np.array([0.9, 1.0, 1.05])


def single(m, omega):
    return bf.TwoFactorBergomi(m.xi, omega, m.theta, m.k1, m.k2, m.rho12, m.rho1, m.rho2)


def native(m, **kw):
    p = dict(theta=m.theta, rho12=m.rho12, rho1=m.rho1, side=m.side) | kw
    rho2 = p["rho12"] * p["rho1"] + np.sqrt(1 - p["rho12"] ** 2) * p.pop("side")
    return replace(m, **p, rho2=rho2)


def test_rejects_bad_parameters():
    with pytest.raises(ValueError, match="gamma"):
        replace(M, gamma=1.2)
    with pytest.raises(ValueError, match="omega2"):
        replace(M, omega2=-0.1)
    with pytest.raises(ValueError, match="positive semi-definite"):
        replace(M, rho12=0.0, rho1=-0.9, rho2=-0.9)


@pytest.mark.parametrize(("gamma", "omega"), [(0.0, 5.0), (1.0, 1.2)])
def test_pure_weights_reduce_to_one_exponential(gamma, omega):
    m = replace(M, gamma=gamma)
    K = np.linspace(0.18, 0.45, 6)
    assert bf.vix_law(m, 0.1).call(K) == pytest.approx(
        bf.vix_law(single(m, omega), 0.1).call(K), abs=1e-14
    )
    assert bf.smooth_iv(m, STRIKES, 0.1, **GRAD) == pytest.approx(
        bf.smooth_iv(single(m, omega), STRIKES, 0.1, **GRAD), abs=1e-13
    )


def test_equal_vols_of_vol_collapse_the_mixture():
    m = replace(M, omega2=M.omega)
    K = np.linspace(0.18, 0.45, 6)
    assert bf.vix_law(m, 0.2).call(K) == pytest.approx(
        bf.vix_law(single(m, M.omega), 0.2).call(K), abs=1e-14
    )


def test_instantaneous_variance_is_a_martingale_in_the_mean():
    rng = np.random.default_rng(7)
    (X1, X2), _, _ = bf.factors(M, 0.3, 30, 400_000, rng)
    t = np.arange(30) * 0.01
    V = M.variance(t, X1, X2)
    assert V.mean(axis=0) == pytest.approx(CURVE(t), rel=0.01)


def test_conditional_forward_variance_obeys_the_tower_property():
    T, u, n = 0.1, 0.16, 80
    rng = np.random.default_rng(11)
    (X1, X2), (Y1, Y2), _ = bf.factors(M, u, n, 400_000, rng)
    i = round(T / u * n)
    up = X1[:, i] > 0.0
    Vu = M.variance(np.array(u), Y1, Y2)
    xi_T = sum(
        CURVE(u) * a * np.exp(b1 * X1[:, i] + b2 * X2[:, i])
        for a, b1, b2 in M.vix_terms(T, np.array(u - T))
    )
    assert xi_T.mean() == pytest.approx(CURVE(u), rel=0.01)
    assert (Vu * up).mean() == pytest.approx((xi_T * up).mean(), rel=0.02)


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


def test_vix_quadrature_matches_qmc():
    law = bf.vix_law(M, 0.1)
    z = ndtri(qmc.Sobol(2, scramble=True, seed=1).random(2**18))
    v = law.vix(z[:, 0], z[:, 1])
    K = law.future * np.linspace(0.8, 2.0, 7)
    assert law.future == pytest.approx(v.mean(), rel=1e-6)
    assert law.call(K) == pytest.approx(np.maximum(v[:, None] - K, 0.0).mean(axis=0), abs=1e-6)


@pytest.mark.parametrize(("theta", "gamma"), [(0.0, 0.6), (0.3, 0.2), (1.0, 0.9)])
def test_vix_quadrature_converges(theta, gamma):
    m = replace(M, theta=theta, gamma=gamma)
    K = np.linspace(0.18, 0.45, 6)
    fine = bf.vix_law(m, 0.1, n_outer=128, n_inner=128)
    coarse = bf.vix_law(m, 0.1)
    assert coarse.call(K) == pytest.approx(fine.call(K), abs=1e-12)


def test_mixing_tilts_the_vix_smile_upward():
    T = 0.1
    mixed = bf.vix_law(M, T)
    plain = bf.vix_law(single(M, M.omega_bar), T)
    K = np.array([0.9, 1.5])
    s_mix = mixed.smile(K * mixed.future, T)
    s_one = plain.smile(K * plain.future, T)
    assert s_one[1] - s_one[0] == pytest.approx(0.0, abs=0.03)
    assert s_mix[1] - s_mix[0] > 0.15


def test_atm_skew_is_first_order_in_the_mean_vol_of_vol():
    m = replace(M, xi=0.04, omega=0.3, omega2=0.1, gamma=0.4, theta=0.4, k1=6.0, k2=0.4, rho12=0.3)
    m = native(m, rho1=-0.7, side=-0.3)
    K, h = np.exp([-0.01, 0.01]), 0.02

    def skew(m):
        iv = bf.smooth_iv(m, K, 0.5, 128, 200_000, seed=1)
        return (iv[1] - iv[0]) / h

    flat = replace(m, omega=0.0, omega2=0.0)
    assert skew(m) - skew(flat) == pytest.approx(bf.atm_skew(m, 0.5), rel=0.05)


def test_mixed_estimator_agrees_with_plain_mc():
    K = np.array([0.92, 1.0, 1.04])
    mixed = bf.smile(M, K, 0.08, 32, 100_000, seed=2)
    base = bf.smile(M, K, 0.08, 32, 100_000, seed=2, estimator="base")
    assert np.all(np.abs(mixed.iv - base.iv) < 4 * np.hypot(mixed.iv_stderr, base.iv_stderr))


def test_gradient_prices_match_smooth_iv():
    g = bf.smooth_grad(M, STRIKES, 0.1, **GRAD)
    assert g.iv == pytest.approx(bf.smooth_iv(M, STRIKES, 0.1, **GRAD), abs=1e-13)
    assert g.dparams.shape == (3, len(bf.MIXED_PARAMS))


@pytest.mark.parametrize("name", bf.MIXED_PARAMS)
def test_pathwise_gradient_matches_differences(name):
    g = bf.smooth_grad(M, STRIKES, 0.1, **GRAD)
    h = 1e-5
    v = M.side if name == "side" else getattr(M, name)
    up = bf.smooth_iv(native(M, **{name: v + h}), STRIKES, 0.1, **GRAD)
    dn = bf.smooth_iv(native(M, **{name: v - h}), STRIKES, 0.1, **GRAD)
    i = bf.MIXED_PARAMS.index(name)
    assert g.dparams[:, i] == pytest.approx((up - dn) / (2 * h), rel=1e-6)


def test_curve_gradient_matches_differences():
    T, h = 0.1, 1e-5
    g = bf.smooth_grad(M, STRIKES, T, **GRAD)
    t = np.arange(GRAD["n_steps"]) * T / GRAD["n_steps"]
    piece = np.minimum(np.searchsorted(CURVE.T, t, side="right"), len(CURVE.T) - 1)
    for j in range(2):
        f = np.ones(3)
        f[j] = np.exp(h)
        up = bf.smooth_iv(replace(M, xi=CURVE.scaled(f)), STRIKES, T, **GRAD)
        f[j] = np.exp(-h)
        dn = bf.smooth_iv(replace(M, xi=CURVE.scaled(f)), STRIKES, T, **GRAD)
        assert g.dlogxi[:, piece == j].sum(axis=1) == pytest.approx((up - dn) / (2 * h), rel=1e-6)
