from dataclasses import replace

import numpy as np
import pytest

from vollab import bergomi2f as bf
from vollab import nfactor as nf
from vollab import varswap
from vollab import vixmodel as vm

CURVE = varswap.ForwardVariance(np.array([0.05, 0.12, 0.3]), np.array([0.003, 0.0072, 0.0162]))
M = nf.FastMixture(
    CURVE, nu=4.0, eta=1.5, rho=0.3, chi=0.5, nu0=5.0, k0=40.0, k1=8.0, k2=0.5,
    rho0=-0.7, rho1=-0.5, rho2=0.2,
)  # fmt: skip
OU = bf.OUMixture(CURVE, nu=4.0, eta=1.5, rho=0.3, chi=0.5, k1=8.0, k2=0.5, rho1=-0.5, rho2=0.2)
GRAD = dict(n_steps=24, n_paths=4_000, seed=3)
STRIKES = np.array([0.92, 1.0, 1.05])
VIX_K = np.array([0.1, 0.13, 0.16, 0.2, 0.3])


def no_fast(m):
    return replace(m, nu0=0.0, rho0=0.0)


def test_rejects_bad_parameters():
    with pytest.raises(ValueError, match="k0 > k1 > k2"):
        replace(M, k0=5.0)
    with pytest.raises(ValueError, match="chi"):
        replace(M, chi=1.2)
    with pytest.raises(ValueError, match="unit ball"):
        replace(M, rho0=-0.9, rho1=-0.5)
    with pytest.raises(ValueError, match="sum to 1"):
        nf.OUBergomi(CURVE, [0.5, 0.6], np.ones((2, 1)), [1.0], [0.0])
    with pytest.raises(ValueError, match="shapes"):
        nf.OUBergomi(CURVE, [1.0], np.ones((1, 2)), [1.0], [0.0])


def test_without_the_fast_factor_it_is_the_ou_mixture():
    m = no_fast(M)
    X = np.random.default_rng(0).standard_normal((3, 5, 4))
    t = np.array([0.0, 0.01, 0.05, 0.2])
    assert m.ou.variance(t, X) == pytest.approx(OU.variance(t, X[1], X[2]), rel=1e-14)
    for T in (0.05, 0.1):
        assert nf.vix_law(m, T).call(VIX_K) == pytest.approx(
            bf.vix_law(OU, T).call(VIX_K), abs=1e-14
        )
    T = np.array([0.02, 0.1, 0.5])
    assert nf.atm_skew(m, T) == pytest.approx(bf.atm_skew(OU, T), rel=1e-13)


def test_fast_factor_alone_is_one_factor_bergomi():
    m = replace(M, nu=0.0, eta=0.0, rho1=0.0, rho2=0.0)
    ref = bf.TwoFactorBergomi(CURVE, M.nu0, 0.0, M.k0, M.k2, 0.0, M.rho0, 0.0)
    assert nf.vix_law(m, 0.1).call(VIX_K) == pytest.approx(
        bf.vix_law(ref, 0.1).call(VIX_K), abs=1e-13
    )
    T = np.array([0.01, 0.1, 1.0])
    assert nf.atm_skew(m, T) == pytest.approx(bf.atm_skew(ref, T), rel=1e-13)


def test_smiles_match_the_ou_mixture_within_noise():
    ours = nf.smile(no_fast(M), STRIKES, 0.1, 32, 100_000, seed=1)
    ref = bf.smile(OU, STRIKES, 0.1, 32, 100_000, seed=2)
    se = np.hypot(ours.iv_stderr, ref.iv_stderr)
    assert np.all(np.abs(ours.iv - ref.iv) < 4 * se)


def test_instantaneous_variance_is_a_martingale_in_the_mean():
    ou = M.ou
    _, X = nf._draws(ou, 0.2, 20, 100_000, np.random.default_rng(4))
    t = np.linspace(0.0, 0.2, 21)
    V = ou.variance(t, X) / CURVE(t)
    assert np.all(np.abs(V.mean(axis=0) - 1.0) <= 4 * V.std(axis=0) / np.sqrt(len(V)))


def test_vix_squared_mean_is_the_window_mean_of_the_curve():
    T = 0.08
    law = nf.vix_law(M, T)
    u, wu = vm.window_nodes(T, vm.WINDOW, 16, CURVE.T)
    mean = law.wz @ (law.A @ np.exp(0.5 * law.b**2))
    assert mean == pytest.approx(wu @ CURVE(u) / vm.WINDOW, rel=1e-13)


def test_vix_law_converges_in_three_factors():
    fine = nf.vix_law(M, 0.1, n_outer=48, n_inner=96)
    assert nf.vix_law(M, 0.1).call(VIX_K) == pytest.approx(fine.call(VIX_K), abs=1e-12)


def test_vix_calls_match_exact_factor_samples():
    ou, T = M.ou, 0.1
    u, wu = vm.window_nodes(T, vm.WINDOW, 16, CURVE.T)
    Z = np.random.default_rng(6).standard_normal((3, 400_000))
    X = np.sqrt(ou.factor_var(T))[:, None] * Z
    g = np.exp(-np.multiply.outer(u - T, ou.k))
    vix2 = (
        sum(
            w
            * (wu * CURVE(u) * np.exp(-0.5 * (g**2 * ou.factor_var(T)) @ b**2))
            @ np.exp((g * b) @ X)
            for w, b in zip(ou.w, ou.B, strict=True)
        )
        / vm.WINDOW
    )
    payoff = np.maximum(np.sqrt(vix2)[:, None] - VIX_K, 0.0)
    se = payoff.std(axis=0) / np.sqrt(len(payoff))
    assert np.all(np.abs(nf.vix_law(M, T).call(VIX_K) - payoff.mean(axis=0)) < 4 * se)


def test_vix_puts_are_zero_under_the_floor():
    law = nf.vix_law(M, 0.1)
    F = law.future
    assert law.call(1e-4) == pytest.approx(F - 1e-4, abs=1e-14)


def test_atm_skew_is_first_order_in_the_vols_of_vol():
    m = replace(M, xi=0.04, nu=0.3, eta=0.2, nu0=0.4)
    K, h, T = np.exp([-0.01, 0.01]), 0.02, 0.1

    def skew(m):
        iv = nf.smooth_iv(m, K, T, 64, 200_000, seed=1)
        return (iv[1] - iv[0]) / h

    flat = replace(m, nu=0.0, eta=0.0, nu0=0.0)
    assert skew(m) - skew(flat) == pytest.approx(nf.atm_skew(m, T), rel=0.05)


def test_short_skew_limit():
    lr = M.ou.first_order() @ M.ou.rho
    assert nf.atm_skew(M, 1e-6) == pytest.approx(lr / 4, rel=1e-4)


def test_smooth_grad_matches_iv():
    g = nf.smooth_grad(M, STRIKES, 0.06, **GRAD)
    assert g.iv == pytest.approx(nf.smooth_iv(M, STRIKES, 0.06, **GRAD), abs=1e-14)


@pytest.mark.parametrize("name", M.params)
def test_pathwise_gradient_matches_differences(name):
    g = nf.smooth_grad(M, STRIKES, 0.06, **GRAD)
    h = 1e-6
    up = nf.smooth_iv(replace(M, **{name: getattr(M, name) + h}), STRIKES, 0.06, **GRAD)
    dn = nf.smooth_iv(replace(M, **{name: getattr(M, name) - h}), STRIKES, 0.06, **GRAD)
    j = M.params.index(name)
    assert g.dparams[:, j] == pytest.approx((up - dn) / (2 * h), abs=1e-7)


def test_curve_gradient_matches_differences():
    T, n = 0.06, GRAD["n_steps"]
    g = nf.smooth_grad(M, STRIKES, T, **GRAD)
    t = np.arange(n) * (T / n)
    first = t < CURVE.T[0]
    h = 1e-6

    def iv(f):
        return nf.smooth_iv(replace(M, xi=CURVE.scaled([np.exp(f)])), STRIKES, T, **GRAD)

    assert g.dlogxi[:, first].sum(axis=1) == pytest.approx((iv(h) - iv(-h)) / (2 * h), abs=1e-7)


def vix_diff(m, name, T, K, h=1e-6):
    up = nf.vix_law(replace(m, **{name: getattr(m, name) + h}), T)
    dn = nf.vix_law(replace(m, **{name: getattr(m, name) - h}), T)
    return (up.future - dn.future) / (2 * h), (up.smile(K, T) - dn.smile(K, T)) / (2 * h)


VIX_T = 0.1
VIX_STRIKES = nf.vix_law(M, VIX_T).future * np.linspace(0.85, 2.0, 8)


def test_vix_grad_prices_like_the_law():
    g = nf.vix_grad(M, VIX_T, VIX_STRIKES)
    law = nf.vix_law(M, VIX_T)
    assert g.future == law.future
    assert g.iv == pytest.approx(law.smile(VIX_STRIKES, VIX_T), abs=1e-15)


@pytest.mark.parametrize("name", nf.FAST_PARAMS)
def test_vix_grad_matches_differences(name):
    g = nf.vix_grad(M, VIX_T, VIX_STRIKES)
    dF, div = vix_diff(M, name, VIX_T, VIX_STRIKES)
    j = M.params.index(name)
    assert g.dfuture[j] == pytest.approx(dF, abs=1e-9)
    assert g.div[:, j] == pytest.approx(div, abs=1e-8)


def test_vix_grad_ignores_spot_correlations():
    g = nf.vix_grad(M, VIX_T, VIX_STRIKES)
    assert not np.any(g.dfuture[5:8]) and not np.any(g.div[:, 5:8])


def test_vix_grad_on_the_curve_pieces():
    g = nf.vix_grad(M, VIX_T, VIX_STRIKES, n_free=3)
    h = 1e-6
    for q in range(3):
        f = np.zeros(q + 1)
        f[q] = h
        up = nf.vix_law(replace(M, xi=CURVE.scaled(np.exp(f))), VIX_T)
        dn = nf.vix_law(replace(M, xi=CURVE.scaled(np.exp(-f))), VIX_T)
        j = len(M.params) + q
        assert g.dfuture[j] == pytest.approx((up.future - dn.future) / (2 * h), abs=1e-9)
        diff = (up.smile(VIX_STRIKES, VIX_T) - dn.smile(VIX_STRIKES, VIX_T)) / (2 * h)
        assert g.div[:, j] == pytest.approx(diff, abs=1e-8)
    assert not np.any(g.dfuture[len(M.params)])


def test_vix_grad_at_an_empty_component():
    m = replace(M, chi=0.0)
    h = 1e-7
    g = nf.vix_grad(m, VIX_T, VIX_STRIKES)
    one_sided = (nf.vix_law(replace(m, chi=h), VIX_T).future - g.future) / h
    assert g.dfuture[3] == pytest.approx(one_sided, rel=1e-5)
    assert g.dfuture[0] == 0.0
