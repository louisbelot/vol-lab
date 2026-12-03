from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtri, roots_hermitenorm
from scipy.stats import norm, qmc

from vollab import bergomi as bg
from vollab import bergomi2f as bf
from vollab import varswap
from vollab import vixmodel as vm

CURVE = varswap.ForwardVariance(np.array([0.05, 0.12, 0.3]), np.array([0.003, 0.0072, 0.0162]))
M = bf.TwoFactorBergomi(
    CURVE, omega=3.0, theta=0.3, k1=8.0, k2=0.5, rho12=0.2, rho1=-0.8, rho2=-0.4
)
EPS = 1 / 52


def shared(m):
    a = m.omega * m.alpha
    H, H_l = 0.5 - m.k1 * EPS, 0.5 - m.k2 * EPS
    kernel = bg.TwoFactor(
        eta=a * (1 - m.theta) * EPS ** (0.5 - H),
        H=H,
        eta_l=a * m.theta * EPS ** (0.5 - H_l),
        H_l=H_l,
        eps=EPS,
    )
    return bg.Bergomi(m.xi, m.rho1, kernel)


SHARED = replace(M, omega=2.0, theta=0.4, k1=10.0, k2=1.0, rho12=1.0, rho1=-0.7, rho2=-0.7)


def test_rejects_bad_correlations():
    with pytest.raises(ValueError, match="positive semi-definite"):
        replace(M, rho12=0.0, rho1=-0.9, rho2=-0.9)
    with pytest.raises(ValueError, match="rho12"):
        replace(M, rho12=1.0, rho1=-0.7, rho2=-0.5)
    with pytest.raises(ValueError, match="k1 > k2"):
        replace(M, k1=0.5, k2=8.0)


def test_spot_loadings_reproduce_both_correlations():
    corr_w2 = M.rho12 * M.rho1 + M.perp * M.side
    assert corr_w2 == pytest.approx(M.rho2, abs=1e-15)
    assert M.spot_corr**2 == pytest.approx(M.rho1**2 + M.side**2)


def test_alpha_gives_omega_as_instantaneous_vol_of_variance():
    dt = 1e-7
    assert M.log_var(dt) / dt == pytest.approx(M.omega**2, rel=1e-5)


def test_factor_variance_matches_simulation():
    rng = np.random.default_rng(3)
    _, (X1, X2), _ = bf.factors(M, 0.4, 50, 200_000, rng)
    v11, c12, v22 = M.factor_cov(0.4)
    C = np.cov(X1, X2)
    assert C[0, 0] == pytest.approx(v11, rel=0.01)
    assert C[0, 1] == pytest.approx(c12, rel=0.03)
    assert C[1, 1] == pytest.approx(v22, rel=0.01)


def test_vix_squared_is_the_mean_forward_variance():
    law = bf.vix_law(M, 0.1)
    u, wu = vm.window_nodes(0.1, bf.WINDOW, 16, CURVE.T)
    assert law.A @ np.exp(0.5 * (law.B1**2 + law.B2**2)) == pytest.approx(
        wu @ CURVE(u) / bf.WINDOW, rel=1e-13
    )


def test_vix_quadrature_matches_qmc():
    law = bf.vix_law(M, 0.1)
    z = ndtri(qmc.Sobol(2, scramble=True, seed=1).random(2**18))
    v = law.vix(z[:, 0], z[:, 1])
    K = law.future * np.linspace(0.8, 2.0, 7)
    assert law.future == pytest.approx(v.mean(), rel=1e-6)
    assert law.call(K) == pytest.approx(np.maximum(v[:, None] - K, 0.0).mean(axis=0), abs=1e-6)


@pytest.mark.parametrize("theta", [0.0, 0.3, 1.0])
def test_vix_quadrature_converges(theta):
    m = replace(M, theta=theta)
    K = np.linspace(0.18, 0.45, 6)
    fine = bf.vix_law(m, 0.1, n_outer=128, n_inner=128)
    coarse = bf.vix_law(m, 0.1)
    assert coarse.call(K) == pytest.approx(fine.call(K), abs=1e-12)


def test_put_call_parity():
    law = bf.vix_law(M, 0.2)
    K = np.array([0.15, 0.2, 0.3])
    assert law.call(K) - law.put(K) == pytest.approx(law.future - K, abs=1e-14)


def test_shared_driver_matches_volterra_vix_law():
    ours = bf.vix_law(SHARED, 0.1)
    ref = vm.volterra(CURVE, shared(SHARED).kernel, 0.1, tol=1e-9, n_gh=400)
    K = ours.future * np.linspace(0.8, 1.8, 6)
    assert ours.future == pytest.approx(ref.future, rel=1e-12)
    assert ours.smile(K, 0.1) == pytest.approx(ref.smile(K, 0.1), abs=3e-3)


def test_shared_driver_matches_volterra_smile():
    K = np.array([0.9, 1.0, 1.05])
    ours = bf.smile(SHARED, K, 0.1, 64, 200_000, seed=4)
    ref = bg.smile(shared(SHARED), K, 0.1, 64, 200_000, seed=3)
    se = np.hypot(ours.iv_stderr, ref.iv_stderr)
    assert np.all(np.abs(ours.iv - ref.iv) < 1e-4 + 4 * se)


def test_atm_skew_is_first_order_in_omega():
    m = replace(M, xi=0.04, omega=0.2, theta=0.4, k1=6.0, k2=0.4, rho12=0.3, rho1=-0.7, rho2=-0.5)
    K, h = np.exp([-0.01, 0.01]), 0.02

    def skew(m):
        iv = bf.smooth_iv(m, K, 0.5, 128, 200_000, seed=1)
        return (iv[1] - iv[0]) / h

    assert skew(m) - skew(replace(m, omega=0.0)) == pytest.approx(bf.atm_skew(m, 0.5), rel=0.05)


def test_mixed_estimator_agrees_with_plain_mc():
    K = np.array([0.92, 1.0, 1.04])
    mixed = bf.smile(M, K, 0.08, 32, 100_000, seed=2)
    base = bf.smile(M, K, 0.08, 32, 100_000, seed=2, estimator="base")
    assert np.all(np.abs(mixed.iv - base.iv) < 4 * np.hypot(mixed.iv_stderr, base.iv_stderr))
    assert np.all(mixed.stderr < base.stderr)


def native(m, **kw):
    p = dict(omega=m.omega, theta=m.theta, rho12=m.rho12, rho1=m.rho1, side=m.side) | kw
    rho2 = p["rho12"] * p["rho1"] + np.sqrt(1 - p["rho12"] ** 2) * p["side"]
    return replace(
        m, omega=p["omega"], theta=p["theta"], rho12=p["rho12"], rho1=p["rho1"], rho2=rho2
    )


GRAD = dict(n_steps=32, n_paths=20_000, seed=5)
STRIKES = np.array([0.9, 1.0, 1.05])


def test_gradient_prices_match_smooth_iv():
    g = bf.smooth_grad(M, STRIKES, 0.1, **GRAD)
    assert g.iv == pytest.approx(bf.smooth_iv(M, STRIKES, 0.1, **GRAD), abs=1e-13)


@pytest.mark.parametrize("name", bf.PARAMS)
def test_pathwise_gradient_matches_differences(name):
    g = bf.smooth_grad(M, STRIKES, 0.1, **GRAD)
    h = 1e-5
    v = M.side if name == "side" else getattr(M, name)
    up = bf.smooth_iv(native(M, **{name: v + h}), STRIKES, 0.1, **GRAD)
    dn = bf.smooth_iv(native(M, **{name: v - h}), STRIKES, 0.1, **GRAD)
    assert g.dparams[:, bf.PARAMS.index(name)] == pytest.approx((up - dn) / (2 * h), rel=1e-6)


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


def law_1d(a1, a2, b, n=48):
    z, wz = roots_hermitenorm(n)
    x, wx = np.polynomial.legendre.leggauss(n)
    zero = np.zeros(2)
    return bf.VixLaw(np.array([a1, a2]), zero, np.array([b, -b]), z, wz / wz.sum(), x, wx)


def test_two_sided_cut_matches_adaptive_quadrature():
    a1, a2, b = 0.02, 0.03, 0.8
    law = law_1d(a1, a2, b)
    floor = np.sqrt(2 * np.sqrt(a1 * a2))

    def payoff(z, K):
        return max(np.sqrt(a1 * np.exp(b * z) + a2 * np.exp(-b * z)) - K, 0.0) * norm.pdf(z)

    for K in (0.15, floor - 1e-3, 0.25, 0.4, 0.6):
        disc = K**4 - 4 * a1 * a2
        pts = np.log((K**2 + np.array([-1, 1]) * np.sqrt(disc)) / (2 * a1)) / b if disc > 0 else []
        ref = quad(
            payoff, -bf.EDGE, bf.EDGE, (K,), points=list(pts), epsabs=1e-14, epsrel=1e-13, limit=200
        )[0]
        assert law.call(K)[0] == pytest.approx(ref, abs=1e-12)


def test_puts_below_the_vix_floor_are_worthless():
    law = law_1d(0.02, 0.03, 0.8)
    assert law.put(np.array([0.1, 0.2])) == pytest.approx(0.0, abs=1e-14)
