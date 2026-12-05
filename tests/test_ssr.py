from dataclasses import astuple, replace

import numpy as np
import pytest
from scipy.integrate import dblquad, quad
from scipy.interpolate import CubicSpline

from vollab import bergomi, calib, ssr, surface
from vollab import nfactor as nf
from vollab import rbergomi as rb
from vollab import rough_heston as rh
from vollab.heston import Heston
from vollab.history import Series
from vollab.varswap import ForwardVariance


def fast(xi=0.04, **kw):
    p = dict(nu=3.0, eta=1.0, rho=0.3, chi=0.5, nu0=6.0, k0=50.0, k1=8.0, k2=0.35)
    p |= dict(rho0=-0.7, rho1=-0.5, rho2=-0.2) | kw
    return nf.FastMixture(xi, **p)


def two(scale=1.0, xi=0.04):
    return nf.OUBergomi(xi, [1.0], [[0.3 * scale, 0.1 * scale]], [8.0, 0.35], [-0.6, -0.3])


@pytest.mark.parametrize("H", [0.05, 0.1, 0.3, 0.5])
def test_power_law_is_h_plus_three_halves(H):
    R = ssr.first_order(lambda u: u ** (H - 0.5), [0.01, 0.25, 2.0])
    assert R == pytest.approx(H + 1.5, rel=1e-7)


def test_exponential_limits():
    k = 10.0
    R = ssr.first_order(lambda u: np.exp(-k * u), [1e-5, 100.0])
    assert R[0] == pytest.approx(2.0, abs=1e-4)
    assert R[1] == pytest.approx(1000.0 / 999.0, rel=1e-9)


def test_kernel_bergomi_one_factor_matches_closed_form():
    K = bergomi.OneFactor(eta=1.5, H=0.1)
    m = nf.OUBergomi(0.04, [1.0], [[K(0.0)]], [K.decay], [-0.8])
    T = np.array([0.02, 0.1, 0.5, 1.5])
    assert nf.ssr_first_order(m, T) == pytest.approx(ssr.first_order(K, T), rel=1e-6)


def test_first_order_flat_matches_kernel_formula():
    m = fast().ou
    lr = m.first_order() * m.rho

    def kappa(u):
        return float(np.sum(lr * np.exp(-m.k * u)))

    T = np.array([0.01, 0.08, 0.5, 1.0])
    assert nf.ssr_first_order(m, T) == pytest.approx(ssr.first_order(kappa, T), rel=1e-6)


def test_first_order_skew_matches_atm_skew_on_flat_curve():
    m = fast()
    T = np.array([0.02, 0.25, 1.0])
    skew = np.array([nf._first(m.ou, t, 4096)[1] for t in T])
    assert skew == pytest.approx(nf.atm_skew(m, T), rel=1e-6)


def test_first_order_with_curve_against_double_quadrature():
    def xi(u):
        return 0.02 + 0.03 * (1 - np.exp(-2.0 * np.asarray(u)))

    m = two(xi=xi)
    lr = m.first_order() * m.rho

    def kappa(u):
        return float(np.sum(lr * np.exp(-m.k * u)))

    T = 0.7
    var = quad(xi, 0.0, T)[0] / T
    level = quad(lambda u: xi(u) * kappa(u), 0.0, T, epsrel=1e-12)[0]
    ramp = dblquad(lambda u, t: np.sqrt(xi(t)) * xi(u) * kappa(u - t), 0.0, T, lambda t: t, T)[0]
    beta = level / (2 * T * np.sqrt(var * xi(0.0)))
    skew = ramp / (2 * var**1.5 * T * T)
    assert nf._first(m, T, 4096) == pytest.approx((beta, skew), rel=1e-6)


def test_shock_on_one_term_is_a_new_curve():
    m = two()
    h = np.array([0.4, -0.3])
    b = m.B[0]

    def curve(u):
        return 0.04 * np.exp(np.exp(-np.multiply.outer(np.asarray(u), m.k)) @ (b * h))

    moved = nf.OUBergomi(curve, m.w, m.B, m.k, m.rho)
    K = np.exp(np.linspace(-0.2, 0.1, 5))
    a = nf.smooth_iv(nf.shock(m, h), K, 0.4, 32, 4000, seed=3)
    assert a == pytest.approx(nf.smooth_iv(moved, K, 0.4, 32, 4000, seed=3), rel=1e-12)


def test_zero_shock_changes_nothing():
    m = fast()
    K = np.exp([-0.05, 0.0, 0.05])
    a = nf.smooth_iv(nf.shock(m, np.zeros(3)), K, 0.1, 32, 4000, seed=1)
    assert a == pytest.approx(nf.smooth_iv(m, K, 0.1, 32, 4000, seed=1), rel=1e-14)


def test_shock_shape_checked():
    with pytest.raises(ValueError, match="shape"):
        nf.shock(two(), [0.1])


@pytest.mark.parametrize("scale", [0.1, 1.0])
def test_exact_matches_first_order_at_small_vol_of_vol(scale):
    m = two(scale)
    r = nf.ssr(m, [0.1, 0.5], 64, 20_000, seed=0)
    assert r.ratio == pytest.approx(nf.ssr_first_order(m, [0.1, 0.5]), rel=5e-3 * scale + 1e-3)


def test_exact_is_seed_stable_and_near_first_order_on_fast_factor():
    m = fast()
    a, b = (nf.ssr(m, 0.1, 64, 20_000, seed=s) for s in (0, 1))
    assert a.ratio == pytest.approx(b.ratio, rel=0.05)
    assert a.ratio == pytest.approx(nf.ssr_first_order(m, 0.1), rel=0.06)
    assert a.skew < 0.0 and a.beta < 0.0


def test_exact_atm_close_to_root_mean_variance():
    r = nf.ssr(two(), 0.25, 32, 10_000, seed=0)
    assert r.atm == pytest.approx(0.2, abs=2e-3)


def series(d, x):
    return Series(np.asarray(d, dtype="datetime64[D]"), np.asarray(x, dtype=float))


def test_beta_recovers_exact_linear_relation():
    rng = np.random.default_rng(0)
    d = np.arange("2025-01-01", "2025-03-01", dtype="datetime64[D]")
    x = np.cumsum(rng.normal(0.0, 0.01, len(d)))
    spot = series(d, 100.0 * np.exp(x))
    vol = series(d, 0.2 - 1.3 * x)
    b = ssr.beta(vol, spot, d[0], d[-1])
    assert b.beta == pytest.approx(-1.3, rel=1e-10)
    assert b.se < 1e-10 and b.n == len(d) - 1


def test_beta_window_and_alignment():
    rng = np.random.default_rng(1)
    d = np.arange("2025-01-01", "2026-01-01", dtype="datetime64[D]")
    x = np.cumsum(rng.normal(0.0, 0.01, len(d)))
    noise = rng.normal(0.0, 0.004, len(d))
    spot = series(d, np.exp(x))
    vol = series(d[::2], (0.2 - 0.9 * x + noise)[::2])
    b = ssr.beta(vol, spot, d[30], d[300])
    assert abs(b.beta + 0.9) < 4 * b.se
    assert b.n == len(range(30, 301, 2)) - 1


def test_beta_needs_data():
    d = np.arange("2025-01-01", "2025-01-10", dtype="datetime64[D]")
    s = series(d, np.linspace(1, 2, len(d)))
    with pytest.raises(ValueError, match="at least 3"):
        ssr.beta(s, s, d[0], d[2])


def smile(T, skew):
    K = 100.0 * np.exp(np.linspace(-0.3, 0.2, 61))
    k = np.log(K / 100.0)
    iv = 0.2 + skew * k + 0.4 * k**2
    return surface.Smile(np.datetime64("2026-12-01"), T, 100.0, 1.0, K, iv, iv, iv, K, K)


def test_smile_skew_reads_linear_coefficient():
    assert ssr.smile_skew(smile(0.1, -0.7)) == pytest.approx(-0.7, rel=1e-10)


def test_skew_at_interpolates_power_law():
    T = np.array([0.02, 0.08, 0.32])
    smiles = [smile(t, -0.2 * t**-0.4) for t in T[::-1]]
    assert ssr.skew_at(smiles, [0.04, 0.16]) == pytest.approx(-0.2 * np.array([0.04, 0.16]) ** -0.4)


HESTON = Heston(0.04, 1.5, 0.06, 0.6, -0.7)


def rough(nu=0.3, lam=0.3, H=0.1, n=200):
    return rh.RoughHeston(0.04, lam, 0.04, nu, -0.7, H, n)


def test_affine_heston_against_bumped_prices():
    T, k, e = 0.5, 1e-4, 1e-5
    out = ssr.affine(HESTON, [T])
    v = calib.model_vols(HESTON, 1.0, np.exp([-k, 0.0, k]), T)
    up, dn = (calib.model_vols(replace(HESTON, v0=HESTON.v0 + d), 1.0, [1.0], T) for d in (e, -e))
    assert out.atm[0] == pytest.approx(v[1], rel=1e-7)
    assert out.skew[0] == pytest.approx((v[2] - v[0]) / (2 * k), rel=1e-5)
    assert out.beta[0] == pytest.approx(HESTON.rho * HESTON.xi * (up - dn)[0] / (2 * e), rel=1e-5)


def test_affine_quadrature_converged():
    T = [0.01, 2.0]
    base = ssr.affine(HESTON, T).ratio
    for panels, order in ((64, 16), (32, 32)):
        assert ssr.affine(HESTON, T, panels, order).ratio == pytest.approx(base, rel=1e-10)


def test_affine_heston_short_end_is_two():
    assert ssr.affine(HESTON, [1e-4]).ratio[0] == pytest.approx(2.0, abs=2e-3)


def test_rough_at_one_half_is_heston():
    m = rh.RoughHeston(*astuple(HESTON)[:4], HESTON.rho, 0.5, 400)
    T = [0.1, 1.0]
    assert ssr.affine(m, T).ratio == pytest.approx(ssr.affine(HESTON, T).ratio, rel=2e-6)


def test_rough_skew_against_bumped_strikes():
    m, T, k = rough(n=400), 0.25, 1e-3
    v = calib.model_vols(m, 1.0, np.exp([-k, 0.0, k]), T)
    out = ssr.affine(m, [T])
    assert out.atm[0] == pytest.approx(v[1], rel=1e-7)
    assert out.skew[0] == pytest.approx((v[2] - v[0]) / (2 * k), rel=1e-4)


def test_rough_shock_is_the_resolvent_convolution():
    m, T = rough(nu=0.4, lam=2.0, n=800), 0.5
    a = np.array([1.0, 5.0, 20.0]) - 0.5j
    h, f = rh.fractional_adams(a, T, m.alpha, m.lam, m.nu, m.rho, m.n_steps)
    tau = np.linspace(0.0, T, m.n_steps + 1)
    dpsi = m.exponents(a, T)[1]

    def conv(g, part):
        def f(s):
            return m.nu * rh.mittag_leffler(-m.lam * s**m.alpha, m.alpha, m.alpha) * part(g(T - s))

        return quad(f, 0.0, T, weight="alg", wvar=(m.alpha - 1.0, 0.0), limit=200)[0]

    for i in range(len(a)):
        g = CubicSpline(tau, f[i] + m.lam * h[i])
        parts = [conv(g, p) for p in (np.real, np.imag)]
        assert complex(*parts) == pytest.approx(dpsi[i], rel=1e-5)


def test_rough_short_end_tends_to_h_plus_three_halves():
    m = rough()
    gap = ssr.affine(m, [1e-6, 1e-8, 1e-10]).ratio - (m.H + 1.5)
    assert np.all(gap > 0) and gap[-1] < 2e-3
    assert gap[1] / gap[0] == pytest.approx(100.0 ** (-2 * m.H), rel=0.05)


@pytest.mark.parametrize("lam", [0.0, 2.0])
def test_rough_small_vol_of_vol_is_first_order(lam):
    T = [0.1, 1.0]
    a = 0.6
    first = ssr.first_order(lambda u: u ** (a - 1) * rh.mittag_leffler(-lam * u**a, a, a), T)
    gaps = [np.abs(ssr.affine(rough(nu, lam), T).ratio - first).max() for nu in (0.1, 0.001)]
    assert gaps[0] > 5e-3
    assert gaps[1] < 2e-4


def test_rough_xi_with_flat_curve_matches_rough():
    m = rough(lam=0.0)
    flat = rh.RoughHestonXi(ForwardVariance(np.array([5.0]), np.array([0.2])), 0.0, 0.3, -0.7, 0.1)
    T = [0.05, 1.0]
    assert ssr.affine(flat, T).ratio == pytest.approx(ssr.affine(m, T).ratio, rel=1e-6)


def test_lift_ssr_converges_to_rough():
    m, T = rough(), [0.05, 1.0]
    want = ssr.affine(m, T).ratio
    errs = [
        np.abs(ssr.affine(rh.LiftedHeston.from_rough(m, n), T).ratio - want).max()
        for n in (10, 40, 160)
    ]
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 1e-2


def test_cutoff_refuses_a_blown_up_riccati():
    m = rh.LiftedHeston.from_rough(rough(), 10, n_steps=4)
    with pytest.raises(ValueError, match="above 1"):
        ssr.affine(m, [2.0])


def rising(t):
    return 0.03 + 0.02 * np.asarray(t, dtype=float)


def test_rbergomi_first_order_flat_closed_forms():
    m, T = rb.RoughBergomi(0.04, 1.9, 0.1, -0.9), 0.1
    c = m.rho * m.eta * np.sqrt(2 * m.H) * T ** (m.H - 0.5) / (2 * (m.H + 0.5))
    assert rb.ssr_parts(m, T) == pytest.approx((c, c / (m.H + 1.5)), rel=1e-5)
    assert rb.ssr_first_order(m, [0.01, 1.0]) == pytest.approx(m.H + 1.5, rel=1e-5)


def test_rbergomi_first_order_with_curve_against_quadrature():
    m, T = rb.RoughBergomi(rising, 1.5, 0.1, -0.8), 0.5
    a, c = m.H + 0.5, m.rho * m.eta * np.sqrt(2 * m.H)
    w = quad(rising, 0.0, T)[0] / T

    def inner(t):
        return quad(rising, t, T, weight="alg", wvar=(a - 1.0, 0.0))[0] if t < T else 0.0

    beta = c * inner(0.0) / (2 * T * np.sqrt(w * rising(0.0)))
    skew = c * quad(lambda t: np.sqrt(rising(t)) * inner(t), 0.0, T, limit=200)[0]
    assert rb.ssr_parts(m, T) == pytest.approx((beta, skew / (2 * w**1.5 * T * T)), rel=1e-5)


def test_rbergomi_shock_cells_integrate_the_kernel():
    m, T, n, e = rb.RoughBergomi(rising, 1.5, 0.1, -0.8), 0.5, 64, 1e-3
    t = np.arange(n) * (T / n)
    log = np.log(rb.shock(m, e, T / n).forward_variance(t) / rising(t))
    a = m.H + 0.5
    assert log.sum() * (T / n) == pytest.approx(e * m.eta * np.sqrt(2 * m.H) * T**a / a, rel=1e-12)
    assert rb.shock(m, 0.0, T / n).forward_variance(t) == pytest.approx(rising(t), rel=1e-15)


def test_rbergomi_exact_matches_first_order_at_small_eta():
    m, T = rb.RoughBergomi(rising, 0.03, 0.1, -0.8), [0.1, 0.5]
    out = rb.ssr(m, T, 64, 20_000, seed=1)
    assert out.ratio == pytest.approx(rb.ssr_first_order(m, T), abs=2e-3)


def test_rbergomi_exact_is_seed_stable():
    m, T = rb.RoughBergomi(0.04, 1.0, 0.1, -0.8), [0.1, 0.5]
    a, b = (rb.ssr(m, T, 64, 40_000, seed=s) for s in (1, 2))
    assert a.ratio == pytest.approx(b.ratio, rel=0.05)
    assert a.beta == pytest.approx(b.beta, rel=0.02)
    assert a.atm == pytest.approx(b.atm, rel=1e-2)
