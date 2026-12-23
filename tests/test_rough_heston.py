from dataclasses import astuple, replace

import numpy as np
import pytest
import synthetic
from backends import BACKENDS, needs_core
from scipy.integrate import quad, solve_ivp
from scipy.optimize import minimize
from scipy.special import gamma

from vollab import calib, fourier, iv, varswap
from vollab import rough_heston as rh
from vollab.heston import Heston

F = 100.0
K = np.array([70.0, 90.0, 100.0, 110.0, 130.0])
HESTON = Heston(0.04, 1.5, 0.05, 0.6, -0.7)
ROUGH = rh.RoughHeston(0.02, 0.3, 0.02, 0.3, -0.7, 0.1)


def as_rough(h, n_steps):
    return rh.RoughHeston(h.v0, h.kappa, h.theta, h.xi, h.rho, 0.5, n_steps)


def cos_fixed(m, T=1.0, N=256):
    interval = fourier.cos_interval(*HESTON.cumulants(T), 0.002)
    return fourier.cos(lambda u: m.cf(u, T), F, K, interval, N=N)


def atm_skew(m, T, e=0.005):
    k = e * np.sqrt(T)
    v = calib.model_vols(m, 1.0, np.exp([-k, k]), T)
    return (v[1] - v[0]) / (2 * k)


def test_mittag_leffler_special_cases():
    z = np.array([-3.0, -0.5, 0.0, 0.7])
    np.testing.assert_allclose(rh.mittag_leffler(z, 1.0), np.exp(z), rtol=1e-14)
    np.testing.assert_allclose(
        rh.mittag_leffler(z, 1.0, 2.0)[z != 0], np.expm1(z[z != 0]) / z[z != 0]
    )
    np.testing.assert_allclose(rh.mittag_leffler(-(z**2), 2.0), np.cos(z), atol=1e-14)


def test_half_is_heston_with_second_order_convergence():
    errs = [
        np.abs(cos_fixed(as_rough(HESTON, n)) - cos_fixed(HESTON)).max() for n in (100, 200, 400)
    ]
    assert errs[2] < 2e-6
    assert errs[0] / errs[1] == pytest.approx(4.0, rel=0.02)
    assert errs[1] / errs[2] == pytest.approx(4.0, rel=0.02)


def test_explicit_adams_blows_up_where_the_implicit_step_does_not():
    u = np.array([300.0, 600.0])
    with np.errstate(all="ignore"):
        h, _ = rh.fractional_adams(u, 1.0, 0.6, 0.3, 0.3, -0.7, 200, implicit=False)
    assert not np.all(np.isfinite(h[:, -1])) or np.abs(h[:, -1]).max() > 1e6
    phi = ROUGH.cf(u, 1.0)
    assert np.all(np.isfinite(phi)) and np.abs(phi).max() < 1e-8


def test_cf_is_a_martingale():
    assert ROUGH.cf(np.array(-1j), 0.5) == pytest.approx(1.0, abs=1e-10)
    assert ROUGH.cf(np.array(0.0), 0.5) == pytest.approx(1.0, abs=1e-15)


def test_mean_variance_matches_mittag_leffler():
    m = rh.RoughHeston(0.05, 1.2, 0.02, 0.3, -0.7, 0.1, 400)
    for T in (0.1, 1.0):
        c1 = fourier.cumulants(lambda u, T=T: m.cf(u, T))[0]
        assert -2 * c1 == pytest.approx(m.integrated_variance(T), rel=1e-4)


def test_mean_variance_curve():
    m = rh.RoughHeston(0.05, 1.2, 0.02, 0.3, -0.7, 0.1)
    assert m.mean_variance(0.0) == pytest.approx(0.05)
    t = np.linspace(0.0, 2.0, 2001)
    v = m.mean_variance(t)
    assert np.all(np.diff(v) < 0) and v[-1] > m.theta
    assert m.integrated_variance(2.0) == pytest.approx(np.trapezoid(v, t), rel=1e-4)


def test_prices_converge_in_steps():
    coarse = replace(ROUGH, n_steps=100).price(F, K, 0.5)
    fine = replace(ROUGH, n_steps=800).price(F, K, 0.5)
    assert np.abs(coarse - fine).max() < 2e-3
    np.testing.assert_allclose(ROUGH.price(F, K, 0.5), fine, atol=2e-4)


def test_put_call_parity():
    call, put = ROUGH.price(F, K, 0.25, 0.98), ROUGH.price(F, K, 0.25, 0.98, "put")
    np.testing.assert_allclose(call - put, 0.98 * (F - K), atol=1e-10)


def test_short_skew_matches_the_leading_asymptotic():
    m = ROUGH
    lead = m.rho * m.nu / (2 * np.sqrt(m.v0)) / gamma(m.H + 2.5)
    ratios = [atm_skew(m, T) / (lead * T ** (m.H - 0.5)) for T in (1e-3, 1e-4, 1e-6)]
    assert ratios[0] < ratios[1] < ratios[2] < 1.0
    assert ratios[2] == pytest.approx(1.0, abs=0.01)


def test_short_skew_power_law():
    T = np.array([0.002, 0.01])
    s = np.array([atm_skew(ROUGH, t) for t in T])
    slope = np.diff(np.log(-s))[0] / np.diff(np.log(T))[0]
    assert slope == pytest.approx(ROUGH.H - 0.5, abs=0.04)
    flat = np.array([atm_skew(HESTON, t) for t in T])
    assert abs(np.diff(np.log(-flat))[0] / np.diff(np.log(T))[0]) < 0.01


def test_lift_kernel_improves_with_factors():
    t = np.array([0.01, 0.1, 1.0])
    want = t ** (ROUGH.H - 0.5) / gamma(ROUGH.H + 0.5)

    def err(n):
        c, x = rh.lift_weights(ROUGH.H, n)
        return np.abs((c * np.exp(-np.outer(t, x))).sum(1) / want - 1).max()

    assert err(20) > err(80) > err(320)
    assert err(320) < 0.05


def test_one_factor_lift_at_zero_speed_is_heston():
    def lift(n):
        return rh.LiftedHeston(*astuple(HESTON), np.array([1.0]), np.array([0.0]), n)

    errs = [np.abs(cos_fixed(lift(n)) - cos_fixed(HESTON)).max() for n in (200, 400, 800)]
    assert errs[2] < 3e-5
    assert errs[0] / errs[1] == pytest.approx(4.0, rel=0.05)


def test_lift_converges_to_rough():
    T = 0.5
    want = calib.model_vols(ROUGH, F, K, T)
    errs = [
        np.abs(calib.model_vols(rh.LiftedHeston.from_rough(ROUGH, n), F, K, T) - want).max()
        for n in (10, 40, 160)
    ]
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 1.5e-3


def test_lifted_monte_carlo_converges_to_fourier():
    m = rh.LiftedHeston.from_rough(ROUGH, 20)
    T = 0.5
    want = m.price(F, K, T)
    errs = []
    for n in (50, 400):
        X, V = m.simulate(T, n, 50_000, seed=3)
        payoff = np.maximum(F * np.exp(X)[:, None] - K, 0.0)
        mc, se = payoff.mean(0), payoff.std(0) / np.sqrt(len(X))
        errs.append(np.abs(mc - want) - 4 * se)
    assert errs[0].max() > 0.05
    assert errs[1].max() < 0.04
    assert V.mean() == pytest.approx(m.theta, abs=4 * V.std() / np.sqrt(len(V)))


def test_kernel_error_matches_quadrature():
    H, T = 0.1, 1.0
    c, x = rh.lift_weights(H, 5)

    def gap(t):
        return t ** (H - 0.5) / gamma(H + 0.5) - (c * np.exp(-x * t)).sum()

    num = quad(lambda t: gap(t) ** 2, 0, T, limit=500, points=[1e-8, 1e-6, 1e-4, 1e-2])[0]
    den = T ** (2 * H) / (2 * H * gamma(H + 0.5) ** 2)
    assert rh.kernel_error(H, c, x, T) == pytest.approx(np.sqrt(num / den), rel=1e-9)
    assert rh.kernel_error(H, [1.0], [0.0], T) == pytest.approx(
        rh.kernel_error(H, [1.0], [1e-12], T), rel=1e-8
    )


def test_kernel_fit_beats_the_partition():
    errs = [rh.kernel_error(0.1, *rh.kernel_fit(0.1, n, 1.0), 1.0) for n in (1, 2, 4, 6)]
    assert all(a > b for a, b in zip(errs, errs[1:], strict=False))
    assert errs[-1] < 0.125
    assert errs[2] < rh.kernel_error(0.1, *rh.lift_weights(0.1, 40), 1.0)


def test_kernel_fit_is_the_multistart_minimum():
    H, T, n = 0.1, 1.0, 3
    rng = np.random.default_rng(0)

    def err2(z):
        return rh.kernel_error(H, np.exp(z[:n]), np.exp(z[n:]), T) ** 2

    best = min(
        minimize(
            err2,
            np.r_[rng.normal(0, 1, n), np.sort(rng.uniform(-2, 10, n))],
            method="BFGS",
            options=dict(gtol=1e-14, maxiter=5000),
        ).fun
        for _ in range(8)
    )
    c, x = rh.kernel_fit(H, n, T)
    assert np.all(c > 0) and np.all(np.diff(x) > 0)
    assert rh.kernel_error(H, c, x, T) <= np.sqrt(best) * (1 + 1e-6)


def test_kernel_l1_matches_quadrature():
    H, T = 0.1, 1.0
    c, x = rh.kernel_fit(H, 3, T)

    def gap(t):
        return abs(t ** (H - 0.5) / gamma(H + 0.5) - (c * np.exp(-x * t)).sum())

    cuts = [*rh.kernel_roots(H, c, x, T), 1e-8, 1e-6, 1e-4, 1e-2]
    num = quad(gap, 0, T, limit=1000, points=cuts)[0]
    assert len(rh.kernel_roots(H, c, x, T)) > 0
    assert rh.kernel_l1(H, c, x, T) == pytest.approx(
        num * gamma(H + 1.5) / T ** (H + 0.5), rel=1e-9
    )


def test_kernel_l1_gradient_matches_differences():
    H, T, e = 0.1, 1.0, 1e-6
    c, x = rh.kernel_fit(H, 3, T)
    _, gc, gx = rh.kernel_l1(H, c * 1.1, x * 0.9, T, grad=True)
    for i, d in enumerate(np.eye(3)):
        dc = rh.kernel_l1(H, c * 1.1 + e * d, x * 0.9, T) - rh.kernel_l1(
            H, c * 1.1 - e * d, x * 0.9, T
        )
        dx = rh.kernel_l1(H, c * 1.1, x * 0.9 + e * x * d, T) - rh.kernel_l1(
            H, c * 1.1, x * 0.9 - e * x * d, T
        )
        assert gc[i] == pytest.approx(dc / (2 * e), abs=1e-8)
        assert gx[i] == pytest.approx(dx / (2 * e * x[i]), abs=1e-8)


def test_kernel_l1_is_scale_free():
    H, T = 0.1, 0.01
    c, x = rh.kernel_fit(H, 4, 1.0, "l1")
    cT, xT = rh.kernel_fit(H, 4, T, "l1")
    np.testing.assert_allclose(cT, c * T ** (H - 0.5), rtol=1e-12)
    np.testing.assert_allclose(xT, x / T, rtol=1e-12)
    assert rh.kernel_l1(H, cT, xT, T) == pytest.approx(rh.kernel_l1(H, c, x, 1.0), rel=1e-9)


def test_each_fit_wins_in_its_own_norm():
    H, T = 0.1, 1.0
    l1 = [rh.kernel_fit(H, n, T, "l1") for n in (1, 2, 4, 6)]
    l2 = [rh.kernel_fit(H, n, T) for n in (1, 2, 4, 6)]
    errs = [rh.kernel_l1(H, c, x, T) for c, x in l1]
    assert all(a > 2 * b for a, b in zip(errs, errs[1:], strict=False))
    assert errs[-1] < 0.005
    for (c1, x1), (c2, x2) in zip(l1, l2, strict=True):
        assert rh.kernel_l1(H, c1, x1, T) < rh.kernel_l1(H, c2, x2, T)
        assert rh.kernel_error(H, c2, x2, T) < rh.kernel_error(H, c1, x1, T)


def test_kernel_fit_rejects_unknown_norm():
    with pytest.raises(ValueError, match="norm"):
        rh.kernel_fit(0.1, 2, 1.0, "L1")


def test_l1_fit_is_the_multistart_minimum():
    H, n = 0.1, 3
    rng = np.random.default_rng(0)

    def objective(z):
        c, x = np.exp(z[:n]), np.exp(z[n:])
        err, gc, gx = rh.kernel_l1(H, c, x, 1.0, grad=True)
        return err, np.r_[c * gc, x * gx]

    best = min(
        minimize(
            objective,
            np.r_[rng.normal(0, 1, n), np.sort(rng.uniform(-2, 10, n))],
            jac=True,
            method="BFGS",
        ).fun
        for _ in range(8)
    )
    c, x = rh.kernel_fit(H, n, 1.0, "l1")
    assert np.all(c > 0) and np.all(np.diff(x) > 0)
    assert rh.kernel_l1(H, c, x, 1.0) <= best * (1 + 1e-6)


@pytest.mark.parametrize(
    "norm, n, paper", [("l1", 3, 0.738), ("l1", 5, 0.140), ("l2", 3, 0.553), ("l2", 5, 0.319)]
)
def test_short_smile_error_matches_bayer_breneis(norm, n, paper):
    T = 0.01
    K = np.exp(np.linspace(-1.0, 0.5, 301) * np.sqrt(T))
    want = calib.model_vols(replace(ROUGH, n_steps=2000), 1.0, K, T, 1024)
    lift = rh.LiftedHeston(*astuple(ROUGH)[:5], *rh.kernel_fit(ROUGH.H, n, T, norm), 1600)
    got = 100 * np.abs(calib.model_vols(lift, 1.0, K, T, 1024) / want - 1).max()
    assert got == pytest.approx(paper, rel=0.02)


def test_exact_lift_step_is_unbiased_where_euler_is_not():
    T, K = 1.0, np.array([0.9, 1.0, 1.1, 1.2])
    lift = rh.LiftedHeston(0.04, 1.0, 0.04, 0.05, -0.7, *rh.kernel_fit(0.1, 6, T, "l1"), 800)
    want = lift.price(1.0, K, T, N=512)

    def z(scheme):
        X, _ = lift.simulate(T, 12, 400_000, 3, scheme)
        P = np.maximum(np.exp(X)[:, None] - K, 0.0)
        return (P.mean(0) - want) / (P.std(0) / np.sqrt(len(X)))

    assert np.abs(z("exact")).max() < 3.0
    assert z("euler").max() > 3.5


def test_fitted_lift_needs_few_factors():
    T = 0.5
    want = calib.model_vols(ROUGH, F, K, T)
    fitted = rh.LiftedHeston.from_rough(ROUGH, 4, T=2.0)
    wide = rh.LiftedHeston.from_rough(ROUGH, 20)
    gap = np.abs(calib.model_vols(fitted, F, K, T) - want).max()
    assert gap < 2.5e-3
    assert gap < np.abs(calib.model_vols(wide, F, K, T) - want).max() / 2


def mean_curve(m, horizon=2.0, n=2000):
    t = np.linspace(horizon / n, horizon, n)
    return varswap.ForwardVariance(t, np.array([m.integrated_variance(s) for s in t]))


def test_xi_with_the_mean_curve_is_flat_theta():
    m = rh.RoughHeston(0.02, 1.5, 0.05, 0.3, -0.7, 0.1)
    fv = mean_curve(m)

    def gap(n):
        x = rh.RoughHestonXi(fv, m.lam, m.nu, m.rho, m.H, n)
        return np.abs(cos_fixed(x) - cos_fixed(replace(m, n_steps=n))).max()

    errs = [gap(n) for n in (100, 200, 400)]
    assert errs[2] < 3e-5
    assert errs[0] / errs[1] > 2.5 and errs[1] / errs[2] > 2.5


def test_xi_at_one_half_with_flat_curve_is_driftless_heston():
    h = Heston(0.04, 1e-9, 0.04, 0.5, -0.6)
    fv = varswap.ForwardVariance(np.array([1.0]), np.array([0.04]))
    errs = [
        np.abs(cos_fixed(rh.RoughHestonXi(fv, 0.0, 0.5, -0.6, 0.5, n)) - cos_fixed(h)).max()
        for n in (100, 200, 400)
    ]
    assert errs[2] < 2e-6
    assert errs[0] / errs[1] == pytest.approx(4.0, rel=0.05)


def test_xi_first_cumulant_is_the_curve_integral():
    fv = varswap.ForwardVariance(np.array([0.1, 0.3, 1.0]), np.array([0.003, 0.012, 0.05]))
    m = rh.RoughHestonXi(fv, 2.0, 0.4, -0.7, 0.1)
    for T in (0.05, 0.2, 0.7, 1.5):
        c1 = fourier.cumulants(lambda u, T=T: m.cf(u, T))[0]
        assert -2 * c1 == pytest.approx(fv.integral(T), rel=1e-9)
    assert m.cf(np.array(-1j), 0.7) == pytest.approx(1.0, abs=1e-12)


def test_xi_put_call_parity():
    fv = varswap.ForwardVariance(np.array([0.1, 0.3]), np.array([0.003, 0.012]))
    m = rh.RoughHestonXi(fv, 1.0, 0.5, -0.7, 0.1)
    call, put = m.price(F, K, 0.25), m.price(F, K, 0.25, kind="put")
    np.testing.assert_allclose(call - put, F - K, atol=1e-9)


def test_calibrate_xi_recovers_the_model():
    fv = varswap.ForwardVariance(np.array([0.05, 0.2]), np.array([0.0015, 0.0075]))
    true = rh.RoughHestonXi(fv, 2.0, 0.6, -0.65, 0.15, n_steps=50)
    w = lambda k, t: calib.model_vols(true, 100.0, 100.0 * np.exp(k), t) ** 2 * t  # noqa: E731
    got = rh.calibrate_xi(synthetic.smiles(w, [0.05, 0.2]), n_steps=50)
    np.testing.assert_allclose([got.nu, got.rho, got.H], [0.6, -0.65, 0.15], atol=2e-3)
    np.testing.assert_allclose(got.xi.W, fv.W, rtol=1e-4)


def test_lifted_xi_with_a_flat_curve_is_the_lift():
    c, x = rh.kernel_fit(0.1, 4, 1.0, "l1")
    flat = varswap.ForwardVariance(np.array([2.0]), np.array([0.08]))

    def gap(n):
        lift = rh.LiftedHeston(0.04, 0.8, 0.04, 0.4, -0.7, c, x, n)
        xi = rh.LiftedHestonXi(flat, 0.8, 0.4, -0.7, 0.1, c, x, n)
        return np.abs(lift.price(F, K, 0.5) - xi.price(F, K, 0.5)).max()

    assert gap(200) < 5e-4
    assert gap(800) < gap(200) / 8


def test_lifted_xi_converges_to_rough_xi():
    fv = varswap.ForwardVariance(np.array([0.1, 0.3, 0.6]), np.array([0.003, 0.012, 0.03]))
    T = 0.5
    want = calib.model_vols(rh.RoughHestonXi(fv, 0.8, 0.4, -0.7, 0.1, 400), F, K, T)

    def gap(n):
        lift = rh.LiftedHestonXi(fv, 0.8, 0.4, -0.7, 0.1, *rh.kernel_fit(0.1, n, T, "l1"))
        return np.abs(calib.model_vols(lift, F, K, T) - want).max()

    assert gap(2) > 3 * gap(4) > 3 * gap(6)
    assert gap(6) < 1e-4


def test_kernel_table_interpolates_the_fit():
    nodes = rh.kernel_table(3)
    for H, T in ((0.0537, 1.0), (0.2234, 0.25)):
        c, x = nodes(H, T)
        best = rh.kernel_l1(H, *rh.kernel_fit(H, 3, T, "l1"), T)
        assert rh.kernel_l1(H, c, x, T) == pytest.approx(best, rel=1e-6)


def besq_moments(x, z, k):
    m = [np.polynomial.Polynomial([1.0])]
    for j in range(1, k + 1):
        m.append(np.polynomial.Polynomial([x**j]) + j * (j - 1) / 2 * m[-1].integ())
    return np.array([p(z) for p in m])


@pytest.mark.parametrize("x", [0.0, 1e-6, 0.02, 0.3])
def test_three_point_matches_the_besq_moments(x):
    def gap(z):
        y, p = rh.three_point_law(np.array([x]), z)
        assert y.min() >= 0.0
        assert p.min() >= 0.0
        return (y[None, :, 0] ** np.arange(6)[:, None]) @ p[:, 0] - besq_moments(x, z, 5)

    g, g2 = gap(0.01), gap(0.005)
    assert np.abs(g[:5]).max() < 1e-15
    assert abs(g[5]) < 1e-6
    if x > 0:
        assert 7.5 < g[5] / g2[5] < 16.5


def test_three_point_draws_follow_the_law():
    x = np.full(400_000, 0.02)
    y, p = rh.three_point_law(x[:1], 0.01)
    draws = rh.three_point(x, 0.01, np.random.default_rng(0).random(len(x)))
    freq = np.array([np.mean(draws == v) for v in y[:, 0]])
    assert freq == pytest.approx(p[:, 0], abs=4 * np.sqrt(0.25 / len(x)))


def test_three_point_never_goes_negative():
    x = np.concatenate([[0.0], np.geomspace(1e-14, 5, 40)])
    for z in np.linspace(3.7e-4, 0.7, 400):
        y, p = rh.three_point_law(x, z)
        assert y.min() >= 0.0 and p.min() >= 0.0
        assert y[0, 0] == p[1, 0] == p[2, 0] == 0.0


def test_three_point_absorbs_at_zero():
    assert np.all(rh.three_point(np.zeros(5), 0.3, np.linspace(0.05, 0.95, 5)) == 0.0)


def test_drift_flow_is_the_ode_solution():
    m = rh.LiftedHeston(0.03, 0.8, 0.05, 0.3, -0.7, *rh.kernel_fit(0.1, 3, 1.0, "l1"))
    P, q = m.drift_flow(0.2)
    z0 = np.array([0.01, -0.02, 0.005])
    A = -np.diag(m.x) - m.lam * m.c[None, :]
    b = m.lam * (m.theta - m.v0)
    sol = solve_ivp(lambda t, z: A @ z + b, (0, 0.2), z0, rtol=1e-12, atol=1e-14)
    assert P @ z0 + q == pytest.approx(sol.y[:, -1], rel=1e-9, abs=1e-13)


def test_weak_scheme_at_zero_speed_is_heston_without_feller():
    h = HESTON
    m = rh.LiftedHeston(h.v0, h.kappa, h.theta, h.xi, h.rho, np.ones(1), np.zeros(1))
    T, K = 1.0, np.array([0.8, 0.9, 1.0, 1.1, 1.2])
    want = h.price(1.0, K, T)
    X, V = m.simulate(T, 8, 400_000, seed=5, scheme="weak")
    P = np.maximum(np.exp(X)[:, None] - K, 0.0)
    assert np.abs(P.mean(0) - want).max() < 3 * (P.std(0) / np.sqrt(len(X))).max()
    EV = h.theta + (h.v0 - h.theta) * np.exp(-h.kappa * T)
    assert V.mean() == pytest.approx(EV, abs=3 * V.std() / np.sqrt(len(V)))
    assert V.min() >= 0.0


BL2 = (np.array([0.76733, 3.2294]), np.array([0.05, 8.7171]))


def test_weak_scheme_reproduces_bayer_breneis_table_2():
    m = rh.LiftedHeston(0.02, 0.3, 0.02 / 0.3, 0.3, -0.7, *BL2, 2000)
    T, K = 1.0, np.exp(np.linspace(-0.1, 0.05, 16))
    want = iv.implied_vol(m.price(1.0, K, T, N=1024), 1.0, K, T, 0.0)

    def err(M, scheme):
        X, V = m.simulate(T, M, 400_000, seed=1, scheme=scheme)
        P = np.maximum(np.exp(X)[:, None] - K, 0.0).mean(0)
        return np.abs(iv.implied_vol(P, 1.0, K, T, 0.0) / want - 1).max(), V

    e8, V = err(8, "weak")
    e16, _ = err(16, "weak")
    assert V.min() >= 0.0
    assert e16 < 0.01
    assert e8 / e16 > 2.5
    assert err(16, "euler")[0] > 0.05


def test_unknown_scheme_is_rejected():
    with pytest.raises(ValueError):
        rh.LiftedHeston.from_rough(ROUGH, 4).simulate(1.0, 4, 10, scheme="milstein")


@pytest.mark.parametrize("backend", BACKENDS)
def test_monitored_weak_paths_price_the_smile(backend):
    m = rh.LiftedHeston(0.02, 0.3, 0.02 / 0.3, 0.3, -0.7, *BL2, 2000)
    T, K = 1.0, np.exp(np.linspace(-0.1, 0.05, 16))
    want = iv.implied_vol(m.price(1.0, K, T, N=1024), 1.0, K, T, 0.0)
    X, lo, hi, V = m.monitored(T, 32, 400_000, every=4, seed=2, backend=backend)
    P = np.maximum(np.exp(X)[:, None] - K, 0.0).mean(0)
    assert np.abs(iv.implied_vol(P, 1.0, K, T, 0.0) / want - 1).max() < 0.005
    assert np.all(lo <= np.minimum(X, 0.0)) and np.all(hi >= np.maximum(X, 0.0))
    assert V.min() >= 0.0


@needs_core
def test_cpp_and_numpy_weak_barriers_agree():
    T = 0.25
    m = rh.LiftedHeston(0.02, 0.3, 0.02 / 0.3, 0.3, -0.7, *rh.kernel_fit(0.1, 6, T, "l1"))

    def down_out(backend, seed):
        X, lo, _, _ = m.monitored(T, 42, 200_000, every=2, seed=seed, backend=backend)
        P = np.maximum(1.0 - np.exp(X), 0.0) * (lo > np.log(0.9))
        return P.mean(), P.std() / np.sqrt(len(P))

    (a, sa), (b, sb) = down_out("numpy", 1), down_out("cpp", 1)
    assert abs(a - b) < 4 * np.hypot(sa, sb)
    with pytest.raises(ValueError):
        m.monitored(T, 42, 10, every=4)


@pytest.mark.parametrize("norm", ["l1", "l2"])
def test_capped_fit_trades_error_for_slower_nodes(norm):
    H, T = 0.1, 0.25

    def error(c, x):
        return rh.kernel_l1(H, c, x, T) if norm == "l1" else rh.kernel_error(H, c, x, T)

    free = rh.kernel_fit(H, 4, T, norm)
    loose = rh.kernel_fit(H, 4, T, norm, 2 * free[1].max())
    assert error(*loose) == pytest.approx(error(*free), rel=1e-4)
    errs = []
    for cap in (500.0, 100.0, 20.0):
        c, x = rh.kernel_fit(H, 4, T, norm, cap)
        assert x.max() <= cap * (1 + 1e-9)
        errs.append(error(c, x))
    assert error(*free) < errs[0] < errs[1] < errs[2]
