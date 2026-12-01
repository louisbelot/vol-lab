import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad, trapezoid
from scipy.special import roots_hermitenorm
from scipy.stats import ncx2

from vollab import bergomi as bg
from vollab import heston, varswap
from vollab import quintic as qn
from vollab import rbergomi as rb
from vollab import rbergomi2 as r2
from vollab import vixmodel as vm

H0 = heston.Heston(v0=0.04, kappa=3.0, theta=0.05, xi=1.2, rho=-0.7)
CURVE = varswap.ForwardVariance(np.array([0.05, 0.12, 0.3]), np.array([0.003, 0.0072, 0.0162]))
R2 = r2.RoughTwoFactor(CURVE, nu=2.5, eta=1.2, rho=0.3, chi=0.5, H=0.1, rho1=-0.7)
Q0 = qn.Quintic(CURVE, -0.68, -0.036, (0.59, 1.0, 0.29, 0.055))


def heston_parts(h, T):
    k = h.kappa
    c = h.xi**2 * -np.expm1(-k * T) / (4 * k)
    df, nc = 4 * k * h.theta / h.xi**2, h.v0 * np.exp(-k * T) / c
    b = -np.expm1(-k * vm.WINDOW) / (k * vm.WINDOW)
    return c, df, nc, b


def test_window_nodes_integrate_a_stepped_curve_exactly():
    T = 0.04
    u, w = vm.window_nodes(T, breaks=CURVE.T)
    assert w.sum() == pytest.approx(vm.WINDOW, rel=1e-14)
    ref = CURVE.integral(T + vm.WINDOW) - CURVE.integral(T)
    assert w @ CURVE(u) == pytest.approx(ref, rel=1e-13)
    assert np.all((u > T) & (u < T + vm.WINDOW))


def test_heston_second_moment_is_exact():
    T = 0.1
    _, _, _, b = heston_parts(H0, T)
    Ev = H0.theta + (H0.v0 - H0.theta) * np.exp(-H0.kappa * T)
    law = vm.heston(H0, T)
    assert law.second_moment == pytest.approx(H0.theta + (Ev - H0.theta) * b, rel=1e-12)


def test_heston_prices_match_direct_integration():
    T = 0.1
    c, df, nc, b = heston_parts(H0, T)
    law = vm.heston(H0, T)

    def price(f):
        def g(y):
            return f(np.sqrt(H0.theta + (c * y - H0.theta) * b)) * ncx2.pdf(y, df, nc)

        return quad(g, 0, 1, limit=400)[0] + quad(g, 1, np.inf, limit=400)[0]

    assert law.future == pytest.approx(price(lambda v: v), abs=2e-6)
    for K in (0.15, 0.2, 0.3):
        assert law.call(K)[0] == pytest.approx(price(lambda v, K=K: max(v - K, 0.0)), abs=3e-6)


def test_heston_vix_smile_slopes_down():
    law = vm.heston(H0, 0.1)
    iv = law.smile([0.15, 0.2, 0.25, 0.3], 0.1)
    assert np.all(np.diff(iv) < 0.0)


def exp_cov(K, T, a, b):
    out = 0.0
    for f in K.factors if isinstance(K, bg.TwoFactor) else (K,):
        for g in K.factors if isinstance(K, bg.TwoFactor) else (K,):
            cf, cg = f.eta * f.eps ** (f.H - 0.5), g.eta * g.eps ** (g.H - 0.5)
            s = f.decay + g.decay
            out = out + cf * cg * np.exp(-f.decay * a - g.decay * b) * -np.expm1(-s * T) / s
    return out


@pytest.mark.parametrize("K", [bg.OneFactor(0.75, -0.36), bg.TwoFactor(0.43, -0.5, 0.98)])
def test_covariance_matches_the_exponential_closed_form(K):
    T, lag = 0.1, np.linspace(0.001, vm.WINDOW, 7)
    C = vm.volterra_cov(K, T, lag)
    ref = exp_cov(K, T, lag[:, None], lag[None, :])
    assert np.abs(C - ref).max() <= 1e-10 * np.abs(ref).max()


def test_rough_covariance_diagonal_matches_the_closed_form():
    eta, H, T = 1.9, 0.1, 0.1
    lag = np.array([1e-4, 0.003, 0.04])
    C = vm.volterra_cov(vm.rough_kernel(eta, H), T, lag)
    ref = eta**2 * ((lag + T) ** (2 * H) - lag ** (2 * H))
    assert np.diag(C) == pytest.approx(ref, rel=1e-8)


def ou_vix(K, T, z):
    s = np.sqrt(exp_cov(K, T, 0.0, 0.0))
    a = np.linspace(0.0, vm.WINDOW, 4001)
    load = exp_cov(K, T, a, 0.0) / s
    var = exp_cov(K, T, a, a)
    out = []
    for zc in np.array_split(z, len(z) // 10_000 + 1):
        f = 0.04 * np.exp(zc[:, None] * load - 0.5 * var)
        out.append(np.sqrt(trapezoid(f, a, axis=1) / vm.WINDOW))
    return np.concatenate(out)


def test_one_factor_law_matches_an_exact_ou_sample():
    K, T = bg.OneFactor(0.75, -0.36), 0.1
    law = vm.volterra(0.04, K, T)
    vix = ou_vix(K, T, np.random.default_rng(3).standard_normal(400_000))
    se = vix.std() / np.sqrt(len(vix))
    assert law.future == pytest.approx(vix.mean(), abs=4 * se)
    for strike in (0.17, 0.2, 0.25):
        pay = np.maximum(vix - strike, 0.0)
        se = pay.std() / np.sqrt(len(pay))
        assert law.call(strike)[0] == pytest.approx(pay.mean(), abs=4 * se + 1e-6)


@pytest.mark.parametrize(
    "m",
    [
        bg.Bergomi(CURVE, -0.7, bg.OneFactor(0.75, -0.36)),
        bg.Bergomi(CURVE, -0.7, bg.TwoFactor(0.43, -0.5, 0.98)),
        rb.RoughBergomi(CURVE, eta=1.9, H=0.1, rho=-0.9),
        Q0,
    ],
    ids=["one", "two", "rough", "quintic"],
)
def test_second_moment_is_the_forward_variance(m):
    T = 0.04
    ref = (CURVE.integral(T + vm.WINDOW) - CURVE.integral(T)) / vm.WINDOW
    tol = 1e-3 if isinstance(m, rb.RoughBergomi) else 1e-10
    assert vm.law(m, T).second_moment == pytest.approx(ref, rel=tol)


def test_short_window_rough_vix_is_lognormal():
    eta, H, T = 1.5, 0.4, 0.1
    law = vm.volterra(0.04, vm.rough_kernel(eta, H), T, window=1e-9, n=4)
    iv = law.smile(np.array([0.16, 0.2, 0.25]), T)
    assert iv == pytest.approx(0.5 * eta * T**H / np.sqrt(T), rel=2e-3)


def test_quintic_vix_squared_matches_the_binomial_expansion():
    T = 0.04
    m = Q0
    law = vm.quintic(m, T, n_gh=40)
    z, _ = roots_hermitenorm(40)
    x = np.sqrt(m.var(T)) * z
    a0, a1, a3, a5 = m.alpha
    q = np.polynomial.polynomial.polypow([a0, a1, 0, a3, 0, a5], 2)
    u, w = vm.window_nodes(T, breaks=CURVE.T)
    vix2 = np.zeros_like(x)
    for uj, wj in zip(u, w, strict=True):
        c, s2 = np.exp(-m.decay * (uj - T)), m.var(uj - T)
        cond = np.zeros_like(x)
        for n, qk in enumerate(q):
            for i in range(0, n + 1):
                j = n - i
                if j % 2 == 0:
                    moment = s2 ** (j // 2) * np.prod(np.arange(j - 1, 0, -2), initial=1.0)
                    cond += qk * math.comb(n, i) * (c * x) ** i * moment
        vix2 += wj * CURVE(uj) / m.g(uj) * cond
    assert law.vix**2 == pytest.approx(vix2 / vm.WINDOW, rel=1e-10)


def test_constant_polynomial_gives_a_deterministic_vix():
    m = qn.Quintic(0.04, -0.7, 0.1, (1.0, 0.0, 0.0, 0.0))
    law = vm.law(m, 0.1)
    assert np.ptp(law.vix) < 1e-12
    assert law.future == pytest.approx(0.2, rel=1e-12)


def test_quintic_vix_smile_slopes_up():
    law = vm.quintic(Q0, 0.04)
    F = law.future
    iv = law.smile(F * np.array([1.0, 1.2, 1.5, 2.0]), 0.04)
    assert np.all(np.diff(iv) > 0.0)


def test_put_call_parity_on_the_law():
    law = vm.law(H0, 0.1)
    K = np.array([0.12, 0.2, 0.35])
    assert law.call(K) - law.put(K) == pytest.approx(law.future - K, abs=1e-14)


def test_rough_dispatch_uses_the_rough_kernel():
    m = rb.RoughBergomi(0.04, eta=1.9, H=0.1, rho=-0.9)
    a = vm.law(m, 0.05)
    b = vm.volterra(0.04, vm.rough_kernel(1.9, 0.1), 0.05)
    assert a.future == b.future


def test_rejects_unknown_models():
    with pytest.raises(TypeError):
        vm.law(object(), 0.1)


RB = rb.RoughBergomi(rb.stepped([0.05, 0.12, 0.3], [0.03, 0.045, 0.05]), eta=1.8, H=0.1, rho=-0.7)


@pytest.mark.parametrize("T", [0.01, 0.06, 0.15])
def test_rough_future_matches_the_gaussian_law(T):
    ref = vm.law(RB, T, n=16, n_qmc=2**16).future
    assert vm.rough_future(RB, T, n_qmc=2**15).price == pytest.approx(ref, rel=5e-5)


@pytest.mark.parametrize("T", [0.01, 0.06])
def test_rough_future_gradient_matches_bumps(T):
    g = vm.rough_future(RB, T)
    h = 1e-6

    def bump(**kw):
        return vm.rough_future(replace(RB, **kw), T).price

    assert g.deta == pytest.approx((bump(eta=1.8 + h) - bump(eta=1.8 - h)) / (2 * h), rel=1e-7)
    assert g.dH == pytest.approx((bump(H=0.1 + 1e-4) - bump(H=0.1 - 1e-4)) / 2e-4, rel=1e-5)
    for j, e in enumerate(np.eye(3) * h):
        up = bump(xi=rb.stepped(RB.xi.T, RB.xi.xi + e))
        dn = bump(xi=rb.stepped(RB.xi.T, RB.xi.xi - e))
        assert g.dxi[j] == pytest.approx((up - dn) / (2 * h), rel=1e-7, abs=1e-12)


def test_rough_future_loads_only_the_knots_under_its_window():
    assert np.flatnonzero(vm.rough_future(RB, 0.06).dxi).tolist() == [1, 2]
    assert np.flatnonzero(vm.rough_future(RB, 0.2).dxi).tolist() == [2]


def test_rough_future_without_vol_of_vol_is_the_window_average():
    flat = replace(RB, eta=1e-8)
    g = vm.rough_future(flat, 0.03)
    u, w = vm.window_nodes(0.03, breaks=RB.xi.T)
    assert g.price == pytest.approx(np.sqrt(w @ RB.xi(u) / vm.WINDOW), rel=1e-12)


def test_rough_future_needs_a_stepped_curve():
    with pytest.raises(TypeError, match="stepped"):
        vm.rough_future(replace(RB, xi=0.04), 0.1)


@pytest.mark.parametrize("T", [0.02, 0.1, 0.25])
def test_two_factor_second_moment_is_the_forward_variance(T):
    u, w = vm.window_nodes(T, breaks=CURVE.T)
    target = CURVE(u) @ w / vm.WINDOW
    assert vm.law(R2, T, n_qmc=2**16).second_moment == pytest.approx(target, rel=1e-3)


@pytest.mark.parametrize("H", [0.1, 0.3])
def test_two_factor_short_time_atm_vol_matches_the_limit(H):
    m = replace(R2, xi=0.04, H=H)
    s = np.sqrt(2 * H)
    psi = np.hypot(m.chi * m.nu + (1 - m.chi) * m.eta * m.rho, (1 - m.chi) * m.eta * m.rhobar)
    limit = vm.WINDOW ** (H - 0.5) / (2 * H + 1) * s * psi
    law = vm.law(m, 1e-6, n=64)
    assert law.smile(law.future, 1e-6)[0] == pytest.approx(limit, rel=5e-3)


def test_two_factor_with_chi_one_is_the_rough_law():
    m = replace(R2, chi=1.0, eta=0.4)
    a = vm.law(rb.RoughBergomi(CURVE, eta=m.nu, H=m.H, rho=-0.7), 0.1).future
    assert vm.law(m, 0.1).future == pytest.approx(a, rel=1e-3)


def test_two_factor_vix_smile_slopes_up_where_rough_is_flat():
    flat = replace(R2, xi=0.04, nu=1.5, eta=1.5, rho=1.0, chi=1.0)
    mixed = replace(R2, xi=0.04, nu=4.0, eta=0.8, rho=0.0, chi=0.3)
    slope = []
    for m in (flat, mixed):
        law = vm.law(m, 0.1)
        iv = law.smile(law.future * np.array([0.9, 1.6]), 0.1)
        slope.append(iv[1] - iv[0])
    assert abs(slope[0]) < 0.03
    assert slope[1] > 0.3


def test_rough_smile_matches_the_gaussian_law():
    T = 0.06
    law = vm.law(RB, T, n=16, n_qmc=2**16)
    K = law.future * np.array([0.9, 1.0, 1.2, 1.6])
    g = vm.rough_smile(RB, T, K, n_qmc=2**15)
    assert g.F == pytest.approx(law.future, rel=5e-5)
    assert g.iv == pytest.approx(law.smile(K, T), abs=2e-3)


def test_rough_smile_jacobian_matches_bumps():
    T = 0.06
    K = vm.rough_future(RB, T).price * np.array([0.9, 1.1, 1.5])
    g = vm.rough_smile(RB, T, K)

    def iv(**kw):
        return vm.rough_smile(replace(RB, **kw), T, K).iv

    h = 1e-6
    assert g.jac[:, 1] == pytest.approx((iv(eta=1.8 + h) - iv(eta=1.8 - h)) / (2 * h), rel=1e-5)
    assert g.jac[:, 0] == pytest.approx((iv(H=0.1 + 1e-4) - iv(H=0.1 - 1e-4)) / 2e-4, rel=1e-3)
    for j, e in enumerate(np.eye(3) * h):
        up = iv(xi=rb.stepped(RB.xi.T, RB.xi.xi + e))
        dn = iv(xi=rb.stepped(RB.xi.T, RB.xi.xi - e))
        assert g.jac[:, 2 + j] == pytest.approx((up - dn) / (2 * h), rel=1e-5, abs=1e-8)


SPLIT2 = replace(R2, H2=0.25, rho2=-0.3)
KV = np.array([0.16, 0.2, 0.26, 0.32])


def test_two_factor_smile_prices_are_the_law():
    g = vm.two_factor_smile(SPLIT2, 0.1, KV)
    law = vm.law(SPLIT2, 0.1)
    assert g.F == pytest.approx(law.future, rel=1e-14)
    assert g.iv == pytest.approx(law.smile(KV, 0.1), abs=1e-12)


def test_tied_h2_law_is_unchanged():
    a = vm.law(R2, 0.1)
    b = vm.law(replace(R2, H2=R2.H), 0.1)
    assert b.vix == pytest.approx(a.vix, rel=1e-14)


@pytest.mark.parametrize("name", ["H", "H2", "nu", "eta", "rho", "chi"])
def test_two_factor_smile_jacobian_matches_bumps(name):
    g = vm.two_factor_smile(SPLIT2, 0.1, KV)
    h = 1e-6
    x = getattr(SPLIT2, name)

    def f(v):
        law = vm.law(replace(SPLIT2, **{name: v}), 0.1)
        return np.r_[law.future, law.smile(KV, 0.1)]

    fd = (f(x + h) - f(x - h)) / (2 * h)
    j = r2.PARAMS.index(name)
    assert g.dF[j] == pytest.approx(fd[0], rel=1e-5)
    assert g.jac[:, j] == pytest.approx(fd[1:], rel=1e-5, abs=1e-8)


def test_two_factor_smile_curve_jacobian_matches_bumps():
    T = 0.1
    g = vm.two_factor_smile(SPLIT2, T, KV)
    h = 1e-6
    for j in range(3):
        f = np.ones(3)
        f[j] = np.exp(h)
        up = vm.law(replace(SPLIT2, xi=CURVE.scaled(f)), T)
        f[j] = np.exp(-h)
        dn = vm.law(replace(SPLIT2, xi=CURVE.scaled(f)), T)
        col = len(r2.PARAMS) + j
        assert g.dF[col] == pytest.approx((up.future - dn.future) / (2 * h), rel=1e-6, abs=1e-9)
        fd = (up.smile(KV, T) - dn.smile(KV, T)) / (2 * h)
        assert g.jac[:, col] == pytest.approx(fd, rel=1e-5, abs=1e-8)
    assert np.all(g.jac[:, len(r2.PARAMS) - 2 : len(r2.PARAMS)] == 0.0)
