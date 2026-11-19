import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import ncx2

from vollab.heston import Heston
from vollab.hhw import HHW, HullWhite, flat_curve, sqrt_cir, sqrt_variance_mean
from vollab.iv import implied_vol

GO = Heston(v0=0.05, kappa=0.3, theta=0.05, xi=0.6, rho=-0.3)
GO_RATES = HullWhite(lam=0.01, eta=0.01)
GO_CURVE = GO_RATES.vasicek(r0=0.02, theta=0.02)
STRIKES = np.array([40.0, 80.0, 100.0, 120.0, 180.0])

GO_TABLE_1 = {
    0.2: (
        [26.26, 20.07, 18.43, 17.51, 17.40],
        [0.22, 0.22, 0.24, 0.20, 0.22],
        [25.87, 20.03, 18.55, 17.74, 17.55],
    ),
    0.6: (
        [26.27, 20.59, 19.11, 18.31, 18.25],
        [0.14, 0.11, 0.10, 0.10, 0.11],
        [26.21, 21.00, 19.84, 19.21, 18.92],
    ),
}


def mc_vols(m, T, curve, n_steps, n_paths, seed):
    res = m.mc_price(100.0, STRIKES, T, curve, n_steps, n_paths, seed=seed)
    px = np.array([x.price for x in res])
    se = np.array([x.stderr for x in res])
    r = -np.log(curve(T)) / T
    iv = implied_vol(px, 100.0, STRIKES, T, r)
    return iv, implied_vol(px + se, 100.0, STRIKES, T, r) - iv


@pytest.mark.parametrize("t", [0.01, 0.5, 3.0, 20.0])
def test_sqrt_variance_mean_matches_noncentral_chi_square(t):
    e = np.exp(-GO.kappa * t)
    c = GO.xi**2 * (1 - e) / (4 * GO.kappa)
    dist = ncx2(4 * GO.kappa * GO.theta / GO.xi**2, GO.v0 * e / c, scale=c)
    ref = quad(lambda x: np.sqrt(x) * dist.pdf(x), 0, np.inf, limit=400, epsabs=1e-13)[0]
    assert sqrt_variance_mean(GO, t) == pytest.approx(ref, rel=1e-9)


def test_sqrt_variance_mean_starts_at_sqrt_v0():
    assert sqrt_variance_mean(GO, [0.0, 1e-7]) == pytest.approx(np.sqrt(GO.v0), rel=1e-6)


def test_vasicek_discount_matches_mc_short_rate():
    T = 10.0
    _, disc = HHW(GO, HullWhite(0.5, 0.03)).simulate(100.0, T, GO_CURVE, 40, 200_000, seed=1)
    se = disc.std() / np.sqrt(len(disc))
    assert abs(disc.mean() - GO_CURVE(T)) < 3 * se


def test_discounted_stock_is_a_martingale():
    T = 5.0
    curve = flat_curve(0.03)
    m = HHW(GO, HullWhite(0.1, 0.02), rho_xr=0.4, rho_vr=0.3)
    ST, disc = m.simulate(100.0, T, curve, 50, 200_000, seed=2)
    y = disc * ST
    assert abs(y.mean() - 100.0) < 3 * y.std() / np.sqrt(len(y))


def test_zero_rate_vol_is_heston():
    T, P = 7.0, 0.8
    m = HHW(GO, HullWhite(0.1, 1e-12), rho_xr=0.5)
    ref = GO.price(100.0 / P, STRIKES, T, D=P)
    assert m.price(100.0, STRIKES, T, P) == pytest.approx(ref, abs=1e-9)


def test_constant_variance_is_black_scholes_hull_white():
    T, P, v, rho = 10.0, 0.7, 0.04, 0.4
    hw = HullWhite(0.08, 0.015)
    m = HHW(Heston(v0=v, kappa=1.0, theta=v, xi=1e-4, rho=0.0), hw, rho_xr=rho)
    tau = np.linspace(0, T, 20001)
    B = hw.B(tau)
    var = np.trapezoid(v + 2 * rho * hw.eta * B * np.sqrt(v) + (hw.eta * B) ** 2, tau)
    assert m.implied_vol(100.0, STRIKES, T, P) == pytest.approx(np.sqrt(var / T), abs=2e-5)


def test_uncorrelated_rates_match_mc():
    T = 10.0
    m = HHW(GO, HullWhite(0.05, 0.02))
    iv, se = mc_vols(m, T, GO_CURVE, 50, 100_000, seed=3)
    assert np.all(np.abs(m.implied_vol(100.0, STRIKES, T, float(GO_CURVE(T))) - iv) < 3 * se)


@pytest.mark.parametrize("rho", [0.2, 0.6])
def test_h1hw_reproduces_grzelak_oosterlee_table_1(rho):
    m = HHW(GO, GO_RATES, rho_xr=rho)
    iv = 100 * m.implied_vol(100.0, STRIKES, 10.0, float(GO_CURVE(10.0)))
    assert iv == pytest.approx(GO_TABLE_1[rho][2], abs=0.006)


@pytest.mark.parametrize("rho", [0.2, 0.6])
def test_mc_agrees_with_published_mc(rho):
    iv, se = mc_vols(HHW(GO, GO_RATES, rho_xr=rho), 10.0, GO_CURVE, 100, 100_000, seed=4)
    ref, ref_se, _ = GO_TABLE_1[rho]
    assert np.all(np.abs(100 * iv - ref) < 3 * np.hypot(100 * se, ref_se))


def test_h1hw_is_rich_at_high_correlation_and_h2hw_is_not():
    m = HHW(GO, GO_RATES, rho_xr=0.6)
    P = float(GO_CURVE(10.0))
    iv, se = mc_vols(m, 10.0, GO_CURVE, 100, 100_000, seed=5)
    err = m.implied_vol(100.0, STRIKES, 10.0, P) - iv
    err2 = m.implied_vol(100.0, STRIKES, 10.0, P, approx="h2") - iv
    assert np.all(err[2:] > 0.0025 + 3 * se[2:])
    assert np.abs(err2).max() < 0.5 * np.abs(err).max()
    assert np.all(np.abs(err2) < 0.0035)


def test_h2hw_prices_negative_correlation_where_h1hw_cannot():
    m = HHW(GO, GO_RATES, rho_xr=-0.3)
    P = float(GO_CURVE(10.0))
    with pytest.raises(ValueError, match="grows before it decays"):
        m.price(100.0, STRIKES, 10.0, P)
    iv, se = mc_vols(m, 10.0, GO_CURVE, 100, 100_000, seed=7)
    err = m.implied_vol(100.0, STRIKES, 10.0, P, approx="h2") - iv
    assert np.all(np.abs(err) < 3 * se + 0.0005)


def test_generic_riccati_reproduces_closed_form_h1hw():
    m = HHW(GO, HullWhite(0.05, 0.02), rho_xr=0.3, rho_vr=0.4)
    u = np.linspace(0.0, 30.0, 7)
    assert m.cf_riccati(u, 10.0, stochastic=False) == pytest.approx(m.cf(u, 10.0), abs=1e-8)


def test_h2hw_is_exact_without_cross_correlation():
    m = HHW(GO, HullWhite(0.05, 0.02))
    u = np.linspace(0.0, 30.0, 7)
    assert m.cf(u, 10.0, approx="h2") == pytest.approx(m.cf(u, 10.0), abs=1e-8)


def test_h2hw_forward_is_a_martingale():
    m = HHW(GO, HullWhite(0.05, 0.02), rho_xr=0.5, rho_vr=-0.3)
    assert m.cf(np.array([-1j]), 8.0, approx="h2")[0] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("t", [1e-3, 0.5, 5.0])
def test_sqrt_cir_rates_match_finite_differences(t):
    x0, k, th, xi = 0.05, 0.3, 0.05, 0.6
    h = 1e-5 * t

    def var(s):
        return th + (x0 - th) * np.exp(-k * s) - sqrt_cir(x0, k, th, xi, s)[0] ** 2

    m, dm, dvar = sqrt_cir(x0, k, th, xi, t)
    fd = (sqrt_cir(x0, k, th, xi, t + h)[0] - sqrt_cir(x0, k, th, xi, t - h)[0]) / (2 * h)
    assert dm == pytest.approx(fd, rel=1e-6)
    assert dvar == pytest.approx((var(t + h) - var(t - h)) / (2 * h), rel=1e-5)


def test_sqrt_cir_rates_at_zero_are_the_ito_limits():
    x0, k, th, xi = 0.04, 1.5, 0.06, 0.5
    _, dm0, dv0 = sqrt_cir(x0, k, th, xi, 0.0)
    _, dm, dv = sqrt_cir(x0, k, th, xi, 1e-7)
    assert dm0 == pytest.approx((k * (th - x0) - 0.25 * xi**2) / (2 * np.sqrt(x0)))
    assert dv0 == 0.25 * xi**2
    assert float(dm) == pytest.approx(float(dm0), rel=1e-4)
    assert float(dv) == pytest.approx(float(dv0), rel=1e-4)


def test_rate_variance_correlation_term_beats_dropping_it():
    T = 10.0
    hw = HullWhite(0.05, 0.02)
    curve = hw.vasicek(0.02, 0.02)
    P = float(curve(T))
    m = HHW(GO, hw, rho_vr=0.5)
    iv, _ = mc_vols(m, T, curve, 100, 100_000, seed=6)
    with_term = np.abs(m.implied_vol(100.0, STRIKES, T, P) - iv).max()
    without = np.abs(HHW(GO, hw).implied_vol(100.0, STRIKES, T, P) - iv).max()
    assert with_term < 0.6 * without


def test_quadrature_converged():
    m = HHW(GO, HullWhite(0.05, 0.02), rho_xr=0.3, rho_vr=0.3)
    u = np.linspace(0.0, 20.0, 9)
    assert m.cf(u, 15.0) == pytest.approx(m.cf(u, 15.0, n=512), abs=1e-11)


def test_rejects_inconsistent_correlations():
    with pytest.raises(ValueError, match="semidefinite"):
        HHW(Heston(0.04, 1.0, 0.04, 0.5, -0.9), HullWhite(0.1, 0.01), rho_xr=0.9, rho_vr=0.0)


def test_negative_rate_variance_raises_when_cf_blows_up():
    m = HHW(Heston(0.04, 1.5, 0.04, 0.5, -0.7), HullWhite(0.05, 0.01), rho_xr=-0.3)
    assert m.rate_variance(1.0) < 0.0
    with pytest.raises(ValueError, match="grows before it decays"):
        m.price(100.0, 100.0, 1.0, 0.96)
