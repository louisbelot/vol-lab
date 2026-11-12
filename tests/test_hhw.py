import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import ncx2

from vollab.heston import Heston
from vollab.hhw import HHW, HullWhite, sqrt_variance_mean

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


@pytest.mark.parametrize("t", [0.01, 0.5, 3.0, 20.0])
def test_sqrt_variance_mean_matches_noncentral_chi_square(t):
    e = np.exp(-GO.kappa * t)
    c = GO.xi**2 * (1 - e) / (4 * GO.kappa)
    dist = ncx2(4 * GO.kappa * GO.theta / GO.xi**2, GO.v0 * e / c, scale=c)
    ref = quad(lambda x: np.sqrt(x) * dist.pdf(x), 0, np.inf, limit=400, epsabs=1e-13)[0]
    assert sqrt_variance_mean(GO, t) == pytest.approx(ref, rel=1e-9)


def test_sqrt_variance_mean_starts_at_sqrt_v0():
    assert sqrt_variance_mean(GO, [0.0, 1e-7]) == pytest.approx(np.sqrt(GO.v0), rel=1e-6)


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


@pytest.mark.parametrize("rho", [0.2, 0.6])
def test_h1hw_reproduces_grzelak_oosterlee_table_1(rho):
    m = HHW(GO, GO_RATES, rho_xr=rho)
    iv = 100 * m.implied_vol(100.0, STRIKES, 10.0, float(GO_CURVE(10.0)))
    assert iv == pytest.approx(GO_TABLE_1[rho][2], abs=0.006)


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
