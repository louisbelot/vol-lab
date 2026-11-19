import numpy as np
import pytest

from vollab.hcir import CIR, HCIR
from vollab.heston import Heston
from vollab.iv import implied_vol

GO = Heston(v0=0.05, kappa=0.3, theta=0.05, xi=0.6, rho=-0.3)
RATES = CIR(r0=0.04, lam=0.3, theta=0.05, eta=0.1)
STRIKES = np.array([40.0, 80.0, 100.0, 120.0, 180.0])
T = 10.0


def mc_vols(m, n_paths, seed):
    res = m.mc_price(100.0, STRIKES, T, 100, n_paths, seed=seed)
    px = np.array([x.price for x in res])
    se = np.array([x.stderr for x in res])
    r = -np.log(float(m.rates.bond(T))) / T
    iv = implied_vol(px, 100.0, STRIKES, T, r)
    return iv, implied_vol(px + se, 100.0, STRIKES, T, r) - iv


@pytest.mark.parametrize("T", [0.5, 10.0, 30.0])
def test_bond_matches_riccati(T):
    m = HCIR(GO, RATES)
    P = m.affine("h1").transform(np.zeros((1, 3)), T)[0].real
    assert float(RATES.bond(T)) == pytest.approx(P, rel=1e-9)


def test_bond_matches_mc_short_rate():
    _, disc = HCIR(GO, RATES, rho_xr=0.4).simulate(100.0, T, 100, 200_000, seed=1)
    assert abs(disc.mean() - float(RATES.bond(T))) < 3 * disc.std() / np.sqrt(len(disc))


def test_discounted_stock_is_a_martingale():
    m = HCIR(GO, RATES, rho_xr=0.5, rho_vr=0.3)
    ST, disc = m.simulate(100.0, 5.0, 50, 200_000, seed=2)
    y = disc * ST
    assert abs(y.mean() - 100.0) < 3 * y.std() / np.sqrt(len(y))


@pytest.mark.parametrize("approx", ["h1", "h2"])
def test_forward_cf_is_a_martingale(approx):
    m = HCIR(GO, RATES, rho_xr=0.5, rho_vr=-0.2)
    assert m.cf(np.array([-1j]), 8.0, approx)[0] == pytest.approx(1.0, abs=1e-12)


def test_approximations_agree_without_cross_correlation():
    m = HCIR(GO, RATES)
    u = np.linspace(0.0, 30.0, 7)
    assert m.cf(u, T, "h2") == pytest.approx(m.cf(u, T, "h1"), abs=1e-12)


def cir_laplace(q, s, T):
    g = np.sqrt(q.lam**2 + 2 * s * q.eta**2)
    e = np.expm1(g * T)
    den = (g + q.lam) * e + 2 * g
    lnA = 2 * q.lam * q.theta / q.eta**2 * np.log(2 * g * np.exp(0.5 * (q.lam + g) * T) / den)
    return np.exp(lnA - 2 * s * e / den * q.r0)


def test_uncorrelated_cf_factorises_into_heston_and_cir():
    u = np.linspace(0.0, 10.0, 11)
    ref = GO.cf(u, T) * cir_laplace(RATES, 1 - 1j * u, T) * RATES.bond(T) ** (1j * u - 1)
    m = HCIR(GO, RATES)
    fine = m.affine().cf(u, T, n_steps=2000) * RATES.bond(T) ** (1j * u - 1)
    assert fine == pytest.approx(ref, abs=1e-11)
    assert m.cf(u, T) == pytest.approx(ref, abs=1e-7)


def test_uncorrelated_rates_match_mc():
    m = HCIR(GO, RATES)
    iv, se = mc_vols(m, 100_000, seed=8)
    assert np.all(np.abs(m.implied_vol(100.0, STRIKES, T) - iv) < 3 * se)


def test_h2cir_beats_h1cir_at_high_correlation():
    m = HCIR(GO, RATES, rho_xr=0.5)
    iv, _ = mc_vols(m, 100_000, seed=9)
    e1 = m.implied_vol(100.0, STRIKES, T, "h1") - iv
    e2 = m.implied_vol(100.0, STRIKES, T, "h2") - iv
    assert e1[-1] > 0.005
    assert np.abs(e2).max() < 0.5 * np.abs(e1).max()


def test_h2cir_prices_negative_correlation():
    m = HCIR(GO, RATES, rho_xr=-0.3)
    with pytest.raises(ValueError, match="grows before it decays"):
        m.price(100.0, STRIKES, T, approx="h1")
    iv, se = mc_vols(m, 100_000, seed=10)
    assert np.all(np.abs(m.implied_vol(100.0, STRIKES, T) - iv) < 3 * se)


def test_rejects_inconsistent_correlations():
    with pytest.raises(ValueError, match="semidefinite"):
        HCIR(Heston(0.04, 1.0, 0.04, 0.5, -0.9), RATES, rho_xr=0.9)
