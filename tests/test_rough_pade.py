from functools import partial

import numpy as np
import pytest
import synthetic

from vollab import calib, fourier, varswap
from vollab import rough_heston as rh
from vollab import rough_pade as rp
from vollab.heston import Heston
from vollab.xicurve import Exponential, Hump

GR = dict(lam=1.0, nu=0.4, rho=-0.65, H=0.05)
HESTON = Heston(0.04, 1.5, 0.05, 0.6, -0.7)
XI = Exponential(0.02, 0.04, 3.0)
STEP = varswap.ForwardVariance(
    np.array([0.05, 0.1, 0.25, 0.5]), np.cumsum([0.05 * 0.03, 0.05 * 0.035, 0.15 * 0.04, 0.125])
)


def strikes(T):
    return 100.0 * np.exp(np.linspace(-0.25, 0.1, 9) * np.sqrt(T / 0.1))


def adams_dh(a, T, n_steps, lam, nu, rho, H):
    _, f = rh.fractional_adams(a, T, H + 0.5, lam, nu, rho, n_steps)
    return np.linspace(0.0, T, n_steps + 1), f


def pade_dh(m, a, t):
    return rh.riccati_rhs(a[:, None], m.h(a, t), m.lam, m.nu, m.rho)


def test_short_time_series_is_heston_taylor_at_half():
    a = np.array([2.0 - 0.5j, 7.0])
    s, _ = rp.expansions(a, 1.0, HESTON.kappa, HESTON.xi, HESTON.rho, 10, 1)
    t = 0.01
    series = (s * (HESTON.xi * t) ** np.arange(1, 11)).sum(1)
    np.testing.assert_allclose(series, [HESTON.cd(x, t)[1] for x in a], rtol=1e-12)


def test_long_time_limit_is_the_stable_root():
    m = rp.RoughHestonPade(XI, **GR)
    a = np.array([3.0 - 0.5j, 15.0])
    _, g = rp.expansions(a, m.alpha, m.lam, m.nu, m.rho, 1, 3)
    np.testing.assert_allclose(rh.riccati_rhs(a, g[:, 0], m.lam, m.nu, m.rho), 0.0, atol=1e-12)
    np.testing.assert_allclose(m.h(a, [1e6])[:, 0], g[:, 0], rtol=1e-3)


def test_gatheral_radoicic_case_against_adams():
    a = np.array([3.0 - 0.5j])
    t, f = adams_dh(a, 8.0, 2000, **GR)
    away = t > 0.5
    err = [
        np.abs(pade_dh(rp.RoughHestonPade(XI, **GR, n=n, nl=nl), a, t) - f)[:, away].max()
        for n, nl in [(3, 3), (8, 3)]
    ]
    assert err[1] < 1e-4 < err[0] < 1e-2


def test_lopsided_matching_beats_diagonal_at_large_u():
    a = np.array([20.0, 100.0])
    t, f = adams_dh(a, 0.5, 3000, 0.5, 0.35, -0.7, 0.08)
    err = [
        (np.abs(pade_dh(rp.RoughHestonPade(XI, 0.5, 0.35, -0.7, 0.08, n=n, nl=nl), a, t) - f))[
            :, 10:
        ].max()
        / np.abs(f).max()
        for n, nl in [(4, 4), (8, 3)]
    ]
    assert err[1] < 2e-3 < err[0]


def test_heston_limit():
    m = rp.RoughHestonPade(Exponential(HESTON.v0, HESTON.theta, HESTON.kappa), 1.5, 0.6, -0.7, 0.5)
    for T in (0.05, 0.5, 2.0):
        K = strikes(T)
        np.testing.assert_allclose(
            calib.model_vols(m, 100.0, K, T), calib.model_vols(HESTON, 100.0, K, T), atol=2e-6
        )


@pytest.mark.parametrize("T", [0.03, 0.2, 0.7])
def test_prices_match_adams_on_a_step_curve(T):
    args = (0.5, 0.35, -0.7, 0.08)
    K = strikes(T)
    ref = calib.model_vols(rh.RoughHestonXi(STEP, *args, n_steps=800), 100.0, K, T)
    np.testing.assert_allclose(
        calib.model_vols(rp.RoughHestonPade(STEP, *args), 100.0, K, T), ref, atol=3e-5
    )


@pytest.mark.parametrize("xi", [XI, Hump(0.04, -0.015, 0.02, 0.8, 0.1), STEP])
def test_martingale_and_first_cumulant(xi):
    m = rp.RoughHestonPade(xi, **GR)
    T = 0.4
    np.testing.assert_allclose(m.cf(np.array([0.0, -1j]), T), 1.0, atol=1e-14)
    W = xi.W(T) if not isinstance(xi, varswap.ForwardVariance) else np.interp(T, xi.T, xi.W)
    assert fourier.cumulants(partial(m.cf, T=T))[0] == pytest.approx(-0.5 * W, rel=1e-9)


def test_quadrature_converges():
    u = np.linspace(0.0, 150.0, 31)
    ref = rp.RoughHestonPade(XI, **GR, n_nodes=96).cf(u, 0.3)
    errs = [np.abs(rp.RoughHestonPade(XI, **GR, n_nodes=n).cf(u, 0.3) - ref).max() for n in (8, 24)]
    assert errs[1] < 1e-9 < errs[0]


def test_calibrate_recovers_exponential_curve():
    true = rp.RoughHestonPade(Exponential(0.018, 0.035, 4.0), 0.8, 0.4, -0.75, 0.07)

    def w(k, t):
        return calib.model_vols(true, 100.0, 100.0 * np.exp(k), t) ** 2 * t

    smiles = synthetic.smiles(w, [0.04, 0.12, 0.3, 0.6])
    fit = rp.calibrate(smiles, x0=[1.0, 0.5, -0.6, 0.12, 0.02, 0.03, 2.0])
    got = [fit.lam, fit.nu, fit.rho, fit.H, fit.xi.xi0, fit.xi.xi_inf, fit.xi.kappa]
    want = [0.8, 0.4, -0.75, 0.07, 0.018, 0.035, 4.0]
    np.testing.assert_allclose(got, want, rtol=2e-3)


def test_lifted_calibration_recovers_its_own_model():
    smiles_T = [0.04, 0.12, 0.3, 0.6]
    nodes = rh.kernel_table(3)
    true = rh.LiftedHestonXi(Exponential(0.018, 0.035, 4.0), 0.8, 0.4, -0.75, 0.1, *nodes(0.1, 0.6))

    def w(k, t):
        return calib.model_vols(true, 100.0, 100.0 * np.exp(k), t) ** 2 * t

    smiles = synthetic.smiles(w, smiles_T)
    fit = rp.calibrate(
        smiles, x0=[1.0, 0.5, -0.6, 0.12, 0.02, 0.03, 2.0], lift=3, n_steps=true.n_steps
    )
    assert isinstance(fit, rh.LiftedHestonXi)
    got = [fit.lam, fit.nu, fit.rho, fit.H, fit.xi.xi0, fit.xi.xi_inf, fit.xi.kappa]
    want = [0.8, 0.4, -0.75, 0.1, 0.018, 0.035, 4.0]
    np.testing.assert_allclose(got, want, rtol=2e-3)


def test_unknown_curve():
    with pytest.raises(ValueError, match="unknown curve"):
        rp.curve_setup("spline", STEP)
