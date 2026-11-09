import numpy as np
import pytest
from scipy.integrate import quad

from vollab import calib, heston, levy, svi, varswap


@pytest.mark.parametrize("w0", [1e-4, 0.04, 1.0])
def test_flat_smile_gives_its_own_variance(w0):
    assert varswap.total_variance(lambda k: np.full_like(k, w0)) == pytest.approx(w0, rel=1e-12)


def test_matches_the_z_space_formula_on_svi():
    s = svi.SVI(a=0.03, b=0.12, rho=-0.6, m=0.02, sigma=0.15)

    def f(k):
        sw = np.sqrt(s.w(k))
        z = k / sw + sw / 2
        dz = 1 / sw - k * s.dw(k) / (2 * sw**3) + s.dw(k) / (4 * sw)
        return s.w(k) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi) * dz

    ref = quad(f, -np.inf, 0, epsabs=1e-14)[0] + quad(f, 0, np.inf, epsabs=1e-14)[0]
    assert varswap.total_variance(s.w) == pytest.approx(ref, rel=1e-12)


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
def test_heston_smile_gives_the_expected_integrated_variance():
    h = heston.Heston(v0=0.04, kappa=1.5, theta=0.06, xi=0.8, rho=-0.7)
    T = 0.25

    def w(k):
        with np.errstate(all="ignore"):
            vol = calib.model_vols(h, 1.0, np.exp(k), T)
        return np.nan_to_num(vol, nan=1e-3) ** 2 * T

    got = varswap.total_variance(w, k_max=3.0)
    assert got == pytest.approx(h.integrated_variance(T), rel=1e-6)


def test_forward_variance_curve():
    fv = varswap.ForwardVariance([0.1, 0.5, 1.0], [0.002, 0.018, 0.043])
    np.testing.assert_allclose(fv.xi, [0.02, 0.04, 0.05])
    np.testing.assert_allclose(
        fv([0.0, 0.05, 0.1, 0.3, 0.99, 1.0, 2.0]), [0.02, 0.02, 0.04, 0.04, 0.05, 0.05, 0.05]
    )
    np.testing.assert_allclose(
        fv.integral([0.05, 0.1, 0.3, 1.0, 1.5]), [0.001, 0.002, 0.01, 0.043, 0.068]
    )
    t = np.linspace(0, 1.5, 301)
    np.testing.assert_allclose(np.diff(fv.integral(t)) / np.diff(t), fv(t[:-1]), rtol=1e-9)


def test_from_surface_round_trips_term_structure():
    T = np.array([0.05, 0.2, 0.7])
    fv = varswap.from_surface(lambda k, t: np.full_like(k, 0.04 * t + 0.01 * t**2), T)
    np.testing.assert_allclose(fv.W, 0.04 * T + 0.01 * T**2, rtol=1e-12)


def test_rejects_calendar_arbitrage():
    with pytest.raises(ValueError, match="non-decreasing"):
        varswap.ForwardVariance([0.1, 0.2], [0.01, 0.005])
    with pytest.raises(ValueError, match="increasing"):
        varswap.ForwardVariance([0.2, 0.1], [0.01, 0.02])


def test_scaled_curve_multiplies_the_leading_levels():
    fv = varswap.ForwardVariance(np.array([0.1, 0.2, 0.5]), np.array([0.004, 0.01, 0.025]))
    up = fv.scaled([2.0, 0.5])
    assert up.xi == pytest.approx(fv.xi * [2.0, 0.5, 1.0], rel=1e-14)
    assert np.array_equal(up.T, fv.T)


def test_minus_takes_a_rate_off_every_level():
    fv = varswap.ForwardVariance(np.array([0.1, 0.2, 0.5]), np.array([0.004, 0.01, 0.025]))
    lo = fv.minus(0.03)
    assert lo.xi == pytest.approx(fv.xi - 0.03, rel=1e-12)
    assert fv.minus(0.045).xi[0] == pytest.approx(1e-6)


F, T30 = 100.0, 30 / 365
HESTON = heston.Heston(v0=0.04, kappa=2.0, theta=0.05, xi=0.6, rho=-0.7)


def heston_strip(K):
    return varswap.strip(
        K, varswap.otm_strip(lambda k, kind: HESTON.price(F, k, T30, kind=kind), K, F), F, T30
    )


@pytest.mark.parametrize("dK", [2.5, 1.0, 0.25])
def test_strip_bias_is_dk_squared(dK):
    K = np.arange(dK, 400.0, dK)
    true = HESTON.integrated_variance(T30) / T30
    bias = dK**2 / (6.0 * T30 * F**2)
    assert heston_strip(K) - true == pytest.approx(bias, rel=2e-3)


def test_strip_truncation():
    true = HESTON.integrated_variance(T30) / T30
    narrow, wide = (
        heston_strip(np.arange(90.0, 110.5, 0.5)),
        heston_strip(np.arange(60.0, 140.5, 0.5)),
    )
    assert narrow < true - 1e-3
    assert wide == pytest.approx(true + 0.25 / (6 * T30 * F**2), abs=1e-7)


def test_strip_off_grid_forward():
    K = np.arange(0.37, 400.0, 1.0)
    true = HESTON.integrated_variance(T30) / T30
    assert heston_strip(K) - true == pytest.approx(1.0 / (6.0 * T30 * F**2), rel=0.03)


def test_strip_prices_log_contract_under_jumps():
    m = levy.Merton(sigma=0.15, lam=1.0, mu=-0.1, delta=0.1)
    K = np.arange(0.25, 400.0, 0.25)
    Q = varswap.otm_strip(lambda k, kind: m.price(F, k, T30, kind=kind), K, F)
    log_contract = m.sigma**2 + 2 * m.lam * (np.exp(m.mu + 0.5 * m.delta**2) - 1 - m.mu)
    qv = m.sigma**2 + m.lam * (m.mu**2 + m.delta**2)
    est = varswap.strip(K, Q, F, T30) - 0.0625 / (6 * T30 * F**2)
    assert est == pytest.approx(log_contract, abs=1e-8)
    assert qv - est > 1e-3


def test_log_variance():
    r = np.array([-0.2, -0.01, 0.0, 0.01, 0.2])
    lv = varswap.log_variance(r)
    assert lv[2] == 0.0
    assert np.allclose(lv, r**2 + r**3 / 3 + r**4 / 12, atol=1e-5)
    assert lv[0] < r[0] ** 2 and lv[-1] > r[-1] ** 2
