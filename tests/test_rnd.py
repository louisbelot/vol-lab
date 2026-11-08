import numpy as np
import pytest
from scipy.integrate import trapezoid

from vollab import bs, fourier, heston, rnd, svi

HESTON = heston.Heston(0.04, 1.5, 0.05, 0.6, -0.7)
SMILE = svi.SVI(0.01, 0.08, -0.6, 0.02, 0.15)


def test_raw_moments_of_a_normal():
    m, s = 0.3, 0.7
    raw = (m, m * m + s * s, m**3 + 3 * m * s * s, m**4 + 6 * m * m * s * s + 3 * s**4)
    got = rnd.Moments.from_raw(*raw)
    assert got == pytest.approx((m, s * s, 0.0, 3.0), abs=1e-12)


@pytest.mark.parametrize("K", [70.0, 100.0, 140.0])
def test_otm_is_normalized_black(K):
    F, w = 100.0, 0.09
    kind = "put" if K < F else "call"
    want = bs.price(F, K, 1.0, 0.0, np.sqrt(w), 0.0, kind) / F
    assert rnd.otm(np.log(K / F), w) == pytest.approx(want, rel=1e-13)


def test_flat_smile_moments():
    w = 0.04
    got = rnd.smile_moments(lambda k: np.full_like(k, w))
    assert got == pytest.approx((-0.5 * w, w, 0.0, 3.0), abs=2e-6)


def test_spanning_matches_heston_cumulants():
    T = 0.5

    def cf(u):
        return HESTON.cf(u, T)

    kappa = fourier.cumulants(cf)
    want = rnd.Moments.from_cumulants(kappa)
    k = np.union1d(np.linspace(-2.5, 1.5, 4001), [0.0])
    interval = fourier.cos_interval(kappa[0], kappa[1], kappa[3], L=16)
    calls = fourier.cos(cf, 1.0, np.exp(k), interval, N=2048)
    got = rnd.log_moments(k, np.where(k < 0.0, calls - 1.0 + np.exp(k), calls))
    assert got.mean == pytest.approx(want.mean, rel=1e-5)
    assert got.var == pytest.approx(want.var, rel=1e-5)
    assert got.skew == pytest.approx(want.skew, abs=1e-4)
    assert got.kurt == pytest.approx(want.kurt, abs=1e-3)
    assert want.skew < -1.0 and want.kurt > 5.0


def test_density_of_a_flat_smile_is_gaussian_in_log_strike():
    w = 0.09
    k = np.linspace(-1.0, 1.0, 41)
    got = rnd.density(lambda x: np.full_like(x, w), k)
    want = np.exp(-((k + 0.5 * w) ** 2) / (2 * w)) / np.sqrt(2 * np.pi * w)
    np.testing.assert_allclose(got, want, rtol=5e-5, atol=1e-9)


def test_numerical_density_matches_svi_closed_form():
    k = np.linspace(-0.8, 0.5, 27)
    np.testing.assert_allclose(rnd.density(SMILE.w, k), SMILE.density(k), rtol=5e-5, atol=1e-8)


def test_svi_density_is_a_martingale_density():
    k = np.linspace(-4.0, 3.0, 40001)
    f = SMILE.density(k)
    assert trapezoid(f, k) == pytest.approx(1.0, abs=1e-6)
    assert trapezoid(np.exp(k) * f, k) == pytest.approx(1.0, abs=1e-6)


def test_density_from_listed_calls():
    F, T, sigma, D = 100.0, 0.5, 0.25, 0.98
    K = np.linspace(50.0, 180.0, 1301)
    C = D * bs.price(F, K, T, 0.0, sigma)
    Km, q = rnd.from_calls(K, C, D)
    d2 = (np.log(F / Km) - 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    want = bs.norm_pdf(d2) / (Km * sigma * np.sqrt(T))
    np.testing.assert_allclose(q, want, atol=2e-6)


def test_truncation_biases_quoted_moments():
    full = rnd.smile_moments(SMILE.w)
    k = np.linspace(-0.3, 0.2, 51)
    cut = rnd.log_moments(k, rnd.otm(k, SMILE.w(k)))
    assert cut.var < full.var
    assert abs(cut.skew) < abs(full.skew)
