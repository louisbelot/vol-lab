from pathlib import Path

import numpy as np
import pytest
import synthetic
from scipy.integrate import quad

from vollab import bs, chains, surface, svi

VOGT = svi.SVI(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
SKEWED = svi.SVI(a=0.02, b=0.12, rho=-0.6, m=0.05, sigma=0.15)


def test_derivatives_match_finite_differences():
    k = np.linspace(-1.0, 1.0, 21)
    h = 1e-5
    fd1 = (SKEWED.w(k + h) - SKEWED.w(k - h)) / (2 * h)
    fd2 = (SKEWED.w(k + h) - 2 * SKEWED.w(k) + SKEWED.w(k - h)) / h**2
    np.testing.assert_allclose(SKEWED.dw(k), fd1, atol=1e-9)
    np.testing.assert_allclose(SKEWED.d2w(k), fd2, atol=1e-5)


def test_min_and_wings():
    k = np.linspace(-3, 3, 200001)
    assert SKEWED.w(k).min() == pytest.approx(SKEWED.min_w, abs=1e-10)
    left, right = SKEWED.wings
    assert -SKEWED.dw(-1e6) == pytest.approx(left)
    assert SKEWED.dw(1e6) == pytest.approx(right)


def test_density_matches_breeden_litzenberger():
    k = np.linspace(-0.8, 0.6, 15)
    K = np.exp(k)
    h = 1e-4 * K

    def call(K):
        return bs.price(1.0, K, 1.0, 0.0, np.sqrt(SKEWED.w(np.log(K))))

    d2c = (call(K + h) - 2 * call(K) + call(K - h)) / h**2
    np.testing.assert_allclose(SKEWED.density(k), K * d2c, rtol=1e-5)


def test_density_integrates_to_one():
    mass, _ = quad(SKEWED.density, -10, 10, limit=200)
    mean, _ = quad(lambda k: np.exp(k) * SKEWED.density(k), -10, 10, limit=200)
    assert mass == pytest.approx(1.0, abs=1e-8)
    assert mean == pytest.approx(1.0, abs=1e-8)


def test_vogt_example_has_butterfly_arbitrage():
    k = np.linspace(-1.5, 1.5, 3001)
    g = VOGT.g(k)
    assert g.min() == pytest.approx(-0.0329, abs=1e-4)
    assert np.all((k[g < 0] > 0.6) & (k[g < 0] < 1.3))
    assert VOGT.density(k).min() < 0


@pytest.mark.parametrize("theta", [1e-4, 0.01, 0.2, 1.5])
@pytest.mark.parametrize("rho", [-0.95, -0.4, 0.0, 0.7])
def test_ssvi_slice_at_the_bound_is_butterfly_free(theta, rho):
    p = svi.SVI.from_ssvi(theta, svi.ssvi_phi_max(theta, rho), rho)
    k = np.linspace(-6, 6, 24001)
    assert p.w(0.0) == pytest.approx(theta)
    assert p.g(k).min() > -1e-12
    assert max(p.wings) <= 2.0 + 1e-12


def test_fit_recovers_parameters():
    k = np.linspace(-0.6, 0.4, 41)
    p = svi.fit(k, SKEWED.w(k))
    got = np.array([p.a, p.b, p.rho, p.m, p.sigma])
    want = np.array([SKEWED.a, SKEWED.b, SKEWED.rho, SKEWED.m, SKEWED.sigma])
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_fit_respects_lee_bound():
    k = np.linspace(-1.0, 1.0, 41)
    p = svi.fit(k, 0.04 + 2.5 * np.abs(k))
    assert max(p.wings) <= 2.0 + 1e-9


def test_no_butterfly_fit_repairs_vogt():
    k = np.linspace(-1.5, 1.5, 61)
    plain = svi.fit(k, VOGT.w(k))
    fixed = svi.fit(k, VOGT.w(k), no_butterfly=True)
    grid = np.linspace(-8, 8, 32001)
    assert plain.g(grid).min() < -0.03
    assert fixed.g(grid).min() > 0
    assert np.sqrt(np.mean((fixed.w(k) - VOGT.w(k)) ** 2)) < 5e-3


def test_no_butterfly_leaves_clean_fits_alone():
    k = np.linspace(-0.6, 0.4, 41)
    assert svi.fit(k, SKEWED.w(k), no_butterfly=True) == svi.fit(k, SKEWED.w(k))


def test_below_caps_the_wings_and_keeps_the_quotes():
    short = svi.SVI(0.002, 0.04, -0.7, 0.02, 0.08)
    cap = svi.SVI(0.02, 0.035, -0.6, 0.0, 0.1)
    grid = np.linspace(-3.0, 3.0, 601)
    s = synthetic.quoted(short, 0.05, np.linspace(-0.1, 0.1, 15))
    free = svi.fit_smile(s, no_butterfly=True)
    p = svi.fit_smile(s, no_butterfly=True, below=cap)
    assert np.min(cap.w(grid) - free.w(grid)) < -0.01
    assert np.min(cap.w(grid) - p.w(grid)) > -1e-7
    assert p.g(grid).min() >= 0
    np.testing.assert_allclose(np.sqrt(p.w(s.k) / s.T), s.iv, atol=2e-3)


def test_below_leaves_ordered_fits_alone():
    s = synthetic.quoted(svi.SVI(0.002, 0.04, -0.7, 0.02, 0.08), 0.05, np.linspace(-0.3, 0.2, 25))
    high = svi.SVI(0.5, 0.1, 0.0, 0.0, 0.1)
    assert svi.fit_smile(s, below=high) == svi.fit_smile(s)


def test_fit_needs_five_points():
    with pytest.raises(ValueError, match="five"):
        svi.fit([0.0, 0.1, 0.2, 0.3], [0.04, 0.041, 0.043, 0.046])


def test_spy_sample_fits_inside_quotes():
    c = chains.load_snapshot(Path(__file__).parent / "data" / "spy_sample.json")
    for s in surface.surface(c, rate=lambda T: 0.041, american=True):
        p = svi.fit_smile(s, no_butterfly=True)
        vol = np.sqrt(p.w(s.k) / s.T)
        assert np.sqrt(np.mean((vol - s.iv) ** 2)) < 0.01
        assert svi.inside_spread(s, p).mean() > 0.1
        assert p.g(np.linspace(-6, 6, 12001)).min() > 0
