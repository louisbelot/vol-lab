import numpy as np
import pytest

from vollab import bs
from vollab import carry as cy

CURVE = cy.NelsonSiegel(np.array([0.045, -0.006, 0.004]), 1.0, np.zeros((3, 3)))


def test_box_rate_recovers_rate_and_forward_from_european_quotes():
    K = np.linspace(80.0, 120.0, 21)
    S, T, r, q = 100.0, 0.75, 0.047, 0.013
    c = bs.price(S, K, T, r, 0.22, q, "call")
    p = bs.price(S, K, T, r, 0.22, q, "put")
    box = cy.box_rate(K, c, p, T)
    assert box.r == pytest.approx(r, abs=1e-12)
    assert box.F == pytest.approx(S * np.exp((r - q) * T), rel=1e-12)
    assert box.n == 21


def test_box_rate_error_bar_covers_the_truth():
    rng = np.random.default_rng(7)
    K = np.linspace(80.0, 120.0, 15)
    S, T, r = 100.0, 0.5, 0.05
    diff = bs.price(S, K, T, r, 0.2, 0.0, "call") - bs.price(S, K, T, r, 0.2, 0.0, "put")
    spread = 0.02 + 0.002 * np.abs(K - S)
    z = []
    for _ in range(400):
        noisy = diff + spread * rng.standard_normal(len(K))
        box = cy.box_rate(K, noisy, np.zeros_like(K), T, spread**-2.0)
        z.append((box.r - r) / box.sd_r)
    assert 0.85 < np.std(z) < 1.15
    assert abs(np.mean(z)) < 0.15


def test_box_rate_needs_three_strikes():
    with pytest.raises(ValueError):
        cy.box_rate([90.0, 110.0], [12.0, 2.0], [2.0, 12.0], 0.5)


def test_nelson_siegel_limits_and_exact_refit():
    assert CURVE(1e-9) == pytest.approx(0.045 - 0.006, abs=1e-9)
    assert CURVE(1e6) == pytest.approx(0.045, abs=1e-6)
    T = np.linspace(0.05, 3.0, 12)
    fit = cy.fit_nelson_siegel(T, CURVE(T), np.full(12, 1e-4))
    assert fit.beta == pytest.approx(CURVE.beta, abs=1e-12)
    assert np.all(fit.sd(T) > 0.0)
