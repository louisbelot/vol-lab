import numpy as np
import pytest
from scipy.integrate import quad

from vollab import bs, pde, trees


@pytest.mark.parametrize("kind", ["call", "put"])
def test_cell_average_payoff_matches_quadrature(kind):
    K, h = 100.0, 0.07
    x = np.log(K) + np.array([-0.2, -0.03, 0.0, 0.01, 0.2])
    got = pde.cell_average_payoff(x, h, K, kind)
    w = 1.0 if kind == "call" else -1.0
    for xi, g in zip(x, got, strict=True):
        f = lambda s: max(w * (np.exp(s) - K), 0.0)  # noqa: E731
        expected = quad(f, xi - h / 2, xi + h / 2, points=[np.log(K)])[0] / h
        assert g == pytest.approx(expected, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_european_matches_black_scholes(kind):
    args = dict(S=100.0, K=110.0, T=0.5, r=0.03, sigma=0.3, q=0.01, kind=kind)
    res = pde.price(**args, nx=400, nt=200)
    g = bs.greeks(**args)
    assert res.price == pytest.approx(bs.price(**args), abs=2e-4)
    assert res.delta == pytest.approx(g.delta, abs=5e-5)
    assert res.gamma == pytest.approx(g.gamma, abs=1e-6)


def test_second_order_convergence():
    args = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.02, kind="put")
    exact = bs.price(**args)
    err = [abs(pde.price(**args, nx=n, nt=n).price - exact) for n in (100, 200, 400)]
    for coarse, fine in zip(err, err[1:], strict=False):
        assert 3.5 < coarse / fine < 4.5


def test_rannacher_steps_fix_gamma():
    # Big time steps against a fine grid: plain Crank-Nicolson leaves the payoff
    # kink ringing, and gamma at the strike is off by two orders of magnitude.
    args = dict(S=100.0, K=100.0, T=0.25, r=0.05, sigma=0.2, kind="call")
    gamma = bs.greeks(**args).gamma
    plain = pde.price(**args, nx=1000, nt=25, rannacher=0)
    smoothed = pde.price(**args, nx=1000, nt=25, rannacher=4)
    assert abs(plain.gamma - gamma) > 10 * gamma
    assert smoothed.gamma == pytest.approx(gamma, rel=1e-3)


def test_american_put_matches_leisen_reimer():
    args = dict(S=50.0, K=50.0, T=5 / 12, r=0.1, sigma=0.4, kind="put")
    tree = trees.binomial(**args, n=2001, american=True, method="lr")
    assert pde.price(**args, american=True, nx=400, nt=400).price == pytest.approx(tree, abs=5e-4)


def test_american_call_with_dividends_matches_tree_and_symmetry():
    call = pde.price(50, 45, 0.75, 0.02, 0.3, 0.08, kind="call", american=True).price
    put = pde.price(45, 50, 0.75, 0.08, 0.3, 0.02, kind="put", american=True).price
    tree = trees.binomial(
        50, 45, 0.75, 0.02, 0.3, 0.08, kind="call", n=1001, american=True, method="lr"
    )
    assert call == pytest.approx(tree, abs=5e-4)
    assert call == pytest.approx(put, abs=5e-4)


def test_american_call_without_dividends_is_european():
    args = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, kind="call")
    amer = pde.price(**args, american=True).price
    assert amer == pytest.approx(pde.price(**args).price, abs=1e-10)


def test_brennan_schwartz_solves_the_lcp():
    # One implicit step of an American put: European values as the right-hand side,
    # the payoff as the obstacle.
    K, r, sigma, k = 100.0, 0.08, 0.3, 0.05
    x = np.linspace(np.log(40.0), np.log(250.0), 201)
    h = x[1] - x[0]
    alpha, beta = 0.5 * sigma**2 / h**2, 0.5 * (r - 0.5 * sigma**2) / h
    m = len(x)
    a = np.full(m, -k * (alpha - beta))
    b = np.full(m, 1.0 + k * (2 * alpha + r))
    c = np.full(m, -k * (alpha + beta))
    floor = np.maximum(K - np.exp(x), 0.0)
    d = bs.price(np.exp(x), K, 0.5, r, sigma, kind="put")
    v = pde.brennan_schwartz(a, b, c, d, floor)

    A = np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1)
    resid = A @ v - d
    assert np.all(v >= floor)
    assert np.all(resid >= -1e-12)
    np.testing.assert_allclose(resid * (v - floor), 0.0, atol=1e-12)
    exercised = v == floor
    assert 0 < exercised.sum() < m
    assert not np.any(np.diff(exercised.astype(int)) > 0)  # a single block at low S


def test_rejects_odd_rannacher():
    with pytest.raises(ValueError):
        pde.price(100, 100, 1, 0.05, 0.2, rannacher=3)
