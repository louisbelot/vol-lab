import mpmath as mp
import numpy as np
import pytest

from vollab import bs
from vollab.iv import implied_vol, normalized_call, solve_normalized

mp.mp.dps = 50


def mp_normalized_call(x, s):
    x, s = mp.mpf(x), mp.mpf(s)
    d1 = x / s + s / 2
    return mp.exp(x / 2) * mp.ncdf(d1) - mp.exp(-x / 2) * mp.ncdf(d1 - s)


@pytest.mark.parametrize(
    "x, s",
    [
        (-0.5, 0.05),  # b ~ 4e-26
        (-2.0, 0.1),  # b ~ 1e-91
        (-5.0, 0.15),  # b ~ 3e-246, still a normal double
        (-1e-3, 0.002),
        (-0.3, 0.5),
        (-1.0, 3.0),
        (-0.01, 8.0),  # b within 0.01% of its upper bound e^{x/2}
    ],
)
def test_inverts_high_precision_prices(x, s):
    beta = float(mp_normalized_call(x, s))
    got, iters = solve_normalized(x, beta)
    assert got[0] == pytest.approx(s, rel=1e-13)
    assert iters[0] <= 15


def test_round_trip_grid():
    x = -np.array([1e-8, 1e-4, 0.01, 0.1, 0.5, 1.0])
    s = np.array([0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2])
    X, Sv = (a.ravel() for a in np.meshgrid(x, s))
    beta = np.array([float(mp_normalized_call(a, b)) for a, b in zip(X, Sv, strict=True)])
    got, iters = solve_normalized(X, beta)
    np.testing.assert_allclose(got, Sv, rtol=1e-13)
    assert iters.max() <= 15


def test_normalized_call_vs_mpmath():
    for x, s in [(-0.4, 0.3), (-1e-3, 0.05), (0.0, 1.0), (0.7, 0.2)]:
        assert normalized_call(x, s) == pytest.approx(float(mp_normalized_call(x, s)), rel=1e-13)


def test_at_the_money_closed_form():
    s = np.array([1e-6, 0.01, 0.3, 2.0])
    beta = np.array([float(mp_normalized_call(0, v)) for v in s])
    got, iters = solve_normalized(np.zeros(4), beta)
    np.testing.assert_allclose(got, s, rtol=1e-12)
    assert np.all(iters == 0)


def test_out_of_bounds_is_nan():
    x = np.array([-0.2, -0.2, -0.2])
    beta = np.array([-1e-3, np.exp(-0.1), 1.5])
    got, _ = solve_normalized(x, beta)
    assert np.all(np.isnan(got))


@pytest.mark.parametrize("kind", ["call", "put"])
def test_implied_vol_round_trip(kind):
    S = np.array([[50.0], [90.0], [100.0], [110.0], [180.0]])
    T = np.array([0.02, 0.25, 1.0, 5.0])
    K, r, q = 100.0, 0.04, 0.01
    for sigma in (0.05, 0.2, 0.8):
        px = bs.price(S, K, T, r, sigma, q, kind)
        iv = implied_vol(px, S, K, T, r, q, kind)
        # deep in the money with tiny time value is ill-conditioned: skip what parity erased
        w = 1.0 if kind == "call" else -1.0
        intrinsic = np.maximum(w * (S * np.exp(-q * T) - K * np.exp(-r * T)), 0)
        well_posed = (px - intrinsic) > 1e-8 * px
        np.testing.assert_allclose(iv[well_posed], sigma, rtol=1e-9)


def test_call_and_put_agree():
    S, K, T, r, q, sigma = 100.0, np.array([70.0, 100.0, 140.0]), 0.5, 0.05, 0.0, 0.33
    c = implied_vol(bs.price(S, K, T, r, sigma, q, "call"), S, K, T, r, q, "call")
    p = implied_vol(bs.price(S, K, T, r, sigma, q, "put"), S, K, T, r, q, "put")
    np.testing.assert_allclose(c, p, rtol=1e-10)


def test_arbitrage_violations():
    S, K, T, r = 100.0, 90.0, 1.0, 0.0
    assert np.isnan(implied_vol(9.0, S, K, T, r, kind="call"))  # below intrinsic
    assert np.isnan(implied_vol(100.5, S, K, T, r, kind="call"))  # above the spot
    assert np.isnan(implied_vol(-0.1, S, 120.0, T, r, kind="call"))


def test_iteration_count_on_wide_grid():
    # Near the money, rounding noise in ln b once kept a converged iterate bouncing
    # until max_iter; the step tolerance has to sit above that noise floor.
    X, Sv = (a.ravel() for a in np.meshgrid(-np.geomspace(1e-6, 3, 60), np.geomspace(0.02, 4, 60)))
    beta = normalized_call(X, Sv)
    ok = (beta > 0) & (beta < np.exp(0.5 * X))
    got, iters = solve_normalized(X[ok], beta[ok])
    np.testing.assert_allclose(got, Sv[ok], rtol=1e-11)
    assert iters.max() <= 12
