import numpy as np
import pytest

from vollab import bs, hedging, scalp

N = 21
T = N / scalp.DAYS


def paths(sigma, m, seed, n=N, mu=0.0):
    return hedging.gbm(100.0, mu, sigma, n / scalp.DAYS, n, m, seed=seed)


def test_windows_and_realized_vol():
    W = scalp.windows(np.arange(6.0), 2)
    assert W.shape == (3, 4)
    np.testing.assert_array_equal(W[:, 1], [1.0, 2.0, 3.0])
    S = 100.0 * np.exp(0.01 * np.cumsum(np.r_[0.0, np.tile([1.0, -1.0], 10)]))
    assert scalp.realized_vol(S[:, None])[0] == pytest.approx(0.01 * np.sqrt(252.0))


def test_straddle_is_call_plus_put():
    v, d, g, vega = scalp.straddle(105.0, 100.0, 0.1, 0.25)
    c = bs.greeks(105.0, 100.0, 0.1, 0.0, 0.25, kind="call")
    p = bs.greeks(105.0, 100.0, 0.1, 0.0, 0.25, kind="put")
    put = bs.price(105.0, 100.0, 0.1, 0.0, 0.25, kind="put")
    assert v == pytest.approx(bs.price(105.0, 100.0, 0.1, 0.0, 0.25) + put, rel=1e-13)
    assert d == pytest.approx(c.delta + p.delta, abs=1e-14)
    assert g == pytest.approx(c.gamma + p.gamma, rel=1e-14)
    assert vega == pytest.approx(c.vega + p.vega, rel=1e-14)


def test_matches_two_hedged_legs():
    S = paths(0.25, 300, seed=0)
    s = scalp.scalp(S, 0.2)
    legs = [hedging.hedge(S, 100.0, T, 0.0, 0.2, kind=k) for k in ("call", "put")]
    np.testing.assert_allclose(s.pnl, legs[0].pnl + legs[1].pnl, atol=1e-10)
    np.testing.assert_allclose(s.gamma_pnl, legs[0].gamma_pnl + legs[1].gamma_pnl, atol=1e-10)


def test_fair_vol_breaks_even():
    s = scalp.scalp(paths(0.2, 40_000, seed=1), 0.2)
    se = s.pnl.std() / np.sqrt(len(s.pnl))
    assert s.pnl.mean() == pytest.approx(0.0, abs=4 * se)


def test_mean_pnl_is_the_price_difference():
    s = scalp.scalp(paths(0.3, 40_000, seed=2), 0.2)
    se = s.pnl.std() / np.sqrt(len(s.pnl))
    edge = scalp.straddle(100.0, 100.0, T, 0.3)[0] - scalp.straddle(100.0, 100.0, T, 0.2)[0]
    assert s.pnl.mean() == pytest.approx(edge, abs=4 * se)


def test_hedging_at_realized_vol_is_less_noisy():
    S = paths(0.3, 10_000, seed=3, n=252)
    at_implied = scalp.scalp(S, 0.2)
    at_realized = scalp.scalp(S, 0.2, sigma_hedge=0.3)
    se = at_implied.pnl.std() / np.sqrt(len(S[0]))
    assert at_realized.pnl.mean() == pytest.approx(at_implied.pnl.mean(), abs=4 * se)
    assert at_realized.pnl.std() < 0.45 * at_implied.pnl.std()


def test_pnl_tracks_gamma_formula():
    s = scalp.scalp(paths(0.3, 2000, seed=4, n=252), 0.2)
    assert np.corrcoef(s.pnl, s.gamma_pnl)[0, 1] > 0.99
    assert np.std(s.pnl - s.gamma_pnl) < 0.1 * np.std(s.pnl)


def test_flat_path_loses_the_premium():
    S = np.full((N + 1, 1), 100.0)
    s = scalp.scalp(S, 0.2)
    assert s.pnl[0] == pytest.approx(-s.premium[0], rel=1e-12)
    assert s.gamma_pnl[0] < 0.0


def test_single_hedge_is_static():
    S = paths(0.2, 50, seed=5)
    s = scalp.scalp(S, 0.2, every=N)
    d0 = scalp.straddle(100.0, 100.0, T, 0.2)[1]
    static = np.abs(S[-1] - 100.0) - s.premium - d0 * (S[-1] - 100.0)
    np.testing.assert_allclose(s.pnl, static, atol=1e-10)
    assert np.all(s.trades == 1)


def test_wide_band_never_trades():
    S = paths(0.2, 50, seed=6)
    s = scalp.scalp(S, 0.2, band=1.0, cost=0.001)
    np.testing.assert_allclose(s.pnl, np.abs(S[-1] - 100.0) - s.premium, atol=1e-12)
    assert np.all(s.trades == 0) and np.all(s.cost == 0.0)


def test_cost_of_one_trade():
    S = np.array([[100.0], [101.0]])
    s = scalp.scalp(S, 0.2, cost=0.002)
    d0 = scalp.straddle(100.0, 100.0, 1 / 252, 0.2)[1]
    assert s.cost[0] == pytest.approx(0.002 * abs(d0) * 100.0, rel=1e-12)


def test_ww_band():
    assert scalp.ww_band(100.0, 0.05, 0.001, 1.0) == pytest.approx(0.375e-3 ** (1 / 3))
    S = paths(0.2, 100, seed=7)
    free = scalp.scalp(S, 0.2, cost=0.0, risk_aversion=1.0)
    np.testing.assert_array_equal(free.pnl, scalp.scalp(S, 0.2).pnl)


def test_band_saves_cost():
    S = paths(0.2, 2000, seed=8)
    daily = scalp.scalp(S, 0.2, cost=0.0005)
    ww = scalp.scalp(S, 0.2, cost=0.0005, risk_aversion=0.05)
    assert ww.trades.mean() < 0.5 * daily.trades.mean()
    assert ww.cost.mean() < daily.cost.mean()


def test_per_date_hedge_vol():
    S = paths(0.2, 30, seed=9)
    flat = scalp.scalp(S, 0.2, sigma_hedge=np.full((N, 30), 0.25))
    np.testing.assert_allclose(flat.pnl, scalp.scalp(S, 0.2, sigma_hedge=0.25).pnl, atol=1e-12)
