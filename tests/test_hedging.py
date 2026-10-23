import numpy as np
import pytest

from vollab import bs, hedging

S0, K, T = 100.0, 100.0, 1.0


def test_gbm_moments():
    S = hedging.gbm(S0, 0.05, 0.3, T, 4, 200_000, seed=0)
    assert S.shape == (5, 200_000)
    assert np.all(S[0] == S0)
    x = np.log(S[-1] / S0)
    assert x.mean() == pytest.approx(0.05 - 0.045, abs=4 * 0.3 / np.sqrt(200_000))
    assert x.std() == pytest.approx(0.3, rel=0.01)


def test_mean_pnl_is_the_price_difference():
    r = 0.03
    S = hedging.gbm(S0, r, 0.3, T, 50, 40_000, seed=1)
    h = hedging.hedge(S, K, T, r, 0.2)
    se = h.pnl.std() / np.sqrt(len(h.pnl))
    expected = bs.price(S0, K, T, r, 0.3) - bs.price(S0, K, T, r, 0.2)
    assert h.pnl.mean() == pytest.approx(expected, abs=4 * se)


def test_pnl_is_gamma_weighted_variance():
    S = hedging.gbm(S0, 0.1, 0.3, T, 500, 2000, seed=2)
    h = hedging.hedge(S, K, T, 0.03, 0.2)
    assert np.corrcoef(h.pnl, h.gamma_pnl)[0, 1] > 0.995
    assert np.std(h.pnl - h.gamma_pnl) < 0.06 * np.std(h.pnl)


def test_hedging_at_realized_vol_locks_in_the_difference():
    r = 0.03
    expected = bs.price(S0, K, T, r, 0.3) - bs.price(S0, K, T, r, 0.2)
    sd = []
    for n in (100, 400):
        S = hedging.gbm(S0, 0.1, 0.3, T, n, 10_000, seed=3)
        h = hedging.hedge(S, K, T, r, 0.2, sigma_hedge=0.3)
        assert h.pnl.mean() == pytest.approx(expected, abs=4 * h.pnl.std() / 100)
        sd.append(h.pnl.std())
    assert sd[1] / sd[0] == pytest.approx(0.5, abs=0.03)


@pytest.mark.parametrize("n", [100, 400])
def test_hedging_error_matches_derman_kamal(n):
    S = hedging.gbm(S0, 0.0, 0.2, T, n, 20_000, seed=4)
    h = hedging.hedge(S, K, T, 0.0, 0.2)
    vega = bs.greeks(S0, K, T, 0.0, 0.2).vega
    assert h.pnl.std() == pytest.approx(np.sqrt(np.pi / 4) * vega * 0.2 / np.sqrt(n), rel=0.03)
    assert abs(h.pnl.mean()) < 4 * h.pnl.std() / np.sqrt(len(h.pnl))


def test_call_and_put_hedges_have_the_same_pnl():
    S = hedging.gbm(S0, 0.07, 0.25, T, 30, 500, seed=5)
    call = hedging.hedge(S, 90.0, T, 0.02, 0.2)
    put = hedging.hedge(S, 90.0, T, 0.02, 0.2, kind="put")
    np.testing.assert_allclose(call.pnl, put.pnl, atol=1e-12)
    np.testing.assert_allclose(call.gamma_pnl, put.gamma_pnl, atol=1e-12)


def test_costs_come_off_the_pnl():
    S = hedging.gbm(S0, 0.0, 0.2, T, 20, 100, seed=6)
    free = hedging.hedge(S, K, T, 0.01, 0.2, side=-1.0)
    paid = hedging.hedge(S, K, T, 0.01, 0.2, side=-1.0, cost=0.001)
    np.testing.assert_allclose(paid.pnl, free.pnl - paid.cost, atol=1e-12)
    assert np.all(free.cost == 0.0) and np.all(paid.cost > 0.0)


def test_leland_vol():
    assert hedging.leland_vol(0.2, 0.0, 0.01) == 0.2
    short = hedging.leland_vol(0.2, 0.001, 1 / 252)
    long = hedging.leland_vol(0.2, 0.001, 1 / 252, side=1.0)
    lel = 2 * 0.001 * np.sqrt(2 / np.pi) / (0.2 * np.sqrt(1 / 252))
    assert short**2 == pytest.approx(0.04 * (1 + lel))
    assert long**2 == pytest.approx(0.04 * (1 - lel))


@pytest.mark.parametrize("cost", [0.0005, 0.002])
def test_leland_vol_pays_for_the_rebalancing(cost):
    n, dt = 252, T / 252
    S = hedging.gbm(S0, 0.0, 0.2, T, n, 20_000, seed=7)
    naive = hedging.hedge(S, K, T, 0.0, 0.2, side=-1.0, cost=cost)
    sigma = hedging.leland_vol(0.2, cost, dt)
    h = hedging.hedge(S, K, T, 0.0, sigma, side=-1.0, cost=cost)
    setup = cost * S0 * bs.greeks(S0, K, T, 0.0, sigma).delta
    se = h.pnl.std() / np.sqrt(len(h.pnl))
    assert naive.pnl.mean() < -50 * se
    assert h.pnl.mean() + setup == pytest.approx(0.0, abs=4 * se)
