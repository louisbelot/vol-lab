import numpy as np
import pytest

from vollab import bs
from vollab import deephedge as dh


@pytest.mark.parametrize("policy", ["band", "delta"])
def test_loss_grad_matches_fd(policy):
    mkt = dh.Market(n_steps=6)
    S = dh.paths(mkt, 50, 1)
    p = dh.init(policy, (5, 4), 2)
    _, g = dh.loss_grad(p, S, mkt, 0.5, policy)
    h = 1e-6
    for (W, b), (gW, gb) in zip(p, g, strict=True):
        for arr, ga in ((W, gW), (b, gb)):
            for i in np.ndindex(arr.shape):
                o = arr[i]
                arr[i] = o + h
                up = dh.loss_grad(p, S, mkt, 0.5, policy)[0]
                arr[i] = o - h
                dn = dh.loss_grad(p, S, mkt, 0.5, policy)[0]
                arr[i] = o
                assert (up - dn) / (2 * h) == pytest.approx(ga[i], abs=1e-7)


def test_clamp_path():
    rng = np.random.default_rng(0)
    c = rng.uniform(size=(10, 4))
    assert np.array_equal(dh.clamp_path(c, c), c)
    assert not dh.clamp_path(c - 2.0, c + 2.0).any()
    d = dh.clamp_path(c - 0.1, c + 0.1)
    assert np.all(np.abs(d - c) <= 0.1 + 1e-15)
    moved = np.diff(d, axis=0) != 0
    edge = np.isclose(np.abs(d[1:] - c[1:]), 0.1)
    assert np.all(edge[moved])


def test_entropic_risk():
    rng = np.random.default_rng(1)
    X = rng.normal(0.3, 0.5, 2_000_000)
    assert dh.entropic(X, 2.0) == pytest.approx(-0.3 + 2.0 * 0.25 / 2, abs=3e-3)
    assert dh.entropic(X + 1.0, 2.0) == pytest.approx(dh.entropic(X, 2.0) - 1.0, abs=1e-12)
    assert dh.entropic(X, 1e-6) == pytest.approx(-X.mean(), abs=1e-5)


def test_delta_hedge_replicates_without_costs():
    sd = {}
    for n in (16, 64):
        mkt = dh.Market(n_steps=n, cost=0.0)
        S = dh.paths(mkt, 40_000, 3)
        X, cost = dh.pnl(S, dh.bs_delta(S, mkt), mkt)
        price = float(bs.price(mkt.S0, mkt.K, mkt.T, 0.0, mkt.sigma))
        assert -X.mean() == pytest.approx(price, abs=4 * X.std() / np.sqrt(len(X)))
        assert not cost.any()
        sd[n] = X.std()
    assert sd[16] / sd[64] == pytest.approx(2.0, rel=0.1)


def test_baselines():
    mkt = dh.Market()
    S = dh.paths(mkt, 2000, 4)
    assert np.allclose(dh.whalley_wilmott(S, mkt, 1e12), dh.bs_delta(S, mkt), atol=1e-3)
    leland, delta = dh.leland(S, mkt), dh.bs_delta(S, mkt)
    m = np.log(S[:-1] / mkt.K)
    assert np.all(leland[m > 0.2] <= delta[m > 0.2])
    assert leland[m > 0.2].mean() < delta[m > 0.2].mean()
    assert np.all(leland[m < -0.2] >= delta[m < -0.2])
    assert leland[m < -0.2].mean() > delta[m < -0.2].mean()
    X, cost = dh.pnl(S, dh.whalley_wilmott(S, mkt, 1.0), mkt)
    _, cost_bs = dh.pnl(S, dh.bs_delta(S, mkt), mkt)
    assert cost.mean() < 0.6 * cost_bs.mean()


def test_band_network_beats_delta_under_costs():
    mkt = dh.Market(T=1 / 12, n_steps=21, cost=0.005)
    hedger = dh.train(mkt, 1.0, n_iter=150, batch=1024, hidden=(16, 16), lr=1e-2, seed=5)
    S = dh.paths(mkt, 20_000, 6)
    net = dh.stats(S, dh.positions(hedger, S, mkt), mkt, 1.0)
    delta = dh.stats(S, dh.bs_delta(S, mkt), mkt, 1.0)
    assert hedger.history[-20:].mean() < hedger.history[:20].mean()
    assert net.price < delta.price - 0.05
    assert net.turnover < delta.turnover


def test_band_matches_positions():
    mkt = dh.Market(n_steps=5)
    hedger = dh.Hedger(dh.init("band", (6,), 0), "band", np.zeros(0))
    S = dh.paths(mkt, 30, 1)
    lo, hi = dh.band(hedger, S[:-1], dh.taus(mkt), mkt)
    assert np.array_equal(dh.positions(hedger, S, mkt), dh.clamp_path(lo, hi))
