from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from backends import BACKENDS

from vollab import american, bs, chains, surface
from vollab import dividends as dv

T0 = datetime(2026, 1, 5, 15, 0, tzinfo=timezone.utc)


def skew(K, F):
    k = np.log(K / F)
    return 0.2 - 0.15 * k + 0.4 * k**2


def synthetic_chain(S=100.0, r=0.04, q=0.015, days=182, half_spread=0.02, american=False):
    expiry = np.datetime64(T0.replace(tzinfo=None), "s") + np.timedelta64(days * 86400, "s")
    T = days / 365
    F = S * np.exp((r - q) * T)
    K = np.arange(60.0, 150.0, 2.5)
    vol = skew(K, F)
    if american:
        call, _ = american_prices(S, K, T, r, vol, q, "call")
        put, _ = american_prices(S, K, T, r, vol, q, "put")
    else:
        call = bs.price(S, K, T, r, vol, q, "call")
        put = bs.price(S, K, T, r, vol, q, "put")
    n = len(K)
    mid = np.r_[call, put]
    return (
        chains.Chain(
            symbol="TEST",
            spot=S,
            time=T0,
            expiry=np.full(2 * n, expiry),
            is_call=np.r_[np.ones(n, bool), np.zeros(n, bool)],
            strike=np.r_[K, K],
            bid=mid - half_spread,
            ask=mid + half_spread,
            volume=np.zeros(2 * n),
            open_interest=np.zeros(2 * n),
            vendor_iv=np.zeros(2 * n),
        ),
        F,
        np.exp(-r * T),
    )


def american_prices(*args):
    return american.lr_pair(*args, n=1601)


def test_parity_regression_on_european_quotes():
    c, F, D = synthetic_chain()
    calls, puts = c.select(c.is_call), c.select(~c.is_call)
    got_F, got_D = surface.parity_regression(calls.strike, calls.mid, puts.mid)
    assert got_F == pytest.approx(F, rel=1e-12)
    assert got_D == pytest.approx(D, rel=1e-12)


@pytest.mark.parametrize("given_rate", [False, True])
def test_smile_recovers_input_vols(given_rate):
    c, F, D = synthetic_chain()
    T = c.T[0]
    r = -np.log(D) / T if given_rate else None
    s = surface.smile(c, c.expiries()[0], r=r)
    assert s.F == pytest.approx(F, rel=1e-10)
    assert s.D == pytest.approx(D, rel=1e-10)
    assert 20 < len(s.K) <= 36
    np.testing.assert_allclose(s.iv, skew(s.K, F), rtol=1e-8)
    assert np.all((s.iv_bid < s.iv) & (s.iv < s.iv_ask))
    np.testing.assert_allclose(s.k, np.log(s.K / F))


def test_put_quotes_become_call_quotes_through_parity():
    c, F, D = synthetic_chain()
    s = surface.smile(c, c.expiries()[0])
    calls = c.select(c.is_call)
    idx = np.searchsorted(calls.strike, s.K)
    np.testing.assert_allclose(s.call_mid, calls.mid[idx] / D, rtol=1e-10)


def test_wide_spreads_are_dropped():
    c, _, _ = synthetic_chain(half_spread=0.5)
    s = surface.smile(c, c.expiries()[0])
    tight = surface.smile(c, c.expiries()[0], max_rel_spread=10.0)
    assert len(s.K) < len(tight.K)


def test_clean_smile_has_no_static_arbitrage():
    c, _, _ = synthetic_chain()
    s = surface.smile(c, c.expiries()[0])
    assert len(surface.butterfly_violations(s.K, s.call_mid)) == 0
    assert len(surface.call_spread_violations(s.K, s.call_mid)) == 0
    assert len(surface.butterfly_violations(s.K, s.call_bid, s.call_ask)) == 0


def test_butterfly_detects_concavity_on_uneven_strikes():
    K = np.array([80.0, 90.0, 95.0, 100.0, 110.0, 130.0])
    c = bs.price(100.0, K, 0.5, 0.0, 0.25)
    assert len(surface.butterfly_violations(K, c)) == 0
    bumped = c.copy()
    bumped[3] += 1.0
    assert list(surface.butterfly_violations(K, bumped)) == [3]
    assert len(surface.butterfly_violations(K, bumped - 1.0, bumped + 1.0)) == 0


def test_call_spread_bounds():
    K = np.array([90.0, 95.0, 100.0])
    assert list(surface.call_spread_violations(K, np.array([10.0, 10.5, 6.0]))) == [0]
    assert list(surface.call_spread_violations(K, np.array([10.0, 7.0, 1.0]))) == [1]
    assert list(surface.call_spread_violations(K, np.array([10.0, 7.0, 2.0]))) == []
    bid, ask = np.array([9.7, 6.3, 2.0]), np.array([10.3, 6.9, 2.1])
    assert list(surface.call_spread_violations(K, bid, ask)) == []


def flat_smile(T, vol, expiry):
    K = np.linspace(80, 120, 9)
    iv = np.full(9, vol)
    return surface.Smile(np.datetime64(expiry), T, 100.0, 1.0, K, iv, iv, iv, K, K)


def test_calendar_violations():
    a = flat_smile(0.25, 0.20, "2026-04-01")
    rising = flat_smile(0.5, 0.15, "2026-07-01")
    falling = flat_smile(0.5, 0.13, "2026-07-01")
    assert surface.calendar_violations([a, rising]) == []
    assert len(surface.calendar_violations([a, falling], n_grid=11)) == 11


def test_spy_sample_close_to_vendor_vols():
    c = chains.load_snapshot(Path(__file__).parent / "data" / "spy_sample.json")
    smiles = surface.surface(c, rate=lambda T: 0.041)
    assert len(smiles) == 2
    for s in smiles:
        assert s.F > c.spot
        sub = c.select(c.expiry == s.expiry)
        for K, iv in zip(s.K, s.iv, strict=True):
            if abs(np.log(K / s.F)) < 0.03:
                j = np.flatnonzero((sub.strike == K) & (sub.is_call == (K >= s.F)))[0]
                assert iv == pytest.approx(sub.vendor_iv[j], abs=5e-3)


def test_american_forward_removes_early_exercise_bias():
    S, r, q = 100.0, 0.045, 0.012
    c, F, D = synthetic_chain(S, r, q, days=730, american=True)
    calls, puts = c.select(c.is_call), c.select(~c.is_call)
    naive = surface.parity_forward(calls.strike, calls.mid, puts.mid, D)
    fixed = surface.american_forward(S, calls.strike, calls.mid, puts.mid, c.T[0], r)
    assert F - naive > 1.0
    assert fixed == pytest.approx(F, abs=0.01)


def test_american_smile_recovers_input_vols():
    r = 0.045
    c, F, _ = synthetic_chain(r=r, q=0.012, days=730, american=True)
    e = c.expiries()[0]
    s = surface.smile(c, e, r=r, american=True)
    naive = surface.smile(c, e, r=r)
    assert s.F == pytest.approx(F, abs=0.01)
    assert np.max(np.abs(s.iv - skew(s.K, F))) < 2e-4
    assert np.max(np.abs(naive.iv - skew(naive.K, F))) > 5e-3
    assert np.all((s.iv_bid < s.iv) & (s.iv < s.iv_ask))
    assert len(surface.butterfly_violations(s.K, s.call_mid)) == 0


def test_american_smile_needs_a_rate():
    c, _, _ = synthetic_chain(american=True)
    with pytest.raises(ValueError, match="rate"):
        surface.smile(c, c.expiries()[0], american=True)


@pytest.mark.parametrize("backend", BACKENDS)
def test_dividend_aware_forward_beats_a_flat_yield(backend):
    S, r, q, T, sigma = 100.0, 0.045, 0.002, 0.6, 0.25
    d = dv.Dividends.of([0.05, 0.3, 0.55], 1.5)
    K = np.arange(80.0, 121.0, 2.5)
    c = dv.price(S, K, T, r, sigma, d, q, "call", n=200)
    p = dv.price(S, K, T, r, sigma, d, q, "put", n=200)
    F = dv.forward(S, T, r, d, q)
    got = surface.american_forward(S, K, c, p, T, r, divs=d, backend=backend)
    assert got == pytest.approx(F, abs=1e-8)
    assert abs(surface.american_forward(S, K, c, p, T, r) - F) > 0.1
