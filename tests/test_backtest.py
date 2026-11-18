from dataclasses import fields, replace
from datetime import date, timezone

import numpy as np
import pytest
from scipy.integrate import quad

from vollab import backtest as bt
from vollab import bs
from vollab.chains import Chain

T0 = np.datetime64("2026-01-05T15:00:00", "s")
EXPIRY = T0 + np.timedelta64(30, "D")
STRIKES = np.arange(80.0, 121.0, 2.5)


def chain(t, S, sigma=0.2, r=0.0, q=0.0, half=0.0, expiry=EXPIRY, K=STRIKES, root="TEST"):
    tau = bt.years(expiry - t)
    call = bs.price(S, K, tau, r, sigma, q, "call")
    put = bs.price(S, K, tau, r, sigma, q, "put")
    n = len(K)
    mid = np.r_[call, put]
    return Chain(
        symbol="TEST",
        spot=S,
        time=t.item().replace(tzinfo=timezone.utc),
        expiry=np.full(2 * n, expiry),
        is_call=np.r_[np.ones(n, bool), np.zeros(n, bool)],
        strike=np.r_[K, K],
        bid=np.maximum(mid - half, 0.0),
        ask=mid + half,
        volume=np.zeros(2 * n),
        open_interest=np.zeros(2 * n),
        vendor_iv=np.zeros(2 * n),
        root=np.full(2 * n, root),
    )


def stack(*cs):
    first = cs[0]
    return Chain(
        **{
            f.name: np.concatenate([getattr(c, f.name) for c in cs])
            if isinstance(getattr(first, f.name), np.ndarray)
            else getattr(first, f.name)
            for f in fields(Chain)
        }
    )


def quote(t, S, **kw):
    return bt.Event(t, S, chain(t, S, **kw))


def gbm(n_steps, n_paths, sigma, seed, S0=100.0):
    dt = bt.years(EXPIRY - T0) / n_steps
    z = np.random.default_rng(seed).standard_normal((n_steps, n_paths))
    logS = np.cumsum(-0.5 * sigma**2 * dt + sigma * np.sqrt(dt) * z, axis=0)
    return np.vstack([np.full(n_paths, S0), S0 * np.exp(logS)])


def hedged_call(S, sigma_imp, liquidate=False):
    n = S.shape[0] - 1
    times = T0 + (EXPIRY - T0) * np.arange(n + 1) // n
    events = [quote(T0, S[0], sigma=sigma_imp, K=np.array([100.0]))]
    events += [bt.Event(t, s) for t, s in zip(times[1:], S[1:], strict=True)]
    buy = bt.once(T0, lambda m: [bt.Order(EXPIRY, True, 100.0, 1.0)])
    return bt.run(events, buy, liquidate=liquidate)


def test_attribution_sums_to_equity():
    rng = np.random.default_rng(7)
    times = T0 + np.arange(0, 20 * 86400, 7 * 3600).astype("timedelta64[s]")
    S = 100.0 * np.exp(np.cumsum(0.012 * rng.standard_normal(len(times))))
    vols = 0.2 + 0.03 * np.sin(np.arange(len(times)))
    events = [
        quote(t, s, sigma=v, r=0.04, q=0.01, half=0.05) if i % 4 == 0 else bt.Event(t, s)
        for i, (t, s, v) in enumerate(zip(times, S, vols, strict=True))
    ]
    res = bt.run(events, bt.once(T0, bt.straddle(30)), r=0.04, stock_cost=2e-4)
    total = sum(res.pnl.values())
    np.testing.assert_allclose(np.cumsum(total), res.equity, rtol=0, atol=1e-9)
    assert res.pnl["vega"].std() > 0.0
    assert res.shares[-1] == 0.0 and len(res.fills) == 4
    assert res.attribution()["cost"] < -2 * 2 * 0.05 * bt.MULT


def test_rolling_book_nets_the_hedge():
    times = T0 + np.arange(0, 6 * 86400, 86400).astype("timedelta64[s]")
    S = [100.0, 101.0, 99.5, 100.5, 102.0, 101.0]
    events = [quote(t, s, half=0.02) for t, s in zip(times, S, strict=True)]
    res = bt.run(events, bt.every(bt.straddle(30)), stock_cost=1e-4)
    opened = [f for f in res.fills if f.qty < 0]
    assert len(opened) == 2 * (len(events) - 1)
    assert sum(f.qty for f in res.fills) == 0.0 and res.shares[-1] == 0.0
    single = [bt.run(events, bt.once(t, bt.straddle(30)), stock_cost=0.0) for t in times[:-1]]
    flat = bt.run(events, bt.every(bt.straddle(30)), stock_cost=0.0)
    assert flat.total == pytest.approx(sum(r.total for r in single), abs=1e-8)


def test_round_trip_costs_the_spread():
    k = (EXPIRY, True, 100.0)
    flip = bt.once(T0, lambda m: [bt.Order(*k, 2.0), bt.Order(*k, -2.0)])
    res = bt.run([quote(T0, 100.0, half=0.07)], flip, hedge=False, liquidate=False)
    assert res.total == pytest.approx(-2 * 2 * 0.07 * bt.MULT, abs=1e-9)
    assert [f.px - f.mid for f in res.fills] == pytest.approx([0.07, -0.07])


def test_fill_inside_the_spread():
    k = (EXPIRY, False, 95.0)
    flip = bt.once(T0, lambda m: [bt.Order(*k, -1.0), bt.Order(*k, 1.0)])
    res = bt.run([quote(T0, 100.0, half=0.1)], flip, hedge=False, fill=0.5, liquidate=False)
    assert res.total == pytest.approx(-0.1 * bt.MULT, abs=1e-9)


def test_unhedged_call_settles_at_intrinsic():
    events = [quote(T0, 100.0, half=0.05), bt.Event(EXPIRY, 107.5)]
    buy = bt.once(T0, lambda m: [bt.Order(EXPIRY, True, 102.5, 3.0)])
    res = bt.run(events, buy, hedge=False)
    ask = res.fills[0].px
    assert res.total == pytest.approx(3 * bt.MULT * (5.0 - ask), abs=1e-9)
    assert not res.shares.any()


def test_cash_earns_the_rate():
    events = [quote(T0, 100.0, r=0.05), bt.Event(EXPIRY, 100.0)]
    sell = bt.once(T0, lambda m: [bt.Order(EXPIRY, False, 80.0, -1.0)])
    res = bt.run(events, sell, r=0.05, hedge=False)
    premium = res.fills[0].px * bt.MULT
    assert res.pnl["financing"][1] == pytest.approx(premium * np.expm1(0.05 * 30 / 365))


def test_carry_from_parity():
    m = bt.Market(quote(T0, 100.0, r=0.045, q=0.015), r=0.045)
    assert m.carry(EXPIRY) == pytest.approx(0.03, abs=1e-10)
    tau = bt.years(EXPIRY - T0)
    assert m.forward(EXPIRY) == pytest.approx(100.0 * np.exp(0.03 * tau), rel=1e-12)


def test_pickers():
    far = EXPIRY + np.timedelta64(30, "D")
    c1, c2 = chain(T0, 101.4), chain(T0, 101.4, expiry=far)
    m = bt.Market(bt.Event(T0, 101.4, stack(c1, c2)), r=0.0)
    assert m.nearest_expiry(20) == EXPIRY and m.nearest_expiry(50) == far
    assert m.atm(EXPIRY) == 102.5
    K = m.delta_strike(EXPIRY, -0.25, False)
    d = bs.greeks(101.4, STRIKES, 30 / 365, 0.0, 0.2, kind="put").delta
    assert K == STRIKES[np.argmin(np.abs(d + 0.25))]
    legs = bt.strangle(30)(m)
    assert legs[0].K > 101.4 > legs[1].K and all(o.qty == -1.0 for o in legs)


def test_unquoted_order_raises():
    bad = bt.once(T0, lambda m: [bt.Order(EXPIRY, True, 101.0, 1.0)])
    with pytest.raises(ValueError):
        bt.run([quote(T0, 100.0)], bad, liquidate=False)


def test_timeline_and_sessions():
    t = np.datetime64("2026-11-17T21:00:00", "s")
    far = np.datetime64("2026-12-18T21:00:00", "s")
    close = bt.close_events(np.array(["2026-11-17"], dtype="datetime64[D]"), np.array([737.0]))
    assert close[0].time == t
    late = quote(np.datetime64("2026-11-18T01:04:43", "s"), 737.4, expiry=far)
    same = quote(t, 737.2, expiry=far)
    events = bt.timeline([late, same], close)
    assert [e.chain is None for e in events] == [True, False, False]
    assert bt.last_per_session(events) == [late]
    noon = quote(np.datetime64("2026-11-17T17:00:00", "s"), 735.0, expiry=far)
    assert [e.time for e in bt.last_per_session([noon, late])] == [late.time]


def test_session_day_rolls_back_to_the_trading_day():
    assert bt.session_day(np.datetime64("2026-11-18T01:04:43")) == date(2026, 11, 17)
    assert bt.session_day(np.datetime64("2026-11-07T13:42:54")) == date(2026, 11, 6)
    assert bt.session_day(np.datetime64("2026-11-17T14:00:00")) == date(2026, 11, 16)
    assert bt.session_day(np.datetime64("2026-11-17T14:31:00")) == date(2026, 11, 17)


def test_quote_events_use_the_close_after_hours():
    late = np.datetime64("2026-11-18T01:04:43", "s")
    noon = np.datetime64("2026-11-17T17:00:00", "s")
    far = np.datetime64("2026-12-18T21:00:00", "s")
    snaps = [replace(chain(t, 737.42, expiry=far), close=732.44) for t in (late, noon)]
    assert [e.spot for e in bt.quote_events(snaps)] == [732.44, 737.42]
    (e,) = bt.quote_events([chain(late, 737.42, expiry=far)])
    assert e.spot == 737.42


def test_quote_events_filter_root():
    c = chain(T0, 100.0)
    c = replace(c, root=np.where(c.strike > 100.0, "B1TEST", "TEST"))
    (e,) = bt.quote_events([c], root="TEST")
    assert np.all(e.chain.strike <= 100.0) and e.time == T0


def test_discrete_hedging_error_matches_derman_kamal():
    n = 32
    S = gbm(n, 600, 0.2, seed=3)
    pnl = np.array([hedged_call(S[:, j], 0.2).total for j in range(S.shape[1])]) / bt.MULT
    vega = bs.greeks(100.0, 100.0, 30 / 365, 0.0, 0.2).vega
    assert abs(pnl.mean()) < 4 * pnl.std() / np.sqrt(len(pnl))
    assert pnl.std() == pytest.approx(np.sqrt(np.pi / 4) * vega * 0.2 / np.sqrt(n), rel=0.12)


def expected_gamma_pnl(S0, K, T, si, sr):
    def e_gamma_s2(t):
        v = si**2 * (T - t) + sr**2 * t
        x = np.log(S0 / K) - 0.5 * sr**2 * t - 0.5 * si**2 * (T - t)
        return K * np.exp(-0.5 * x * x / v) / np.sqrt(2 * np.pi * v)

    return 0.5 * (sr**2 - si**2) * quad(e_gamma_s2, 0.0, T)[0]


@pytest.mark.parametrize("sr", [0.15, 0.25])
def test_vol_mismatch_mean_matches_gamma_integral(sr):
    S = gbm(32, 600, sr, seed=11)
    runs = [hedged_call(S[:, j], 0.2) for j in range(S.shape[1])]
    pnl = np.array([r.total for r in runs]) / bt.MULT
    want = expected_gamma_pnl(100.0, 100.0, 30 / 365, 0.2, sr)
    assert pnl.mean() == pytest.approx(want, abs=4 * pnl.std() / np.sqrt(len(pnl)))
    gamma_theta = np.array([r.pnl["gamma"].sum() + r.pnl["theta"].sum() for r in runs])
    assert np.corrcoef(gamma_theta, pnl)[0, 1] > 0.9
