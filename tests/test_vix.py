import csv
import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pytest

from vollab import bs, vix
from vollab.chains import NEW_YORK

DATA = Path(__file__).parent / "data"
CBOE_NOW = datetime(2022, 9, 27, 10, 45, 15, tzinfo=NEW_YORK)
CBOE_NEAR = vix.Expiry("SPX", date(2022, 10, 21))
CBOE_NEXT = vix.Expiry("SPXW", date(2022, 10, 28))


def cboe_strip(which):
    rows = [r for r in csv.DictReader((DATA / "vix_sample.csv").open()) if r["term"] == which]

    def col(k):
        return np.array([float(r[k]) for r in rows])

    return vix.Strip(*(col(k) for k in ("strike", "call_bid", "call_ask", "put_bid", "put_ask")))


@pytest.fixture(scope="module")
def cboe_terms():
    near = vix.term(cboe_strip("near"), CBOE_NEAR.minutes(CBOE_NOW), 0.00031664)
    nxt = vix.term(cboe_strip("next"), CBOE_NEXT.minutes(CBOE_NOW), 0.00028797)
    return near, nxt


def bs_strip(F, T, r, sigma, K):
    S = F * np.exp(-r * T)
    c = bs.price(S, K, T, r, sigma, kind="call")
    p = bs.price(S, K, T, r, sigma, kind="put")
    return vix.Strip(K, c, c, p, p)


def test_settlement_minutes_round_down(cboe_terms):
    near, nxt = cboe_terms
    assert near.minutes == 34484
    assert nxt.minutes == 44954
    np.testing.assert_allclose([near.T, nxt.T], [0.0656088, 0.0855289], atol=5e-8)


def test_cboe_forward_and_k0(cboe_terms):
    near, nxt = cboe_terms
    np.testing.assert_allclose([near.F, nxt.F], [1962.89996, 1962.40006], atol=5e-6)
    assert near.K0 == nxt.K0 == 1960.0


def test_cboe_strike_selection(cboe_terms):
    near, nxt = cboe_terms
    assert (near.K[0], near.K[-1]) == (1370.0, 2125.0)
    assert (nxt.K[0], nxt.K[-1]) == (1275.0, 2200.0)
    assert 1355.0 not in near.K and 1360.0 not in near.K
    i = np.flatnonzero(near.K == near.K0)[0]
    assert near.Q[i] == pytest.approx(22.775)
    assert nxt.Q[nxt.K == nxt.K0][0] == pytest.approx(26.10)
    assert near.is_put[:i].all() and not near.is_put[i:].any()


def test_cboe_contributions(cboe_terms):
    near, nxt = cboe_terms
    assert near.contributions[0] == pytest.approx(0.0000005328, abs=5e-11)
    assert nxt.dK[:2].tolist() == [50.0, 37.5]
    assert nxt.contributions[1] == pytest.approx(0.0000032041, abs=5e-11)
    assert near.dK[near.K == 2100.0][0] == 15.0
    assert near.contributions.sum() == pytest.approx(0.0006320516, abs=5e-11)
    assert nxt.contributions.sum() == pytest.approx(0.0008314016, abs=5e-11)


def test_cboe_sample_index(cboe_terms):
    near, nxt = cboe_terms
    assert near.variance == pytest.approx(0.019233906, abs=5e-10)
    assert nxt.variance == pytest.approx(0.019423884, abs=5e-10)
    assert vix.constant_maturity(near, nxt, 30 * 1440) == pytest.approx(13.927842, abs=5e-7)


def test_isolated_zero_bid_is_skipped():
    K = np.arange(80.0, 121.0, 5.0)
    s = bs_strip(100.0, 0.1, 0.0, 0.3, K)
    put_bid = s.put_bid.copy()
    put_bid[K == 90.0] = 0.0
    put_bid[K == 80.0] = 0.0
    t = vix.term(vix.Strip(K, s.call_bid, s.call_ask, put_bid, s.put_ask), 36 * 1440, 0.0)
    assert 90.0 not in t.K and 85.0 in t.K and 80.0 not in t.K


def test_two_zero_bids_stop_the_walk():
    K = np.arange(80.0, 131.0, 5.0)
    s = bs_strip(100.0, 0.1, 0.0, 0.3, K)
    call_bid = s.call_bid.copy()
    call_bid[(K == 110.0) | (K == 115.0)] = 0.0
    t = vix.term(vix.Strip(K, call_bid, s.call_ask, s.put_bid, s.put_ask), 36 * 1440, 0.0)
    assert t.K[-1] == 105.0 and 120.0 not in t.K


def test_forward_tie_takes_lowest_strike():
    K = np.array([90.0, 100.0, 110.0])
    nan = np.full(3, np.nan)
    c = np.array([12.0, 3.0, 1.0])
    p = np.array([10.0, 5.0, 9.0])
    F, K0 = vix.forward(vix.Strip(K, c, c, p, p), 0.1, 0.0)
    assert (F, K0) == (92.0, 90.0)
    with pytest.raises(ValueError):
        vix.forward(vix.Strip(K, nan, nan, p, p), 0.1, 0.0)


def test_missing_side_raises():
    K = np.arange(90.0, 111.0, 5.0)
    s = bs_strip(100.0, 0.1, 0.0, 0.3, K)
    zero = np.zeros_like(K)
    with pytest.raises(ValueError, match="out-of-the-money"):
        vix.term(vix.Strip(K, s.call_bid, s.call_ask, zero, s.put_ask), 36 * 1440, 0.0)


@pytest.mark.parametrize("sigma", [0.12, 0.25, 0.6])
def test_flat_black_scholes_strip_gives_sigma(sigma):
    r, F = 0.04, 5000.0
    K = np.arange(5.0, 40001.0, 5.0)
    terms = []
    for days in (24, 38):
        n = days * 1440
        T = n / vix.MINUTES_PER_YEAR
        terms.append(vix.term(bs_strip(F, T, r, sigma, K), n, r))
    for t in terms:
        assert np.sqrt(t.variance) == pytest.approx(sigma, rel=2e-4)
    assert vix.constant_maturity(*terms, 30 * 1440) == pytest.approx(100 * sigma, rel=2e-4)


def test_expiry_settlement_times():
    assert vix.Expiry("SPX", date(2026, 12, 18)).settle.hour == 9
    assert vix.Expiry("SPXW", date(2026, 12, 18)).settle.hour == 16
    assert vix.Expiry("VIXW", date(2026, 12, 9)).settle.minute == 30
    now = datetime(2026, 11, 6, 16, 15, 59, tzinfo=NEW_YORK)
    assert vix.Expiry("SPXW", date(2026, 11, 9)).minutes(now) == 3 * 1440 - 16


def test_minutes_across_dst():
    now = datetime(2026, 10, 30, 16, 0, tzinfo=NEW_YORK)
    assert vix.Expiry("SPXW", date(2026, 11, 6)).minutes(now) == 7 * 1440 + 60


def test_universes():
    days = {
        ("SPXW", date(2026, 11, 9)),
        ("SPXW", date(2026, 11, 13)),
        ("SPX", date(2026, 11, 20)),
        ("SPXW", date(2026, 11, 20)),
        ("SPXW", date(2026, 11, 25)),
        ("SPXW", date(2026, 11, 26)),
        ("SPX", date(2026, 12, 18)),
        ("SPX", date(2027, 1, 15)),
        ("SPX", date(2027, 3, 19)),
    }
    es = [vix.Expiry(root, d) for root, d in days]
    assert [(e.root, e.day.day) for e in vix.weekly(es)][:3] == [
        ("SPXW", 13),
        ("SPX", 20),
        ("SPXW", 26),
    ]
    assert len(vix.weekly(es)) == 6
    assert [e.day.month for e in vix.monthly(es)] == [11, 12, 1, 3]
    assert [e.day for e in vix.quarterly(es)] == [date(2026, 12, 18), date(2027, 3, 19)]


def test_bracket():
    now = datetime(2026, 11, 6, 16, 15, tzinfo=NEW_YORK)
    es = [vix.Expiry("SPXW", date(2026, 12, d)) for d in (4, 6, 11)]
    assert vix.bracket(es, now, 30) == (es[1], es[2])
    assert vix.bracket(es, now, 9) == (es[0], es[1])
    with pytest.raises(ValueError):
        vix.bracket(es, now, 40)


def test_strips_parse_both_sides():
    p = json.loads((DATA / "spx_20261106.json").read_text())
    s = vix.strips(p)
    assert set(s) == {
        vix.Expiry("SPXW", date(2026, 12, 4)),
        vix.Expiry("SPXW", date(2026, 12, 11)),
        vix.Expiry("SPX", date(2026, 12, 18)),
    }
    dec4 = s[vix.Expiry("SPXW", date(2026, 12, 4))]
    assert np.all(np.diff(dec4.K) > 0)
    assert np.all(dec4.call_ask >= dec4.call_bid)


def test_vix_on_the_6_november_2026_close():
    s = vix.strips(json.loads((DATA / "spx_20261106.json").read_text()))
    now = datetime(2026, 11, 6, 16, 15, tzinfo=NEW_YORK)
    v = vix.vol_index(s, now, lambda T: 0.0395)
    assert [e.day for e in v.expiries] == [date(2026, 12, 4), date(2026, 12, 11)]
    assert v.value == pytest.approx(25.64, abs=0.01)


def test_total_variance_skips_expired_and_sorts():
    s = vix.strips(json.loads((DATA / "spx_20261106.json").read_text()))
    now = datetime(2026, 12, 7, 10, 0, tzinfo=NEW_YORK)
    m, W = vix.total_variance(s, now, lambda T: 0.0395)
    assert len(m) == 2 and np.all(np.diff(m) > 0) and np.all(W > 0)


def test_atm_vol_flat_strip():
    F, T, r, sigma = 250.0, 0.3, 0.04, 0.35
    K = np.arange(150.0, 351.0, 2.5)
    assert vix.atm_vol(bs_strip(F, T, r, sigma, K), T, r) == pytest.approx(sigma, rel=1e-9)


def test_atm_vol_linear_skew_reads_the_forward():
    F, T, r = 101.3, 0.25, 0.03
    K = np.arange(60.0, 141.0, 5.0)
    vol = 0.3 - 0.004 * (K - F)
    S = F * np.exp(-r * T)
    c = bs.price(S, K, T, r, vol, kind="call")
    p = bs.price(S, K, T, r, vol, kind="put")
    assert vix.atm_vol(vix.Strip(K, c, c, p, p), T, r) == pytest.approx(0.3, rel=1e-9)


def test_atm_vol_needs_both_sides():
    F, T, r = 100.0, 0.25, 0.0
    K = np.arange(80.0, 121.0, 5.0)
    s = bs_strip(F, T, r, 0.2, K)
    zero = np.where(K > F, 0.0, s.call_bid)
    with pytest.raises(ValueError, match="both sides"):
        vix.atm_vol(vix.Strip(K, zero, s.call_ask, s.put_bid, s.put_ask), T, r)


def test_atm_term_filters_roots_and_short_expiries():
    now = datetime(2026, 11, 13, 14, 0, tzinfo=NEW_YORK)
    K = np.arange(50.0, 151.0, 5.0)
    strips = {}
    for root, day, sigma in [
        ("ABC", date(2026, 11, 13), 0.9),
        ("ABC", date(2026, 12, 18), 0.3),
        ("ABC", date(2026, 11, 20), 0.4),
        ("ABC1", date(2026, 11, 20), 0.7),
        ("ABC", date(2027, 6, 18), 0.25),
    ]:
        e = vix.Expiry(root, day)
        strips[e] = bs_strip(100.0, e.minutes(now) / vix.MINUTES_PER_YEAR, 0.04, sigma, K)
    picked, T, vol = vix.atm_term(strips, now, lambda t: 0.04, {"ABC"}, max_days=100)
    assert [e.day for e in picked] == [date(2026, 11, 20), date(2026, 12, 18)]
    np.testing.assert_allclose(vol, [0.4, 0.3], rtol=1e-9)
    assert np.all(np.diff(T) > 0)


def test_atm_vol_rejects_prices_above_the_bounds():
    K = np.arange(80.0, 121.0, 5.0)
    big = np.full_like(K, 500.0)
    with pytest.raises(ValueError, match="no implied vol"):
        vix.atm_vol(vix.Strip(K, big, big, big, big), 0.25, 0.0)
