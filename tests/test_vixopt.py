import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pytest

from vollab import bs, vix, vixopt
from vollab.chains import NEW_YORK

DATA = Path(__file__).parent / "data"
CLOSE = datetime(2026, 11, 6, 16, 15, tzinfo=NEW_YORK)
NOV = vix.Expiry("VIX", date(2026, 11, 18))


def black_strip(F, T, r, sigma, K, half_spread=0.0):
    S = F * np.exp(-r * T)
    c = bs.price(S, K, T, r, sigma, kind="call")
    p = bs.price(S, K, T, r, sigma, kind="put")
    lo, hi = 1.0 - half_spread, 1.0 + half_spread
    return vix.Strip(K, lo * c, hi * c, lo * p, hi * p)


@pytest.fixture(scope="module")
def vix_strips():
    return vix.strips(json.loads((DATA / "vix_20261106.json").read_text()))


def test_parse_settlements_keeps_monthly_vx():
    vx = vixopt.parse_settlements((DATA / "vx_settle_20261106.csv").read_text())
    assert vx[date(2026, 11, 18)] == 23.6945
    assert vx[date(2026, 12, 16)] == 22.1837
    assert date(2026, 11, 11) not in vx
    assert len(vx) == 9


def test_settlements_cache(tmp_path):
    raw = (DATA / "vx_settle_20261106.csv").read_bytes()
    calls = []

    def get(url):
        calls.append(url)
        return raw

    first = vixopt.settlements(date(2026, 11, 6), tmp_path, get)
    again = vixopt.settlements(date(2026, 11, 6), tmp_path, get)
    assert first == again and len(calls) == 1
    assert "dt=2026-11-06" in calls[0]


def test_empty_settlements_are_not_cached(tmp_path):
    with pytest.raises(LookupError):
        vixopt.settlements(
            date(2026, 11, 8), tmp_path, lambda url: b"Product,Symbol,Expiration Date,Price\n"
        )
    assert not list(tmp_path.iterdir())


def test_smile_recovers_flat_black_vol():
    F, r, sigma = 20.3, 0.04, 0.9
    K = np.arange(10.0, 60.5, 0.5)
    e = vix.Expiry("VIX", date(2026, 12, 9))
    now = datetime(2026, 11, 9, 9, 30, tzinfo=NEW_YORK)
    T = e.minutes(now) / vix.MINUTES_PER_YEAR
    s = vixopt.smile(black_strip(F, T, r, sigma, K, 0.02), e, now, r)
    assert s.F == pytest.approx(F, rel=1e-10)
    np.testing.assert_allclose(s.mid, sigma, rtol=1e-6)
    assert np.all(s.bid < s.mid) and np.all(s.ask > s.mid)
    assert np.all(s.is_put == (s.K < F))


def test_lognormal_second_moment_and_vol_of_vol():
    F, T, r, sigma = 20.0, 0.1, 0.03, 1.0
    n = round(T * vix.MINUTES_PER_YEAR)
    K = np.arange(0.1, 400.0, 0.1)
    t = vix.term(black_strip(F, n / vix.MINUTES_PER_YEAR, r, sigma, K), n, r)
    T = t.T
    assert vixopt.second_moment(t) == pytest.approx(F**2 * np.exp(sigma**2 * T), rel=1e-4)
    assert vixopt.vol_of_vol(t) == pytest.approx(sigma, rel=2e-3)


def test_band_brackets_mid():
    F, T, r = 20.0, 0.1, 0.03
    n = round(T * vix.MINUTES_PER_YEAR)
    strip = black_strip(F, n / vix.MINUTES_PER_YEAR, r, 1.0, np.arange(5.0, 150.0, 1.0), 0.05)
    t = vix.term(strip, n, r)
    lo, hi = vixopt.second_moment_band(strip, t)
    assert lo < vixopt.second_moment(t) < hi
    tight = black_strip(F, n / vix.MINUTES_PER_YEAR, r, 1.0, np.arange(5.0, 150.0, 1.0))
    t = vix.term(tight, n, r)
    np.testing.assert_allclose(vixopt.second_moment_band(tight, t), vixopt.second_moment(t))


def test_forward_vix2_reads_the_variance_curve():
    day = 1440
    minutes = np.array([10, 40, 70]) * day
    xi = np.array([0.04, 0.09, 0.0625])
    W = np.cumsum(xi * np.diff(minutes, prepend=0) / vix.MINUTES_PER_YEAR)
    assert vixopt.forward_vix2(minutes, W, 10 * day) == pytest.approx(900.0)
    assert vixopt.forward_vix2(minutes, W, 25 * day) == pytest.approx(0.5 * 900 + 0.5 * 625)
    assert vixopt.forward_vix2(minutes, W, 0) == pytest.approx((10 * 400 + 20 * 900) / 30)
    with pytest.raises(ValueError):
        vixopt.forward_vix2(minutes, W, 41 * day)


def test_parity_forward_matches_vx_settlement(vix_strips):
    vx = vixopt.parse_settlements((DATA / "vx_settle_20261106.csv").read_text())
    for e in vix_strips:
        F, _ = vix.forward(vix_strips[e], e.minutes(CLOSE) / vix.MINUTES_PER_YEAR, 0.0395)
        assert F == pytest.approx(vx[e.day], abs=0.1)


def test_vix_smile_slopes_up(vix_strips):
    s = vixopt.smile(vix_strips[NOV], NOV, CLOSE, 0.0395)
    atm = s.mid[np.argmin(np.abs(s.K - s.F))]
    assert s.mid[np.argmin(np.abs(s.K - 2 * s.F))] > atm + 0.5
    assert np.all(s.bid <= s.ask)


def test_vix_option_moment_exceeds_futures_squared(vix_strips):
    n = NOV.minutes(CLOSE)
    t = vix.term(vix_strips[NOV], n, 0.0395)
    lo, hi = vixopt.second_moment_band(vix_strips[NOV], t)
    assert t.F**2 < lo < vixopt.second_moment(t) < hi
