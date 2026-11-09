import json

import numpy as np
import pytest
from scipy.special import zeta

from vollab import realized as rz

V = 0.04 / 252


def payload(rows, market_time=None, regular=None):
    meta = {"regularMarketTime": market_time or 2_000_000_000}
    if regular:
        meta["currentTradingPeriod"] = {"regular": {"start": regular[0], "end": regular[1]}}
    t, o, h, lo, c = zip(*rows, strict=True)
    quote = {"open": list(o), "high": list(h), "low": list(lo), "close": list(c)}
    result = {"meta": meta, "timestamp": list(t), "indicators": {"quote": [quote]}}
    return {"chart": {"result": [result]}}


DAY = 86_400
T0 = 1_700_000_000 - 1_700_000_000 % DAY + 14 * 3600 + 1800


@pytest.fixture(scope="module")
def flat():
    return rz.simulate(200_000, 0.2, np.random.default_rng(1))


def test_parse_drops_nulls_and_fixes_bounds():
    rows = [
        (T0, 100.0, 101.0, 99.0, 100.5),
        (T0 + DAY, None, None, None, None),
        (T0 + 2 * DAY, 100.0, 100.2, 99.5, 100.4),
    ]
    b = rz.parse_yahoo(payload(rows))
    assert len(b.date) == 2
    assert b.high[1] == 100.4
    assert b.date[1] - b.date[0] == np.timedelta64(2, "D")


def test_parse_drops_open_session():
    rows = [(T0, 100.0, 101.0, 99.0, 100.5), (T0 + DAY, 100.0, 100.0, 100.0, 100.0)]
    live = payload(rows, market_time=T0 + DAY + 600, regular=(T0 + DAY, T0 + DAY + 23_400))
    closed = payload(rows, market_time=T0 + DAY + 23_400, regular=(T0 + DAY, T0 + DAY + 23_400))
    assert len(rz.parse_yahoo(live).date) == 1
    assert len(rz.parse_yahoo(closed).date) == 2


def test_fetch_caches(tmp_path):
    calls = []
    body = json.dumps(payload([(T0, 1.0, 2.0, 0.5, 1.5)])).encode()

    def get(url):
        calls.append(url)
        return body

    rz.fetch_bars("^GSPC", cache_dir=tmp_path, get=get)
    rz.fetch_bars("^GSPC", cache_dir=tmp_path, get=get)
    assert len(calls) == 1
    assert "%5EGSPC" in calls[0]
    assert (tmp_path / "GSPC.json").exists()


def test_simulated_range_moments(flat):
    R = np.log(flat.high / flat.low)
    up = np.log(flat.high / flat.open)
    assert np.mean(R**2) / (4 * np.log(2) * V) == pytest.approx(1.0, abs=0.01)
    assert np.mean(R**4) / (9 * zeta(3) * V**2) == pytest.approx(1.0, abs=0.02)
    assert np.mean(up) / np.sqrt(2 * V / np.pi) == pytest.approx(1.0, abs=0.005)


def test_unbiased_without_drift(flat):
    for name, est in rz.estimators(flat, 21).items():
        target = 0.0 if name == "overnight" else 1.0
        assert np.nanmean(est) / V == pytest.approx(target, abs=0.01), name


def test_efficiencies(flat):
    o, h, lo, c = flat.open, flat.high, flat.low, flat.close
    eff = {
        "parkinson": rz.parkinson_terms(h, lo),
        "garman_klass": rz.gk_terms(o, h, lo, c),
        "rogers_satchell": rz.rs_terms(o, h, lo, c),
    }
    eff = {k: np.var(np.log(c[1:] / c[:-1]) ** 2) / np.var(x) for k, x in eff.items()}
    ln2 = np.log(2)
    assert eff["parkinson"] == pytest.approx(32 * ln2**2 / (9 * zeta(3) - 16 * ln2**2), rel=0.03)
    assert eff["garman_klass"] == pytest.approx(7.4, rel=0.04)
    assert eff["parkinson"] < eff["rogers_satchell"] < eff["garman_klass"]


def test_drift_and_overnight():
    sd = np.sqrt(V)
    b = rz.simulate(100_000, 0.2, np.random.default_rng(2), mu=126 * sd, night=0.2)
    e = {k: np.nanmean(x) / V for k, x in rz.estimators(b, 21).items()}
    assert e["yang_zhang"] == pytest.approx(1.0, abs=0.01)
    assert e["rogers_satchell"] == pytest.approx(0.8, abs=0.01)
    assert e["overnight"] == pytest.approx(0.2, abs=0.005)
    assert e["close"] == pytest.approx(1.25, abs=0.02)
    assert e["parkinson"] > 0.85 and e["garman_klass"] > 0.82


def test_window_alignment():
    b = rz.simulate(30, 0.2, np.random.default_rng(3))
    est = rz.estimators(b, 5)
    assert np.isnan(est["parkinson"][3]) and np.isfinite(est["parkinson"][4])
    assert np.isnan(est["yang_zhang"][4]) and np.isfinite(est["yang_zhang"][5])
    r = np.log(b.close[1:6] / b.close[:5])
    assert est["close"][5] == pytest.approx(np.mean(r**2), rel=1e-12)
    assert rz.yz_weight(21) == pytest.approx(0.34 / (1.34 + 22 / 20))


def test_stale_opens():
    b = rz.simulate(10, 0.2, np.random.default_rng(4), night=0.2)
    b = b._replace(open=b.open.copy())
    b.open[3] = b.close[2]
    assert np.flatnonzero(rz.stale_opens(b)).tolist() == [3]
    assert rz.annualize(np.array([V]))[0] == pytest.approx(0.2)
