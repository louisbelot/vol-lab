import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from vollab import chains

SAMPLE = Path(__file__).parent / "data" / "spy_sample.json"


def test_parse_occ():
    assert chains.parse_occ("SPY261120C00700000") == ("SPY", date(2026, 11, 20), True, 700.0)
    assert chains.parse_occ("SPXW270115P04012500") == ("SPXW", date(2027, 1, 15), False, 4012.5)
    with pytest.raises(ValueError):
        chains.parse_occ("SPY261120X00700000")


def test_session_close_follows_new_york_dst():
    assert chains.session_close(date(2026, 10, 30)) == np.datetime64("2026-10-30T20:00:00")
    assert chains.session_close(date(2026, 11, 20)) == np.datetime64("2026-11-20T21:00:00")


def test_load_sample():
    c = chains.load_snapshot(SAMPLE)
    assert c.symbol == "SPY"
    assert c.spot == 766.87
    assert c.close == 766.48
    assert c.time == datetime(2026, 10, 19, 20, 37, 40, tzinfo=timezone.utc)
    assert len(c) == 32
    assert c.is_call.sum() == 16
    assert len(c.expiries()) == 2
    nov = c.expiry == c.expiries()[0]
    seconds = (32 * 24 * 3600) + (21 * 3600) - (20 * 3600 + 37 * 60 + 40)
    np.testing.assert_allclose(c.T[nov], seconds / chains.SECONDS_PER_YEAR)
    assert np.all(c.ask >= c.bid)


def test_select_keeps_fields_aligned():
    c = chains.load_snapshot(SAMPLE)
    puts = c.select(~c.is_call)
    assert len(puts) == 16 and not puts.is_call.any()
    i = np.flatnonzero(~c.is_call)
    np.testing.assert_array_equal(puts.strike, c.strike[i])
    np.testing.assert_array_equal(puts.vendor_iv, c.vendor_iv[i])
    assert puts.spot == c.spot
    assert np.all(puts.root == "SPY")


def test_root_separates_adjusted_contracts():
    payload = json.loads(SAMPLE.read_text())
    row = dict(payload["data"]["options"][0], option="B1SPY261120C00700000")
    payload["data"]["options"].append(row)
    c = chains.parse_cboe(payload)
    assert c.root[-1] == "B1SPY"
    assert (c.root == "SPY").sum() == 32


def test_fetch_writes_and_reuses_cache(tmp_path):
    raw = SAMPLE.read_bytes()
    calls = []

    def fake_get(url):
        calls.append(url)
        return raw

    c = chains.fetch_cboe("spy", cache_dir=tmp_path, get=fake_get)
    assert calls == [chains.CBOE_URL.format(symbol="SPY")]
    assert [p.name for p in chains.snapshots("SPY", tmp_path)] == ["SPY_20261019T203740.json"]
    assert len(c) == 32

    def offline(url):
        raise AssertionError("should have used the cache")

    assert len(chains.fetch_cboe("SPY", cache_dir=tmp_path, get=offline)) == 32
    chains.fetch_cboe("SPY", cache_dir=tmp_path, max_age=0, get=fake_get)
    assert len(calls) == 2


def test_close_pairs_match_sessions_and_skip_intraday(tmp_path):
    def snap(name, t):
        (tmp_path / f"{name}.json").write_text(json.dumps({"data": {"last_trade_time": t}}))

    snap("_SPX_a", "2026-11-06T16:14:59")
    snap("_SPX_b", "2026-11-13T13:58:33")
    snap("_SPX_c", "2026-11-13T16:14:59")
    snap("_SPX_d", "2026-11-17T16:14:59")
    snap("_VIX_a", "2026-11-06T16:15:01")
    snap("_VIX_b", "2026-11-13T16:15:01")
    pairs = chains.close_pairs("_SPX", "_VIX", tmp_path)
    assert [(a.stem, b.stem) for a, b in pairs] == [("_SPX_a", "_VIX_a"), ("_SPX_c", "_VIX_b")]
    assert chains.last_trade(pairs[1][0]).tzinfo is chains.NEW_YORK
