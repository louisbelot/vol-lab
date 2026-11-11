import json

import numpy as np
import pytest

from vollab import history

VIX = """DATE,OPEN,HIGH,LOW,CLOSE
01/02/1990,17.240000,17.240000,17.240000,17.240000
01/03/1990,18.190000,18.190000,18.190000,18.190000
01/05/1990,19.220000,19.220000,19.220000,19.220000
"""

SPX = """DATE,SPX
01/03/1990,358.760000
01/02/1990,359.690000
01/04/1990,355.670000
01/05/1990,0.000000
01/08/1990,
01/04/1990,355.670000
01/09/1990,349.620000
"""


def test_parse_ohlc_takes_close():
    s = history.parse_history(VIX)
    assert list(s.date.astype(str)) == ["1990-01-02", "1990-01-03", "1990-01-05"]
    assert s.close[1] == 18.19


def test_parse_sorts_and_drops_bad_rows():
    s = history.parse_history(SPX)
    assert list(s.date.astype(str)) == ["1990-01-02", "1990-01-03", "1990-01-04", "1990-01-09"]
    assert s.close.tolist() == [359.69, 358.76, 355.67, 349.62]


def test_align_keeps_common_dates():
    d, spx, vix = history.align(history.parse_history(SPX), history.parse_history(VIX))
    assert list(d.astype(str)) == ["1990-01-02", "1990-01-03"]
    assert spx.tolist() == [359.69, 358.76]
    assert vix.tolist() == [17.24, 18.19]


def test_fetch_caches(tmp_path):
    calls = []

    def get(url):
        calls.append(url)
        return VIX.encode()

    a = history.fetch_history("vix", cache_dir=tmp_path, get=get)
    b = history.fetch_history("VIX", cache_dir=tmp_path, get=get)
    assert calls == [history.HISTORY_URL.format(symbol="VIX")]
    assert (tmp_path / "VIX.csv").exists()
    np.testing.assert_array_equal(a.close, b.close)
    history.fetch_history("VIX", cache_dir=tmp_path, max_age=0.0, get=get)
    assert len(calls) == 2


def test_parse_rejects_bad_dates():
    with pytest.raises(ValueError):
        history.parse_history("DATE,CLOSE\n1990-01-02,17.2\n")


def chart(events):
    divs = {str(t): {"amount": a, "date": t} for t, a in events}
    return {"chart": {"result": [{"meta": {}, "events": {"dividends": divs}}]}}


KO = chart(
    [
        (1764599400, 0.51),
        (1757943000, 0.51),
        (1773408600, 0.53),
        (1781530200, 0.53),
        (1789479000, 0.53),
    ]
)


def test_parse_dividends_sorts_by_ex_date():
    p = history.parse_dividends(KO)
    assert list(p.date.astype(str)) == [
        "2025-09-15",
        "2025-12-01",
        "2026-03-13",
        "2026-06-15",
        "2026-09-15",
    ]
    assert list(p.amount) == [0.51, 0.51, 0.53, 0.53, 0.53]


def test_parse_dividends_without_events_is_empty():
    p = history.parse_dividends({"chart": {"result": [{"meta": {}}]}})
    assert len(p.date) == 0


def test_projection_repeats_last_years_calendar_at_the_latest_amount():
    p = history.parse_dividends(KO)
    ahead = history.project_dividends(p, np.datetime64("2026-11-11"), np.datetime64("2027-12-31"))
    assert list(ahead.date.astype(str)) == [
        "2026-11-30",
        "2027-03-12",
        "2027-06-14",
        "2027-09-14",
        "2027-11-29",
    ]
    assert np.all(ahead.amount == 0.53)


def test_projection_keeps_known_dates_inside_the_window():
    p = history.parse_dividends(KO)
    ahead = history.project_dividends(p, np.datetime64("2026-06-01"), np.datetime64("2026-12-01"))
    assert list(ahead.date.astype(str)) == ["2026-06-15", "2026-09-15", "2026-11-30"]
    assert list(ahead.amount) == [0.53, 0.53, 0.53]


def test_fetch_dividends_caches(tmp_path):
    calls = []

    def get(url):
        calls.append(url)
        return json.dumps(KO).encode()

    first = history.fetch_dividends("ko", tmp_path, get=get)
    second = history.fetch_dividends("KO", tmp_path, get=get)
    assert len(calls) == 1 and "KO" in calls[0] and "events=div" in calls[0]
    assert list(first.amount) == list(second.amount)
