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
