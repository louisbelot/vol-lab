from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from vollab.chains import http_get

YAHOO_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    "?period1={start}&period2={end}&interval=1d"
)
LN2 = np.log(2.0)


class Bars(NamedTuple):
    date: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray

    def since(self, day: str) -> Bars:
        return Bars(*(x[self.date >= np.datetime64(day)] for x in self))


def parse_yahoo(payload: dict) -> Bars:
    r = payload["chart"]["result"][0]
    t = np.asarray(r["timestamp"], dtype=np.int64)
    q = r["indicators"]["quote"][0]
    o, h, lo, c = (
        np.array([np.nan if x is None else x for x in q[k]], dtype=float)
        for k in ("open", "high", "low", "close")
    )
    keep = np.isfinite(o) & np.isfinite(h) & np.isfinite(lo) & np.isfinite(c) & (lo > 0.0)
    meta = r["meta"]
    regular = meta.get("currentTradingPeriod", {}).get("regular")
    if regular and meta.get("regularMarketTime", 0) < regular["end"]:
        keep &= t < regular["start"]
    d = t[keep].astype("datetime64[s]").astype("datetime64[D]")
    o, h, lo, c = o[keep], h[keep], lo[keep], c[keep]
    h = np.maximum(h, np.maximum(o, c))
    lo = np.minimum(lo, np.minimum(o, c))
    first = np.r_[True, d[1:] != d[:-1]]
    return Bars(d[first], o[first], h[first], lo[first], c[first])


def fetch_bars(
    symbol: str = "^GSPC",
    start: str = "1990-01-01",
    cache_dir: str | Path = "data/yahoo",
    max_age: float = 12 * 3600.0,
    get: Callable[[str], bytes] = http_get,
) -> Bars:
    path = Path(cache_dir) / f"{symbol.lstrip('^')}.json"
    if path.exists() and time.time() - path.stat().st_mtime < max_age:
        return parse_yahoo(json.loads(path.read_text()))
    t0 = int(np.datetime64(start, "s").astype(np.int64))
    url = YAHOO_URL.format(symbol=quote(symbol), start=t0, end=int(time.time()))
    raw = get(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return parse_yahoo(json.loads(raw))


def _rolling(x: np.ndarray, n: int, f) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1 :] = f(sliding_window_view(x, n), axis=1)
    return out


def _lag(x: np.ndarray) -> np.ndarray:
    return np.r_[np.nan, x[:-1]]


def rs_terms(o, h, lo, c) -> np.ndarray:
    return np.log(h / c) * np.log(h / o) + np.log(lo / c) * np.log(lo / o)


def gk_terms(o, h, lo, c) -> np.ndarray:
    return 0.5 * np.log(h / lo) ** 2 - (2.0 * LN2 - 1.0) * np.log(c / o) ** 2


def parkinson_terms(h, lo) -> np.ndarray:
    return np.log(h / lo) ** 2 / (4.0 * LN2)


def close_to_close(c: np.ndarray, n: int, demean: bool = False) -> np.ndarray:
    r = np.log(c / _lag(c))
    if demean:
        return _rolling(r, n, lambda w, axis: np.var(w, axis=axis, ddof=1))
    return _rolling(r * r, n, np.mean)


def overnight(o: np.ndarray, c: np.ndarray, n: int) -> np.ndarray:
    return _rolling(np.log(o / _lag(c)) ** 2, n, np.mean)


def parkinson(h: np.ndarray, lo: np.ndarray, n: int) -> np.ndarray:
    return _rolling(parkinson_terms(h, lo), n, np.mean)


def garman_klass(o, h, lo, c, n: int) -> np.ndarray:
    return _rolling(gk_terms(o, h, lo, c), n, np.mean)


def rogers_satchell(o, h, lo, c, n: int) -> np.ndarray:
    return _rolling(rs_terms(o, h, lo, c), n, np.mean)


def yz_weight(n: int) -> float:
    return 0.34 / (1.34 + (n + 1) / (n - 1))


def yang_zhang(o, h, lo, c, n: int) -> np.ndarray:
    def var(x):
        return _rolling(x, n, lambda w, axis: np.var(w, axis=axis, ddof=1))

    k = yz_weight(n)
    return (
        var(np.log(o / _lag(c)))
        + k * var(np.log(c / o))
        + (1.0 - k) * rogers_satchell(o, h, lo, c, n)
    )


def estimators(b: Bars, n: int) -> dict[str, np.ndarray]:
    o, h, lo, c = b.open, b.high, b.low, b.close
    return {
        "close": close_to_close(c, n),
        "parkinson": parkinson(h, lo, n),
        "garman_klass": garman_klass(o, h, lo, c, n),
        "rogers_satchell": rogers_satchell(o, h, lo, c, n),
        "yang_zhang": yang_zhang(o, h, lo, c, n),
        "overnight": overnight(o, c, n),
    }


def annualize(var: np.ndarray, days: float = 252.0) -> np.ndarray:
    return np.sqrt(days * var)


def stale_opens(b: Bars, tol: float = 1e-6) -> np.ndarray:
    return np.r_[False, np.abs(b.open[1:] / b.close[:-1] - 1.0) < tol]


def simulate(
    days: int,
    sigma: float,
    rng: np.random.Generator,
    mu: float = 0.0,
    night: float = 0.0,
    steps: int = 78,
    S0: float = 100.0,
) -> Bars:
    v = sigma * sigma / 252.0
    s2 = (1.0 - night) * v / steps
    dx = np.empty((days, steps + 1))
    dx[:, 0] = np.sqrt(night * v) * rng.standard_normal(days)
    dx[:, 1:] = mu / 252.0 / steps + np.sqrt(s2) * rng.standard_normal((days, steps))
    x = np.log(S0) + np.cumsum(dx.ravel()).reshape(days, steps + 1)
    a, b = x[:, :-1], x[:, 1:]
    jump = (b - a) ** 2
    hi = 0.5 * (a + b + np.sqrt(jump - 2.0 * s2 * np.log1p(-rng.random(a.shape))))
    lo = 0.5 * (a + b - np.sqrt(jump - 2.0 * s2 * np.log1p(-rng.random(a.shape))))
    d = np.arange(days).astype("datetime64[D]")
    return Bars(d, *np.exp([x[:, 0], hi.max(axis=1), lo.min(axis=1), x[:, -1]]))
