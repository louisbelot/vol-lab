from __future__ import annotations

import csv
import io
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np

from vollab.chains import http_get

HISTORY_URL = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/{symbol}_History.csv"


class Series(NamedTuple):
    date: np.ndarray
    close: np.ndarray


def parse_history(text: str) -> Series:
    rows = [r for r in csv.reader(io.StringIO(text)) if r]
    header = [h.strip().upper() for h in rows[0]]
    j = header.index("CLOSE") if "CLOSE" in header else len(header) - 1
    days, px = [], []
    for r in rows[1:]:
        if not r[j].strip():
            continue
        days.append(datetime.strptime(r[0].strip(), "%m/%d/%Y").date())
        px.append(float(r[j]))
    d = np.array(days, dtype="datetime64[D]")
    px = np.array(px)
    order = np.argsort(d, kind="stable")
    d, px = d[order], px[order]
    keep = (px > 0.0) & np.r_[True, d[1:] != d[:-1]]
    return Series(d[keep], px[keep])


def fetch_history(
    symbol: str,
    cache_dir: str | Path = "data/cboe/history",
    max_age: float = 12 * 3600.0,
    get: Callable[[str], bytes] = http_get,
) -> Series:
    symbol = symbol.upper()
    path = Path(cache_dir) / f"{symbol}.csv"
    if path.exists() and time.time() - path.stat().st_mtime < max_age:
        return parse_history(path.read_text())
    raw = get(HISTORY_URL.format(symbol=symbol))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return parse_history(raw.decode())


def align(*series: Series) -> tuple[np.ndarray, ...]:
    common = series[0].date
    for s in series[1:]:
        common = np.intersect1d(common, s.date)
    return (common, *(s.close[np.searchsorted(s.date, common)] for s in series))
