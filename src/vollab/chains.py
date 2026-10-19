"""Option chains from CBOE's free delayed-quote feed, with a local snapshot cache.

The feed (about 15 minutes delayed, no key needed) returns every listed option
for an underlying as JSON. Each download is saved under the quote timestamp, so
the cache doubles as a history of snapshots for later work.
"""

from __future__ import annotations

import json
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

CBOE_URL = "https://cdn-api.cboe.com/api/global/delayed_quotes/options/{symbol}.json"
NEW_YORK = ZoneInfo("America/New_York")
SECONDS_PER_YEAR = 365.0 * 24 * 3600


def parse_occ(symbol: str) -> tuple[str, date, bool, float]:
    """Split an OCC option symbol like SPY261120C00700000 into (root, expiry, is_call, strike)."""
    root, body = symbol[:-15], symbol[-15:]
    expiry = date(2000 + int(body[:2]), int(body[2:4]), int(body[4:6]))
    if body[6] not in "CP":
        raise ValueError(f"not an OCC option symbol: {symbol!r}")
    return root.strip(), expiry, body[6] == "C", int(body[7:]) / 1000.0


@dataclass(frozen=True, eq=False)
class Chain:
    """One snapshot of an option chain. Array fields are aligned, one entry per option."""

    symbol: str
    spot: float
    time: datetime  # quote time, UTC
    expiry: np.ndarray  # expiry instant as datetime64[s], UTC
    is_call: np.ndarray
    strike: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    volume: np.ndarray
    open_interest: np.ndarray
    vendor_iv: np.ndarray  # CBOE's own implied vol, kept only for comparison

    @property
    def mid(self) -> np.ndarray:
        return 0.5 * (self.bid + self.ask)

    @property
    def T(self) -> np.ndarray:
        """Year fraction (ACT/365, calendar time) from the quote time to expiry."""
        now = np.datetime64(self.time.replace(tzinfo=None), "s")
        return (self.expiry - now).astype(float) / SECONDS_PER_YEAR

    def expiries(self) -> np.ndarray:
        return np.unique(self.expiry)

    def select(self, mask: np.ndarray) -> Chain:
        arrays = {
            f.name: getattr(self, f.name)[mask]
            for f in fields(self)
            if isinstance(getattr(self, f.name), np.ndarray)
        }
        return replace(self, **arrays)

    def __len__(self) -> int:
        return len(self.strike)


def _expiry_instant(d: date) -> np.datetime64:
    # Equity and ETF options stop trading at 16:00 New York time on expiry day.
    close = datetime(d.year, d.month, d.day, 16, tzinfo=NEW_YORK).astimezone(timezone.utc)
    return np.datetime64(close.replace(tzinfo=None), "s")


def parse_cboe(payload: dict) -> Chain:
    data = payload["data"]
    rows = data["options"]
    parsed = [parse_occ(r["option"]) for r in rows]
    expiry_of = {d: _expiry_instant(d) for d in {p[1] for p in parsed}}

    def col(name):
        return np.array([r[name] for r in rows], dtype=float)

    stamp = datetime.strptime(payload["timestamp"], "%Y-%m-%d %H:%M:%S")
    return Chain(
        symbol=data["symbol"],
        spot=float(data["current_price"]),
        time=stamp.replace(tzinfo=timezone.utc),
        expiry=np.array([expiry_of[p[1]] for p in parsed], dtype="datetime64[s]"),
        is_call=np.array([p[2] for p in parsed]),
        strike=np.array([p[3] for p in parsed]),
        bid=col("bid"),
        ask=col("ask"),
        volume=col("volume"),
        open_interest=col("open_interest"),
        vendor_iv=col("iv"),
    )


def load_snapshot(path: str | Path) -> Chain:
    return parse_cboe(json.loads(Path(path).read_text()))


def _http_get(url: str) -> bytes:
    # The CDN rejects urllib's default user agent.
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (vol-lab)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def snapshots(symbol: str, cache_dir: str | Path = "data/cboe") -> list[Path]:
    """Cached snapshot files for a symbol, oldest first."""
    return sorted(Path(cache_dir).glob(f"{symbol.upper()}_*.json"))


def fetch_cboe(
    symbol: str,
    cache_dir: str | Path = "data/cboe",
    max_age: float = 900.0,
    get: Callable[[str], bytes] = _http_get,
) -> Chain:
    """Latest chain for ``symbol``, downloading only if the newest snapshot is older
    than ``max_age`` seconds (by file time)."""
    symbol = symbol.upper()
    cached = snapshots(symbol, cache_dir)
    if cached and time.time() - cached[-1].stat().st_mtime < max_age:
        return load_snapshot(cached[-1])

    raw = get(CBOE_URL.format(symbol=symbol))
    payload = json.loads(raw)
    stamp = payload["timestamp"].replace("-", "").replace(":", "").replace(" ", "T")
    path = Path(cache_dir) / f"{symbol}_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return parse_cboe(payload)
