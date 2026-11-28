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
    root, body = symbol[:-15], symbol[-15:]
    expiry = date(2000 + int(body[:2]), int(body[2:4]), int(body[4:6]))
    if body[6] not in "CP":
        raise ValueError(f"not an OCC option symbol: {symbol!r}")
    return root.strip(), expiry, body[6] == "C", int(body[7:]) / 1000.0


@dataclass(frozen=True, eq=False)
class Chain:
    symbol: str
    spot: float
    time: datetime
    expiry: np.ndarray
    is_call: np.ndarray
    strike: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    volume: np.ndarray
    open_interest: np.ndarray
    vendor_iv: np.ndarray
    root: np.ndarray | None = None
    close: float = float("nan")

    @property
    def mid(self) -> np.ndarray:
        return 0.5 * (self.bid + self.ask)

    @property
    def T(self) -> np.ndarray:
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


def session_close(d: date) -> np.datetime64:
    close = datetime(d.year, d.month, d.day, 16, tzinfo=NEW_YORK).astimezone(timezone.utc)
    return np.datetime64(close.replace(tzinfo=None), "s")


def parse_cboe(payload: dict) -> Chain:
    data = payload["data"]
    rows = data["options"]
    parsed = [parse_occ(r["option"]) for r in rows]
    expiry_of = {d: session_close(d) for d in {p[1] for p in parsed}}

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
        root=np.array([p[0] for p in parsed]),
        close=float(data.get("close") or "nan"),
    )


def load_snapshot(path: str | Path) -> Chain:
    return parse_cboe(json.loads(Path(path).read_text()))


def http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (vol-lab)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def snapshots(symbol: str, cache_dir: str | Path = "data/cboe") -> list[Path]:
    return sorted(Path(cache_dir).glob(f"{symbol.upper()}_*.json"))


def last_trade(path: Path) -> datetime:
    t = datetime.fromisoformat(json.loads(path.read_text())["data"]["last_trade_time"])
    return t.replace(second=0, tzinfo=NEW_YORK)


def close_pairs(a: str, b: str, cache_dir: str | Path = "data/cboe") -> list[tuple[Path, Path]]:
    closes = {}
    for p in snapshots(a, cache_dir):
        t = last_trade(p)
        if t.hour >= 16:
            closes[t.date()] = p
    out = []
    for q in snapshots(b, cache_dir):
        t = last_trade(q)
        if t.hour >= 16 and t.date() in closes:
            out.append((closes[t.date()], q))
    return out


def fetch_cboe(
    symbol: str,
    cache_dir: str | Path = "data/cboe",
    max_age: float = 900.0,
    get: Callable[[str], bytes] = http_get,
) -> Chain:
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
