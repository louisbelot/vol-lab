from __future__ import annotations

import csv
import io
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np

from vollab.chains import http_get
from vollab.iv import implied_vol
from vollab.vix import MINUTES_PER_YEAR, Expiry, Strip, Term, forward

SETTLEMENT_URL = "https://www.cboe.com/us/futures/market_statistics/settlement/csv?dt={day}"


def parse_settlements(text: str) -> dict[date, float]:
    out = {}
    for row in csv.DictReader(io.StringIO(text)):
        if row["Product"] == "VX" and row["Symbol"].startswith("VX/"):
            out[date.fromisoformat(row["Expiration Date"])] = float(row["Price"])
    return out


def settlements(
    day: date,
    cache_dir: str | Path = "data/cboe",
    get: Callable[[str], bytes] = http_get,
) -> dict[date, float]:
    path = Path(cache_dir) / f"VX_settle_{day.isoformat()}.csv"
    if path.exists():
        return parse_settlements(path.read_text())
    raw = get(SETTLEMENT_URL.format(day=day.isoformat()))
    out = parse_settlements(raw.decode())
    if not out:
        raise LookupError(f"no VX settlements published for {day}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return out


@dataclass(frozen=True, eq=False)
class Smile:
    expiry: Expiry
    T: float
    r: float
    F: float
    K: np.ndarray
    is_put: np.ndarray
    bid: np.ndarray
    mid: np.ndarray
    ask: np.ndarray


def smile(strip: Strip, expiry: Expiry, now: datetime, r: float) -> Smile:
    T = expiry.minutes(now) / MINUTES_PER_YEAR
    F, _ = forward(strip, T, r)
    is_put = strip.K < F
    bid = np.where(is_put, strip.put_bid, strip.call_bid)
    ask = np.where(is_put, strip.put_ask, strip.call_ask)
    keep = np.isfinite(bid) & np.isfinite(ask) & (bid > 0.0) & (ask > bid)
    K, is_put, bid, ask = strip.K[keep], is_put[keep], bid[keep], ask[keep]

    def iv(px):
        return np.where(
            is_put,
            implied_vol(px, F, K, T, r, r, "put"),
            implied_vol(px, F, K, T, r, r, "call"),
        )

    mid = iv(0.5 * (bid + ask))
    ok = np.isfinite(mid)
    return Smile(expiry, T, r, F, K[ok], is_put[ok], iv(bid)[ok], mid[ok], iv(ask)[ok])


def _moment(t: Term, Q: np.ndarray) -> float:
    return float(2.0 * np.exp(t.R * t.T) * np.sum(t.dK * Q) + t.F**2 - (t.F - t.K0) ** 2)


def second_moment(t: Term) -> float:
    return _moment(t, t.Q)


def second_moment_band(strip: Strip, t: Term) -> tuple[float, float]:
    i = np.searchsorted(strip.K, t.K)
    at_k0 = t.K == t.K0

    def side(put, call):
        Q = np.where(t.is_put, put[i], call[i])
        Q[at_k0] = 0.5 * (put[i][at_k0] + call[i][at_k0])
        return _moment(t, Q)

    return side(strip.put_bid, strip.call_bid), side(strip.put_ask, strip.call_ask)


def vol_of_vol(t: Term) -> float:
    return float(np.sqrt(np.log(second_moment(t) / t.F**2) / t.T))


def forward_vix2(minutes: np.ndarray, W: np.ndarray, start: int, days: int = 30) -> float:
    end = start + days * 1440
    if end > minutes[-1]:
        raise ValueError("the SPX strips stop before the end of the forward window")
    w0, w1 = np.interp([start, end], np.r_[0, minutes], np.r_[0.0, W])
    return float(1e4 * (w1 - w0) * MINUTES_PER_YEAR / (days * 1440))
