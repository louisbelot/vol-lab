from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timezone

import numpy as np

from vollab.chains import NEW_YORK

MINUTES_PER_YEAR = 365 * 1440
AM_SETTLE = time(9, 30)
PM_SETTLE = time(16, 0)
AM_ROOTS = frozenset({"SPX", "VIX", "VIXW"})


@dataclass(frozen=True, eq=False)
class Strip:
    K: np.ndarray
    call_bid: np.ndarray
    call_ask: np.ndarray
    put_bid: np.ndarray
    put_ask: np.ndarray

    def __post_init__(self):
        order = np.argsort(self.K)
        for name in ("K", "call_bid", "call_ask", "put_bid", "put_ask"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=float)[order])
        if np.any(np.diff(self.K) <= 0.0):
            raise ValueError("strikes must be distinct")


@dataclass(frozen=True, eq=False)
class Term:
    minutes: int
    R: float
    F: float
    K0: float
    K: np.ndarray
    Q: np.ndarray
    is_put: np.ndarray

    @property
    def T(self) -> float:
        return self.minutes / MINUTES_PER_YEAR

    @property
    def dK(self) -> np.ndarray:
        return np.gradient(self.K)

    @property
    def contributions(self) -> np.ndarray:
        return self.dK / self.K**2 * np.exp(self.R * self.T) * self.Q

    @property
    def variance(self) -> float:
        return (2.0 * self.contributions.sum() - (self.F / self.K0 - 1.0) ** 2) / self.T


def _quoted(bid, ask):
    return np.isfinite(bid) & np.isfinite(ask) & (bid <= ask)


def forward(strip: Strip, T: float, R: float) -> tuple[float, float]:
    c = 0.5 * (strip.call_bid + strip.call_ask)
    p = 0.5 * (strip.put_bid + strip.put_ask)
    ok = _quoted(strip.call_bid, strip.call_ask) & _quoted(strip.put_bid, strip.put_ask)
    if not ok.any():
        raise ValueError("no strike has both a call and a put quote")
    i = np.argmin(np.where(ok, np.abs(c - p), np.inf))
    F = strip.K[i] + np.exp(R * T) * (c[i] - p[i])
    j = np.searchsorted(strip.K, F, side="right") - 1
    if j < 0 or not ok[j]:
        raise ValueError("no two-sided quotes at K0")
    return float(F), float(strip.K[j])


def _walk(bid, ask, order):
    picked, zeros = [], 0
    for i in order:
        if not _quoted(bid[i], ask[i]):
            continue
        if bid[i] == 0.0 or ask[i] == 0.0:
            zeros += 1
            if zeros == 2:
                break
        else:
            zeros = 0
            picked.append(i)
    return picked


def term(strip: Strip, minutes: int, R: float) -> Term:
    T = minutes / MINUTES_PER_YEAR
    F, K0 = forward(strip, T, R)
    k0 = int(np.searchsorted(strip.K, K0))
    puts = _walk(strip.put_bid, strip.put_ask, range(k0 - 1, -1, -1))
    calls = _walk(strip.call_bid, strip.call_ask, range(k0 + 1, len(strip.K)))
    if not puts or not calls:
        raise ValueError("no out-of-the-money puts or calls survive strike selection")

    idx = np.array(puts[::-1] + [k0] + calls)
    mid_put = 0.5 * (strip.put_bid + strip.put_ask)
    mid_call = 0.5 * (strip.call_bid + strip.call_ask)
    Q = np.where(idx < k0, mid_put[idx], mid_call[idx])
    Q[len(puts)] = 0.5 * (mid_put[k0] + mid_call[k0])
    return Term(minutes, R, F, K0, strip.K[idx], Q, idx < k0)


def constant_maturity(near: Term, nxt: Term, minutes: int) -> float:
    w = (nxt.minutes - minutes) / (nxt.minutes - near.minutes)
    total = near.T * near.variance * w + nxt.T * nxt.variance * (1.0 - w)
    return 100.0 * float(np.sqrt(total * MINUTES_PER_YEAR / minutes))


@dataclass(frozen=True)
class Expiry:
    root: str
    day: date

    @property
    def settle(self) -> datetime:
        at = AM_SETTLE if self.root in AM_ROOTS else PM_SETTLE
        return datetime.combine(self.day, at, tzinfo=NEW_YORK)

    def minutes(self, now: datetime) -> int:
        return int((self.settle.astimezone(timezone.utc) - now).total_seconds() // 60)
