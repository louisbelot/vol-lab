from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timezone

import numpy as np

from vollab import varswap
from vollab.chains import NEW_YORK, parse_occ
from vollab.iv import implied_vol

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
        return varswap.strip(self.K, self.Q, self.F, self.T, np.exp(-self.R * self.T))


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


def atm_vol(strip: Strip, T: float, R: float) -> float:
    F, _ = forward(strip, T, R)
    D = np.exp(-R * T)
    ok = (
        _quoted(strip.call_bid, strip.call_ask)
        & _quoted(strip.put_bid, strip.put_ask)
        & (strip.call_bid > 0.0)
        & (strip.put_bid > 0.0)
    )
    below = np.flatnonzero(ok & (strip.K <= F))
    above = np.flatnonzero(ok & (strip.K > F))
    if not len(below) or not len(above):
        raise ValueError("no two-sided strikes on both sides of the forward")
    vols = []
    for i in (below[-1], above[0]):
        call = implied_vol(0.5 * (strip.call_bid[i] + strip.call_ask[i]), D * F, strip.K[i], T, R)
        put = implied_vol(
            0.5 * (strip.put_bid[i] + strip.put_ask[i]), D * F, strip.K[i], T, R, kind="put"
        )
        both = np.array([call, put], dtype=float)
        if not np.isfinite(both).any():
            raise ValueError("no implied vol at the strikes around the forward")
        vols.append(np.nanmean(both))
    k = strip.K[[below[-1], above[0]]]
    return float(np.interp(F, k, vols))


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


def strips(payload: dict) -> dict[Expiry, Strip]:
    rows: dict[Expiry, dict[float, list[float]]] = {}
    for r in payload["data"]["options"]:
        root, day, is_call, K = parse_occ(r["option"])
        quotes = rows.setdefault(Expiry(root, day), {}).setdefault(K, [np.nan] * 4)
        j = 0 if is_call else 2
        quotes[j : j + 2] = [r["bid"], r["ask"]]
    out = {}
    for e, by_strike in rows.items():
        K = np.array(sorted(by_strike))
        q = np.array([by_strike[k] for k in K], dtype=float)
        out[e] = Strip(K, q[:, 0], q[:, 1], q[:, 2], q[:, 3])
    return out


def _by_settle(expiries):
    return sorted(expiries, key=lambda e: e.settle)


def weekly(expiries) -> list[Expiry]:
    standard = {e.day for e in expiries if e.root == "SPX"}
    last_in_week: dict[tuple[int, int], date] = {}
    for e in expiries:
        if e.root == "SPXW":
            week = e.day.isocalendar()[:2]
            last_in_week[week] = max(last_in_week.get(week, e.day), e.day)
    fridays = set(last_in_week.values()) - standard
    return _by_settle(
        e for e in expiries if e.root == "SPX" or (e.root == "SPXW" and e.day in fridays)
    )


def monthly(expiries) -> list[Expiry]:
    return _by_settle(e for e in expiries if e.root == "SPX")


def quarterly(expiries) -> list[Expiry]:
    return _by_settle(e for e in expiries if e.root == "SPX" and e.day.month % 3 == 0)


INDICES = {
    "VIX9D": (9, weekly),
    "VIX": (30, weekly),
    "VIX3M": (93, weekly),
    "VIX6M": (184, monthly),
    "VIX1Y": (365, quarterly),
}


def bracket(expiries: list[Expiry], now: datetime, days: int) -> tuple[Expiry, Expiry]:
    live = [e for e in expiries if e.minutes(now) > 0]
    near = [e for e in live if (e.day - now.astimezone(NEW_YORK).date()).days <= days]
    i = live.index(near[-1]) if near else 0
    if i + 1 >= len(live):
        raise ValueError(f"no expiry after the near term for a {days} day index")
    return live[i], live[i + 1]


@dataclass(frozen=True, eq=False)
class VolIndex:
    value: float
    near: Term
    next: Term
    expiries: tuple[Expiry, Expiry]


def _term_at(strips, e, now, rate):
    n = e.minutes(now)
    return term(strips[e], n, float(rate(n / MINUTES_PER_YEAR)))


def vol_index(
    strips: dict[Expiry, Strip],
    now: datetime,
    rate: Callable[[float], float],
    name: str = "VIX",
) -> VolIndex:
    days, universe = INDICES[name]
    e1, e2 = bracket(universe(list(strips)), now, days)
    near, nxt = _term_at(strips, e1, now, rate), _term_at(strips, e2, now, rate)
    return VolIndex(constant_maturity(near, nxt, days * 1440), near, nxt, (e1, e2))


def atm_term(
    strips: dict[Expiry, Strip],
    now: datetime,
    rate: Callable[[float], float],
    roots: set[str],
    max_days: float = np.inf,
) -> tuple[list[Expiry], np.ndarray, np.ndarray]:
    picked, T, vol = [], [], []
    for e in _by_settle(e for e in strips if e.root in roots):
        n = e.minutes(now)
        if n < 1440 or n > max_days * 1440:
            continue
        t = n / MINUTES_PER_YEAR
        try:
            v = atm_vol(strips[e], t, float(rate(t)))
        except ValueError:
            continue
        picked.append(e)
        T.append(t)
        vol.append(v)
    return picked, np.array(T), np.array(vol)


def total_variance(
    strips: dict[Expiry, Strip],
    now: datetime,
    rate: Callable[[float], float],
    universe: Callable[[list[Expiry]], list[Expiry]] = weekly,
) -> tuple[np.ndarray, np.ndarray]:
    minutes, W = [], []
    for e in universe(list(strips)):
        if e.minutes(now) <= 0:
            continue
        try:
            t = _term_at(strips, e, now, rate)
        except ValueError:
            continue
        minutes.append(t.minutes)
        W.append(t.T * t.variance)
    return np.array(minutes), np.array(W)
