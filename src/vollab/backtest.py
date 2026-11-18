from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, time, timedelta, timezone
from typing import NamedTuple

import numpy as np

from vollab import bs, iv, surface
from vollab.chains import NEW_YORK, SECONDS_PER_YEAR, Chain, session_close

MULT = 100.0
OPEN = time(9, 30)
COMPONENTS = ("delta", "gamma", "theta", "vega", "residual", "financing", "cost")

Key = tuple[np.datetime64, bool, float]


class Order(NamedTuple):
    expiry: np.datetime64
    is_call: bool
    K: float
    qty: float

    @property
    def key(self) -> Key:
        return (self.expiry, self.is_call, self.K)


class Event(NamedTuple):
    time: np.datetime64
    spot: float
    chain: Chain | None = None


class Fill(NamedTuple):
    time: np.datetime64
    key: Key
    qty: float
    px: float
    mid: float


class Result(NamedTuple):
    time: np.ndarray
    spot: np.ndarray
    equity: np.ndarray
    shares: np.ndarray
    pnl: dict[str, np.ndarray]
    fills: list[Fill]

    @property
    def total(self) -> float:
        return float(self.equity[-1])

    def attribution(self) -> dict[str, float]:
        return {k: float(v.sum()) for k, v in self.pnl.items()}


def years(dt: np.timedelta64) -> float:
    return float(dt / np.timedelta64(1, "s")) / SECONDS_PER_YEAR


def utc(chain: Chain) -> np.datetime64:
    return np.datetime64(chain.time.replace(tzinfo=None), "s")


def close_events(days: np.ndarray, px: np.ndarray) -> list[Event]:
    return [Event(session_close(d.item()), float(s)) for d, s in zip(days, px, strict=True)]


def quote_events(snaps: Iterable[Chain], root: str | None = None) -> list[Event]:
    out = []
    for c in snaps:
        if root is not None and c.root is not None:
            c = c.select(c.root == root)
        t = utc(c)
        after = t >= session_close(session_day(t)) and c.close > 0.0
        out.append(Event(t, c.close if after else float(c.spot), c))
    return out


def timeline(*streams: Iterable[Event]) -> list[Event]:
    return sorted((e for s in streams for e in s), key=lambda e: (e.time, e.chain is not None))


def session_day(t: np.datetime64) -> date:
    ny = t.item().replace(tzinfo=timezone.utc).astimezone(NEW_YORK)
    d = ny.date() - timedelta(days=ny.time() < OPEN)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def last_per_session(events: list[Event]) -> list[Event]:
    by_day: dict[date, Event] = {}
    for e in events:
        day = session_day(e.time)
        if day not in by_day or e.time > by_day[day].time:
            by_day[day] = e
    return sorted(by_day.values(), key=lambda e: e.time)


def kind(is_call: bool) -> str:
    return "call" if is_call else "put"


def payoff(key: Key, S: float) -> float:
    return max(S - key[2], 0.0) if key[1] else max(key[2] - S, 0.0)


class Market:
    def __init__(self, event: Event, r: float):
        c = event.chain
        self.time, self.spot, self.chain, self.r = event.time, event.spot, c, r
        ok = (c.ask > 0.0) & (c.bid >= 0.0) & (c.ask >= c.bid)
        self._quotes = {
            (e, bool(call), float(K)): (float(b), float(a))
            for e, call, K, b, a in zip(
                c.expiry[ok], c.is_call[ok], c.strike[ok], c.bid[ok], c.ask[ok], strict=True
            )
        }
        self._ok = ok
        self._carry: dict[np.datetime64, float] = {}

    def tau(self, expiry: np.datetime64) -> float:
        return years(expiry - self.time)

    def quote(self, key: Key) -> tuple[float, float] | None:
        return self._quotes.get(key)

    def mid(self, key: Key) -> float | None:
        q = self._quotes.get(key)
        return None if q is None else 0.5 * (q[0] + q[1])

    def expiries(self) -> np.ndarray:
        e = np.unique(self.chain.expiry[self._ok])
        return e[e > self.time]

    def _pairs(self, expiry: np.datetime64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = self.chain
        m = self._ok & (c.expiry == expiry) & (c.bid > 0.0)
        calls, puts = m & c.is_call, m & ~c.is_call
        K, i, j = np.intersect1d(c.strike[calls], c.strike[puts], return_indices=True)
        return K, c.mid[calls][i], c.mid[puts][j]

    def carry(self, expiry: np.datetime64) -> float:
        if expiry not in self._carry:
            tau = self.tau(expiry)
            K, cm, pm = self._pairs(expiry)
            if len(K):
                F = surface.parity_forward(K, cm, pm, np.exp(-self.r * tau))
                self._carry[expiry] = float(np.log(F / self.spot) / tau)
            else:
                self._carry[expiry] = self.r
        return self._carry[expiry]

    def forward(self, expiry: np.datetime64) -> float:
        return self.spot * np.exp(self.carry(expiry) * self.tau(expiry))

    def vol(self, key: Key, px: float) -> float:
        tau = self.tau(key[0])
        q = self.r - self.carry(key[0])
        s = float(iv.implied_vol(px, self.spot, key[2], tau, self.r, q, kind(key[1])))
        return s if np.isfinite(s) and s > 0.0 else np.nan

    def nearest_expiry(self, days: float, min_days: float = 1.0) -> np.datetime64:
        e = self.expiries()
        d = np.array([self.tau(x) * 365.0 for x in e])
        e, d = e[d >= min_days], d[d >= min_days]
        return e[np.argmin(np.abs(d - days))]

    def atm(self, expiry: np.datetime64) -> float:
        K, _, _ = self._pairs(expiry)
        return float(K[np.argmin(np.abs(K - self.forward(expiry)))])

    def delta_strike(self, expiry: np.datetime64, delta: float, is_call: bool) -> float:
        c = self.chain
        m = self._ok & (c.expiry == expiry) & (c.is_call == is_call) & (c.bid > 0.0)
        K, px = c.strike[m], c.mid[m]
        tau, q = self.tau(expiry), self.r - self.carry(expiry)
        sigma = iv.implied_vol(px, self.spot, K, tau, self.r, q, kind(is_call))
        d = bs.greeks(self.spot, K, tau, self.r, sigma, q, kind(is_call)).delta
        d = np.where(np.isfinite(d), d, np.inf)
        return float(K[np.argmin(np.abs(d - delta))])


Strategy = Callable[[Market, dict[Key, float]], list[Order]]
Picker = Callable[[Market], list[Order]]


@dataclass
class Leg:
    qty: float
    sigma: float
    b: float
    value: float


def _greeks(key: Key, leg: Leg, S: float, t: np.datetime64, r: float) -> bs.Greeks:
    return bs.greeks(S, key[2], years(key[0] - t), r, leg.sigma, r - leg.b, kind(key[1]))


def _model(key: Key, leg: Leg, S: float, t: np.datetime64, r: float) -> float:
    tau = years(key[0] - t)
    return float(bs.price(S, key[2], tau, r, leg.sigma, r - leg.b, kind(key[1])))


def run(
    events: list[Event],
    strategy: Strategy,
    r: float = 0.0,
    fill: float = 1.0,
    stock_cost: float = 0.0,
    hedge: bool = True,
    liquidate: bool = True,
) -> Result:
    cash, h = 0.0, 0.0
    legs: dict[Key, Leg] = {}
    fills: list[Fill] = []
    rows = {k: np.zeros(len(events)) for k in COMPONENTS}
    equity, shares = np.zeros(len(events)), np.zeros(len(events))
    prev: Event | None = None

    for n, ev in enumerate(events):
        mkt = Market(ev, r) if ev.chain is not None else None
        last = n == len(events) - 1

        if prev is not None:
            dt = years(ev.time - prev.time)
            dS = ev.spot - prev.spot
            interest = cash * np.expm1(r * dt)
            cash += interest
            rows["financing"][n] = interest
            rows["delta"][n] = h * dS
            for key, leg in legs.items():
                g = _greeks(key, leg, prev.spot, prev.time, r)
                sigma = leg.sigma
                if ev.time >= key[0]:
                    value = payoff(key, ev.spot)
                elif mkt is not None and (mid := mkt.mid(key)) is not None:
                    value = mid
                    leg.b = mkt.carry(key[0])
                    s = mkt.vol(key, mid)
                    sigma = s if np.isfinite(s) else sigma
                else:
                    value = _model(key, leg, ev.spot, ev.time, r)
                w = leg.qty * MULT
                parts = (
                    g.delta * dS,
                    0.5 * g.gamma * dS * dS,
                    g.theta * dt,
                    g.vega * (sigma - leg.sigma),
                )
                for name, x in zip(("delta", "gamma", "theta", "vega"), parts, strict=True):
                    rows[name][n] += w * x
                rows["residual"][n] += w * (value - leg.value - sum(parts))
                leg.value, leg.sigma = value, sigma

        for key in [k for k in legs if ev.time >= k[0]]:
            cash += legs.pop(key).qty * MULT * payoff(key, ev.spot)

        if mkt is not None:
            if liquidate and last:
                orders = [Order(*k, -leg.qty) for k, leg in legs.items() if mkt.quote(k)]
            else:
                orders = list(strategy(mkt, {k: leg.qty for k, leg in legs.items()}))
            for o in orders:
                q = mkt.quote(o.key)
                if q is None:
                    raise ValueError(f"no quote for {o}")
                mid, half = 0.5 * (q[0] + q[1]), 0.5 * (q[1] - q[0])
                px = mid + np.sign(o.qty) * fill * half
                cash -= o.qty * MULT * px
                rows["cost"][n] -= abs(o.qty) * MULT * fill * half
                fills.append(Fill(ev.time, o.key, o.qty, px, mid))
                leg = legs.get(o.key)
                if leg is None:
                    sigma = mkt.vol(o.key, mid)
                    if not np.isfinite(sigma):
                        raise ValueError(f"no implied vol for {o}")
                    legs[o.key] = Leg(o.qty, sigma, mkt.carry(o.expiry), mid)
                elif leg.qty + o.qty == 0.0:
                    del legs[o.key]
                else:
                    leg.qty += o.qty

        if hedge or (liquidate and last):
            target = 0.0
            if hedge and not (liquidate and last):
                target = -sum(
                    leg.qty * MULT * _greeks(k, leg, ev.spot, ev.time, r).delta
                    for k, leg in legs.items()
                )
            paid = stock_cost * abs(target - h) * ev.spot
            cash -= (target - h) * ev.spot + paid
            rows["cost"][n] -= paid
            h = target

        equity[n] = cash + h * ev.spot + sum(leg.qty * MULT * leg.value for leg in legs.values())
        shares[n] = h
        prev = ev

    return Result(
        np.array([e.time for e in events]),
        np.array([e.spot for e in events]),
        equity,
        shares,
        rows,
        fills,
    )


def every(pick: Picker) -> Strategy:
    return lambda mkt, pos: pick(mkt)


def once(at: np.datetime64, pick: Picker) -> Strategy:
    return lambda mkt, pos: pick(mkt) if mkt.time == at else []


def straddle(days: float, qty: float = -1.0) -> Picker:
    def pick(mkt: Market) -> list[Order]:
        e = mkt.nearest_expiry(days)
        K = mkt.atm(e)
        return [Order(e, True, K, qty), Order(e, False, K, qty)]

    return pick


def strangle(days: float, delta: float = 0.25, qty: float = -1.0) -> Picker:
    def pick(mkt: Market) -> list[Order]:
        e = mkt.nearest_expiry(days)
        return [
            Order(e, True, mkt.delta_strike(e, delta, True), qty),
            Order(e, False, mkt.delta_strike(e, -delta, False), qty),
        ]

    return pick


def put(days: float, delta: float = -0.25, qty: float = -1.0) -> Picker:
    def pick(mkt: Market) -> list[Order]:
        e = mkt.nearest_expiry(days)
        return [Order(e, False, mkt.delta_strike(e, delta, False), qty)]

    return pick
