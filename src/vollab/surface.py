from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from vollab.chains import Chain
from vollab.iv import implied_vol


@dataclass(frozen=True, eq=False)
class Smile:
    expiry: np.datetime64
    T: float
    F: float
    D: float
    K: np.ndarray
    iv: np.ndarray
    iv_bid: np.ndarray
    iv_ask: np.ndarray
    call_bid: np.ndarray
    call_ask: np.ndarray

    @property
    def call_mid(self) -> np.ndarray:
        return 0.5 * (self.call_bid + self.call_ask)

    @property
    def k(self) -> np.ndarray:
        return np.log(self.K / self.F)

    @property
    def w(self) -> np.ndarray:
        return self.iv**2 * self.T


def parity_regression(
    K: np.ndarray, call_mid: np.ndarray, put_mid: np.ndarray
) -> tuple[float, float]:
    if len(K) < 2:
        raise ValueError("need at least two strikes quoted on both sides")
    slope, intercept = np.polyfit(K, call_mid - put_mid, 1)
    D = -slope
    return intercept / D, D


def parity_forward(
    K: np.ndarray, call_mid: np.ndarray, put_mid: np.ndarray, D: float, n: int = 3
) -> float:
    diff = call_mid - put_mid
    near = np.argsort(np.abs(diff))[:n]
    return float(np.median(K[near] + diff[near] / D))


def smile(
    chain: Chain, expiry: np.datetime64, r: float | None = None, max_rel_spread: float = 0.5
) -> Smile:
    c = chain.select(chain.expiry == expiry)
    good = (c.bid > 0) & (c.ask > c.bid) & ((c.ask - c.bid) < max_rel_spread * c.mid)
    c = c.select(good)
    T = float(c.T[0])

    calls, puts = c.select(c.is_call), c.select(~c.is_call)
    common, ic, ip = np.intersect1d(calls.strike, puts.strike, return_indices=True)
    if r is None:
        F, D = parity_regression(common, calls.mid[ic], puts.mid[ip])
        r = -np.log(D) / T
    else:
        D = float(np.exp(-r * T))
        F = parity_forward(common, calls.mid[ic], puts.mid[ip], D)

    otm = c.select(np.where(c.is_call, c.strike >= F, c.strike < F))
    otm = otm.select(np.argsort(otm.strike))
    K = otm.strike

    def vol(px):
        call_iv = implied_vol(px, F, K, T, r, r, "call")
        put_iv = implied_vol(px, F, K, T, r, r, "put")
        return np.where(otm.is_call, call_iv, put_iv)

    shift = np.where(otm.is_call, 0.0, F - K)
    return Smile(
        expiry,
        T,
        F,
        D,
        K,
        vol(otm.mid),
        vol(otm.bid),
        vol(otm.ask),
        otm.bid / D + shift,
        otm.ask / D + shift,
    )


def surface(
    chain: Chain, rate: Callable[[float], float] | None = None, min_T: float = 7 / 365, **kwargs
) -> list[Smile]:
    T_of = dict(zip(chain.expiry, chain.T, strict=True))
    out = []
    for e in chain.expiries():
        if T_of[e] < min_T:
            continue
        r = None if rate is None else float(rate(T_of[e]))
        out.append(smile(chain, e, r=r, **kwargs))
    return out


def call_spread_violations(
    K: np.ndarray, bid: np.ndarray, ask: np.ndarray | None = None, tol: float = 1e-9
) -> np.ndarray:
    ask = bid if ask is None else ask
    dK = np.diff(K)
    buy = ask[:-1] - bid[1:]
    sell = bid[:-1] - ask[1:]
    return np.flatnonzero((buy < -tol) | (sell > dK + tol))


def butterfly_violations(
    K: np.ndarray, bid: np.ndarray, ask: np.ndarray | None = None, tol: float = 1e-9
) -> np.ndarray:
    ask = bid if ask is None else ask
    lam = (K[2:] - K[1:-1]) / (K[2:] - K[:-2])
    cost = lam * ask[:-2] + (1 - lam) * ask[2:] - bid[1:-1]
    return 1 + np.flatnonzero(cost < -tol)


def calendar_violations(smiles: list[Smile], n_grid: int = 41, tol: float = 0.0) -> list[tuple]:
    out = []
    for near, far in zip(smiles, smiles[1:], strict=False):
        lo = max(near.k.min(), far.k.min())
        hi = min(near.k.max(), far.k.max())
        if lo >= hi:
            continue
        grid = np.linspace(lo, hi, n_grid)
        w_near = np.interp(grid, near.k, near.w)
        w_far = np.interp(grid, far.k, far.w)
        out += [(near.expiry, far.expiry, k) for k in grid[w_far < w_near - tol]]
    return out
