from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from vollab import dividends as dv
from vollab.american import european_equivalent
from vollab.bs import Kind
from vollab.chains import Chain
from vollab.core import Backend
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


def vol_weights(s: Smile) -> np.ndarray:
    return 1.0 / (s.iv_ask - np.nan_to_num(s.iv_bid))


def delta_band(s: Smile, delta: tuple[float, float]) -> np.ndarray:
    sd = s.iv * np.sqrt(s.T)
    call_delta = ndtr(-s.k / sd + 0.5 * sd)
    return (call_delta >= delta[0]) & (call_delta <= delta[1])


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


def de_americanize(
    quote: np.ndarray,
    S: float,
    K: np.ndarray,
    T: float,
    r: float,
    F: float,
    kind: Kind,
    divs: dv.Dividends | None = None,
    backend: Backend = "numpy",
) -> np.ndarray:
    if divs is None:
        q = r - np.log(F / S) / T
        return european_equivalent(quote, S, K, T, r, q, kind)[0]
    q = dv.implied_carry(F, S, T, r, divs)
    return dv.european_equivalent(quote, S, K, T, r, divs, q, kind, backend=backend)


def american_forward(
    S: float,
    K: np.ndarray,
    call_mid: np.ndarray,
    put_mid: np.ndarray,
    T: float,
    r: float,
    n: int = 3,
    tol: float = 1e-12,
    max_iter: int = 20,
    divs: dv.Dividends | None = None,
    backend: Backend = "numpy",
) -> float:
    D = np.exp(-r * T)
    near = np.argsort(np.abs(call_mid - put_mid))[: 2 * n]
    K, call_mid, put_mid = K[near], call_mid[near], put_mid[near]
    F = parity_forward(K, call_mid, put_mid, D, n)
    for _ in range(max_iter):
        c = de_americanize(call_mid, S, K, T, r, F, "call", divs, backend)
        p = de_americanize(put_mid, S, K, T, r, F, "put", divs, backend)
        prev, F = F, parity_forward(K, c, p, D, n)
        if abs(F - prev) <= tol * F:
            break
    return F


def smile(
    chain: Chain,
    expiry: np.datetime64,
    r: float | None = None,
    max_rel_spread: float = 0.5,
    american: bool = False,
    divs: dv.Dividends | None = None,
    backend: Backend = "numpy",
) -> Smile:
    c = chain.select(chain.expiry == expiry)
    good = (c.bid > 0) & (c.ask > c.bid) & ((c.ask - c.bid) < max_rel_spread * c.mid)
    c = c.select(good)
    T = float(c.T[0])

    calls, puts = c.select(c.is_call), c.select(~c.is_call)
    common, ic, ip = np.intersect1d(calls.strike, puts.strike, return_indices=True)
    if american and r is None:
        raise ValueError("de-Americanizing needs a rate, not a parity regression")
    if r is None:
        F, D = parity_regression(common, calls.mid[ic], puts.mid[ip])
        r = -np.log(D) / T
    else:
        D = float(np.exp(-r * T))
        if american:
            F = american_forward(
                chain.spot, common, calls.mid[ic], puts.mid[ip], T, r, divs=divs, backend=backend
            )
        else:
            F = parity_forward(common, calls.mid[ic], puts.mid[ip], D)

    otm = c.select(np.where(c.is_call, c.strike >= F, c.strike < F))
    otm = otm.select(np.argsort(otm.strike))
    K = otm.strike
    quotes = np.stack([otm.bid, otm.mid, otm.ask])
    if american:
        for kind, side in (("call", otm.is_call), ("put", ~otm.is_call)):
            quotes[:, side] = de_americanize(
                quotes[:, side], chain.spot, K[side], T, r, F, kind, divs, backend
            )

    call_iv = implied_vol(quotes, F, K, T, r, r, "call")
    put_iv = implied_vol(quotes, F, K, T, r, r, "put")
    bid_iv, mid_iv, ask_iv = np.where(otm.is_call, call_iv, put_iv)
    calls_px = quotes / D + np.where(otm.is_call, 0.0, F - K)

    ok = np.isfinite(mid_iv)
    return Smile(
        expiry,
        T,
        F,
        D,
        K[ok],
        mid_iv[ok],
        bid_iv[ok],
        ask_iv[ok],
        calls_px[0, ok],
        calls_px[2, ok],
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
