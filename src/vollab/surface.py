"""Implied-volatility smiles from an option chain, and static-arbitrage checks.

Every expiry needs a forward F and a discount factor D. For European options both
come out of put-call parity, C - P = D (F - K), as a straight-line fit across
strikes. For American options such as SPY's that fit is biased: in-the-money puts
(and in-the-money calls ahead of a dividend) carry early-exercise value, which
steepens the C - P line, and on a real SPY chain it returned D > 1. So for those
the rate comes from Treasury bills and the forward from the strike where |C - P|
is smallest, the same recipe the VIX uses.

Vols come from out-of-the-money mids (puts below F, calls above), the liquid side
and the one with the least early-exercise value. Treating American quotes as
European is still an approximation; de-Americanizing them comes later.
"""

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
    call_bid: np.ndarray  # undiscounted call prices C/D implied by the OTM quotes
    call_ask: np.ndarray

    @property
    def call_mid(self) -> np.ndarray:
        return 0.5 * (self.call_bid + self.call_ask)

    @property
    def k(self) -> np.ndarray:
        """Log-moneyness ln(K/F)."""
        return np.log(self.K / self.F)

    @property
    def w(self) -> np.ndarray:
        """Total implied variance sigma^2 T."""
        return self.iv**2 * self.T


def parity_regression(
    K: np.ndarray, call_mid: np.ndarray, put_mid: np.ndarray
) -> tuple[float, float]:
    """(F, D) from a least-squares fit of C - P = D (F - K). European options only."""
    if len(K) < 2:
        raise ValueError("need at least two strikes quoted on both sides")
    slope, intercept = np.polyfit(K, call_mid - put_mid, 1)
    D = -slope
    return intercept / D, D


def parity_forward(
    K: np.ndarray, call_mid: np.ndarray, put_mid: np.ndarray, D: float, n: int = 3
) -> float:
    """Forward from parity at the ``n`` strikes where |C - P| is smallest (median)."""
    diff = call_mid - put_mid
    near = np.argsort(np.abs(diff))[:n]
    return float(np.median(K[near] + diff[near] / D))


def smile(
    chain: Chain, expiry: np.datetime64, r: float | None = None, max_rel_spread: float = 0.5
) -> Smile:
    """Smile for one expiry, keeping two-sided quotes whose spread is under
    ``max_rel_spread`` of the mid.

    Pass the continuously compounded rate ``r`` for American options; without it F and
    D both come from the parity regression.
    """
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

    # Black-76 through the BSM interface: spot = F and q = r make the forward F.
    def vol(px):
        call_iv = implied_vol(px, F, K, T, r, r, "call")
        put_iv = implied_vol(px, F, K, T, r, r, "put")
        return np.where(otm.is_call, call_iv, put_iv)

    # A put quote becomes a call quote through parity; the spread carries over unchanged.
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
    """Smiles for every expiry at least ``min_T`` years out, nearest first. ``rate`` maps a
    maturity in years to a continuous rate (a ``BillCurve`` works)."""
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
    """Left indices i where a vertical spread between K[i] and K[i+1] is an arbitrage.

    Prices are undiscounted calls. A call spread pays between 0 and K[i+1] - K[i], so
    buying it at the ask must cost at least 0 and selling it at the bid must bring in
    at most the width. Pass mids alone to test the mid curve instead. ``tol`` (price
    units) absorbs rounding, since mid curves are often exactly linear in places.
    """
    ask = bid if ask is None else ask
    dK = np.diff(K)
    buy = ask[:-1] - bid[1:]  # long K[i], short K[i+1]
    sell = bid[:-1] - ask[1:]
    return np.flatnonzero((buy < -tol) | (sell > dK + tol))


def butterfly_violations(
    K: np.ndarray, bid: np.ndarray, ask: np.ndarray | None = None, tol: float = 1e-9
) -> np.ndarray:
    """Middle indices i where a butterfly on K[i-1], K[i], K[i+1] could be bought for a credit.

    With uneven strikes the butterfly holds lam calls at K[i-1] and 1 - lam at K[i+1],
    lam = (K[i+1] - K[i]) / (K[i+1] - K[i-1]), against one short call at K[i]. Its payoff
    is non-negative, so convexity of the call price in strike is exactly the statement
    that this costs at least zero. Prices are undiscounted calls; pass mids alone to
    test the mid curve. ``tol`` is as in ``call_spread_violations``.
    """
    ask = bid if ask is None else ask
    lam = (K[2:] - K[1:-1]) / (K[2:] - K[:-2])
    cost = lam * ask[:-2] + (1 - lam) * ask[2:] - bid[1:-1]
    return 1 + np.flatnonzero(cost < -tol)


def calendar_violations(smiles: list[Smile], n_grid: int = 41, tol: float = 0.0) -> list[tuple]:
    """(near expiry, far expiry, k) wherever total variance falls from one expiry to the
    next at the same log-moneyness. Each pair is compared on the strikes both cover."""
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
