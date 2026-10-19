"""Black-Scholes implied volatility.

The solver works in Jaeckel's normalized coordinates ("By Implication", 2006):
with forward F, log-moneyness x = ln(F/K) and total vol s = sigma*sqrt(T), the
undiscounted call divided by sqrt(F*K) is

    b(x, s) = e^{x/2} N(x/s + s/2) - e^{-x/2} N(x/s - s/2).

Puts and in-the-money calls are mapped to an out-of-the-money call (x <= 0) by
put-call parity, so there is a single monotone equation b(x, s) = beta to solve.
For x < 0, b is convex in s below the inflection point s_c = sqrt(-2x) and
concave above it (Manaster and Koehler, 1982), which tells us where to start
Newton and which objective to use on each side.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import erfcx, erfinv, ndtr

from vollab.bs import Kind, payoff_sign

_SQRT2 = np.sqrt(2.0)
_SQRT_2_OVER_PI = np.sqrt(2.0 / np.pi)
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def normalized_call(x, s):
    """b(x, s): undiscounted Black call over sqrt(F*K), as a function of total vol s."""
    x, s = np.asarray(x, dtype=float), np.asarray(s, dtype=float)
    return np.exp(0.5 * x) * ndtr(x / s + 0.5 * s) - np.exp(-0.5 * x) * ndtr(x / s - 0.5 * s)


def _log_b_low(x, s):
    """ln b and d(ln b)/ds for x < 0 and s below the inflection point (d1 < 0).

    Writing N(d) = erfcx(-d/sqrt2) exp(-d^2/2) / 2 and using
    x/2 - d1^2/2 = -x/2 - d2^2/2, both terms share one exponential, so
    ln b = x/2 - d1^2/2 + ln((erfcx(-d1/sqrt2) - erfcx(-d2/sqrt2)) / 2).
    No underflow even when b itself is far below 1e-300, and the log-derivative
    vega/b collapses to sqrt(2/pi) / (erfcx difference).
    """
    d1 = x / s + 0.5 * s
    d2 = x / s - 0.5 * s
    t = erfcx(-d1 / _SQRT2) - erfcx(-d2 / _SQRT2)
    return 0.5 * x - 0.5 * d1 * d1 + np.log(0.5 * t), _SQRT_2_OVER_PI / t


def solve_normalized(
    x: ArrayLike, beta: ArrayLike, tol: float = 1e-12, max_iter: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Total vol s with b(x, s) = beta, for x <= 0 and 0 < beta < e^{x/2}.

    Returns (s, iterations). Out-of-range targets give NaN.
    """
    x, beta = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(beta, dtype=float))
    x, beta = x.ravel(), beta.ravel()
    if np.any(x > 0):
        raise ValueError("solve_normalized expects x <= 0 (out-of-the-money calls)")

    s = np.full(x.shape, np.nan)
    iters = np.zeros(x.shape, dtype=int)
    ok = (beta > 0) & (beta < np.exp(0.5 * x))

    # At the money b(0, s) = erf(s / (2 sqrt2)), which inverts in closed form.
    atm = ok & (x == 0)
    s[atm] = 2.0 * _SQRT2 * erfinv(beta[atm])

    s_c = np.sqrt(-2.0 * x)
    b_c = np.full(x.shape, np.nan)
    b_c[ok & ~atm] = normalized_call(x[ok & ~atm], s_c[ok & ~atm])
    low = ok & ~atm & (beta < b_c)
    high = ok & ~atm & ~low

    # Below the inflection point: Newton on ln b, which is close to -x^2 / (2 s^2)
    # for small s, so the starting guess inverts that leading term. Steps that leave
    # the bracket (lo, hi) fall back to bisection, so convergence is guaranteed. The
    # bracket test is strict: a converged iterate can land exactly on lo or hi.
    if np.any(low):
        xl, lb = x[low], np.log(beta[low])
        lo, hi = np.zeros_like(xl), s_c[low]
        sl = np.minimum(-xl / np.sqrt(-2.0 * lb), hi)
        it = np.zeros(xl.shape, dtype=int)
        active = np.ones(xl.shape, dtype=bool)
        for _ in range(max_iter):
            if not active.any():
                break
            f, df = _log_b_low(xl[active], sl[active])
            f -= lb[active]
            above = f > 0
            hi[active] = np.where(above, sl[active], hi[active])
            lo[active] = np.where(above, lo[active], sl[active])
            step = sl[active] - f / df
            bad = (step < lo[active]) | (step > hi[active])
            step = np.where(bad, 0.5 * (lo[active] + hi[active]), step)
            done = np.abs(step - sl[active]) <= tol * step
            sl[active] = step
            it[active] += 1
            active[np.flatnonzero(active)[done]] = False
        s[low], iters[low] = sl, it

    # Above the inflection point b is concave and increasing, so Newton started at
    # s_c climbs monotonically to the root and never overshoots.
    if np.any(high):
        xh, bh = x[high], beta[high]
        sh = s_c[high].copy()
        it = np.zeros(xh.shape, dtype=int)
        active = np.ones(xh.shape, dtype=bool)
        for _ in range(max_iter):
            if not active.any():
                break
            xa, sa = xh[active], sh[active]
            f = normalized_call(xa, sa) - bh[active]
            vega = _INV_SQRT_2PI * np.exp(0.5 * xa - 0.5 * np.square(xa / sa + 0.5 * sa))
            step = sa - f / vega
            done = np.abs(step - sa) <= tol * step
            sh[active] = step
            it[active] += 1
            active[np.flatnonzero(active)[done]] = False
        s[high], iters[high] = sh, it

    return s, iters


def implied_vol(
    price: ArrayLike,
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    q: ArrayLike = 0.0,
    kind: Kind = "call",
) -> np.ndarray:
    """Black-Scholes implied volatility; NaN where the price breaks no-arbitrage bounds.

    Deep in-the-money prices carry little time value, so their implied vol is only as
    accurate as price minus intrinsic value.
    """
    w = payoff_sign(kind)
    price, S, K, T, r, q = np.broadcast_arrays(
        *(np.asarray(a, dtype=float) for a in (price, S, K, T, r, q))
    )
    F = S * np.exp((r - q) * T)
    x = np.log(F / K)
    beta = price * np.exp(r * T) / np.sqrt(F * K)
    # In the money: subtract normalized intrinsic to get the out-of-the-money twin,
    # which by parity has the same implied vol. Then b_put(x) = b_call(-x).
    itm = w * x > 0
    beta = np.where(itm, beta - w * (np.exp(0.5 * x) - np.exp(-0.5 * x)), beta)
    s, _ = solve_normalized(-np.abs(x), beta)
    return s.reshape(x.shape) / np.sqrt(T)
