from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import erfcx, erfinv, ndtr

from vollab.bs import Kind, payoff_sign

_SQRT2 = np.sqrt(2.0)
_SQRT_2_OVER_PI = np.sqrt(2.0 / np.pi)
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def normalized_call(x, s):
    x, s = np.asarray(x, dtype=float), np.asarray(s, dtype=float)
    return np.exp(0.5 * x) * ndtr(x / s + 0.5 * s) - np.exp(-0.5 * x) * ndtr(x / s - 0.5 * s)


def _log_b_low(x, s):
    d1 = x / s + 0.5 * s
    d2 = x / s - 0.5 * s
    t = erfcx(-d1 / _SQRT2) - erfcx(-d2 / _SQRT2)
    return 0.5 * x - 0.5 * d1 * d1 + np.log(0.5 * t), _SQRT_2_OVER_PI / t


def solve_normalized(
    x: ArrayLike, beta: ArrayLike, tol: float = 1e-12, max_iter: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    x, beta = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(beta, dtype=float))
    x, beta = x.ravel(), beta.ravel()
    if np.any(x > 0):
        raise ValueError("solve_normalized expects x <= 0 (out-of-the-money calls)")

    s = np.full(x.shape, np.nan)
    iters = np.zeros(x.shape, dtype=int)
    ok = (beta > 0) & (beta < np.exp(0.5 * x))

    atm = ok & (x == 0)
    s[atm] = 2.0 * _SQRT2 * erfinv(beta[atm])

    s_c = np.sqrt(-2.0 * x)
    b_c = np.full(x.shape, np.nan)
    b_c[ok & ~atm] = normalized_call(x[ok & ~atm], s_c[ok & ~atm])
    low = ok & ~atm & (beta < b_c)
    high = ok & ~atm & ~low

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
    w = payoff_sign(kind)
    price, S, K, T, r, q = np.broadcast_arrays(
        *(np.asarray(a, dtype=float) for a in (price, S, K, T, r, q))
    )
    F = S * np.exp((r - q) * T)
    x = np.log(F / K)
    beta = price * np.exp(r * T) / np.sqrt(F * K)
    itm = w * x > 0
    beta = np.where(itm, beta - w * (np.exp(0.5 * x) - np.exp(-0.5 * x)), beta)
    s, _ = solve_normalized(-np.abs(x), beta)
    return s.reshape(x.shape) / np.sqrt(T)
