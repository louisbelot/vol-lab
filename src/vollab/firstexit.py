from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.special import ndtr

from vollab import double_barrier as db


def _single(S: float, H: float, T: float, mu: float, sigma: float, up: bool) -> float:
    nu = mu - 0.5 * sigma * sigma
    b = np.log(H / S)
    if up:
        nu, b = -nu, -b
    if b >= 0.0:
        return 0.0
    sd = sigma * np.sqrt(T)
    return float(
        ndtr((nu * T - b) / sd) - np.exp(2.0 * nu * b / sigma**2) * ndtr((b + nu * T) / sd)
    )


def survival(S: float, L: float, U: float, T: float, mu: float, sigma: float) -> float:
    if T <= 0.0:
        return float(L < S < U)
    lo, hi = L > 0.0, np.isfinite(U)
    if lo and hi:
        if not L < S < U:
            return 0.0
        return min(max(db.no_touch(S, L, U, T, 0.0, sigma, -mu), 0.0), 1.0)
    if lo:
        return _single(S, L, T, mu, sigma, up=False)
    if hi:
        return _single(S, U, T, mu, sigma, up=True)
    return 1.0


def exit_fraction(
    S: float, L: float, U: float, T: float, mu: float, sigma: float, n: int = 48
) -> float:
    x, w = np.polynomial.legendre.leggauss(n)
    t = 0.5 * T * (x + 1.0)
    return float(0.5 * w @ np.array([survival(S, L, U, ti, mu, sigma) for ti in t]))


class Gamma(NamedTuple):
    survival: float
    exit: float


def gamma(S: float, L: float, U: float, T: float, r: float, q: float, sigma: float) -> Gamma:
    drifts = (r - q, r - q + sigma * sigma)
    return Gamma(
        survival=float(np.mean([survival(S, L, U, T, m, sigma) for m in drifts])),
        exit=float(np.mean([exit_fraction(S, L, U, T, m, sigma) for m in drifts])),
    )
