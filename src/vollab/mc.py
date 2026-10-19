"""Monte Carlo pricing under geometric Brownian motion, with variance reduction.

Antithetic pairs are averaged before computing the standard error: the two halves
of a pair are negatively correlated, so treating 2n draws as independent would
misstate the error. Control variates use the regression coefficient estimated on
the same sample, which adds an O(1/n) bias that is negligible next to the noise.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.special import ndtr

from vollab.bs import Kind, payoff_sign

Seed = int | np.random.Generator | None


class MCResult(NamedTuple):
    price: float
    stderr: float
    n: int  # independent samples behind the estimate (pairs count once)


def _estimate(y: np.ndarray, x: np.ndarray | None = None, x_mean: float = 0.0) -> MCResult:
    if x is not None:
        xc = x - x.mean()
        b = np.dot(xc, y - y.mean()) / np.dot(xc, xc)
        y = y - b * (x - x_mean)
    n = len(y)
    return MCResult(float(y.mean()), float(y.std(ddof=1) / np.sqrt(n)), n)


def european(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    n_paths: int = 100_000,
    antithetic: bool = False,
    control: bool = False,
    seed: Seed = None,
) -> MCResult:
    """European option from exact terminal draws. The control is the discounted S_T."""
    w = payoff_sign(kind)
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)
    n = n_paths // 2 if antithetic else n_paths
    z = rng.standard_normal(n)
    drift = (r - q - 0.5 * sigma**2) * T
    vol = sigma * np.sqrt(T)

    def sample(z):
        ST = S * np.exp(drift + vol * z)
        return disc * np.maximum(w * (ST - K), 0.0), disc * ST

    y, x = sample(z)
    if antithetic:
        y2, x2 = sample(-z)
        y, x = 0.5 * (y + y2), 0.5 * (x + x2)
    if control:
        return _estimate(y, x, S * np.exp(-q * T))
    return _estimate(y)


def geometric_asian(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    n_fix: int = 252,
) -> float:
    """Closed form for a geometric-average option with fixings at T/n, 2T/n, ..., T.

    ln G is normal with mean ln S + (r - q - sigma^2/2) T (n+1)/(2n) and variance
    sigma^2 T (n+1)(2n+1)/(6n^2), from summing min(t_i, t_j) over all fixing pairs.
    """
    w = payoff_sign(kind)
    n = n_fix
    mu = np.log(S) + (r - q - 0.5 * sigma**2) * T * (n + 1) / (2 * n)
    sd = sigma * np.sqrt(T * (n + 1) * (2 * n + 1) / (6 * n * n))
    d1 = (mu - np.log(K) + sd * sd) / sd
    d2 = d1 - sd
    fwd = np.exp(mu + 0.5 * sd * sd)
    return float(np.exp(-r * T) * w * (fwd * ndtr(w * d1) - K * ndtr(w * d2)))


def arithmetic_asian(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    n_fix: int = 252,
    n_paths: int = 100_000,
    antithetic: bool = False,
    control: bool = False,
    seed: Seed = None,
) -> MCResult:
    """Arithmetic-average Asian option, fixings at T/n, ..., T.

    With ``control`` the geometric-average option on the same paths is the control
    variate (Kemna and Vorst, 1990): it has a closed form and moves almost one for
    one with the arithmetic payoff.
    """
    w = payoff_sign(kind)
    rng = np.random.default_rng(seed)
    n = n_paths // 2 if antithetic else n_paths
    dt = T / n_fix
    drift = (r - q - 0.5 * sigma**2) * dt
    vol = sigma * np.sqrt(dt)
    disc = np.exp(-r * T)

    signs = (1.0, -1.0) if antithetic else (1.0,)
    log_s = np.full((len(signs), n), np.log(S))
    arith = np.zeros_like(log_s)
    geo = np.zeros_like(log_s)
    sign = np.array(signs)[:, None]
    for _ in range(n_fix):
        log_s += drift + vol * sign * rng.standard_normal(n)
        arith += np.exp(log_s)
        geo += log_s
    arith /= n_fix
    geo = np.exp(geo / n_fix)

    y = (disc * np.maximum(w * (arith - K), 0.0)).mean(axis=0)
    if not control:
        return _estimate(y)
    x = (disc * np.maximum(w * (geo - K), 0.0)).mean(axis=0)
    return _estimate(y, x, geometric_asian(S, K, T, r, sigma, q, kind, n_fix))
