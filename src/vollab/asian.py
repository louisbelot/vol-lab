from __future__ import annotations

import numpy as np
from scipy.special import exprel, ndtr

from vollab.bs import Kind, payoff_sign

_GL_U, _GL_W = np.polynomial.legendre.leggauss(32)


def _black(F: float, K: float, var: float, disc: float, w: float) -> float:
    sd = np.sqrt(var)
    d1 = (np.log(F / K) + 0.5 * var) / sd
    return float(disc * w * (F * ndtr(w * d1) - K * ndtr(w * (d1 - sd))))


def geometric(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    n_fix: int | None = None,
) -> float:
    w = payoff_sign(kind)
    if n_fix is None:
        a1, a2 = 0.5, 1.0 / 3.0
    else:
        n = n_fix
        a1, a2 = (n + 1) / (2 * n), (n + 1) * (2 * n + 1) / (6 * n * n)
    mu = np.log(S) + (r - q - 0.5 * sigma**2) * T * a1
    var = sigma**2 * T * a2
    return _black(np.exp(mu + 0.5 * var), K, var, np.exp(-r * T), w)


def moments(
    S: float, T: float, r: float, sigma: float, q: float = 0.0, n_fix: int | None = None
) -> tuple[float, float]:
    g = r - q
    if n_fix is None:
        u = 0.5 * T * (_GL_U + 1.0)
        f = np.exp(g * u) * u * exprel((g + sigma**2) * u)
        return S * exprel(g * T), float(S * S / T * np.dot(_GL_W, f))
    t = T * np.arange(1, n_fix + 1) / n_fix
    F = S * np.exp(g * t)
    later = np.cumsum(F[::-1])[::-1] - F
    m2 = np.sum(F * np.exp(sigma**2 * t) * (F + 2.0 * later)) / n_fix**2
    return float(F.mean()), float(m2)


def lognormal(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    n_fix: int | None = None,
) -> float:
    m1, m2 = moments(S, T, r, sigma, q, n_fix)
    return _black(m1, K, np.log(m2 / m1**2), np.exp(-r * T), payoff_sign(kind))
