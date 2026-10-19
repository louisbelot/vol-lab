"""Black-Scholes-Merton prices and Greeks for European options.

Every function broadcasts over numpy arrays. ``q`` is a continuous dividend yield
(or the foreign rate for FX, or ``r`` itself for options on futures). Expects
``T > 0`` and ``sigma > 0``.
"""

from __future__ import annotations

from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

Kind = Literal["call", "put"]

_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def payoff_sign(kind: Kind) -> float:
    """+1 for a call, -1 for a put, so the payoff is max(w (S - K), 0)."""
    if kind == "call":
        return 1.0
    if kind == "put":
        return -1.0
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def norm_pdf(x):
    return _INV_SQRT_2PI * np.exp(-0.5 * np.square(x))


def d1_d2(S, K, T, r, sigma, q=0.0):
    S, K, T, r, sigma, q = (np.asarray(a, dtype=float) for a in (S, K, T, r, sigma, q))
    vol = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q) * T) / vol + 0.5 * vol
    return d1, d1 - vol


def price(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    sigma: ArrayLike,
    q: ArrayLike = 0.0,
    kind: Kind = "call",
) -> np.ndarray:
    """Black-Scholes-Merton price of a European call or put."""
    w = payoff_sign(kind)
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    disc_S = np.asarray(S, dtype=float) * np.exp(-np.asarray(q, dtype=float) * T)
    disc_K = np.asarray(K, dtype=float) * np.exp(-np.asarray(r, dtype=float) * T)
    return w * (disc_S * ndtr(w * d1) - disc_K * ndtr(w * d2))


class Greeks(NamedTuple):
    """First and second order sensitivities. Theta is dV/dt per year of calendar time."""

    delta: np.ndarray
    gamma: np.ndarray
    vega: np.ndarray
    theta: np.ndarray
    rho: np.ndarray
    vanna: np.ndarray
    volga: np.ndarray


def greeks(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    sigma: ArrayLike,
    q: ArrayLike = 0.0,
    kind: Kind = "call",
) -> Greeks:
    """Analytic Greeks. Vega, vanna and volga are per unit of vol (not per vol point)."""
    w = payoff_sign(kind)
    S, K, T, r, sigma, q = (np.asarray(a, dtype=float) for a in (S, K, T, r, sigma, q))
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    sqrt_T = np.sqrt(T)
    dq = np.exp(-q * T)
    dr = np.exp(-r * T)
    pdf = norm_pdf(d1)
    n1 = ndtr(w * d1)
    n2 = ndtr(w * d2)

    vega = S * dq * pdf * sqrt_T
    return Greeks(
        delta=w * dq * n1,
        gamma=dq * pdf / (S * sigma * sqrt_T),
        vega=vega,
        theta=-S * dq * pdf * sigma / (2.0 * sqrt_T) - w * r * K * dr * n2 + w * q * S * dq * n1,
        rho=w * K * T * dr * n2,
        vanna=-dq * pdf * d2 / sigma,
        volga=vega * d1 * d2 / sigma,
    )
