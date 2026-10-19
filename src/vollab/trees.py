"""Lattice pricers for European and American vanilla options.

CRR converges at O(1/n) with an oscillating error, because the strike moves
relative to the terminal nodes as n changes. Leisen-Reimer chooses the tree so
that it matches the Black-Scholes d1 and d2 exactly (through Peizer-Pratt
inversion of the binomial distribution) and gets O(1/n^2) for European options.
The trinomial tree is the Boyle/Clewlow-Strickland log-space version.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from vollab.bs import Kind, d1_d2, payoff_sign

Method = Literal["crr", "lr"]


def _peizer_pratt(z: float, n: int) -> float:
    """Peizer-Pratt method 2: binomial probability that matches N(z) for n steps."""
    a = z / (n + 1.0 / 3.0 + 0.1 / (n + 1))
    return 0.5 + np.copysign(0.5, z) * np.sqrt(1.0 - np.exp(-a * a * (n + 1.0 / 6.0)))


def binomial(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    n: int = 500,
    american: bool = False,
    method: Method = "crr",
) -> float:
    """Binomial tree price. Leisen-Reimer needs an odd n, so even n is bumped by one."""
    w = payoff_sign(kind)
    if method == "lr":
        n += 1 - n % 2
    dt = T / n
    growth = np.exp((r - q) * dt)
    if method == "crr":
        u = np.exp(sigma * np.sqrt(dt))
        d = 1.0 / u
        p = (growth - d) / (u - d)
    elif method == "lr":
        d1, d2 = d1_d2(S, K, T, r, sigma, q)
        p = _peizer_pratt(float(d2), n)
        u = growth * _peizer_pratt(float(d1), n) / p
        d = (growth - p * u) / (1.0 - p)
    else:
        raise ValueError(f"unknown method {method!r}")

    disc = np.exp(-r * dt)
    pu, pd = disc * p, disc * (1.0 - p)
    log_u, log_d = np.log(u), np.log(d)

    j = np.arange(n + 1)
    V = np.maximum(w * (S * np.exp(j * log_u + (n - j) * log_d) - K), 0.0)
    for i in range(n - 1, -1, -1):
        V = pu * V[1:] + pd * V[:-1]
        if american:
            j = np.arange(i + 1)
            V = np.maximum(V, w * (S * np.exp(j * log_u + (i - j) * log_d) - K))
    return float(V[0])


def trinomial(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    n: int = 500,
    american: bool = False,
) -> float:
    """Trinomial tree in ln S with spacing dx = sigma*sqrt(3 dt).

    The probabilities match the first two moments of the log-price increment.
    """
    w = payoff_sign(kind)
    dt = T / n
    dx = sigma * np.sqrt(3.0 * dt)
    nu = r - q - 0.5 * sigma**2
    var = (sigma**2 * dt + nu**2 * dt**2) / dx**2
    drift = nu * dt / dx
    disc = np.exp(-r * dt)
    pu = disc * 0.5 * (var + drift)
    pd = disc * 0.5 * (var - drift)
    pm = disc * (1.0 - var)

    j = np.arange(-n, n + 1)
    V = np.maximum(w * (S * np.exp(j * dx) - K), 0.0)
    for i in range(n - 1, -1, -1):
        V = pu * V[2:] + pm * V[1:-1] + pd * V[:-2]
        if american:
            j = np.arange(-i, i + 1)
            V = np.maximum(V, w * (S * np.exp(j * dx) - K))
    return float(V[0])
