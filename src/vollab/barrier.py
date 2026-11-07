from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.special import ndtr, zeta

from vollab import bs
from vollab.bs import Kind, payoff_sign

Barrier = Literal["down-out", "down-in", "up-out", "up-in"]

BETA = -float(zeta(0.5)) / np.sqrt(2.0 * np.pi)

_TERMS = {
    ("down-in", "call", True): (0, 0, 1, 0),
    ("down-in", "call", False): (1, -1, 0, 1),
    ("down-in", "put", True): (0, 1, -1, 1),
    ("down-in", "put", False): (1, 0, 0, 0),
    ("up-in", "call", True): (1, 0, 0, 0),
    ("up-in", "call", False): (0, 1, -1, 1),
    ("up-in", "put", True): (1, -1, 0, 1),
    ("up-in", "put", False): (0, 0, 1, 0),
    ("down-out", "call", True): (1, 0, -1, 0),
    ("down-out", "call", False): (0, 1, 0, -1),
    ("down-out", "put", True): (1, -1, 1, -1),
    ("down-out", "put", False): (0, 0, 0, 0),
    ("up-out", "call", True): (0, 0, 0, 0),
    ("up-out", "call", False): (1, -1, 1, -1),
    ("up-out", "put", True): (0, 1, 0, -1),
    ("up-out", "put", False): (1, 0, -1, 0),
}


def _parse(barrier: Barrier) -> tuple[bool, bool]:
    if barrier not in ("down-out", "down-in", "up-out", "up-in"):
        raise ValueError(f"unknown barrier {barrier!r}")
    return barrier.startswith("down"), barrier.endswith("out")


def breached(S: float, H: float, barrier: Barrier) -> bool:
    down, _ = _parse(barrier)
    return S <= H if down else S >= H


def price(
    S: float,
    K: float,
    H: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    barrier: Barrier = "down-out",
    rebate: float = 0.0,
) -> float:
    phi = payoff_sign(kind)
    down, out = _parse(barrier)
    if breached(S, H, barrier):
        return rebate if out else float(bs.price(S, K, T, r, sigma, q, kind))
    eta = 1.0 if down else -1.0
    vol = sigma * np.sqrt(T)
    mu = (r - q - 0.5 * sigma**2) / sigma**2
    lam2 = mu * mu + 2.0 * r / sigma**2
    if lam2 < 0.0:
        raise ValueError("closed form needs mu^2 + 2r/sigma^2 >= 0")
    lam = np.sqrt(lam2)
    fs, fk = S * np.exp(-q * T), K * np.exp(-r * T)
    hs = H / S
    pa, pb = hs ** (2.0 * (mu + 1.0)), hs ** (2.0 * mu)

    def leg(x):
        return phi * (fs * ndtr(phi * x) - fk * ndtr(phi * (x - vol)))

    def image(y):
        return phi * (fs * pa * ndtr(eta * y) - fk * pb * ndtr(eta * (y - vol)))

    x1 = np.log(S / K) / vol + (1.0 + mu) * vol
    x2 = np.log(S / H) / vol + (1.0 + mu) * vol
    y1 = np.log(H * H / (S * K)) / vol + (1.0 + mu) * vol
    y2 = np.log(H / S) / vol + (1.0 + mu) * vol
    z = np.log(H / S) / vol + lam * vol

    a, b, c, d = _TERMS[(barrier, kind, K >= H)]
    v = a * leg(x1) + b * leg(x2) + c * image(y1) + d * image(y2)
    if out:
        v += rebate * (
            hs ** (mu + lam) * ndtr(eta * z) + hs ** (mu - lam) * ndtr(eta * (z - 2.0 * lam * vol))
        )
    else:
        v += rebate * np.exp(-r * T) * (ndtr(eta * (x2 - vol)) - pb * ndtr(eta * (y2 - vol)))
    return float(v)


def bgk(H: float, sigma: float, dt: float, barrier: Barrier) -> float:
    down, _ = _parse(barrier)
    return H * np.exp((-BETA if down else BETA) * sigma * np.sqrt(dt))


def discrete(
    S: float,
    K: float,
    H: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    barrier: Barrier = "down-out",
    rebate: float = 0.0,
    n_mon: int = 252,
) -> float:
    Hs = bgk(H, sigma, T / n_mon, barrier)
    return price(S, K, Hs, T, r, sigma, q, kind, barrier, rebate)
