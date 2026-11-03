from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from vollab import bs

DAYS = 252


class Scalp(NamedTuple):
    pnl: np.ndarray
    gamma_pnl: np.ndarray
    premium: np.ndarray
    vega: np.ndarray
    cost: np.ndarray
    trades: np.ndarray


def windows(x: ArrayLike, n: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(np.asarray(x, dtype=float), n + 1).T


def realized_vol(S: np.ndarray) -> np.ndarray:
    R = np.diff(np.log(S), axis=0)
    return np.sqrt(DAYS * np.mean(R * R, axis=0))


def straddle(S, K, tau, sigma) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c = bs.greeks(S, K, tau, 0.0, sigma, kind="call")
    value = 2.0 * bs.price(S, K, tau, 0.0, sigma) - np.asarray(S) + K
    return value, 2.0 * c.delta - 1.0, 2.0 * c.gamma, 2.0 * c.vega


def ww_band(S, gamma, cost: float, risk_aversion: ArrayLike) -> np.ndarray:
    return np.cbrt(1.5 * cost * S * gamma**2 / risk_aversion)


def scalp(
    S: np.ndarray,
    sigma_price: ArrayLike,
    sigma_hedge: ArrayLike | None = None,
    every: int = 1,
    band: ArrayLike = 0.0,
    cost: float = 0.0,
    risk_aversion: ArrayLike | None = None,
) -> Scalp:
    n, m = S.shape[0] - 1, S.shape[1]
    dt = 1.0 / DAYS
    K = S[0]
    tau = (n - np.arange(n))[:, None] * dt
    sigma_price = np.broadcast_to(np.asarray(sigma_price, dtype=float), (m,))
    sh = sigma_price if sigma_hedge is None else sigma_hedge
    sh = np.broadcast_to(np.asarray(sh, dtype=float), (n, m))

    value, delta, gamma, _ = straddle(S[:-1], K, tau, sh)
    premium, _, _, vega = straddle(K, K, n * dt, sigma_price)
    half = np.broadcast_to(np.asarray(band, dtype=float), (n, m))
    if risk_aversion is not None:
        half = half + ww_band(S[:-1], gamma, cost, risk_aversion)

    h = np.zeros(m)
    hedge_pnl, paid, trades = np.zeros(m), np.zeros(m), np.zeros(m, dtype=int)
    for i in range(n):
        if i % every == 0:
            target = -delta[i]
            new = np.clip(h, target - half[i], target + half[i])
            dh = new - h
            paid += cost * np.abs(dh) * S[i]
            trades += dh != 0.0
            h = new
        hedge_pnl += h * (S[i + 1] - S[i])

    pnl = np.abs(S[-1] - K) - premium + hedge_pnl - paid
    R = S[1:] / S[:-1] - 1.0
    gamma_pnl = value[0] - premium + (0.5 * gamma * S[:-1] ** 2 * (R * R - sh**2 * dt)).sum(axis=0)
    return Scalp(pnl, gamma_pnl, premium, vega, paid, trades)
