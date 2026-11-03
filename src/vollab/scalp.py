from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from vollab import bs

DAYS = 252


def windows(x: ArrayLike, n: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(np.asarray(x, dtype=float), n + 1).T


def realized_vol(S: np.ndarray) -> np.ndarray:
    R = np.diff(np.log(S), axis=0)
    return np.sqrt(DAYS * np.mean(R * R, axis=0))


def straddle(S, K, tau, sigma) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c = bs.greeks(S, K, tau, 0.0, sigma, kind="call")
    value = 2.0 * bs.price(S, K, tau, 0.0, sigma) - np.asarray(S) + K
    return value, 2.0 * c.delta - 1.0, 2.0 * c.gamma, 2.0 * c.vega
