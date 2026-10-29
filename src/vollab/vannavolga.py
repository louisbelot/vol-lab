from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from vollab import bs
from vollab.bs import Greeks, Kind
from vollab.iv import implied_vol


def lagrange(K: ArrayLike, pillars: Sequence[float]) -> np.ndarray:
    k = np.log(np.asarray(K, dtype=float))
    k1, k2, k3 = np.log(np.asarray(pillars, dtype=float))
    return np.stack(
        [
            (k - k2) * (k - k3) / ((k1 - k2) * (k1 - k3)),
            (k - k1) * (k - k3) / ((k2 - k1) * (k2 - k3)),
            (k - k1) * (k - k2) / ((k3 - k1) * (k3 - k2)),
        ]
    )


def weights(F: float, K: ArrayLike, T: float, pillars: Sequence[float], sigma: float) -> np.ndarray:
    K = np.asarray(K, dtype=float)
    Ki = np.asarray(pillars, dtype=float).reshape((3,) + (1,) * K.ndim)
    vega = bs.greeks(F, K, T, 0.0, sigma).vega
    return lagrange(K, pillars) * vega / bs.greeks(F, Ki, T, 0.0, sigma).vega


def price(
    F: float,
    K: ArrayLike,
    T: float,
    pillars: Sequence[float],
    vols: Sequence[float],
    D: float = 1.0,
    kind: Kind = "call",
) -> np.ndarray:
    K = np.asarray(K, dtype=float)
    sigma = vols[1]
    x = weights(F, K, T, pillars, sigma)
    Ki = np.asarray(pillars, dtype=float)
    smile_cost = bs.price(F, Ki, T, 0.0, np.asarray(vols)) - bs.price(F, Ki, T, 0.0, sigma)
    cost = np.tensordot(smile_cost, x, axes=1)
    return D * (bs.price(F, K, T, 0.0, sigma, kind=kind) + cost)


def implied(
    F: float, K: ArrayLike, T: float, pillars: Sequence[float], vols: Sequence[float]
) -> np.ndarray:
    return implied_vol(price(F, K, T, pillars, vols), F, K, T, 0.0)


def first_order(K: ArrayLike, pillars: Sequence[float], vols: Sequence[float]) -> np.ndarray:
    return np.tensordot(np.asarray(vols, dtype=float), lagrange(K, pillars), axes=1)


def second_order(
    F: float, K: ArrayLike, T: float, pillars: Sequence[float], vols: Sequence[float]
) -> np.ndarray:
    s1, s2, s3 = vols
    ell = lagrange(K, pillars)

    def d1d2(K):
        d1, d2 = bs.d1_d2(F, K, T, 0.0, s2)
        return d1 * d2

    P1, P3 = d1d2(pillars[0]), d1d2(pillars[2])
    D1 = first_order(K, pillars, vols) - s2
    D2 = ell[0] * P1 * (s1 - s2) ** 2 + ell[2] * P3 * (s3 - s2) ** 2
    q = 2.0 * s2 * D1 + D2
    with np.errstate(invalid="ignore"):
        return s2 + q / (s2 + np.sqrt(s2 * s2 + d1d2(K) * q))


def hedge_ratios(target: Greeks, hedges: Sequence[Greeks]) -> np.ndarray:
    def col(g):
        return np.stack(np.broadcast_arrays(g.vega, g.vanna, g.volga), axis=-1)

    G = np.stack([col(g) for g in hedges], axis=-1)
    return np.linalg.solve(G, col(target)[..., None])[..., 0]
