from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from vollab import bs
from vollab.bs import Greeks, Kind
from vollab.iv import implied_vol

Pricer = Callable[[float, float], float]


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


class Exposure(NamedTuple):
    vega: float
    vanna: float
    volga: float


def exposure(fn: Pricer, S: float, sigma: float, dS: float = 1e-4, dv: float = 1e-4) -> Exposure:
    e = dS * S
    up, mid, dn = fn(S, sigma + dv), fn(S, sigma), fn(S, sigma - dv)
    cross = fn(S + e, sigma + dv) - fn(S + e, sigma - dv) - fn(S - e, sigma + dv)
    cross += fn(S - e, sigma - dv)
    return Exposure(
        vega=(up - dn) / (2.0 * dv),
        vanna=cross / (4.0 * e * dv),
        volga=(up - 2.0 * mid + dn) / dv**2,
    )


def exotic(
    fn: Pricer,
    S: float,
    T: float,
    r: float,
    q: float,
    pillars: Sequence[float],
    vols: Sequence[float],
    survival: float = 1.0,
) -> float:
    sigma = vols[1]
    Ki = np.asarray(pillars, dtype=float)
    hedges = [bs.greeks(S, K, T, r, sigma, q) for K in Ki]
    x = hedge_ratios(exposure(fn, S, sigma), hedges)
    cost = bs.price(S, Ki, T, r, np.asarray(vols), q) - bs.price(S, Ki, T, r, sigma, q)
    return float(fn(S, sigma) + survival * x @ cost)


def omega(
    S: float, T: float, r: float, q: float, pillars: Sequence[float], vols: Sequence[float]
) -> np.ndarray:
    sigma = vols[1]
    Ki = np.asarray(pillars, dtype=float)
    g = bs.greeks(S, Ki, T, r, sigma, q)
    G = np.stack([g.vega, g.vanna, g.volga], axis=-1)
    cost = bs.price(S, Ki, T, r, np.asarray(vols), q) - bs.price(S, Ki, T, r, sigma, q)
    return np.linalg.solve(G, cost)


class Parts(NamedTuple):
    bs: float
    vega: float
    vanna: float
    volga: float


def parts(
    fn: Pricer,
    S: float,
    T: float,
    r: float,
    q: float,
    pillars: Sequence[float],
    vols: Sequence[float],
) -> Parts:
    sigma = vols[1]
    e = exposure(fn, S, sigma)
    w = omega(S, T, r, q, pillars, vols)
    return Parts(fn(S, sigma), e.vega * w[0], e.vanna * w[1], e.volga * w[2])


class Weights(NamedTuple):
    a: float
    b: float
    c: float

    def p(self, gamma: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        g = np.asarray(gamma, dtype=float)
        return self.a * g, self.b + self.c * g


MARKET_SURVIVAL = Weights(1.0, 0.5, 0.5)
MARKET_EXIT = Weights(1.0, 0.0, 1.0)


def attenuated(p: Sequence[Parts], gamma: ArrayLike, w: Weights) -> np.ndarray:
    P = np.atleast_2d(np.asarray(p, dtype=float))
    p_vanna, p_volga = w.p(gamma)
    return P[:, 0] + p_vanna * P[:, 2] + p_volga * P[:, 3]


def fit_weights(
    p: Sequence[Parts], gamma: ArrayLike, target: ArrayLike, tied: bool = False
) -> Weights:
    P = np.atleast_2d(np.asarray(p, dtype=float))
    g = np.asarray(gamma, dtype=float)
    y = np.asarray(target, dtype=float) - P[:, 0]
    if tied:
        X = (g * (P[:, 2] + P[:, 3]))[:, None]
        a = float(np.linalg.lstsq(X, y, rcond=None)[0][0])
        return Weights(a, 0.0, a)
    X = np.column_stack([g * P[:, 2], P[:, 3], g * P[:, 3]])
    return Weights(*(float(x) for x in np.linalg.lstsq(X, y, rcond=None)[0]))
