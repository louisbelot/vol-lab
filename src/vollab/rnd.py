from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import trapezoid
from scipy.special import ndtr


class Moments(NamedTuple):
    mean: float
    var: float
    skew: float
    kurt: float

    @classmethod
    def from_raw(cls, m1: float, m2: float, m3: float, m4: float) -> Moments:
        var = m2 - m1 * m1
        c3 = m3 - 3.0 * m1 * m2 + 2.0 * m1**3
        c4 = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1**4
        return cls(m1, var, c3 / var**1.5, c4 / var**2)

    @classmethod
    def from_cumulants(cls, kappa: ArrayLike) -> Moments:
        k1, k2, k3, k4 = np.asarray(kappa, dtype=float)[:4]
        return cls(k1, k2, k3 / k2**1.5, 3.0 + k4 / k2**2)


def otm(k: ArrayLike, w: ArrayLike) -> np.ndarray:
    k, w = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(w, dtype=float))
    sd = np.sqrt(w)
    d1 = -k / sd + 0.5 * sd
    s = np.where(k < 0.0, -1.0, 1.0)
    return s * (ndtr(s * d1) - np.exp(k) * ndtr(s * (d1 - sd)))


def density(w: Callable[[np.ndarray], np.ndarray], k: ArrayLike, dk: float = 1e-3) -> np.ndarray:
    k = np.asarray(k, dtype=float)
    lo, mid, hi = (
        otm(x, w(x)) + np.where(x < 0.0, 1.0 - np.exp(x), 0.0) for x in (k - dk, k, k + dk)
    )
    d1 = (hi - lo) / (2.0 * dk)
    d2 = (hi - 2.0 * mid + lo) / dk**2
    return (d2 - d1) * np.exp(-k)


def from_calls(K: ArrayLike, C: ArrayLike, D: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    K, C = np.asarray(K, dtype=float), np.asarray(C, dtype=float)
    h = np.diff(K)
    slope = np.diff(C) / h
    return K[1:-1], 2.0 * np.diff(slope) / (h[1:] + h[:-1]) / D


def log_moments(k: ArrayLike, p: ArrayLike) -> Moments:
    k, p = np.asarray(k, dtype=float), np.asarray(p, dtype=float)
    base = np.exp(-k) * p
    raw = [-trapezoid(base, k)]
    for j in (2, 3, 4):
        raw.append(trapezoid((j * (j - 1) * k ** (j - 2) - j * k ** (j - 1)) * base, k))
    return Moments.from_raw(*raw)


def smile_moments(
    w: Callable[[np.ndarray], np.ndarray], width: float = 12.0, num: int = 20001
) -> Moments:
    sd = float(np.sqrt(w(np.zeros(1))[0]))
    k = np.linspace(-width * sd, width * sd, num)
    k = np.union1d(k, [0.0])
    return log_moments(k, otm(k, w(k)))
