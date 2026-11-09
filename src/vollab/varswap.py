from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad
from scipy.special import log_ndtr, ndtr


def _otm_over_strike(k: float, w: float) -> float:
    sd = np.sqrt(w)
    d1 = -k / sd + 0.5 * sd
    if k < 0.0:
        return ndtr(sd - d1) - np.exp(log_ndtr(-d1) - k)
    return np.exp(log_ndtr(d1) - k) - ndtr(d1 - sd)


def total_variance(w: Callable[[np.ndarray], np.ndarray], k_max: float = np.inf) -> float:
    def f(k):
        return 2.0 * _otm_over_strike(k, np.asarray(w(np.array(k))).item())

    opts = dict(epsabs=1e-13, epsrel=1e-11, limit=200)
    return quad(f, -k_max, 0.0, **opts)[0] + quad(f, 0.0, k_max, **opts)[0]


def strip(K: ArrayLike, Q: ArrayLike, F: float, T: float, D: float = 1.0) -> float:
    K, Q = np.asarray(K, dtype=float), np.asarray(Q, dtype=float)
    K0 = K[np.searchsorted(K, F, side="right") - 1]
    return float((2.0 * np.sum(np.gradient(K) / K**2 * Q) / D - (F / K0 - 1.0) ** 2) / T)


def otm_strip(price: Callable[..., np.ndarray], K: ArrayLike, F: float) -> np.ndarray:
    K = np.asarray(K, dtype=float)
    k0 = np.searchsorted(K, F, side="right") - 1
    Q = np.where(K < K[k0], price(K, "put"), price(K, "call"))
    Q[k0] = 0.5 * (price(K[k0 : k0 + 1], "put")[0] + price(K[k0 : k0 + 1], "call")[0])
    return Q


def log_variance(r: ArrayLike) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    return 2.0 * (np.expm1(r) - r)


@dataclass(frozen=True, eq=False)
class ForwardVariance:
    T: np.ndarray
    W: np.ndarray

    def __post_init__(self):
        T, W = np.asarray(self.T, dtype=float), np.asarray(self.W, dtype=float)
        if T.ndim != 1 or T.shape != W.shape or len(T) == 0:
            raise ValueError("T and W must be 1-d and the same length")
        if not (T[0] > 0.0 and np.all(np.diff(T) > 0.0)):
            raise ValueError("T must be positive and increasing")
        if not (W[0] >= 0.0 and np.all(np.diff(W) >= 0.0)):
            raise ValueError("total variance must be non-negative and non-decreasing")
        object.__setattr__(self, "T", T)
        object.__setattr__(self, "W", W)

    @property
    def xi(self) -> np.ndarray:
        return np.diff(self.W, prepend=0.0) / np.diff(self.T, prepend=0.0)

    def __call__(self, t: ArrayLike) -> np.ndarray:
        i = np.searchsorted(self.T, np.asarray(t, dtype=float), side="right")
        return self.xi[np.minimum(i, len(self.T) - 1)]

    def scaled(self, factors: ArrayLike) -> ForwardVariance:
        f = np.ones_like(self.xi)
        f[: len(factors)] = factors
        return ForwardVariance(self.T, np.cumsum(self.xi * f * np.diff(self.T, prepend=0.0)))

    def minus(self, rate: float, floor: float = 1e-6) -> ForwardVariance:
        xi = np.maximum(self.xi - rate, floor)
        return ForwardVariance(self.T, np.cumsum(xi * np.diff(self.T, prepend=0.0)))

    def integral(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        inside = np.interp(t, np.r_[0.0, self.T], np.r_[0.0, self.W])
        return np.where(t > self.T[-1], self.W[-1] + self.xi[-1] * (t - self.T[-1]), inside)


def from_surface(w: Callable[[np.ndarray, float], np.ndarray], T: ArrayLike) -> ForwardVariance:
    T = np.asarray(T, dtype=float)
    return ForwardVariance(T, np.array([total_variance(lambda k, t=t: w(k, t)) for t in T]))
