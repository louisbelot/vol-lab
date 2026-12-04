from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike


class Box(NamedTuple):
    r: float
    F: float
    sd_r: float
    n: int


def box_rate(
    K: ArrayLike, call: ArrayLike, put: ArrayLike, T: float, weights: ArrayLike | None = None
) -> Box:
    K, call, put = (np.asarray(a, dtype=float) for a in (K, call, put))
    if len(K) < 3:
        raise ValueError("need three strikes quoted on both sides")
    w = np.ones_like(K) if weights is None else np.asarray(weights, dtype=float)
    sw = np.sqrt(w)
    A = np.c_[np.ones_like(K), -K] * sw[:, None]
    y = (call - put) * sw
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    cov = (res @ res / (len(K) - 2)) * np.linalg.inv(A.T @ A)
    a, DF = coef
    return Box(float(-np.log(DF) / T), float(a / DF), float(np.sqrt(cov[1, 1]) / (DF * T)), len(K))


def _ns_basis(T: np.ndarray, tau: float) -> np.ndarray:
    x = np.maximum(T, 1e-12) / tau
    f1 = -np.expm1(-x) / x
    return np.stack([np.ones_like(x), f1, f1 - np.exp(-x)], axis=-1)


class NelsonSiegel(NamedTuple):
    beta: np.ndarray
    tau: float
    cov: np.ndarray

    def __call__(self, T):
        return _ns_basis(np.asarray(T, dtype=float), self.tau) @ self.beta

    def sd(self, T):
        X = _ns_basis(np.asarray(T, dtype=float), self.tau)
        return np.sqrt(np.einsum("...i,ij,...j->...", X, self.cov, X))


def fit_nelson_siegel(T: ArrayLike, r: ArrayLike, sd: ArrayLike, tau: float = 1.0) -> NelsonSiegel:
    T, r, sd = (np.asarray(a, dtype=float) for a in (T, r, sd))
    X = _ns_basis(T, tau) / sd[:, None]
    beta, *_ = np.linalg.lstsq(X, r / sd, rcond=None)
    return NelsonSiegel(beta, tau, np.linalg.inv(X.T @ X))
