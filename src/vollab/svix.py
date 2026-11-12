from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike


def strip(K: ArrayLike, Q: ArrayLike, F: float, T: float, D: float = 1.0) -> float:
    K, Q = np.asarray(K, dtype=float), np.asarray(Q, dtype=float)
    K0 = K[np.searchsorted(K, F, side="right") - 1]
    return float((2.0 * np.sum(np.gradient(K) * Q) / (D * F * F) - (1.0 - K0 / F) ** 2) / T)


def from_cf(cf: Callable[[np.ndarray], np.ndarray], T: float) -> float:
    return float((cf(np.array([-2j]))[0].real - 1.0) / T)


def log_contract(cf: Callable[[np.ndarray], np.ndarray], T: float, h: float = 1e-4) -> float:
    lp = np.log(cf(np.array([-h, h]))).imag
    return float(-(lp[1] - lp[0]) / h / T)


def premium_bound(svix2: float, S: float, F: float, D: float) -> float:
    return D * (F / S) ** 2 * svix2


def simple_variance(F: np.ndarray, T: float) -> np.ndarray:
    return np.sum(np.diff(F, axis=0) ** 2, axis=0) / (F[0] ** 2 * T)


def log_variance(F: np.ndarray, T: float) -> np.ndarray:
    return np.sum(np.diff(np.log(F), axis=0) ** 2, axis=0) / T
