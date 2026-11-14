from __future__ import annotations

import numpy as np

DT = 1.0 / 252.0
LAGS = 1000


def tspl(alpha: float, delta: float, n: int = LAGS, dt: float = DT) -> np.ndarray:
    w = (dt * np.arange(n) + delta) ** -alpha
    return w / w.sum()


def expo(lam: float, n: int = LAGS, dt: float = DT) -> np.ndarray:
    w = np.exp(-lam * dt * np.arange(n))
    return w / w.sum()


def exp2(lam: tuple[float, float], theta: float, n: int = LAGS, dt: float = DT) -> np.ndarray:
    return (1.0 - theta) * expo(lam[0], n, dt) + theta * expo(lam[1], n, dt)


def features(
    r: np.ndarray, w1: np.ndarray, w2: np.ndarray, dt: float = DT
) -> tuple[np.ndarray, np.ndarray]:
    return np.convolve(r, w1, "valid") / dt, np.convolve(r * r, w2, "valid") / dt


def design(r: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    R1, R2 = features(r, w1, w2)
    return np.column_stack([np.ones_like(R1), R1, np.sqrt(R2)])


def weights(family: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if family == "tspl":
        return tspl(x[0], x[1]), tspl(x[2], x[3])
    if family == "exp2":
        return exp2((x[0], x[1]), x[2]), exp2((x[3], x[4]), x[5])
    raise ValueError(f"unknown kernel family {family!r}")
