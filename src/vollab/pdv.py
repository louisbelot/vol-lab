from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares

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


TSPL_START = np.array([1.0, 0.02, 1.5, 0.05])
EXP2_START = np.array([50.0, 5.0, 0.5, 20.0, 2.0, 0.5])


def _to_z(family, x):
    x = np.asarray(x, dtype=float)
    if family == "tspl":
        return np.array([x[0], np.log(x[1]), x[2], np.log(x[3])])
    return np.array([np.log(x[0]), np.log(x[1]), x[2], np.log(x[3]), np.log(x[4]), x[5]])


def _to_x(family, z):
    if family == "tspl":
        return np.array([z[0], np.exp(z[1]), z[2], np.exp(z[3])])
    return np.array([np.exp(z[0]), np.exp(z[1]), z[2], np.exp(z[3]), np.exp(z[4]), z[5]])


def _bounds(family):
    if family == "tspl":
        lo = [0.0, np.log(1e-4), 0.0, np.log(1e-4)]
        hi = [5.0, 0.0, 5.0, 0.0]
    else:
        lo = [np.log(0.5), np.log(0.5), 0.0] * 2
        hi = [np.log(2000.0), np.log(2000.0), 1.0] * 2
    return np.array(lo), np.array(hi)


class Fit(NamedTuple):
    family: str
    x: np.ndarray
    beta: np.ndarray
    r2: float


def r2(y: np.ndarray, f: np.ndarray) -> float:
    return float(1.0 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2))


def predict(fit: Fit, r: np.ndarray) -> np.ndarray:
    return design(r, *weights(fit.family, fit.x)) @ fit.beta


def fit(
    r: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray | None = None,
    family: str = "tspl",
    x0: np.ndarray | None = None,
) -> Fit:
    y = np.asarray(y, dtype=float)[LAGS - 1 :]
    keep = np.ones(len(y), bool) if mask is None else np.asarray(mask)[LAGS - 1 :]
    target = y[keep]

    def ols(x):
        X = design(r, *weights(family, x))[keep]
        return X, np.linalg.lstsq(X, target, rcond=None)[0]

    def resid(z):
        X, b = ols(_to_x(family, z))
        return X @ b - target

    lo, hi = _bounds(family)
    if x0 is None:
        x0 = TSPL_START if family == "tspl" else EXP2_START
    z0 = np.clip(_to_z(family, x0), lo + 1e-9, hi - 1e-9)
    sol = least_squares(resid, z0, bounds=(lo, hi), x_scale="jac")
    x = _to_x(family, sol.x)
    X, b = ols(x)
    return Fit(family, x, b, r2(target, X @ b))


class Model(NamedTuple):
    beta0: float
    beta1: float
    beta2: float
    lam1: tuple[float, float]
    theta1: float
    lam2: tuple[float, float]
    theta2: float
    beta12: float = 0.0
    sigma_max: float = 1.5


GL_TABLE8 = Model(0.026, -0.138, 0.69, (62.11, 32.25), 0.23, (9.57, 3.51), 0.99)


def model(f: Fit, **kw) -> Model:
    if f.family != "exp2":
        raise ValueError("only exponential kernels give a Markovian model")
    x, b = f.x.tolist(), f.beta.tolist()
    return Model(b[0], b[1], b[2], (x[0], x[1]), x[2], (x[3], x[4]), x[5], **kw)


def factors(m: Model, r: np.ndarray) -> np.ndarray:
    tail = np.asarray(r, dtype=float)[-LAGS:][::-1]
    R1 = [expo(lam, len(tail)) @ tail / DT for lam in m.lam1]
    R2 = [expo(lam, len(tail)) @ tail**2 / DT for lam in m.lam2]
    return np.array(R1 + R2)


def vol(m: Model, R: np.ndarray) -> np.ndarray:
    R1 = (1.0 - m.theta1) * R[0] + m.theta1 * R[1]
    R2 = (1.0 - m.theta2) * R[2] + m.theta2 * R[3]
    s = m.beta0 + m.beta1 * R1 + m.beta2 * np.sqrt(R2) + m.beta12 * np.maximum(R1, 0.0) ** 2
    return np.clip(s, 0.0, m.sigma_max)
