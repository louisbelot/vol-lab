from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares

from vollab.iv import implied_vol
from vollab.vixmodel import Law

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


def _normals(rng, n_paths):
    if n_paths % 2:
        return rng.standard_normal(n_paths)
    z = rng.standard_normal(n_paths // 2)
    return np.concatenate([z, -z])


def evolve(
    m: Model,
    R: np.ndarray,
    n_steps: int,
    h: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    R = np.array(R, dtype=float)
    a1 = np.exp(-np.asarray(m.lam1) * h)[:, None]
    a2 = np.exp(-np.asarray(m.lam2) * h)[:, None]
    x = np.zeros(R.shape[1])
    var = np.zeros(R.shape[1])
    for _ in range(n_steps):
        s = vol(m, R)
        dW = np.sqrt(h) * _normals(rng, R.shape[1])
        x += s * dW - 0.5 * s * s * h
        var += s * s * h
        R[:2] = a1 * R[:2] + (1.0 - a1) / h * (s * dW)
        R[2:] = a2 * R[2:] + (1.0 - a2) * (s * s)
    return R, x, var


class Paths(NamedTuple):
    days: np.ndarray
    x: np.ndarray
    R: np.ndarray


def simulate(
    m: Model,
    R0: np.ndarray,
    days: list[int] | np.ndarray,
    n_paths: int,
    steps_per_day: int = 4,
    seed: int = 0,
) -> Paths:
    days = np.asarray(days, dtype=int)
    if np.any(np.diff(days) <= 0) or days[0] <= 0:
        raise ValueError("days must be positive and increasing")
    rng = np.random.default_rng(seed)
    h = DT / steps_per_day
    R = np.repeat(np.asarray(R0, dtype=float)[:, None], n_paths, axis=1)
    x = np.zeros(n_paths)
    xs, Rs, done = [], [], 0
    for d in days:
        R, dx, _ = evolve(m, R, (d - done) * steps_per_day, h, rng)
        x = x + dx
        xs.append(x)
        Rs.append(R)
        done = d
    return Paths(days, np.array(xs), np.array(Rs))


def otm(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    k = np.asarray(k, dtype=float)
    ST = np.exp(x)[:, None]
    K = np.exp(k)
    return np.where(k >= 0.0, np.maximum(ST - K, 0.0), np.maximum(K - ST, 0.0)).mean(axis=0)


def smile_iv(x: np.ndarray, k: np.ndarray, T: float) -> np.ndarray:
    k = np.asarray(k, dtype=float)
    px = otm(x, k)
    call = implied_vol(px, 1.0, np.exp(k), T, 0.0, 0.0, "call")
    put = implied_vol(px, 1.0, np.exp(k), T, 0.0, 0.0, "put")
    return np.where(k >= 0.0, call, put)


def frozen_variance(m: Model, R: np.ndarray, n_steps: int, h: float) -> np.ndarray:
    R = np.array(R, dtype=float)
    a1 = np.exp(-np.asarray(m.lam1) * h)[:, None]
    a2 = np.exp(-np.asarray(m.lam2) * h)[:, None]
    var = np.zeros(R.shape[1])
    for _ in range(n_steps):
        s = vol(m, R)
        var += s * s * h
        R[:2] *= a1
        R[2:] = a2 * R[2:] + (1.0 - a2) * (s * s)
    return var


def _z(u):
    sd = u.std(axis=-1, keepdims=True)
    return (u - u.mean(axis=-1, keepdims=True)) / np.where(sd > 0, sd, np.inf)


def basis(m: Model, R: np.ndarray, frozen: np.ndarray) -> np.ndarray:
    u = _z(np.vstack([R[0], R[1], np.sqrt(R[2]), np.sqrt(R[3])]))
    s = vol(m, R)
    d = _z(frozen)
    i, j = np.triu_indices(4)
    return np.vstack([np.ones(R.shape[1]), u, u[i] * u[j], s, s**2, s**3, d, d**2, d**3]).T


def vix_squared(
    m: Model,
    R: np.ndarray,
    window: int,
    steps_per_day: int = 4,
    seed: int = 1,
    calendar: float = 30.0 / 365.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n, h = window * steps_per_day, DT / steps_per_day
    _, _, var = evolve(m, R, n, h, rng)
    X = basis(m, R, frozen_variance(m, R, n, h))
    coef = np.linalg.lstsq(X, var, rcond=None)[0]
    return np.maximum(X @ coef, 0.0) / calendar


def vix_law(
    m: Model,
    R0: np.ndarray,
    days: int,
    window: int,
    n_paths: int,
    steps_per_day: int = 4,
    seed: int = 0,
) -> Law:
    p = simulate(m, R0, [days], n_paths, steps_per_day, seed)
    v2 = vix_squared(m, p.R[0], window, steps_per_day, seed + 1)
    return Law(np.sqrt(v2), np.full(n_paths, 1.0 / n_paths))


class Slice(NamedTuple):
    days: int
    T: float
    k: np.ndarray
    iv: np.ndarray


BETAS = ("beta0", "beta1", "beta2", "beta12")


def model_ivs(
    m: Model, R0: np.ndarray, slices: list[Slice], n_paths: int, steps_per_day: int, seed: int
) -> list[np.ndarray]:
    p = simulate(m, R0, [s.days for s in slices], n_paths, steps_per_day, seed)
    return [smile_iv(x, s.k, s.T) for x, s in zip(p.x, slices, strict=True)]


def calibrate(
    m: Model,
    R0: np.ndarray,
    slices: list[Slice],
    free: tuple[str, ...] = BETAS,
    n_paths: int = 40_000,
    steps_per_day: int = 4,
    seed: int = 0,
) -> Model:
    def at(z):
        return m._replace(**{f: float(v) for f, v in zip(free, z, strict=True)})

    def resid(z):
        ivs = model_ivs(at(z), R0, slices, n_paths, steps_per_day, seed)
        e = np.concatenate([iv - s.iv for iv, s in zip(ivs, slices, strict=True)])
        return np.nan_to_num(e, nan=1.0)

    z0 = np.array([getattr(m, f) for f in free], dtype=float)
    sol = least_squares(resid, z0, diff_step=1e-3, x_scale="jac")
    return at(sol.x)
