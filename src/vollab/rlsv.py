from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gamma

from vollab import lsv, rough_heston
from vollab import rbergomi as rb
from vollab.lsv import Estimator, Leverage, LocalVariance
from vollab.mc import Seed
from vollab.rbergomi import RoughBergomi

CHUNK = 20_000


class Drivers(NamedTuple):
    V: np.ndarray
    dW: np.ndarray


@dataclass(frozen=True)
class Lift:
    c: np.ndarray
    x: np.ndarray

    def gram(self, t: float) -> np.ndarray:
        s = self.x[:, None] + self.x[None, :]
        return -np.expm1(-s * t) / s

    def variance(self, t: ArrayLike) -> np.ndarray:
        return np.array([self.c @ self.gram(u) @ self.c for u in np.atleast_1d(t)])

    def step_cov(self, dt: float) -> np.ndarray:
        n = len(self.x)
        C = np.empty((n + 1, n + 1))
        C[0, 0] = dt
        C[0, 1:] = C[1:, 0] = -np.expm1(-self.x * dt) / self.x
        C[1:, 1:] = self.gram(dt)
        return C


def lift(H: float, n: int, T: float) -> Lift:
    c, x = rough_heston.kernel_fit(H, n, T)
    return Lift(c * np.sqrt(2.0 * H) * gamma(H + 0.5), x)


def drivers(
    m: RoughBergomi, T: float, n_steps: int, n_paths: int, seed: Seed = None, chunk: int = CHUNK
) -> Drivers:
    rng = np.random.default_rng(seed)
    xi = m.forward_variance(np.linspace(0.0, T, n_steps + 1))[:, None]
    V = np.empty((n_steps + 1, n_paths), dtype=np.float32)
    dW = np.empty((n_steps, n_paths), dtype=np.float32)
    for a in range(0, n_paths, chunk):
        b = min(a + chunk, n_paths)
        Y, dw, var = rb.volterra(m.H, T, n_steps, b - a, "hybrid", rng)
        V[:, a:b] = xi * np.exp(m.eta * Y.T - 0.5 * m.eta**2 * var[:, None])
        dW[:, a:b] = dw.T
    return Drivers(V, dW)


def sqrt_psd(C: np.ndarray) -> np.ndarray:
    w, U = np.linalg.eigh(C)
    return U * np.sqrt(np.clip(w, 0.0, None))


def lifted(
    m: RoughBergomi, lf: Lift, T: float, n_steps: int, n_paths: int, rng: np.random.Generator
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    dt = T / n_steps
    t = np.linspace(0.0, T, n_steps + 1)
    drift = m.forward_variance(t) * np.exp(-0.5 * m.eta**2 * lf.variance(t))
    decay = np.exp(-lf.x * dt)
    A = sqrt_psd(lf.step_cov(dt))
    Z = np.zeros((n_paths, len(lf.x)))
    for i in range(n_steps):
        v = drift[i] * np.exp(m.eta * (Z @ lf.c))
        g = rng.standard_normal((n_paths, len(lf.x) + 1)) @ A.T
        Z = Z * decay + g[:, 1:]
        yield v, g[:, 0]


def hybrid(
    m: RoughBergomi, T: float, n_steps: int, n_paths: int, rng: np.random.Generator
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    d = drivers(m, T, n_steps, n_paths, rng)
    for i in range(n_steps):
        yield d.V[i].astype(float), d.dW[i].astype(float)


def variance_paths(m, lf, T, n_steps, n_paths, rng):
    if lf is None:
        return hybrid(m, T, n_steps, n_paths, rng)
    return lifted(m, lf, T, n_steps, n_paths, rng)


def move(
    rho: float,
    x: np.ndarray,
    v: np.ndarray,
    dw: np.ndarray,
    L: np.ndarray,
    dt: float,
    z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sv = L * np.sqrt(v)
    mu = x - 0.5 * sv * sv * dt + rho * sv * dw
    sd = np.sqrt((1.0 - rho * rho) * dt) * sv
    return mu + sd * z, mu, sd


def _check(n_steps: int, estimator: str, rho: float) -> bool:
    if n_steps < 1:
        raise ValueError(f"need at least one step, got {n_steps}")
    if estimator not in ("kernel", "conditional"):
        raise ValueError(f"estimator must be 'kernel' or 'conditional', got {estimator!r}")
    cond = estimator == "conditional"
    if cond and abs(rho) >= 1.0:
        raise ValueError("the conditional estimator needs |rho| < 1")
    return cond


def calibrate(
    m: RoughBergomi,
    lv: LocalVariance,
    T: float,
    n_steps: int,
    n_paths: int,
    n_grid: int = 81,
    n_lv: int = 401,
    kappa: float = 1.5,
    seed: Seed = None,
    estimator: Estimator = "kernel",
    smooth: float = 0.1,
    lf: Lift | None = None,
) -> Leverage:
    cond = _check(n_steps, estimator, m.rho)
    rng = np.random.default_rng(seed)
    t = lsv.time_grid(T, n_steps)
    dt = T / n_steps
    x = np.zeros(n_paths)
    mu = sd = None
    grids, values = [], []
    for i, (v, dw) in enumerate(variance_paths(m, lf, T, n_steps, n_paths, rng)):
        tm = 0.5 * (t[i] + t[i + 1])
        grid, L = lsv.leverage_slice(
            x, v, lambda k, tm=tm: lv(tm, k), n_grid, n_lv, kappa, mu=mu, s=sd, smooth=smooth
        )
        grids.append(grid)
        values.append(L)
        z = rng.standard_normal(n_paths)
        x, mu, sd = move(m.rho, x, v, dw, np.interp(x, grid, L), dt, z)
        if not cond:
            mu = None
    return Leverage(t, tuple(grids), tuple(values))


def paths(
    m: RoughBergomi,
    lev: Leverage,
    n_paths: int,
    every: int = 1,
    seed: Seed = None,
    chunk: int = CHUNK,
    lf: Lift | None = None,
) -> np.ndarray:
    n = lev.n_steps
    T = float(lev.t[-1])
    dt = T / n
    if not np.allclose(np.diff(lev.t), dt, rtol=1e-9, atol=0.0):
        raise ValueError("rough paths need a uniform time grid")
    if n % every:
        raise ValueError(f"{n} steps do not split into blocks of {every}")
    rng = np.random.default_rng(seed)
    out = np.zeros((n // every + 1, n_paths))
    for a in range(0, n_paths, chunk):
        b = min(a + chunk, n_paths)
        x = np.zeros(b - a)
        for i, (v, dw) in enumerate(variance_paths(m, lf, T, n, b - a, rng)):
            z = rng.standard_normal(b - a)
            x, _, _ = move(m.rho, x, v, dw, lev(i, x), dt, z)
            if (i + 1) % every == 0:
                out[(i + 1) // every, a:b] = x
    return out
