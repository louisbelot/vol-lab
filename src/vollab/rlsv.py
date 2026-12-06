from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gamma

from vollab import core, lsv, rough_heston
from vollab import rbergomi as rb
from vollab.core import Backend, Floor
from vollab.lsv import Estimator, Leverage, LocalVariance, Watcher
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


def lift(H: float, n: int, T: float, norm: str = "l2") -> Lift:
    c, x = rough_heston.kernel_fit(H, n, T, norm)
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


def pivoted_cholesky(C: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    C = np.asarray(C, dtype=float)
    n = len(C)
    d0 = np.diag(C).copy()
    if np.any(d0 < 0.0):
        raise ValueError("covariance has a negative variance")
    scale = np.where(d0 > 0.0, d0, 1.0)
    d = d0.copy()
    R = np.zeros((n, n))
    free = np.ones(n, dtype=bool)
    for j in range(n):
        rel = np.where(free, d / scale, -np.inf)
        p = int(np.argmax(rel))
        if not rel[p] > tol:
            break
        free[p] = False
        R[p, j] = np.sqrt(d[p])
        rows = np.flatnonzero(free)
        R[rows, j] = (C[rows, p] - R[rows, :j] @ R[p, :j]) / R[p, j]
        d[rows] -= R[rows, j] ** 2
    return R


def rank(R: np.ndarray) -> int:
    cols = np.flatnonzero(np.any(R != 0.0, axis=0))
    return int(cols[-1]) + 1 if len(cols) else 0


def lift_arrays(m: RoughBergomi, lf: Lift, T: float, n_steps: int) -> core.LiftArrays:
    dt = T / n_steps
    t = np.linspace(0.0, T, n_steps + 1)
    drift = m.forward_variance(t) * np.exp(-0.5 * m.eta**2 * lf.variance(t))
    return core.LiftArrays(
        drift,
        lf.c,
        np.exp(-lf.x * dt),
        pivoted_cholesky(lf.step_cov(dt)),
        float(m.eta),
        float(m.rho),
    )


def lifted(
    m: RoughBergomi, lf: Lift, T: float, n_steps: int, n_paths: int, rng: np.random.Generator
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    a = lift_arrays(m, lf, T, n_steps)
    root = a.root[:, : rank(a.root)]
    Z = np.zeros((n_paths, len(lf.x)))
    for i in range(n_steps):
        v = a.drift[i] * np.exp(m.eta * (Z @ a.c))
        g = rng.standard_normal((n_paths, root.shape[1])) @ root.T
        Z = Z * a.decay + g[:, 1:]
        yield v, g[:, 0]


def hybrid(
    m: RoughBergomi, T: float, n_steps: int, n_paths: int, rng: np.random.Generator
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    d = drivers(m, T, n_steps, n_paths, rng)
    for i in range(n_steps):
        yield d.V[i].astype(float), d.dW[i].astype(float)


def variance_paths(
    m: RoughBergomi,
    lf: Lift | None,
    T: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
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


def _cpp(backend: Backend, lf: Lift | None) -> bool:
    cpp = core.use_cpp(backend)
    if cpp and lf is None:
        raise ValueError("the C++ core runs the lifted model only; pass lf")
    return cpp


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
    backend: Backend = "numpy",
    threads: int = 0,
    k_lim: float | None = None,
    n_k: int = 801,
    floor: Floor = "silverman",
    monitor: int | None = None,
    carry: float = 0.0,
) -> Leverage:
    cond = _check(n_steps, estimator, m.rho)
    lsv.check_floor(floor)
    t = lsv.time_grid(T, n_steps)
    watcher = Watcher(t, n_paths, monitor, carry)
    if _cpp(backend, lf):
        a = lift_arrays(m, lf, T, n_steps)
        if k_lim is None:
            k_lim = max(8.0 * np.sqrt(a.drift.max() * T), 0.25)
        table = lsv.lv_table(lv, t, k_lim, n_k)
        run = (n_grid, n_lv, kappa, 1e-3, cond, smooth, seed, threads, floor, monitor, carry)
        lo, hi, L, watch = core.rlsv_calibrate(a, t, (-k_lim, k_lim), table, n_paths, *run)
        return lsv.from_uniform(t, lo, hi, L, lsv.extremes(watch))
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    x = np.zeros(n_paths)
    mu = sd = None
    grids, values = [], []
    for i, (v, dw) in enumerate(variance_paths(m, lf, T, n_steps, n_paths, rng)):
        tm = 0.5 * (t[i] + t[i + 1])
        grid, L = lsv.leverage_slice(
            x,
            v,
            lambda k, tm=tm: lv(tm, k),
            n_grid,
            n_lv,
            kappa,
            mu=mu,
            s=sd,
            smooth=smooth,
            floor=floor,
        )
        grids.append(grid)
        values.append(L)
        z = rng.standard_normal(n_paths)
        x, mu, sd = move(m.rho, x, v, dw, np.interp(x, grid, L), dt, z)
        watcher.see(i, x)
        if not cond:
            mu = None
    return Leverage(t, tuple(grids), tuple(values), watcher.done(x))


def paths(
    m: RoughBergomi,
    lev: Leverage,
    n_paths: int,
    every: int = 1,
    seed: Seed = None,
    chunk: int = CHUNK,
    lf: Lift | None = None,
    backend: Backend = "numpy",
    threads: int = 0,
) -> np.ndarray:
    n = lev.n_steps
    T = float(lev.t[-1])
    dt = T / n
    if not np.allclose(np.diff(lev.t), dt, rtol=1e-9, atol=0.0):
        raise ValueError("rough paths need a uniform time grid")
    if n % every:
        raise ValueError(f"{n} steps do not split into blocks of {every}")
    if _cpp(backend, lf):
        lo, hi, L = lsv.to_uniform(lev, n)
        a = lift_arrays(m, lf, T, n)
        return core.rlsv_paths(a, lev.t, lo, hi, L, n_paths, every, seed, threads)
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
