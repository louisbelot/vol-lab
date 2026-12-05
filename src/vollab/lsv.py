from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from vollab.heston import Heston
from vollab.heston_mc import qe_variance
from vollab.mc import Seed

LocalVariance = Callable[[float, np.ndarray], np.ndarray]
Estimator = Literal["kernel", "conditional"]


@dataclass(frozen=True)
class Leverage:
    t: np.ndarray
    grids: tuple[np.ndarray, ...]
    values: tuple[np.ndarray, ...]

    @property
    def n_steps(self) -> int:
        return len(self.grids)

    def __call__(self, i: int, x: np.ndarray) -> np.ndarray:
        return np.interp(x, self.grids[i], self.values[i])


def bandwidth(x: np.ndarray, kappa: float = 1.5) -> float:
    return kappa * float(np.std(x)) * len(x) ** -0.2


def conditional_mean(x: np.ndarray, y: np.ndarray, grid: np.ndarray, h: float) -> np.ndarray:
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    lo = np.searchsorted(xs, grid - h, "left")
    hi = np.searchsorted(xs, grid + h, "right")
    out = np.full(len(grid), np.nan)
    for j, (a, b) in enumerate(zip(lo, hi, strict=True)):
        w = (1.0 - ((xs[a:b] - grid[j]) / h) ** 2) ** 2
        s = w.sum()
        if s > 0.0:
            out[j] = w @ ys[a:b] / s
    return out


def gaussian_mean(
    mu: np.ndarray, s: np.ndarray, y: np.ndarray, grid: np.ndarray, h: float = 0.0
) -> np.ndarray:
    w = np.hypot(s, h)
    keep = w > 0.0
    mu, w, y = mu[keep], w[keep], y[keep]
    out = np.full(len(grid), np.nan)
    for j, g in enumerate(grid):
        d = np.exp(-0.5 * ((g - mu) / w) ** 2) / w
        tot = d.sum()
        if tot > 0.0:
            out[j] = d @ y / tot
    return out


def leverage_slice(
    x: np.ndarray,
    v: np.ndarray,
    lv: Callable[[np.ndarray], np.ndarray],
    n_grid: int = 81,
    n_lv: int = 401,
    kappa: float = 1.5,
    tail: float = 1e-3,
    mu: np.ndarray | None = None,
    s: np.ndarray | None = None,
    smooth: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    h = bandwidth(x, kappa)
    if h == 0.0:
        grid = x[:1].copy()
        return grid, np.sqrt(lv(grid) / v.mean())
    lo, hi = np.quantile(x, [tail, 1.0 - tail])
    coarse = np.linspace(lo, hi, n_grid)
    if mu is None:
        ev = conditional_mean(x, v, coarse, h)
    else:
        ev = gaussian_mean(mu, s, v, coarse, smooth * h)
    keep = np.isfinite(ev) & (ev > 0.0)
    fine = np.linspace(lo, hi, n_lv)
    return fine, np.sqrt(lv(fine) / np.interp(fine, coarse[keep], ev[keep]))


def move(
    h: Heston, x: np.ndarray, v: np.ndarray, L: np.ndarray, dt: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = rng.standard_normal(len(x))
    if h.xi == 0.0:
        vn = h.theta + (v - h.theta) * np.exp(-h.kappa * dt)
        vbar = 0.5 * (v + vn)
        mu = x - 0.5 * L * L * vbar * dt
        sd = L * np.sqrt(vbar * dt)
    else:
        vn, _ = qe_variance(h, v, dt, rng.random(len(x)))
        vbar = 0.5 * (v + vn)
        dw_v = (vn - v - h.kappa * (h.theta - vbar) * dt) / h.xi
        mu = x - 0.5 * L * L * vbar * dt + L * h.rho * dw_v
        sd = L * np.sqrt((1.0 - h.rho * h.rho) * vbar * dt)
    return mu + sd * z, vn, mu, sd


def step(
    h: Heston, x: np.ndarray, v: np.ndarray, L: np.ndarray, dt: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    x, v, _, _ = move(h, x, v, L, dt, rng)
    return x, v


def time_grid(T: float, n_steps: int, power: float = 1.0) -> np.ndarray:
    return T * np.linspace(0.0, 1.0, n_steps + 1) ** power


def calibrate(
    h: Heston,
    lv: LocalVariance,
    t: ArrayLike,
    n_paths: int,
    n_grid: int = 81,
    n_lv: int = 401,
    kappa: float = 1.5,
    seed: Seed = None,
    estimator: Estimator = "kernel",
    smooth: float = 0.1,
) -> Leverage:
    t = np.asarray(t, dtype=float)
    if t[0] != 0.0 or np.any(np.diff(t) <= 0.0):
        raise ValueError("times must start at 0 and increase")
    if estimator not in ("kernel", "conditional"):
        raise ValueError(f"estimator must be 'kernel' or 'conditional', got {estimator!r}")
    cond = estimator == "conditional"
    if cond and abs(h.rho) >= 1.0:
        raise ValueError("the conditional estimator needs |rho| < 1")
    rng = np.random.default_rng(seed)
    x = np.zeros(n_paths)
    v = np.full(n_paths, h.v0)
    mu = sd = None
    grids, values = [], []
    for t0, t1 in zip(t[:-1], t[1:], strict=True):
        tm = 0.5 * (t0 + t1)
        grid, L = leverage_slice(
            x, v, lambda k, tm=tm: lv(tm, k), n_grid, n_lv, kappa, mu=mu, s=sd, smooth=smooth
        )
        grids.append(grid)
        values.append(L)
        x, v, mu, sd = move(h, x, v, np.interp(x, grid, L), t1 - t0, rng)
        if not cond:
            mu = None
    return Leverage(t, tuple(grids), tuple(values))


def paths(
    h: Heston,
    lev: Leverage,
    n_paths: int,
    n_steps: int | None = None,
    every: int = 1,
    seed: Seed = None,
) -> np.ndarray:
    n_steps = lev.n_steps if n_steps is None else n_steps
    if n_steps > lev.n_steps:
        raise ValueError(f"leverage covers {lev.n_steps} steps, asked for {n_steps}")
    if n_steps % every:
        raise ValueError(f"{n_steps} steps do not split into blocks of {every}")
    rng = np.random.default_rng(seed)
    out = np.zeros((n_steps // every + 1, n_paths))
    x = out[0].copy()
    v = np.full(n_paths, h.v0)
    dt = np.diff(lev.t)
    for i in range(n_steps):
        x, v = step(h, x, v, lev(i, x), dt[i], rng)
        if (i + 1) % every == 0:
            out[(i + 1) // every] = x
    return out
