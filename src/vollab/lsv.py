from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from vollab import core
from vollab.core import Backend, Floor
from vollab.heston import Heston
from vollab.heston_mc import qe_variance
from vollab.mc import Seed

LocalVariance = Callable[[float, np.ndarray], np.ndarray]
Estimator = Literal["kernel", "conditional"]


class Extremes(NamedTuple):
    end: np.ndarray
    low: np.ndarray
    high: np.ndarray


@dataclass(frozen=True)
class Leverage:
    t: np.ndarray
    grids: tuple[np.ndarray, ...]
    values: tuple[np.ndarray, ...]
    extremes: Extremes | None = None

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
    floor: Floor = "silverman",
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
        ev = gaussian_mean(mu, s, v, coarse, smooth * width_floor(s, h, floor))
    keep = np.isfinite(ev) & (ev > 0.0)
    fine = np.linspace(lo, hi, n_lv)
    return fine, np.sqrt(lv(fine) / np.interp(fine, coarse[keep], ev[keep]))


def check_floor(floor: Floor) -> None:
    if floor not in ("silverman", "width"):
        raise ValueError(f"floor must be 'silverman' or 'width', got {floor!r}")


def width_floor(s: np.ndarray, h: float, floor: Floor) -> float:
    return h if floor == "silverman" else float(np.sqrt(np.mean(s * s)))


class Watcher:
    def __init__(self, t: np.ndarray, n_paths: int, monitor: int | None, carry: float = 0.0):
        n_steps = len(t) - 1
        if monitor is not None and (monitor < 1 or n_steps % monitor):
            raise ValueError(f"{n_steps} steps do not split into fixing blocks of {monitor}")
        self.every = monitor
        self.drift = carry * np.asarray(t)
        self.low = np.full(n_paths, np.inf)
        self.high = np.full(n_paths, -np.inf)

    def see(self, i: int, x: np.ndarray) -> None:
        if self.every is not None and (i + 1) % self.every == 0:
            np.minimum(self.low, x + self.drift[i + 1], out=self.low)
            np.maximum(self.high, x + self.drift[i + 1], out=self.high)

    def done(self, x: np.ndarray) -> Extremes | None:
        if self.every is None:
            return None
        return Extremes(x + self.drift[-1], self.low, self.high)


def extremes(watch: np.ndarray | None) -> Extremes | None:
    return None if watch is None else Extremes(*watch)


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
    backend: Backend = "numpy",
    threads: int = 0,
    k_lim: float | None = None,
    n_k: int = 801,
    floor: Floor = "silverman",
    monitor: int | None = None,
    carry: float = 0.0,
) -> Leverage:
    t = np.asarray(t, dtype=float)
    if t[0] != 0.0 or np.any(np.diff(t) <= 0.0):
        raise ValueError("times must start at 0 and increase")
    if estimator not in ("kernel", "conditional"):
        raise ValueError(f"estimator must be 'kernel' or 'conditional', got {estimator!r}")
    cond = estimator == "conditional"
    if cond and abs(h.rho) >= 1.0:
        raise ValueError("the conditional estimator needs |rho| < 1")
    check_floor(floor)
    watcher = Watcher(t, n_paths, monitor, carry)
    if core.use_cpp(backend):
        if k_lim is None:
            k_lim = max(8.0 * np.sqrt(max(h.v0, h.theta) * t[-1]), 0.25)
        table = lv_table(lv, t, k_lim, n_k)
        run = (n_grid, n_lv, kappa, 1e-3, cond, smooth, seed, threads, floor, monitor, carry)
        lo, hi, L, watch = core.lsv_calibrate(h, t, (-k_lim, k_lim), table, n_paths, *run)
        return from_uniform(t, lo, hi, L, extremes(watch))
    rng = np.random.default_rng(seed)
    x = np.zeros(n_paths)
    v = np.full(n_paths, h.v0)
    mu = sd = None
    grids, values = [], []
    for i, (t0, t1) in enumerate(zip(t[:-1], t[1:], strict=True)):
        tm = 0.5 * (t0 + t1)
        grid, L = leverage_slice(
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
        x, v, mu, sd = move(h, x, v, np.interp(x, grid, L), t1 - t0, rng)
        watcher.see(i, x)
        if not cond:
            mu = None
    return Leverage(t, tuple(grids), tuple(values), watcher.done(x))


def _finite(k: np.ndarray, row: np.ndarray) -> np.ndarray:
    ok = np.isfinite(row) & (row >= 0.0)
    if not ok.any():
        raise ValueError("local variance is not finite anywhere on the strike table")
    return row if ok.all() else np.interp(k, k[ok], row[ok])


def lv_table(lv: LocalVariance, t: np.ndarray, k_lim: float, n_k: int) -> np.ndarray:
    k = np.linspace(-k_lim, k_lim, n_k)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.array([_finite(k, lv(tm, k)) for tm in 0.5 * (t[:-1] + t[1:])])


def from_uniform(
    t: np.ndarray, lo: np.ndarray, hi: np.ndarray, L: np.ndarray, ext: Extremes | None = None
) -> Leverage:
    grids, values = [], []
    for a, b, row in zip(lo, hi, L, strict=True):
        degenerate = a == b
        grids.append(np.array([a]) if degenerate else np.linspace(a, b, L.shape[1]))
        values.append(row[:1] if degenerate else row)
    return Leverage(t, tuple(grids), tuple(values), ext)


def to_uniform(lev: Leverage, n_steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grids, vals = lev.grids[:n_steps], lev.values[:n_steps]
    n = max(len(g) for g in grids)
    lo = np.array([g[0] for g in grids])
    hi = np.array([g[-1] for g in grids])
    L = np.array(
        [np.interp(np.linspace(g[0], g[-1], n), g, y) for g, y in zip(grids, vals, strict=True)]
    )
    return lo, hi, L


def paths(
    h: Heston,
    lev: Leverage,
    n_paths: int,
    n_steps: int | None = None,
    every: int = 1,
    seed: Seed = None,
    backend: Backend = "numpy",
    threads: int = 0,
) -> np.ndarray:
    n_steps = lev.n_steps if n_steps is None else n_steps
    if n_steps > lev.n_steps:
        raise ValueError(f"leverage covers {lev.n_steps} steps, asked for {n_steps}")
    if n_steps % every:
        raise ValueError(f"{n_steps} steps do not split into blocks of {every}")
    if core.use_cpp(backend):
        lo, hi, L = to_uniform(lev, n_steps)
        return core.lsv_paths(h, lev.t[: n_steps + 1], lo, hi, L, n_paths, every, seed, threads)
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
