from __future__ import annotations

from collections.abc import Callable

import numpy as np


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


def leverage_slice(
    x: np.ndarray,
    v: np.ndarray,
    lv: Callable[[np.ndarray], np.ndarray],
    n_grid: int = 81,
    kappa: float = 1.5,
    tail: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    h = bandwidth(x, kappa)
    if h == 0.0:
        grid = x[:1].copy()
        ev = np.array([v.mean()])
    else:
        lo, hi = np.quantile(x, [tail, 1.0 - tail])
        grid = np.linspace(lo, hi, n_grid)
        ev = conditional_mean(x, v, grid, h)
        keep = np.isfinite(ev) & (ev > 0.0)
        grid, ev = grid[keep], ev[keep]
    return grid, np.sqrt(lv(grid) / ev)
