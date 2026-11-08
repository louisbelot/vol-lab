from __future__ import annotations

from collections import deque
from functools import cache

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from vollab.asian import geometric
from vollab.bs import Kind, payoff_sign
from vollab.mc import MCResult, Seed


@cache
def bridge_plan(d: int) -> tuple[tuple[int, int, int], ...]:
    plan = []
    todo = deque([(-1, d - 1)])
    while todo:
        lo, hi = todo.popleft()
        if hi - lo < 2:
            continue
        m = (lo + hi) // 2
        plan.append((m, lo, hi))
        todo += [(lo, m), (m, hi)]
    return tuple(plan)


def brownian(z: np.ndarray, t: np.ndarray, bridge: bool = True) -> np.ndarray:
    if not bridge:
        return np.cumsum(z * np.sqrt(np.diff(t, prepend=0.0)), axis=1)
    W = np.empty_like(z)
    W[:, -1] = np.sqrt(t[-1]) * z[:, 0]
    for k, (m, lo, hi) in enumerate(bridge_plan(len(t)), start=1):
        t_lo, W_lo = (0.0, 0.0) if lo < 0 else (t[lo], W[:, lo])
        span = t[hi] - t_lo
        a, b = (t[hi] - t[m]) / span, (t[m] - t_lo) / span
        W[:, m] = a * W_lo + b * W[:, hi] + np.sqrt((t[m] - t_lo) * a) * z[:, k]
    return W


def sobol_normals(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    m = int(np.log2(n))
    if 2**m != n:
        raise ValueError(f"n must be a power of two for a balanced Sobol set, got {n}")
    return ndtri(qmc.Sobol(d, scramble=True, seed=rng).random_base2(m))


def asian(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    n_fix: int = 64,
    n_paths: int = 4096,
    n_rep: int = 16,
    bridge: bool = True,
    control: bool = False,
    seed: Seed = None,
) -> MCResult:
    w = payoff_sign(kind)
    rng = np.random.default_rng(seed)
    t = T * np.arange(1, n_fix + 1) / n_fix
    disc = np.exp(-r * T)
    drift = (r - q - 0.5 * sigma**2) * t
    ys, xs = [], []
    for _ in range(n_rep):
        log_s = np.log(S) + drift + sigma * brownian(sobol_normals(n_paths, n_fix, rng), t, bridge)
        ys.append(disc * np.maximum(w * (np.exp(log_s).mean(axis=1) - K), 0.0))
        xs.append(disc * np.maximum(w * (np.exp(log_s.mean(axis=1)) - K), 0.0))
    y, x = np.array(ys), np.array(xs)
    est = y.mean(axis=1)
    if control:
        xc = x - x.mean()
        b = np.sum(xc * (y - y.mean())) / np.sum(xc * xc)
        est = est - b * (x.mean(axis=1) - geometric(S, K, T, r, sigma, q, kind, n_fix))
    return MCResult(float(est.mean()), float(est.std(ddof=1) / np.sqrt(n_rep)), y.size)
