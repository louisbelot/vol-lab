from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.special import ndtr

from vollab import core
from vollab.bs import Kind, payoff_sign
from vollab.core import Backend

Seed = int | np.random.Generator | None


class MCResult(NamedTuple):
    price: float
    stderr: float
    n: int


def estimate(y: np.ndarray, x: np.ndarray | None = None, x_mean: float = 0.0) -> MCResult:
    if x is not None:
        xc = x - x.mean()
        b = np.dot(xc, y - y.mean()) / np.dot(xc, xc)
        y = y - b * (x - x_mean)
    n = len(y)
    return MCResult(float(y.mean()), float(y.std(ddof=1) / np.sqrt(n)), n)


def european(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    n_paths: int = 100_000,
    antithetic: bool = False,
    control: bool = False,
    seed: Seed = None,
) -> MCResult:
    w = payoff_sign(kind)
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)
    n = n_paths // 2 if antithetic else n_paths
    z = rng.standard_normal(n)
    drift = (r - q - 0.5 * sigma**2) * T
    vol = sigma * np.sqrt(T)

    def sample(z):
        ST = S * np.exp(drift + vol * z)
        return disc * np.maximum(w * (ST - K), 0.0), disc * ST

    y, x = sample(z)
    if antithetic:
        y2, x2 = sample(-z)
        y, x = 0.5 * (y + y2), 0.5 * (x + x2)
    if control:
        return estimate(y, x, S * np.exp(-q * T))
    return estimate(y)


def geometric_asian(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    n_fix: int = 252,
) -> float:
    w = payoff_sign(kind)
    n = n_fix
    mu = np.log(S) + (r - q - 0.5 * sigma**2) * T * (n + 1) / (2 * n)
    sd = sigma * np.sqrt(T * (n + 1) * (2 * n + 1) / (6 * n * n))
    d1 = (mu - np.log(K) + sd * sd) / sd
    d2 = d1 - sd
    fwd = np.exp(mu + 0.5 * sd * sd)
    return float(np.exp(-r * T) * w * (fwd * ndtr(w * d1) - K * ndtr(w * d2)))


def gbm_averages(
    S: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    n_fix: int,
    n_paths: int,
    antithetic: bool = False,
    seed: Seed = None,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_paths // 2 if antithetic else n_paths
    dt = T / n_fix
    drift = (r - q - 0.5 * sigma**2) * dt
    vol = sigma * np.sqrt(dt)

    signs = (1.0, -1.0) if antithetic else (1.0,)
    log_s = np.full((len(signs), n), np.log(S))
    arith = np.zeros_like(log_s)
    geo = np.zeros_like(log_s)
    sign = np.array(signs)[:, None]
    for _ in range(n_fix):
        log_s += drift + vol * sign * rng.standard_normal(n)
        arith += np.exp(log_s)
        geo += log_s
    return arith / n_fix, np.exp(geo / n_fix)


def arithmetic_asian(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    n_fix: int = 252,
    n_paths: int = 100_000,
    antithetic: bool = False,
    control: bool = False,
    seed: Seed = None,
    backend: Backend = "numpy",
) -> MCResult:
    w = payoff_sign(kind)
    sim = core.gbm_averages if core.use_cpp(backend) else gbm_averages
    arith, geo = sim(S, T, r, q, sigma, n_fix, n_paths, antithetic, seed)
    disc = np.exp(-r * T)
    y = (disc * np.maximum(w * (arith - K), 0.0)).mean(axis=0)
    if not control:
        return estimate(y)
    x = (disc * np.maximum(w * (geo - K), 0.0)).mean(axis=0)
    return estimate(y, x, geometric_asian(S, K, T, r, sigma, q, kind, n_fix))
