from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import cholesky
from scipy.signal import fftconvolve
from scipy.special import hyp2f1

from vollab.bs import norm_pdf
from vollab.iv import implied_vol
from vollab.mc import Seed

Scheme = Literal["hybrid", "exact"]


@dataclass(frozen=True)
class RoughBergomi:
    xi: float
    eta: float
    H: float
    rho: float

    def __post_init__(self):
        if not 0.0 < self.H < 0.5:
            raise ValueError(f"H must lie in (0, 1/2), got {self.H}")


class Paths(NamedTuple):
    t: np.ndarray
    S: np.ndarray
    V: np.ndarray


class SmileMC(NamedTuple):
    K: np.ndarray
    price: np.ndarray
    stderr: np.ndarray
    iv: np.ndarray
    iv_stderr: np.ndarray


def bstar(k: ArrayLike, alpha: float) -> np.ndarray:
    k = np.asarray(k, dtype=float)
    return ((k ** (alpha + 1) - (k - 1) ** (alpha + 1)) / (alpha + 1)) ** (1 / alpha)


def pair_cov(H: float, dt: float) -> np.ndarray:
    a = H - 0.5
    c = dt ** (a + 1) / (a + 1)
    return np.array([[dt, c], [c, dt ** (2 * a + 1) / (2 * a + 1)]])


def hybrid_kernel(H: float, dt: float, n: int) -> np.ndarray:
    g = np.zeros(n + 1)
    g[2:] = (bstar(np.arange(2, n + 1), H - 0.5) * dt) ** (H - 0.5)
    return g


def hybrid_variance(H: float, dt: float, n: int) -> np.ndarray:
    g = hybrid_kernel(H, dt, n)
    v = np.zeros(n + 1)
    v[1:] = 2 * H * (pair_cov(H, dt)[1, 1] + dt * np.cumsum(g[1:] ** 2))
    return v


def volterra_cov(H: float, s: ArrayLike, t: ArrayLike) -> np.ndarray:
    s, t = np.asarray(s, dtype=float), np.asarray(t, dtype=float)
    lo, hi = np.minimum(s, t), np.maximum(s, t)
    a = H - 0.5
    x = hi / lo
    return 2 * H * lo ** (2 * H) * x**a / (a + 1) * hyp2f1(1.0, -a, a + 2, 1.0 / x)


def exact_cov(H: float, t: np.ndarray) -> np.ndarray:
    s, u = np.meshgrid(t, t, indexing="ij")
    YY = volterra_cov(H, s, u)
    YW = np.sqrt(2 * H) / (H + 0.5) * (s ** (H + 0.5) - (s - np.minimum(s, u)) ** (H + 0.5))
    return np.block([[YY, YW], [YW.T, np.minimum(s, u)]])


def volterra(
    H: float,
    T: float,
    n_steps: int,
    n_paths: int,
    scheme: Scheme = "hybrid",
    seed: Seed = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_steps
    dt = T / n
    Y = np.zeros((n_paths, n + 1))
    if scheme == "hybrid":
        L = cholesky(pair_cov(H, dt), lower=True)
        z = rng.standard_normal((2, n_paths, n))
        dW = L[0, 0] * z[0]
        W1 = L[1, 0] * z[0] + L[1, 1] * z[1]
        conv = fftconvolve(dW, hybrid_kernel(H, dt, n)[None, :], axes=1)[:, 1 : n + 1]
        Y[:, 1:] = np.sqrt(2 * H) * (W1 + conv)
        return Y, dW, hybrid_variance(H, dt, n)
    if scheme == "exact":
        t = np.linspace(0.0, T, n + 1)
        L = cholesky(exact_cov(H, t[1:]), lower=True)
        g = rng.standard_normal((n_paths, 2 * n)) @ L.T
        Y[:, 1:] = g[:, :n]
        return Y, np.diff(g[:, n:], axis=1, prepend=0.0), t ** (2 * H)
    raise ValueError(f"scheme must be 'hybrid' or 'exact', got {scheme!r}")


def simulate(
    m: RoughBergomi,
    T: float,
    n_steps: int,
    n_paths: int,
    scheme: Scheme = "hybrid",
    seed: Seed = None,
) -> Paths:
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    Y, dW, var = volterra(m.H, T, n_steps, n_paths, scheme, rng)
    V = m.xi * np.exp(m.eta * Y - 0.5 * m.eta**2 * var)
    dZ = m.rho * dW + np.sqrt((1 - m.rho**2) * dt) * rng.standard_normal(dW.shape)
    v = V[:, :-1]
    log_s = np.cumsum(np.sqrt(v) * dZ - 0.5 * v * dt, axis=1)
    S = np.exp(np.concatenate([np.zeros((n_paths, 1)), log_s], axis=1))
    return Paths(np.linspace(0.0, T, n_steps + 1), S, V)


def smile(
    m: RoughBergomi,
    K: ArrayLike,
    T: float,
    n_steps: int,
    n_paths: int,
    scheme: Scheme = "hybrid",
    seed: Seed = None,
    batch: int = 50_000,
) -> SmileMC:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    w = np.where(K < 1.0, -1.0, 1.0)
    rng = np.random.default_rng(seed)
    s1 = np.zeros_like(K)
    s2 = np.zeros_like(K)
    done = 0
    while done < n_paths:
        size = min(batch, n_paths - done)
        ST = simulate(m, T, n_steps, size, scheme, rng).S[:, -1]
        pay = np.maximum(w * (ST[:, None] - K), 0.0)
        s1 += pay.sum(axis=0)
        s2 += (pay * pay).sum(axis=0)
        done += size
    price = s1 / n_paths
    stderr = np.sqrt((s2 / n_paths - price**2) / (n_paths - 1))
    call = np.where(w > 0, price, price + 1.0 - K)
    iv = implied_vol(call, 1.0, K, T, 0.0)
    sd = iv * np.sqrt(T)
    vega = norm_pdf(-np.log(K) / sd + 0.5 * sd) * np.sqrt(T)
    return SmileMC(K, price, stderr, iv, stderr / vega)
