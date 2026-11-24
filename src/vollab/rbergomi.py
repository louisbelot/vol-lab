from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import cholesky
from scipy.optimize import least_squares
from scipy.signal import fftconvolve
from scipy.special import hyp2f1

from vollab import core
from vollab.bs import black_otm, norm_pdf
from vollab.core import Backend, use_cpp
from vollab.iv import implied_vol
from vollab.mc import Seed
from vollab.surface import Smile, delta_band, vol_weights

Scheme = Literal["hybrid", "exact"]
Estimator = Literal["base", "mixed"]
CONTROL_Z = 5.0
BOUNDS = ([0.01, 0.05, -0.999], [0.49, 6.0, 0.999])


@dataclass(frozen=True)
class RoughBergomi:
    xi: float | Callable[[np.ndarray], np.ndarray]
    eta: float
    H: float
    rho: float

    def __post_init__(self):
        if not 0.0 < self.H < 0.5:
            raise ValueError(f"H must lie in (0, 1/2), got {self.H}")

    def forward_variance(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return (
            np.asarray(self.xi(t), dtype=float) if callable(self.xi) else np.full_like(t, self.xi)
        )


class Paths(NamedTuple):
    t: np.ndarray
    S: np.ndarray
    V: np.ndarray


class Terminal(NamedTuple):
    log_s: np.ndarray
    log_s1: np.ndarray
    qv: np.ndarray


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
    t = np.linspace(0.0, T, n_steps + 1)
    V = m.forward_variance(t) * np.exp(m.eta * Y - 0.5 * m.eta**2 * var)
    dZ = m.rho * dW + np.sqrt((1 - m.rho**2) * dt) * rng.standard_normal(dW.shape)
    v = V[:, :-1]
    log_s = np.cumsum(np.sqrt(v) * dZ - 0.5 * v * dt, axis=1)
    S = np.exp(np.concatenate([np.zeros((n_paths, 1)), log_s], axis=1))
    return Paths(t, S, V)


def _terminal_numpy(m, T, n_steps, n_paths, antithetic, scheme, rng):
    dt = T / n_steps
    Y, dW, var = volterra(m.H, T, n_steps, n_paths, scheme, rng)
    dB = np.sqrt((1 - m.rho**2) * dt) * rng.standard_normal(dW.shape)
    drift = m.forward_variance(np.arange(n_steps) * dt) * np.exp(-0.5 * m.eta**2 * var[:-1])
    out = []
    for sign in (1.0, -1.0) if antithetic else (1.0,):
        V = drift * np.exp(sign * m.eta * Y[:, :-1])
        sv = sign * np.sqrt(V)
        qv = V.sum(axis=1) * dt
        log_s1 = m.rho * (sv * dW).sum(axis=1) - 0.5 * m.rho**2 * qv
        log_s = (sv * (m.rho * dW + dB)).sum(axis=1) - 0.5 * qv
        out.append(Terminal(log_s, log_s1, qv))
    return out


def terminal(
    m: RoughBergomi,
    T: float,
    n_steps: int,
    n_paths: int,
    antithetic: bool = False,
    scheme: Scheme = "hybrid",
    seed: Seed = None,
    batch: int = 50_000,
    backend: Backend = "numpy",
    threads: int = 0,
) -> Terminal:
    if use_cpp(backend):
        if scheme != "hybrid":
            raise ValueError("the C++ core only has the hybrid scheme")
        xi = m.forward_variance(np.arange(n_steps) * (T / n_steps))
        return Terminal(
            *core.rbergomi(m.eta, m.H, m.rho, T, xi, n_paths, antithetic, seed, threads)
        )
    rng = np.random.default_rng(seed)
    n = n_paths // 2 if antithetic else n_paths
    parts = []
    for start in range(0, n, batch):
        parts.append(_terminal_numpy(m, T, n_steps, min(batch, n - start), antithetic, scheme, rng))
    return Terminal(
        *(np.concatenate([p[j][i] for j in range(len(parts[0])) for p in parts]) for i in range(3))
    )


class SmileGreeks(NamedTuple):
    K: np.ndarray
    price: np.ndarray
    price_se: np.ndarray
    grad: np.ndarray
    grad_se: np.ndarray
    dxi: np.ndarray
    dxi_se: np.ndarray


def greeks(
    m: RoughBergomi,
    K: ArrayLike,
    T: float,
    n_steps: int,
    n_paths: int,
    antithetic: bool = False,
    seed: Seed = None,
    threads: int = 0,
) -> SmileGreeks:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    xi = m.forward_variance(np.arange(n_steps) * (T / n_steps))
    price, se, g, g_se = core.rbergomi_greeks(
        m.eta, m.H, m.rho, T, xi, np.log(K), n_paths, antithetic, seed, threads
    )
    h_eta_rho = [1, 0, 2]
    return SmileGreeks(K, price, se, g[:, h_eta_rho], g_se[:, h_eta_rho], g[:, 3:], g_se[:, 3:])


def _pairs(x: np.ndarray, antithetic: bool) -> np.ndarray:
    return 0.5 * (x[: len(x) // 2] + x[len(x) // 2 :]) if antithetic else x


def base_otm(
    log_s: np.ndarray, k: ArrayLike, antithetic: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    k = np.atleast_1d(np.asarray(k, dtype=float))
    price, se = np.empty_like(k), np.empty_like(k)
    for j, kj in enumerate(k):
        s = -1.0 if kj < 0.0 else 1.0
        pay = _pairs(np.maximum(s * (np.exp(log_s) - np.exp(kj)), 0.0), antithetic)
        price[j], se[j] = pay.mean(), pay.std(ddof=1) / np.sqrt(len(pay))
    return price, se


def mixed_otm(
    log_s1: np.ndarray,
    qv: np.ndarray,
    rho: float,
    k: ArrayLike,
    antithetic: bool = False,
    backend: Backend = "numpy",
    threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    k = np.atleast_1d(np.asarray(k, dtype=float))
    if use_cpp(backend):
        return core.mixed_otm(log_s1, qv, rho, k, antithetic, threads)
    if abs(rho) > 1.0:
        raise ValueError(f"rho must lie in [-1, 1], got {rho}")
    q_max = qv.max()
    price, se = np.empty_like(k), np.empty_like(k)
    for j, kj in enumerate(k):
        X = _pairs(black_otm(log_s1, kj, (1 - rho**2) * qv), antithetic)
        Y = _pairs(black_otm(log_s1, kj, rho**2 * (q_max - qv)), antithetic)
        dy = Y - Y.mean()
        cyy = dy @ dy
        n = len(Y)
        miss = Y.mean() - black_otm(0.0, kj, rho**2 * q_max)
        usable = cyy > 0.0 and miss**2 * n * (n - 1) < CONTROL_Z**2 * cyy
        alpha = -((X - X.mean()) @ dy) / cyy if usable else 0.0
        Z = X + alpha * Y
        price[j] = X.mean() + alpha * miss
        se[j] = Z.std(ddof=1) / np.sqrt(len(Z))
    return price, se


def smile(
    m: RoughBergomi,
    K: ArrayLike,
    T: float,
    n_steps: int,
    n_paths: int,
    scheme: Scheme = "hybrid",
    seed: Seed = None,
    batch: int = 50_000,
    estimator: Estimator = "base",
    antithetic: bool = False,
    backend: Backend = "numpy",
    threads: int = 0,
) -> SmileMC:
    if estimator not in ("base", "mixed"):
        raise ValueError(f"estimator must be 'base' or 'mixed', got {estimator!r}")
    K = np.atleast_1d(np.asarray(K, dtype=float))
    k = np.log(K)
    p = terminal(m, T, n_steps, n_paths, antithetic, scheme, seed, batch, backend, threads)
    if estimator == "mixed":
        price, stderr = mixed_otm(p.log_s1, p.qv, m.rho, k, antithetic, backend, threads)
    else:
        price, stderr = base_otm(p.log_s, k, antithetic)
    return to_smile(K, T, price, stderr)


def to_smile(K: np.ndarray, T: float, price: np.ndarray, stderr: np.ndarray) -> SmileMC:
    k = np.log(K)
    call = np.where(k < 0.0, price + 1.0 - K, price)
    iv = implied_vol(call, 1.0, K, T, 0.0)
    sd = iv * np.sqrt(T)
    vega = norm_pdf(-k / sd + 0.5 * sd) * np.sqrt(T)
    return SmileMC(K, price, stderr, iv, stderr / vega)


def quotes(
    smiles: list[Smile], delta: tuple[float, float]
) -> list[tuple[np.ndarray, float, np.ndarray, np.ndarray]]:
    data = []
    for s in smiles:
        wt = vol_weights(s)
        ok = np.isfinite(wt) & delta_band(s, delta)
        data.append((s.K[ok] / s.F, s.T, s.iv[ok], np.sqrt(wt[ok] / wt[ok].sum())))
    return data


def calibrate(
    smiles: list[Smile],
    xi: float | Callable[[np.ndarray], np.ndarray],
    start: tuple[float, float, float] = (0.1, 1.5, -0.7),
    delta: tuple[float, float] = (0.05, 0.95),
    n_steps: int = 64,
    n_paths: int = 20_000,
    seed: int = 0,
    backend: Backend = "numpy",
    threads: int = 0,
) -> RoughBergomi:
    data = quotes(smiles, delta)

    def residuals(x):
        m = RoughBergomi(xi, eta=x[1], H=x[0], rho=x[2])
        out = []
        for i, (K, T, iv, sc) in enumerate(data):
            r = smile(
                m,
                K,
                T,
                n_steps,
                n_paths,
                seed=seed + i,
                estimator="mixed",
                antithetic=True,
                backend=backend,
                threads=threads,
            )
            out.append(sc * (np.nan_to_num(r.iv) - iv))
        return np.concatenate(out)

    x0 = np.clip(start, *BOUNDS)
    res = least_squares(residuals, x0, bounds=BOUNDS, x_scale="jac", diff_step=1e-4)
    H, eta, rho = (float(v) for v in res.x)
    return RoughBergomi(xi, eta=eta, H=H, rho=rho)
