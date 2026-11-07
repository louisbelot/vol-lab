from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import ClassVar, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad
from scipy.optimize import least_squares

from vollab.core import Backend
from vollab.mc import Seed
from vollab.rbergomi import (
    Estimator,
    SmileMC,
    Terminal,
    base_otm,
    mixed_otm,
    quotes,
    to_smile,
)
from vollab.surface import Smile

WEEK = 1 / 52
GL_NODES = 8
RHO_BOUNDS = (-0.999, 0.999)


def _check(H: float, eps: float) -> None:
    if H > 0.5 or eps <= 0.0:
        raise ValueError(f"need H <= 1/2 and eps > 0, got H={H}, eps={eps}")


@dataclass(frozen=True)
class OneFactor:
    eta: float
    H: float
    eps: float = WEEK

    free: ClassVar = ("eta", "H")
    bounds: ClassVar = ((0.01, 8.0), (-3.0, 0.5))

    def __post_init__(self):
        _check(self.H, self.eps)

    @property
    def decay(self) -> float:
        return (0.5 - self.H) / self.eps

    def __call__(self, t: ArrayLike) -> np.ndarray:
        return self.eta * self.eps ** (self.H - 0.5) * np.exp(-self.decay * np.asarray(t))


@dataclass(frozen=True)
class TwoFactor:
    eta: float
    H: float
    eta_l: float
    H_l: float = 0.45
    eps: float = WEEK

    free: ClassVar = ("eta", "H", "eta_l")
    bounds: ClassVar = ((0.01, 8.0), (-3.0, 0.5), (0.0, 8.0))

    def __post_init__(self):
        _check(self.H, self.eps)
        _check(self.H_l, self.eps)

    @property
    def factors(self) -> tuple[OneFactor, OneFactor]:
        return OneFactor(self.eta, self.H, self.eps), OneFactor(self.eta_l, self.H_l, self.eps)

    def __call__(self, t: ArrayLike) -> np.ndarray:
        short, long = self.factors
        return short(t) + long(t)


@dataclass(frozen=True)
class PathDependent:
    eta: float
    H: float
    eps: float = WEEK

    free: ClassVar = ("eta", "H")
    bounds: ClassVar = ((1e-4, 8.0), (-3.0, 0.5))

    def __post_init__(self):
        _check(self.H, self.eps)

    def __call__(self, t: ArrayLike) -> np.ndarray:
        return self.eta * (np.asarray(t) + self.eps) ** (self.H - 0.5)


Kernel = OneFactor | TwoFactor | PathDependent


@dataclass(frozen=True)
class Bergomi:
    xi: float | Callable[[np.ndarray], np.ndarray]
    rho: float
    kernel: Kernel

    def __post_init__(self):
        if not -1.0 <= self.rho <= 1.0:
            raise ValueError(f"rho must lie in [-1, 1], got {self.rho}")

    def forward_variance(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return (
            np.asarray(self.xi(t), dtype=float) if callable(self.xi) else np.full_like(t, self.xi)
        )


class Grid(NamedTuple):
    dt: float
    cov: np.ndarray
    load: np.ndarray
    root: np.ndarray


def grid(K: Kernel, T: float, n: int) -> Grid:
    dt = T / n
    x, w = np.polynomial.legendre.leggauss(GL_NODES)
    v, w = 0.5 * dt * (x + 1.0), 0.5 * dt * w
    Kq = K(np.arange(n) * dt + v[:, None])
    b = w @ Kq
    G = Kq.T @ (w[:, None] * Kq)
    cov = np.zeros((n, n))
    for i in range(1, n):
        cov[i, 1:] = cov[i - 1, :-1] + G[i - 1, :-1]
    lag = np.arange(n)[:, None] - 1 - np.arange(n)
    B = np.where(lag >= 0, b[np.maximum(lag, 0)], 0.0)
    lam, Q = np.linalg.eigh(cov - B @ B.T / dt)
    root = (Q * np.sqrt(np.maximum(lam, 0.0))) @ Q.T
    return Grid(dt, cov, B / np.sqrt(dt), root)


def _terminal(m, g, n_paths, antithetic, rng):
    n = len(g.cov)
    z = rng.standard_normal((3, n_paths, n))
    dW = np.sqrt(g.dt) * z[0]
    X = z[0] @ g.load.T + z[1] @ g.root
    dB = np.sqrt((1 - m.rho**2) * g.dt) * z[2]
    drift = m.forward_variance(np.arange(n) * g.dt) * np.exp(-0.5 * np.diag(g.cov))
    out = []
    for sign in (1.0, -1.0) if antithetic else (1.0,):
        V = drift * np.exp(sign * X)
        sv = sign * np.sqrt(V)
        qv = V.sum(axis=1) * g.dt
        log_s1 = m.rho * (sv * dW).sum(axis=1) - 0.5 * m.rho**2 * qv
        log_s = (sv * (m.rho * dW + dB)).sum(axis=1) - 0.5 * qv
        out.append(Terminal(log_s, log_s1, qv))
    return out


def terminal(
    m: Bergomi,
    T: float,
    n_steps: int,
    n_paths: int,
    antithetic: bool = False,
    seed: Seed = None,
    batch: int = 20_000,
) -> Terminal:
    rng = np.random.default_rng(seed)
    g = grid(m.kernel, T, n_steps)
    n = n_paths // 2 if antithetic else n_paths
    parts = [_terminal(m, g, min(batch, n - i), antithetic, rng) for i in range(0, n, batch)]
    return Terminal(
        *(np.concatenate([p[j][i] for j in range(len(parts[0])) for p in parts]) for i in range(3))
    )


def smile(
    m: Bergomi,
    K: ArrayLike,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: Seed = None,
    estimator: Estimator = "mixed",
    antithetic: bool = True,
    batch: int = 20_000,
    backend: Backend = "numpy",
) -> SmileMC:
    if estimator not in ("base", "mixed"):
        raise ValueError(f"estimator must be 'base' or 'mixed', got {estimator!r}")
    K = np.atleast_1d(np.asarray(K, dtype=float))
    k = np.log(K)
    p = terminal(m, T, n_steps, n_paths, antithetic, seed, batch)
    if estimator == "mixed":
        price, stderr = mixed_otm(p.log_s1, p.qv, m.rho, k, antithetic, backend)
    else:
        price, stderr = base_otm(p.log_s, k, antithetic)
    return to_smile(K, T, price, stderr)


def atm_skew(K: Kernel, rho: float, T: ArrayLike) -> np.ndarray:
    def one(T):
        return rho / (2 * T * T) * quad(lambda u: (T - u) * K(u), 0.0, T, epsrel=1e-12)[0]

    return np.vectorize(one, otypes=[float])(np.asarray(T, dtype=float))


def calibrate(
    smiles: list[Smile],
    xi: float | Callable[[np.ndarray], np.ndarray],
    start: Kernel,
    rho: float = -0.7,
    delta: tuple[float, float] = (0.05, 0.95),
    n_steps: int = 64,
    n_paths: int = 20_000,
    seed: int = 0,
    backend: Backend = "numpy",
) -> Bergomi:
    data = quotes(smiles, delta)
    names = start.free

    def model(x):
        params = {f: float(v) for f, v in zip(names, x[:-1], strict=True)}
        return Bergomi(xi, float(x[-1]), replace(start, **params))

    def residuals(x):
        m = model(x)
        out = []
        for i, (K, T, iv, sc) in enumerate(data):
            r = smile(m, K, T, n_steps, n_paths, seed=seed + i, backend=backend)
            out.append(sc * (np.nan_to_num(r.iv) - iv))
        return np.concatenate(out)

    lo, hi = np.array([*start.bounds, RHO_BOUNDS]).T
    x0 = np.clip([*(getattr(start, f) for f in names), rho], lo, hi)
    res = least_squares(residuals, x0, bounds=(lo, hi), x_scale="jac", diff_step=1e-4)
    return model(res.x)
