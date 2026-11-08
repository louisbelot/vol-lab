from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import roots_hermitenorm

from vollab.core import Backend
from vollab.mc import Seed
from vollab.rbergomi import Estimator, SmileMC, Terminal, base_otm, mixed_otm, to_smile

WEEK = 1 / 52


@dataclass(frozen=True)
class Quintic:
    xi: float | Callable[[np.ndarray], np.ndarray]
    rho: float
    H: float
    alpha: tuple[float, float, float, float]
    eps: float = WEEK

    def __post_init__(self):
        if not -1.0 <= self.rho <= 1.0:
            raise ValueError(f"rho must lie in [-1, 1], got {self.rho}")
        if self.H >= 0.5 or self.eps <= 0.0:
            raise ValueError(f"need H < 1/2 and eps > 0, got H={self.H}, eps={self.eps}")
        if min(self.alpha) < 0.0 or self.alpha[0] == 0.0:
            raise ValueError(f"need alpha >= 0 with alpha_0 > 0, got {self.alpha}")

    @property
    def decay(self) -> float:
        return (0.5 - self.H) / self.eps

    def p(self, x: ArrayLike) -> np.ndarray:
        a0, a1, a3, a5 = self.alpha
        x = np.asarray(x, dtype=float)
        x2 = x * x
        return a0 + x * (a1 + x2 * (a3 + a5 * x2))

    def var(self, t: ArrayLike) -> np.ndarray:
        c = 1.0 - 2.0 * self.H
        t = np.asarray(t, dtype=float)
        return self.eps ** (2.0 * self.H) / c * -np.expm1(-c * t / self.eps)

    def g(self, t: ArrayLike) -> np.ndarray:
        z, w = roots_hermitenorm(8)
        sd = np.sqrt(self.var(t))[..., None]
        return self.p(sd * z) ** 2 @ (w / w.sum())

    def forward_variance(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return (
            np.asarray(self.xi(t), dtype=float) if callable(self.xi) else np.full_like(t, self.xi)
        )


def time_grid(T: ArrayLike, steps_per_year: float) -> tuple[np.ndarray, np.ndarray]:
    T = np.asarray(T, dtype=float)
    if T.ndim != 1 or T[0] <= 0.0 or np.any(np.diff(T) <= 0.0):
        raise ValueError("maturities must be positive and increasing")
    edges = np.r_[0.0, T]
    pieces = [
        np.linspace(a, b, max(1, int(np.ceil((b - a) * steps_per_year))) + 1)[1:]
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    ]
    t = np.r_[0.0, np.concatenate(pieces)]
    return t, np.searchsorted(t, T)


def terminals(
    m: Quintic,
    T: ArrayLike,
    n_paths: int,
    steps_per_year: float = 1500.0,
    antithetic: bool = True,
    seed: Seed = None,
) -> list[Terminal]:
    rng = np.random.default_rng(seed)
    t, at = time_grid(T, steps_per_year)
    n = n_paths // 2 if antithetic else n_paths
    sign = np.array([1.0, -1.0] if antithetic else [1.0])[:, None]
    k, c, r = m.decay, m.eps ** (m.H - 0.5), m.rho
    dt = np.diff(t)
    decay = np.exp(-k * dt)
    cov = c * -np.expm1(-k * dt) / k
    beta = cov / dt
    resid = np.sqrt(np.maximum(c * c * -np.expm1(-2.0 * k * dt) / (2.0 * k) - beta * cov, 0.0))
    level = m.forward_variance(t[:-1]) / m.g(t[:-1])
    stops = set((at - 1).tolist())
    X = np.zeros((len(sign), n))
    I1, Iw, qv = (np.zeros_like(X) for _ in range(3))
    out = []
    for i in range(len(dt)):
        z = sign[..., None] * rng.standard_normal((3, n))
        dW = np.sqrt(dt[i]) * z[:, 0]
        V = level[i] * m.p(X) ** 2
        sv = np.sqrt(V)
        I1 += sv * dW
        Iw += sv * np.sqrt(dt[i]) * z[:, 2]
        qv += V * dt[i]
        X = decay[i] * X + beta[i] * dW + resid[i] * z[:, 1]
        if i in stops:
            log_s1 = r * I1 - 0.5 * r * r * qv
            log_s = r * I1 + np.sqrt(1.0 - r * r) * Iw - 0.5 * qv
            out.append(Terminal(log_s.ravel(), log_s1.ravel(), qv.flatten()))
    return out


def smiles(
    m: Quintic,
    K: list[ArrayLike],
    T: ArrayLike,
    n_paths: int,
    steps_per_year: float = 1500.0,
    seed: Seed = None,
    estimator: Estimator = "mixed",
    backend: Backend = "numpy",
) -> list[SmileMC]:
    out = []
    for Ki, Ti, p in zip(K, T, terminals(m, T, n_paths, steps_per_year, True, seed), strict=True):
        Ki = np.atleast_1d(np.asarray(Ki, dtype=float))
        k = np.log(Ki)
        if estimator == "mixed":
            price, se = mixed_otm(p.log_s1, p.qv, m.rho, k, True, backend)
        elif estimator == "base":
            price, se = base_otm(p.log_s, k, True)
        else:
            raise ValueError(f"estimator must be 'base' or 'mixed', got {estimator!r}")
        out.append(to_smile(Ki, float(Ti), price, se))
    return out
