from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from vollab import rbergomi as rb
from vollab.core import Backend
from vollab.mc import Seed
from vollab.rbergomi import Estimator, Scheme, SmileMC, Terminal


@dataclass(frozen=True)
class RoughTwoFactor:
    xi: float | Callable[[np.ndarray], np.ndarray]
    nu: float
    eta: float
    rho: float
    chi: float
    H: float
    rho1: float
    rho2: float = 0.0
    H2: float | None = None

    def __post_init__(self):
        if not 0.0 < self.H < 0.5:
            raise ValueError(f"H must lie in (0, 1/2), got {self.H}")
        if self.H2 is not None and not 0.0 < self.H2 < 0.5:
            raise ValueError(f"H2 must lie in (0, 1/2), got {self.H2}")
        if not 0.0 <= self.chi <= 1.0:
            raise ValueError(f"chi must lie in [0, 1], got {self.chi}")
        if abs(self.rho) > 1.0:
            raise ValueError(f"rho must lie in [-1, 1], got {self.rho}")
        if self.rho1**2 + self.rho2**2 > 1.0:
            raise ValueError(f"rho1^2 + rho2^2 must not exceed 1, got {self.rho1}, {self.rho2}")

    @property
    def rhobar(self) -> float:
        return float(np.sqrt(1.0 - self.rho**2))

    @property
    def h2(self) -> float:
        return self.H if self.H2 is None else self.H2

    @property
    def spot_corr(self) -> float:
        return float(np.hypot(self.rho1, self.rho2))

    def forward_variance(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return (
            np.asarray(self.xi(t), dtype=float) if callable(self.xi) else np.full_like(t, self.xi)
        )

    def variance(
        self,
        t: ArrayLike,
        Y1: np.ndarray,
        Y2: np.ndarray,
        var1: ArrayLike,
        var2: ArrayLike | None = None,
    ) -> np.ndarray:
        e1, e2 = self.exponentials(Y1, Y2, var1, var1 if var2 is None else var2)
        return self.forward_variance(t) * (self.chi * e1 + (1.0 - self.chi) * e2)

    def exponentials(self, Y1, Y2, var1, var2) -> tuple[np.ndarray, np.ndarray]:
        var1, var2 = np.asarray(var1, dtype=float), np.asarray(var2, dtype=float)
        w2 = self.rho**2 * var1 + self.rhobar**2 * var2
        e1 = np.exp(self.nu * Y1 - 0.5 * self.nu**2 * var1)
        e2 = np.exp(self.eta * (self.rho * Y1 + self.rhobar * Y2) - 0.5 * self.eta**2 * w2)
        return e1, e2


def one_factor(m: rb.RoughBergomi) -> RoughTwoFactor:
    return RoughTwoFactor(m.xi, nu=m.eta, eta=m.eta, rho=1.0, chi=1.0, H=m.H, rho1=m.rho)


def _terminal(m, T, n_steps, n_paths, antithetic, scheme, rng):
    dt = T / n_steps
    Y1, dW1, var1 = rb.volterra(m.H, T, n_steps, n_paths, scheme, rng)
    Y2, dW2, var2 = rb.volterra(m.h2, T, n_steps, n_paths, scheme, rng)
    dB = np.sqrt((1.0 - m.spot_corr**2) * dt) * rng.standard_normal(dW1.shape)
    t = np.arange(n_steps) * dt
    dM = m.rho1 * dW1 + m.rho2 * dW2
    out = []
    for sign in (1.0, -1.0) if antithetic else (1.0,):
        V = m.variance(t, sign * Y1[:, :-1], sign * Y2[:, :-1], var1[:-1], var2[:-1])
        sv = sign * np.sqrt(V)
        qv = V.sum(axis=1) * dt
        log_s1 = (sv * dM).sum(axis=1) - 0.5 * m.spot_corr**2 * qv
        log_s = (sv * (dM + dB)).sum(axis=1) - 0.5 * qv
        out.append(Terminal(log_s, log_s1, qv))
    return out


def terminal(
    m: RoughTwoFactor,
    T: float,
    n_steps: int,
    n_paths: int,
    antithetic: bool = False,
    scheme: Scheme = "hybrid",
    seed: Seed = None,
    batch: int = 50_000,
) -> Terminal:
    rng = np.random.default_rng(seed)
    n = n_paths // 2 if antithetic else n_paths
    parts = [
        _terminal(m, T, n_steps, min(batch, n - start), antithetic, scheme, rng)
        for start in range(0, n, batch)
    ]
    return Terminal(
        *(np.concatenate([p[j][i] for j in range(len(parts[0])) for p in parts]) for i in range(3))
    )


def smile(
    m: RoughTwoFactor,
    K: ArrayLike,
    T: float,
    n_steps: int,
    n_paths: int,
    scheme: Scheme = "hybrid",
    seed: Seed = None,
    batch: int = 50_000,
    estimator: Estimator = "mixed",
    antithetic: bool = True,
    backend: Backend = "numpy",
    threads: int = 0,
) -> SmileMC:
    if estimator not in ("base", "mixed"):
        raise ValueError(f"estimator must be 'base' or 'mixed', got {estimator!r}")
    K = np.atleast_1d(np.asarray(K, dtype=float))
    k = np.log(K)
    p = terminal(m, T, n_steps, n_paths, antithetic, scheme, seed, batch)
    if estimator == "mixed":
        price, se = rb.mixed_otm(p.log_s1, p.qv, m.spot_corr, k, antithetic, backend, threads)
    else:
        price, se = rb.base_otm(p.log_s, k, antithetic)
    return rb.to_smile(K, T, price, se)


def smooth_iv(
    m: RoughTwoFactor, K: ArrayLike, T: float, n_steps: int, n_paths: int, seed: Seed = None
) -> np.ndarray:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    p = terminal(m, T, n_steps, n_paths, antithetic=True, seed=seed)
    price = rb.conditional_otm(p, m.spot_corr, np.log(K))
    return rb.to_smile(K, T, price, np.zeros_like(price)).iv
