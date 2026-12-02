from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import lfilter

from vollab import rbergomi as rb
from vollab.core import Backend
from vollab.mc import Seed
from vollab.rbergomi import Estimator, SmileMC, Terminal


@dataclass(frozen=True)
class TwoFactorBergomi:
    xi: float | Callable[[np.ndarray], np.ndarray]
    omega: float
    theta: float
    k1: float
    k2: float
    rho12: float
    rho1: float
    rho2: float

    def __post_init__(self):
        if self.omega < 0.0:
            raise ValueError(f"omega must be non-negative, got {self.omega}")
        if not 0.0 <= self.theta <= 1.0:
            raise ValueError(f"theta must lie in [0, 1], got {self.theta}")
        if not self.k1 > self.k2 > 0.0:
            raise ValueError(f"need k1 > k2 > 0, got k1={self.k1}, k2={self.k2}")
        if max(abs(self.rho12), abs(self.rho1), abs(self.rho2)) > 1.0:
            raise ValueError("correlations must lie in [-1, 1]")
        if self.side**2 + self.rho1**2 > 1.0 + 1e-12:
            raise ValueError(
                f"correlation matrix of (W1, W2, S) is not positive semi-definite: "
                f"rho12={self.rho12}, rho1={self.rho1}, rho2={self.rho2}"
            )

    @property
    def perp(self) -> float:
        return float(np.sqrt(1.0 - self.rho12**2))

    @property
    def side(self) -> float:
        gap = self.rho2 - self.rho12 * self.rho1
        if self.perp < 1e-12:
            if abs(gap) > 1e-12:
                raise ValueError(f"with |rho12| = 1 rho2 must equal rho12 * rho1, got {self.rho2}")
            return 0.0
        return gap / self.perp

    @property
    def spot_corr(self) -> float:
        return float(np.hypot(self.rho1, self.side))

    @property
    def alpha(self) -> float:
        t = self.theta
        return float(1.0 / np.sqrt((1 - t) ** 2 + t**2 + 2 * self.rho12 * t * (1 - t)))

    def forward_variance(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return (
            np.asarray(self.xi(t), dtype=float) if callable(self.xi) else np.full_like(t, self.xi)
        )

    def loadings(self, tau: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        tau = np.asarray(tau, dtype=float)
        c = self.omega * self.alpha
        t = self.theta
        return c * (1 - t) * np.exp(-self.k1 * tau), c * t * np.exp(-self.k2 * tau)

    def factor_cov(self, t: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = np.asarray(t, dtype=float)
        k1, k2 = self.k1, self.k2
        v11 = -np.expm1(-2 * k1 * t) / (2 * k1)
        v22 = -np.expm1(-2 * k2 * t) / (2 * k2)
        c12 = self.rho12 * -np.expm1(-(k1 + k2) * t) / (k1 + k2)
        return v11, c12, v22

    def log_var(self, t: ArrayLike, tau: ArrayLike = 0.0) -> np.ndarray:
        b1, b2 = self.loadings(tau)
        v11, c12, v22 = self.factor_cov(t)
        return b1**2 * v11 + 2 * b1 * b2 * c12 + b2**2 * v22

    def variance(self, t: ArrayLike, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        b1, b2 = self.loadings(0.0)
        return self.forward_variance(t) * np.exp(b1 * X1 + b2 * X2 - 0.5 * self.log_var(t))


def _ou_cov(rates: ArrayLike, dt: float) -> np.ndarray:
    s = np.add.outer(rates, rates)
    safe = np.where(s > 0.0, s, 1.0)
    return np.where(s > 0.0, -np.expm1(-safe * dt) / safe, dt)


def _root(cov: np.ndarray) -> np.ndarray:
    lam, Q = np.linalg.eigh(cov)
    return (Q * np.sqrt(np.maximum(lam, 0.0))) @ Q.T


def factors(m: TwoFactorBergomi, T: float, n_steps: int, n_paths: int, rng: np.random.Generator):
    dt = T / n_steps
    R1 = _root(_ou_cov([0.0, m.k1, m.k2], dt))
    R2 = _root(_ou_cov([0.0, m.k2], dt))
    dW1, I11, I12 = np.moveaxis(rng.standard_normal((n_paths, n_steps, 3)) @ R1.T, -1, 0)
    dWp, Ip2 = np.moveaxis(rng.standard_normal((n_paths, n_steps, 2)) @ R2.T, -1, 0)
    X1 = lfilter([1.0], [1.0, -np.exp(-m.k1 * dt)], I11, axis=1)
    X2 = lfilter([1.0], [1.0, -np.exp(-m.k2 * dt)], m.rho12 * I12 + m.perp * Ip2, axis=1)
    pad = np.zeros((n_paths, 1))
    left = np.hstack([pad, X1[:, :-1]]), np.hstack([pad, X2[:, :-1]])
    return left, (X1[:, -1], X2[:, -1]), m.rho1 * dW1 + m.side * dWp


def _terminal(m, T, n_steps, n_paths, antithetic, rng):
    dt = T / n_steps
    (X1, X2), _, dM = factors(m, T, n_steps, n_paths, rng)
    dB = np.sqrt((1.0 - m.spot_corr**2) * dt) * rng.standard_normal(dM.shape)
    t = np.arange(n_steps) * dt
    out = []
    for sign in (1.0, -1.0) if antithetic else (1.0,):
        V = m.variance(t, sign * X1, sign * X2)
        sv = sign * np.sqrt(V)
        qv = V.sum(axis=1) * dt
        log_s1 = (sv * dM).sum(axis=1) - 0.5 * m.spot_corr**2 * qv
        log_s = (sv * (dM + dB)).sum(axis=1) - 0.5 * qv
        out.append(Terminal(log_s, log_s1, qv))
    return out


def terminal(
    m: TwoFactorBergomi,
    T: float,
    n_steps: int,
    n_paths: int,
    antithetic: bool = False,
    seed: Seed = None,
    batch: int = 50_000,
) -> Terminal:
    rng = np.random.default_rng(seed)
    n = n_paths // 2 if antithetic else n_paths
    parts = [
        _terminal(m, T, n_steps, min(batch, n - start), antithetic, rng)
        for start in range(0, n, batch)
    ]
    return Terminal(
        *(np.concatenate([p[j][i] for j in range(len(parts[0])) for p in parts]) for i in range(3))
    )


def smile(
    m: TwoFactorBergomi,
    K: ArrayLike,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: Seed = None,
    estimator: Estimator = "mixed",
    antithetic: bool = True,
    backend: Backend = "numpy",
) -> SmileMC:
    if estimator not in ("base", "mixed"):
        raise ValueError(f"estimator must be 'base' or 'mixed', got {estimator!r}")
    K = np.atleast_1d(np.asarray(K, dtype=float))
    k = np.log(K)
    p = terminal(m, T, n_steps, n_paths, antithetic, seed)
    if estimator == "mixed":
        price, se = rb.mixed_otm(p.log_s1, p.qv, m.spot_corr, k, antithetic, backend)
    else:
        price, se = rb.base_otm(p.log_s, k, antithetic)
    return rb.to_smile(K, T, price, se)


def smooth_iv(
    m: TwoFactorBergomi, K: ArrayLike, T: float, n_steps: int, n_paths: int, seed: Seed = None
) -> np.ndarray:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    p = terminal(m, T, n_steps, n_paths, antithetic=True, seed=seed)
    price = rb.conditional_otm(p, m.spot_corr, np.log(K))
    return rb.to_smile(K, T, price, np.zeros_like(price)).iv


def _ramp(k: float, T: ArrayLike) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    return T / k + np.expm1(-k * T) / k**2


def atm_skew(m: TwoFactorBergomi, T: ArrayLike) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    c = m.omega * m.alpha
    inner = (1 - m.theta) * m.rho1 * _ramp(m.k1, T) + m.theta * m.rho2 * _ramp(m.k2, T)
    return c * inner / (2 * T * T)
