from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

WEEK = 1 / 52
GL_NODES = 8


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
