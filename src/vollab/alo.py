from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.polynomial import chebyshev
from numpy.typing import ArrayLike
from scipy.special import ndtr

from vollab import bs
from vollab.bs import Kind, norm_pdf, payoff_sign

Scheme = Literal["A", "B"]


def _floor(r: float, q: float) -> float:
    return min(1.0, r / q) if q > 0.0 else 1.0


def _d(s, z, r, q, sigma):
    vol = sigma * np.sqrt(s)
    dm = (np.log(z) + (r - q - 0.5 * sigma**2) * s) / vol
    return dm, dm + vol


def perpetual(r: float, q: float, sigma: float) -> float:
    a = r - q - 0.5 * sigma**2
    lam = (-a - np.sqrt(a * a + 2.0 * sigma**2 * r)) / sigma**2
    return lam / (lam - 1.0)


def _seed(tau, r, q, sigma, X):
    b_inf = min(perpetual(r, q, sigma), X)
    h = ((r - q) * tau - 2.0 * sigma * np.sqrt(tau)) * X / (X - b_inf)
    return np.minimum(b_inf + (X - b_inf) * np.exp(h), X)


def _cheb_coef(H: np.ndarray) -> np.ndarray:
    n = len(H) - 1
    i = np.arange(n + 1)
    h = H.copy()
    h[[0, -1]] *= 0.5
    a = 2.0 / n * np.cos(np.outer(i, i) * np.pi / n) @ h
    a[[0, -1]] *= 0.5
    return a


@lru_cache
def _tanh_sinh(h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(-np.ceil(3.2 / h), np.ceil(3.2 / h) + 1) * h
    y = 0.5 * np.pi * np.sinh(t)
    w = h * 0.5 * np.pi * np.cosh(t) / np.cosh(y) ** 2
    keep = w > 1e-20
    omx = 2.0 / (np.exp(2.0 * y) + 1.0)
    return omx[::-1][keep], omx[keep], w[keep]


@dataclass(frozen=True)
class Boundary:
    T: float
    r: float
    q: float
    sigma: float
    coef: np.ndarray
    iterations: int

    @property
    def X(self) -> float:
        return _floor(self.r, self.q)

    def __call__(self, tau: ArrayLike) -> np.ndarray:
        x = 2.0 * np.sqrt(np.asarray(tau, dtype=float) / self.T) - 1.0
        H = chebyshev.chebval(x, self.coef)
        return self.X * np.exp(-np.sqrt(np.maximum(H, 0.0)))

    def premium(self, x: ArrayLike) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        T, r, q, sigma = self.T, self.r, self.q, self.sigma
        a, b, w = _tanh_sinh(1.0 / 16)
        u, s, w = 0.5 * T * a, 0.5 * T * b, 0.5 * T * w
        dm, dp = _d(s, x[..., None] / self(u), r, q, sigma)
        f = r * np.exp(-r * s) * ndtr(-dm) - q * x[..., None] * np.exp(-q * s) * ndtr(-dp)
        return f @ w

    def put(self, x: ArrayLike) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        euro = bs.price(x, 1.0, self.T, self.r, self.sigma, self.q, "put")
        return np.where(x <= self(self.T), 1.0 - x, euro + self.premium(x))


def solve(
    T: float,
    r: float,
    q: float,
    sigma: float,
    n: int = 16,
    h: float = 0.25,
    m: int = 64,
    scheme: Scheme = "A",
    tol: float = 1e-9,
) -> Boundary:
    if r <= 0.0:
        raise ValueError("the put boundary needs r > 0")
    if scheme not in ("A", "B"):
        raise ValueError(f"unknown scheme {scheme!r}")
    X = _floor(r, q)
    xi = 0.5 * np.sqrt(T) * (1.0 + np.cos(np.arange(n + 1) * np.pi / n))
    tau = xi[:-1, None] ** 2
    a, b, w = _tanh_sinh(h)
    u, s, w = 0.5 * tau * a, 0.5 * tau * b, 0.5 * tau * w
    xu = 2.0 * np.sqrt(u / T) - 1.0
    er, eq = np.exp(r * u) * w, np.exp(q * u) * w
    vol = sigma * np.sqrt(s)
    tau = tau[:, 0]
    lead = np.exp(-(r - q) * tau)
    vol0 = sigma * np.sqrt(tau)

    B = _seed(tau, r, q, sigma, X)
    coef = _cheb_coef(np.append(np.log(B / X) ** 2, 0.0))
    it, step = 0, np.inf
    while it < m and step >= tol:
        it += 1
        Bu = X * np.exp(-np.sqrt(np.maximum(chebyshev.chebval(xu, coef), 0.0)))
        dm, dp = _d(s, B[:, None] / Bu, r, q, sigma)
        dm0, dp0 = _d(tau, B, r, q, sigma)
        if scheme == "A":
            N = ndtr(dm0) + r * (er * ndtr(dm)).sum(1)
            D = ndtr(dp0) + q * (eq * ndtr(dp)).sum(1)
        else:
            N = norm_pdf(dm0) / vol0 + r * (er * norm_pdf(dm) / vol).sum(1)
            D = norm_pdf(dp0) / vol0 + ndtr(dp0) + q * (eq * (norm_pdf(dp) / vol + ndtr(dp))).sum(1)
        new = np.minimum(lead * N / D, X)
        step = np.max(np.abs(new - B))
        B = new
        coef = _cheb_coef(np.append(np.log(B / X) ** 2, 0.0))
    return Boundary(T, r, q, sigma, coef, it)


def price(
    S: ArrayLike,
    K: ArrayLike,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "put",
    **kwargs,
) -> np.ndarray:
    S, K = np.broadcast_arrays(np.asarray(S, dtype=float), np.asarray(K, dtype=float))
    if payoff_sign(kind) > 0:
        S, K, r, q = K, S, q, r
    if r <= 0.0:
        if q < r:
            raise ValueError("q < r < 0 has two exercise boundaries")
        return bs.price(S, K, T, r, sigma, q, "put")
    return K * solve(T, r, q, sigma, **kwargs).put(S / K)


def exercise_boundary(
    tau: ArrayLike,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "put",
    **kwargs,
) -> np.ndarray:
    if payoff_sign(kind) > 0:
        return K / solve(T, q, r, sigma, **kwargs)(tau)
    return K * solve(T, r, q, sigma, **kwargs)(tau)
