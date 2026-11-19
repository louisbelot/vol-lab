from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

from vollab.bs import payoff_sign

CharFn = Callable[[np.ndarray], np.ndarray]


def bs_cf(sigma: float, T: float) -> CharFn:
    def cf(u):
        u = np.asarray(u, dtype=complex)
        return np.exp(-0.5 * sigma**2 * T * (1j * u + u * u))

    return cf


def _from_call(call, F, K, D, kind):
    return call if payoff_sign(kind) > 0 else call - D * (F - K)


def lewis(cf: CharFn, F: float, K: ArrayLike, D: float = 1.0, kind: str = "call") -> np.ndarray:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    out = np.empty(len(K))
    for i, k in enumerate(np.log(K / F)):

        def f(u, k=k):
            return (np.exp(-1j * u * k) * cf(np.array(u - 0.5j))).real / (u * u + 0.25)

        integral = quad(f, 0.0, np.inf, limit=500, epsabs=1e-13, epsrel=1e-12)[0]
        out[i] = D * (F - np.sqrt(F * K[i]) / np.pi * integral)
    return _from_call(out, F, K, D, kind)


def cumulants(cf: CharFn, n: int = 4, radius: float = 0.25, N: int = 64) -> np.ndarray:
    theta = 2.0 * np.pi * np.arange(N) / N
    z = radius * np.exp(1j * theta)
    K = np.log(cf(-1j * z))
    j = np.arange(1, n + 1)
    c = (K[None, :] * np.exp(-1j * np.outer(j, theta))).mean(1).real
    return c * np.cumprod(j) / radius**j


def fourth_cumulant(cf: CharFn, h: float = 0.02) -> float:
    lp = np.log(cf(np.array([-2 * h, -h, 0.0, h, 2 * h]))).real
    return float((lp[0] - 4 * lp[1] + 6 * lp[2] - 4 * lp[3] + lp[4]) / h**4)


def cos_interval(c1: float, c2: float, c4: float = 0.0, L: float = 12.0) -> tuple[float, float]:
    half = L * np.sqrt(c2 + np.sqrt(abs(c4)))
    return c1 - half, c1 + half


def cos_terms(
    cf: CharFn, interval: tuple[float, float], eps: float = 1e-15, n_max: int = 65536
) -> int:
    a, b = interval
    N = 64
    with np.errstate(over="ignore", invalid="ignore"):
        while not abs(cf(np.array([N * np.pi / (b - a)]))[0]) <= eps:
            N *= 2
            if N > n_max:
                raise ValueError("characteristic function grows before it decays")
    return N


def cos(
    cf: CharFn,
    F: float,
    K: ArrayLike,
    interval: tuple[float, float],
    D: float = 1.0,
    kind: str = "call",
    N: int = 256,
) -> np.ndarray:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    a, b = interval
    u = np.arange(N) * np.pi / (b - a)
    terms = (cf(u) * np.exp(-1j * u * a)).real
    terms[0] *= 0.5
    put = D * (put_coefficients(u, a, b, F, K) @ terms)
    return put if payoff_sign(kind) < 0 else put + D * (F - K)


def cos_converged(
    cf: CharFn,
    F: float,
    K: ArrayLike,
    interval: tuple[float, float],
    D: float = 1.0,
    kind: str = "call",
    tol: float = 1e-11,
    n_max: int = 65536,
) -> np.ndarray:
    prev = cos(cf, F, K, interval, D, kind, 128)
    n = 256
    while n <= n_max:
        cur = cos(cf, F, K, interval, D, kind, n)
        if np.max(np.abs(cur - prev)) <= tol * F:
            return cur
        prev, n = cur, 2 * n
    raise ValueError(f"COS did not converge with {n_max} terms")


def cos_price(
    cf: CharFn,
    F: float,
    K: ArrayLike,
    D: float = 1.0,
    kind: str = "call",
    N: int | None = None,
    L: float = 12.0,
    tol: float = 1e-11,
) -> np.ndarray:
    c1, c2, _, c4 = cumulants(cf)
    interval = cos_interval(c1, c2, c4, L)
    if N is not None:
        return cos(cf, F, K, interval, D, kind, N)
    return cos_converged(cf, F, K, interval, D, kind, tol)


def put_coefficients(u: np.ndarray, a: float, b: float, F: ArrayLike, K: ArrayLike) -> np.ndarray:
    F, K = np.broadcast_arrays(np.asarray(F, dtype=float), np.asarray(K, dtype=float))
    lo = (np.log(F / K) + a)[..., None]
    hi = np.minimum(0.0, np.log(F / K) + b)[..., None]
    span = hi - lo
    ud = u * span
    e = np.exp(hi)
    chi = (np.cos(ud) * e - np.exp(lo) + u * np.sin(ud) * e) / (1.0 + u * u)
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(u > 0, np.sin(ud) / u, span)
    return np.where(span > 0, 2.0 / (b - a) * K[..., None] * (psi - chi), 0.0)


def carr_madan(
    cf: CharFn,
    F: float,
    K: ArrayLike,
    D: float = 1.0,
    kind: str = "call",
    alpha: float = 1.5,
    N: int = 4096,
    eta: float = 0.25,
) -> np.ndarray:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    j = np.arange(N)
    v = eta * j
    lam = 2.0 * np.pi / (N * eta)
    b = 0.5 * N * lam
    k_grid = -b + lam * j
    damped = cf(v - (alpha + 1.0) * 1j) / (alpha * alpha + alpha - v * v + 1j * (2 * alpha + 1) * v)
    simpson = eta / 3.0 * (3.0 - (-1.0) ** j - (j == 0))
    calls = np.exp(-alpha * k_grid) / np.pi * np.fft.fft(np.exp(1j * b * v) * damped * simpson).real
    call = D * F * CubicSpline(k_grid, calls)(np.log(K / F))
    return _from_call(call, F, K, D, kind)
