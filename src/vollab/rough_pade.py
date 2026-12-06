from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import poch

from vollab import calib
from vollab.rough_heston import (
    LiftedHestonXi,
    RoughHeston,
    atm_curve,
    kernel_table,
    riccati_rhs,
)
from vollab.surface import Smile
from vollab.varswap import ForwardVariance
from vollab.xicurve import Exponential, Hump


def expansions(
    a: np.ndarray, alpha: float, lam: float, nu: float, rho: float, ns: int, nl: int
) -> tuple[np.ndarray, np.ndarray]:
    lt = lam / nu - 1j * rho * a
    A = np.sqrt(a * (a + 1j) + lt * lt)
    b = np.zeros((a.shape[0], ns + 1), dtype=complex)
    g = np.zeros((a.shape[0], nl), dtype=complex)
    b[:, 1] = -0.5 * a * (a + 1j) / poch(1.0, alpha)
    for k in range(2, ns + 1):
        sq = sum(b[:, i] * b[:, k - 1 - i] for i in range(1, k - 1))
        b[:, k] = (-lt * nu * b[:, k - 1] + 0.5 * nu * nu * sq) / poch(1 + (k - 1) * alpha, alpha)
    with np.errstate(divide="ignore", invalid="ignore"):
        g[:, 0] = (lt - A) / nu
        for k in range(1, nl):
            sq = sum(g[:, i] * g[:, k - i] for i in range(1, k))
            g[:, k] = -(poch(1 - k * alpha, alpha) * g[:, k - 1] - 0.5 * nu * nu * sq) / (A * nu)
    return b[:, 1:] * nu ** -np.arange(1.0, ns + 1), g * nu ** np.arange(nl)


def pade(
    a: ArrayLike, alpha: float, lam: float, nu: float, rho: float, n: int = 10, nl: int | None = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.atleast_1d(np.asarray(a, dtype=complex))
    nl = n if nl is None else nl
    ns = 2 * n - nl
    s, g = expansions(a, alpha, lam, nu, rho, ns, nl)
    zero = a * (a + 1j) == 0
    m = np.where(zero, 1.0, np.abs(g[:, 0]))
    c = np.where(zero, 1.0, m / np.abs(np.where(zero, 1.0, s[:, 0])))
    s = s * c[:, None] ** np.arange(1.0, ns + 1) / m[:, None]
    g = g * c[:, None] ** -np.arange(nl) / m[:, None]
    M = np.zeros((a.shape[0], 2 * n, 2 * n), dtype=complex)
    rhs = np.zeros((a.shape[0], 2 * n), dtype=complex)
    for i in range(ns):
        if i < n:
            M[:, i, i] = 1.0
        for j in range(1, min(i, n) + 1):
            M[:, i, n + j - 1] = -s[:, i - j]
        rhs[:, i] = s[:, i]
    for r in range(nl):
        M[:, ns + r, n - r - 1] = -1.0
        for j in range(n - r, n + 1):
            M[:, ns + r, n + j - 1] = g[:, r - n + j]
    M[zero] = np.eye(2 * n)
    rhs[zero] = 0.0
    x = np.linalg.solve(M, rhs[..., None])[..., 0]
    q = np.concatenate([np.ones((a.shape[0], 1)), x[:, n:]], axis=1)
    return m[:, None] * x[:, :n], q, c


def rational(p: np.ndarray, q: np.ndarray, z: np.ndarray) -> np.ndarray:
    num = np.zeros(z.shape, dtype=complex)
    den = np.zeros_like(num)
    for c in p[:, ::-1].T:
        num = (num + c[:, None]) * z
    for c in q[:, ::-1].T:
        den = den * z + c[:, None]
    return num / den


@cache
def gauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def nodes(T: float, cuts: ArrayLike, n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = gauss(n)
    edges = np.r_[0.0, np.sort(np.asarray(cuts, dtype=float)), T]
    t = [edges[1] * x**3]
    wt = [3.0 * edges[1] * x * x * w]
    x, w = gauss(max(n // 3, 8))
    for lo, hi in zip(edges[1:-1], edges[2:], strict=True):
        t.append(lo + (hi - lo) * x)
        wt.append((hi - lo) * w)
    return np.concatenate(t), np.concatenate(wt)


@dataclass(frozen=True)
class RoughHestonPade:
    xi: Callable[[np.ndarray], np.ndarray]
    lam: float
    nu: float
    rho: float
    H: float
    n: int = 10
    nl: int | None = 3
    n_nodes: int = 24

    alpha = RoughHeston.alpha

    def h(self, a: ArrayLike, t: ArrayLike) -> np.ndarray:
        p, q, c = pade(a, self.alpha, self.lam, self.nu, self.rho, self.n, self.nl)
        y = self.nu * np.atleast_1d(np.asarray(t, dtype=float)) ** self.alpha
        return rational(p, q, y[None, :] / c[:, None])

    def g(self, a: ArrayLike, t: ArrayLike) -> np.ndarray:
        a = np.atleast_1d(np.asarray(a, dtype=complex))
        h = self.h(a, t)
        return riccati_rhs(a[:, None], h, self.lam, self.nu, self.rho) + self.lam * h

    def cf(self, u: ArrayLike, T: float) -> np.ndarray:
        u = np.asarray(u, dtype=complex)
        knots = self.xi.T[self.xi.T < T] if isinstance(self.xi, ForwardVariance) else []
        t, w = nodes(T, T - np.asarray(knots), self.n_nodes)
        return np.exp(self.g(u.ravel(), t) @ (w * self.xi(T - t))).reshape(u.shape)

    price = RoughHeston.price


def curve_setup(curve: str, base: ForwardVariance):
    x, z = base.xi[0], base.xi[-1]
    k = len(base.T)
    if curve == "step":
        return base.scaled, [1.0] * k, [0.2] * k, [5.0] * k
    if curve == "exponential":
        return (lambda c: Exponential(*c)), [x, z, 2.0], [1e-4, 1e-4, 0.01], [1.0, 1.0, 100.0]
    if curve == "hump":
        return (
            (lambda c: Hump(*c)),
            [z, x - z, 0.0, 0.25, 0.05],
            [1e-4, -1.0, -1.0, 1e-3, 1e-3],
            [1.0, 1.0, 1.0, 5.0, 0.5],
        )
    raise ValueError(f"unknown curve {curve!r}")


def calibrate(
    smiles: list[Smile],
    curve: str = "exponential",
    delta: tuple[float, float] = (0.05, 0.95),
    N: int = 256,
    x0: ArrayLike | None = None,
    lift: int | None = None,
    norm: str = "l1",
    n_steps: int = 100,
) -> RoughHestonPade | LiftedHestonXi:
    smiles = sorted(smiles, key=lambda s: s.T)
    build, c0, clo, chi = curve_setup(curve, atm_curve(smiles))
    nodes = None if lift is None else kernel_table(lift, norm)
    horizon = smiles[-1].T

    def make(x):
        if nodes is None:
            return RoughHestonPade(build(x[4:]), *x[:4])
        return LiftedHestonXi(build(x[4:]), *x[:4], *nodes(x[3], horizon), n_steps)

    return calib.fit(
        make,
        [1.0, 0.5, -0.7, 0.1, *c0] if x0 is None else x0,
        ([0.0, 0.01, -0.999, 0.01, *clo], [30.0, 5.0, 0.999, 0.49 if lift is None else 0.4, *chi]),
        smiles,
        delta,
        N,
    )
