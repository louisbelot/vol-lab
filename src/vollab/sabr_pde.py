from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import solve_banded

from vollab.iv import implied_vol
from vollab.sabr import SABR

GAMMA = 2.0 - np.sqrt(2.0)


@dataclass(frozen=True)
class Density:
    F: np.ndarray
    m: np.ndarray
    f: float
    T: float

    @property
    def mass(self) -> float:
        return float(self.m.sum())

    @property
    def forward(self) -> float:
        return float(self.m @ self.F)

    @property
    def q(self) -> np.ndarray:
        return self.m[1:-1] / (0.5 * (self.F[2:] - self.F[:-2]))

    def call(self, K: ArrayLike) -> np.ndarray:
        K = np.asarray(K, dtype=float)
        tail_m = np.append(np.cumsum(self.m[::-1])[::-1], 0.0)
        tail_mf = np.append(np.cumsum((self.m * self.F)[::-1])[::-1], 0.0)
        i = np.searchsorted(self.F, K, side="right")
        return tail_mf[i] - K * tail_m[i]

    def put(self, K: ArrayLike) -> np.ndarray:
        K = np.asarray(K, dtype=float)
        head_m = np.append(0.0, np.cumsum(self.m))
        head_mf = np.append(0.0, np.cumsum(self.m * self.F))
        i = np.searchsorted(self.F, K, side="right")
        return K * head_m[i] - head_mf[i]

    def vol(self, K: ArrayLike) -> np.ndarray:
        K = np.asarray(K, dtype=float)
        call = K >= self.f
        price = np.where(call, self.call(K), self.put(K))
        c = implied_vol(price, self.f, K, self.T, 0.0, kind="call")
        p = implied_vol(price, self.f, K, self.T, 0.0, kind="put")
        return np.where(call, c, p)


def y_of_z(z: ArrayLike, p: SABR) -> np.ndarray:
    a, r, n = p.alpha, p.rho, p.nu
    z = np.asarray(z, dtype=float)
    if n == 0.0:
        return z / a
    u = n * z + r * a
    root = np.sqrt(u * u + a * a * (1.0 - r * r))
    num = np.where(u >= 0.0, root + u, a * a * (1.0 - r * r) / (root + np.abs(u)))
    return np.log(num / ((1.0 + r) * a)) / n


def z_of_y(y: ArrayLike, p: SABR) -> np.ndarray:
    a, r, n = p.alpha, p.rho, p.nu
    y = np.asarray(y, dtype=float)
    if n == 0.0:
        return a * y
    return a / n * (np.sinh(n * y) + 2.0 * r * np.sinh(0.5 * n * y) ** 2)


def F_of_z(z: np.ndarray, f: float, beta: float) -> np.ndarray:
    if beta == 1.0:
        return f * np.exp(z)
    c = 1.0 - beta
    return np.maximum(f**c + c * z, 0.0) ** (1.0 / c)


def grid(p: SABR, f: float, T: float, n: int = 400, n_sd: float = 5.0):
    hi = n_sd * np.sqrt(T)
    lo, y0 = -hi, -np.inf
    if p.beta < 1.0:
        y0 = float(y_of_z(-(f ** (1.0 - p.beta)) / (1.0 - p.beta), p))
        lo = max(lo, y0)
    z = z_of_y(np.linspace(lo, hi, n + 1), p)
    F = F_of_z(z, f, p.beta)
    if lo == y0:
        F[0] = 0.0
    return F, z


def gamma(F: np.ndarray, f: float, beta: float) -> np.ndarray:
    d = F - f
    near = np.abs(d) < 1e-12 * f
    ratio = (F**beta - f**beta) / np.where(near, 1.0, d)
    return np.where(near, beta * f ** (beta - 1.0), ratio)


def operator(M: np.ndarray, h: np.ndarray, w: np.ndarray):
    n = len(M) - 1
    lo, di, up = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
    j = np.arange(1, n)
    di[j] = -M[j] * (1.0 / h[j] + 1.0 / h[j - 1]) / w
    up[j] = M[j + 1] / (h[j] * w)
    lo[j] = M[j - 1] / (h[j - 1] * w)
    lo[1] = up[n - 1] = 0.0
    up[0] = M[1] / h[0]
    lo[n] = M[n - 1] / h[n - 1]
    return lo, di, up


def apply(A, u: np.ndarray) -> np.ndarray:
    lo, di, up = A
    out = di * u
    out[1:] += lo[1:] * u[:-1]
    out[:-1] += up[:-1] * u[1:]
    return out


def implicit(A, c: float, rhs: np.ndarray) -> np.ndarray:
    lo, di, up = A
    ab = np.zeros((3, len(di)))
    ab[0, 1:] = -c * up[:-1]
    ab[1] = 1.0 - c * di
    ab[2, :-1] = -c * lo[1:]
    return solve_banded((1, 1), ab, rhs)


def solve(p: SABR, f: float, T: float, n: int = 400, nt: int = 100, n_sd: float = 5.0) -> Density:
    a, b, r, nu = p.alpha, p.beta, p.rho, p.nu
    F, z = grid(p, f, T, n, n_sd)
    h = np.diff(F)
    w = 0.5 * (h[1:] + h[:-1])
    D2 = 0.5 * (a * a + 2.0 * a * r * nu * z + nu * nu * z * z) * F ** (2.0 * b)
    G = r * nu * a * gamma(F, f, b)

    def at(t):
        return operator(D2 * np.exp(G * t), h, w)

    k = int(np.clip(np.searchsorted(F, f) - 1, 1, n - 2))
    lam = (F[k + 1] - f) / h[k]
    u = np.zeros(n + 1)
    u[k], u[k + 1] = lam / w[k - 1], (1.0 - lam) / w[k]

    dt = T / nt
    A0 = at(0.0)
    for i in range(nt):
        Ag, A1 = at((i + GAMMA) * dt), at((i + 1) * dt)
        star = implicit(Ag, 0.5 * GAMMA * dt, u + 0.5 * GAMMA * dt * apply(A0, u))
        rhs = (star - (1.0 - GAMMA) ** 2 * u) / (GAMMA * (2.0 - GAMMA))
        u = implicit(A1, (1.0 - GAMMA) / (2.0 - GAMMA) * dt, rhs)
        A0 = A1

    m = np.concatenate(([u[0]], w * u[1:-1], [u[-1]]))
    return Density(F, m, f, T)
