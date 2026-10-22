from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares

from vollab import ssvi, svi
from vollab.surface import Smile

RHO_MAX = 0.999


@dataclass(frozen=True, eq=False)
class ESSVI:
    T: np.ndarray
    theta: np.ndarray
    rho: np.ndarray
    psi: np.ndarray

    def params_at(self, T: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        T = np.asarray(T, dtype=float)
        T0, TN = self.T[0], self.T[-1]
        rp = self.rho * self.psi
        theta = np.interp(T, self.T, self.theta)
        psi = np.interp(T, self.T, self.psi)
        rho_psi = np.interp(T, self.T, rp)
        short, long = T < T0, T > TN
        theta = np.where(short, self.theta[0] * T / T0, theta)
        psi = np.where(short, self.psi[0] * T / T0, psi)
        rho_psi = np.where(short, rp[0] * T / T0, rho_psi)
        theta = np.where(long, self.theta[-1] * T / TN, theta)
        return theta, psi, rho_psi

    def w(self, k: ArrayLike, T: ArrayLike) -> np.ndarray:
        theta, psi, rho_psi = self.params_at(T)
        k = np.asarray(k, dtype=float)
        root = np.sqrt((psi * k) ** 2 + 2.0 * theta * rho_psi * k + theta**2)
        return 0.5 * (theta + rho_psi * k + root)

    def slice(self, T: float) -> svi.SVI:
        theta, psi, rho_psi = (float(v) for v in self.params_at(T))
        return svi.SVI.from_ssvi(theta, psi / theta, rho_psi / psi)


def calendar_p(rho: np.ndarray) -> np.ndarray:
    r0, r1 = rho[:-1], rho[1:]
    return np.maximum((1.0 + r0) / (1.0 + r1), (1.0 - r0) / (1.0 - r1))


def psi_max(theta: ArrayLike, rho: ArrayLike) -> np.ndarray:
    lim = 4.0 / (1.0 + np.abs(rho))
    return np.minimum(lim, np.sqrt(lim * np.asarray(theta)))


def _bounds(i, theta, psi, p, f, P):
    tail = P[i] * np.min(f[i:] / P[i:])
    if i == 0:
        return 0.0, tail
    return psi[i - 1] * p[i - 1], min(psi[i - 1] * theta[i] / theta[i - 1], tail)


def build(T: ArrayLike, rho: ArrayLike, theta1: float, a: ArrayLike, c: ArrayLike) -> ESSVI:
    T, rho = np.asarray(T, dtype=float), np.asarray(rho, dtype=float)
    a, c = np.asarray(a, dtype=float), np.asarray(c, dtype=float)
    p = calendar_p(rho)
    theta = np.empty(len(T))
    theta[0] = theta1
    for i in range(1, len(T)):
        theta[i] = theta[i - 1] * p[i - 1] + a[i - 1]
    f = psi_max(theta, rho)
    P = np.concatenate([[1.0], np.cumprod(p)])
    psi = np.empty(len(T))
    for i in range(len(T)):
        lo, hi = _bounds(i, theta, psi, p, f, P)
        psi[i] = lo + c[i] * (hi - lo)
    return ESSVI(T, theta, rho, psi)


def to_free(s: ESSVI) -> np.ndarray:
    p = calendar_p(s.rho)
    a = s.theta[1:] - s.theta[:-1] * p
    f = psi_max(s.theta, s.rho)
    P = np.concatenate([[1.0], np.cumprod(p)])
    c = np.empty(len(s.T))
    for i in range(len(s.T)):
        lo, hi = _bounds(i, s.theta, s.psi, p, f, P)
        c[i] = (s.psi[i] - lo) / (hi - lo) if hi > lo else 1.0
    return np.concatenate([s.rho, [s.theta[0]], a, c])


def from_free(T: ArrayLike, x: ArrayLike) -> ESSVI:
    n = len(T)
    x = np.asarray(x, dtype=float)
    return build(T, x[:n], x[n], x[n + 1 : 2 * n], x[2 * n :])


def from_ssvi(s: ssvi.SSVI) -> ESSVI:
    n = len(s.T)
    return ESSVI(s.T, s.theta, np.full(n, s.rho), s.theta * s.phi(s.theta))


def vol_weights(s: Smile) -> np.ndarray:
    return 1.0 / (s.iv_ask - np.nan_to_num(s.iv_bid))


def weighted_rmse(s: Smile, w) -> float:
    wt = vol_weights(s)
    ok = np.isfinite(wt) & np.isfinite(s.iv)
    err = np.sqrt(w(s.k[ok], s.T) / s.T) - s.iv[ok]
    return float(np.sqrt(np.sum(wt[ok] * err**2) / np.sum(wt[ok])))


def fit(smiles: list[Smile], fits: list[svi.SVI] | None = None) -> ESSVI:
    start = from_ssvi(ssvi.fit(smiles, fits))
    T = start.T
    by_T = sorted(smiles, key=lambda s: s.T)

    data = []
    for s in by_T:
        wt = vol_weights(s)
        ok = np.isfinite(wt) & np.isfinite(s.iv)
        data.append((s.k[ok], s.iv[ok], np.sqrt(wt[ok] / wt[ok].sum()), s.T))

    def residuals(x):
        surf = from_free(T, x)
        return np.concatenate([sc * (np.sqrt(surf.w(k, t) / t) - v) for k, v, sc, t in data])

    n = len(T)
    x0 = to_free(start)
    x0[2 * n :] = np.clip(x0[2 * n :], 0.0, 1.0)
    x0[n + 1 : 2 * n] = np.maximum(x0[n + 1 : 2 * n], 0.0)
    lo = np.concatenate([np.full(n, -RHO_MAX), [1e-10], np.zeros(n - 1), np.zeros(n)])
    hi = np.concatenate([np.full(n, RHO_MAX), [np.inf], np.full(n - 1, np.inf), np.ones(n)])
    res = least_squares(residuals, x0, bounds=(lo, hi), x_scale="jac", xtol=1e-8, ftol=1e-8)
    return from_free(T, res.x)
