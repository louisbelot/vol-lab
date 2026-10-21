from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize

from vollab import svi
from vollab.surface import Smile


def isotonic(y: ArrayLike, weights: ArrayLike | None = None) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    wt = np.ones_like(y) if weights is None else np.asarray(weights, dtype=float)
    blocks = []
    for yi, wi in zip(y, wt, strict=True):
        blocks.append([yi * wi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, w, n = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += w
            blocks[-1][2] += n
    return np.concatenate([np.full(n, s / w) for s, w, n in blocks])


@dataclass(frozen=True, eq=False)
class SSVI:
    T: np.ndarray
    theta: np.ndarray
    rho: float
    eta: float
    gamma: float

    def phi(self, theta: ArrayLike) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        return self.eta / (theta**self.gamma * (1.0 + theta) ** (1.0 - self.gamma))

    def theta_at(self, T: ArrayLike) -> np.ndarray:
        T = np.asarray(T, dtype=float)
        inside = np.interp(T, self.T, self.theta)
        short = self.theta[0] * T / self.T[0]
        long = self.theta[-1] * T / self.T[-1]
        return np.where(T < self.T[0], short, np.where(T > self.T[-1], long, inside))

    def w(self, k: ArrayLike, T: ArrayLike) -> np.ndarray:
        theta = self.theta_at(T)
        pk = self.phi(theta) * np.asarray(k, dtype=float)
        rho = self.rho
        return 0.5 * theta * (1.0 + rho * pk + np.sqrt((pk + rho) ** 2 + 1.0 - rho**2))

    def slice(self, T: float) -> svi.SVI:
        theta = float(self.theta_at(T))
        return svi.SVI.from_ssvi(theta, float(self.phi(theta)), self.rho)


def _unpack(x) -> tuple[float, float, float]:
    rho = float(np.tanh(x[0]))
    eta = 2.0 / (1.0 + abs(rho)) / (1.0 + np.exp(-x[1]))
    gamma = 0.5 / (1.0 + np.exp(-x[2]))
    return rho, eta, gamma


def fit(smiles: list[Smile], fits: list[svi.SVI] | None = None) -> SSVI:
    if fits is None:
        fits = [svi.fit_smile(s) for s in smiles]
    T = np.array([s.T for s in smiles])
    order = np.argsort(T)
    smiles = [smiles[i] for i in order]
    fits = [fits[i] for i in order]
    T = T[order]
    theta = isotonic([float(p.w(0.0)) for p in fits])

    data = []
    for s, th in zip(smiles, theta, strict=True):
        wt = svi.smile_weights(s)
        ok = np.isfinite(wt) & np.isfinite(s.w)
        wt = wt[ok] / wt[ok].mean()
        data.append((s.k[ok], s.w[ok], wt, th))

    def cost(x):
        surf = SSVI(T, theta, *_unpack(x))
        total = 0.0
        for (k, w, wt, th), t in zip(data, T, strict=True):
            total += np.mean(wt * ((surf.w(k, t) - w) / th) ** 2)
        return total

    best = None
    for x0 in ([-0.5, 0.0, 0.0], [-1.5, 1.0, -1.0], [-1.0, -1.0, 1.0]):
        res = minimize(cost, x0, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-14})
        if best is None or res.fun < best.fun:
            best = res
    return SSVI(T, theta, *_unpack(best.x))
