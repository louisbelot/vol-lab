from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import erfcx

from vollab import svi
from vollab.iv import solve_normalized
from vollab.surface import Smile

SQRT2 = np.sqrt(2.0)


def otm(k: np.ndarray, w: np.ndarray) -> np.ndarray:
    s = np.sqrt(w)
    d1 = -k / s + 0.5 * s
    x = np.where(k >= 0.0, 1.0, -1.0)
    gap = erfcx(-x * d1 / SQRT2) - erfcx(-x * (d1 - s) / SQRT2)
    return 0.5 * np.exp(-0.5 * d1 * d1) * x * gap


def black(k: np.ndarray, w: np.ndarray) -> np.ndarray:
    return otm(k, w) + np.maximum(1.0 - np.exp(k), 0.0)


def scaled_local_variance(p: svi.SVI, T0: float, k: np.ndarray, T: np.ndarray) -> np.ndarray:
    lam = T / T0
    g = svi.butterfly_g(k, lam * p.w(k), lam * p.dw(k), lam * p.d2w(k))
    return p.w(k) / T0 / g


@dataclass(frozen=True)
class SliceSurface:
    T: np.ndarray
    slices: tuple[svi.SVI, ...]

    def call(self, k: ArrayLike, T: ArrayLike) -> np.ndarray:
        k, T = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(T, dtype=float))
        Ts = self.T
        i, j, a = self.bracket(T)
        W = np.stack([s.w(k) for s in self.slices])
        wi = np.take_along_axis(W, i[None], 0)[0]
        wj = np.take_along_axis(W, j[None], 0)[0]
        inside = a * black(k, wi) + (1.0 - a) * black(k, wj)
        short = black(k, self.slices[0].w(k) * T / Ts[0])
        long = black(k, self.slices[-1].w(k) * T / Ts[-1])
        return np.where(T < Ts[0], short, np.where(T > Ts[-1], long, inside))

    def w(self, k: ArrayLike, T: ArrayLike) -> np.ndarray:
        k, T = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(T, dtype=float))
        c = self.call(k, T)
        otm = np.where(k >= 0.0, c, c - 1.0 + np.exp(k))
        s, _ = solve_normalized(-np.abs(k), otm * np.exp(-0.5 * k))
        return s.reshape(k.shape) ** 2

    def bracket(self, T: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Ts, n = self.T, len(self.T)
        i = np.clip(np.searchsorted(Ts, T) - 1, 0, max(n - 2, 0))
        j = np.minimum(i + 1, n - 1)
        a = np.clip((Ts[j] - T) / np.where(j > i, Ts[j] - Ts[i], 1.0), 0.0, 1.0)
        return i, j, a

    def atm(self, T: ArrayLike) -> np.ndarray:
        T = np.asarray(T, dtype=float)
        theta = np.array([s.w(0.0) for s in self.slices])
        inside = np.interp(T, self.T, theta)
        return np.where(T < self.T[0], theta[0] * T / self.T[0], inside) * np.where(
            T > self.T[-1], T / self.T[-1], 1.0
        )

    def local_variance(self, k: ArrayLike, T: ArrayLike, n_sd: float = 25.0) -> np.ndarray:
        k, T = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(T, dtype=float))
        T = np.maximum(T, 1e-6)
        band = n_sd * np.sqrt(self.atm(T))
        k = np.clip(k, -band, band)
        i, j, a = self.bracket(T)
        W = np.stack([s.w(k) for s in self.slices])
        G = np.stack([s.g(k) for s in self.slices])
        wi, wj = (np.take_along_axis(W, x[None], 0)[0] for x in (i, j))
        gi, gj = (np.take_along_axis(G, x[None], 0)[0] for x in (i, j))
        dc = (otm(k, wj) - otm(k, wi)) / np.where(j > i, self.T[j] - self.T[i], 1.0)
        den = np.exp(k) * (
            a * svi.lognormal_density(k, wi, gi) + (1 - a) * svi.lognormal_density(k, wj, gj)
        )
        inside = np.divide(2.0 * dc, den, out=np.zeros_like(den), where=den > 0.0)
        short = scaled_local_variance(self.slices[0], self.T[0], k, T)
        long = scaled_local_variance(self.slices[-1], self.T[-1], k, T)
        return np.where(T < self.T[0], short, np.where(T > self.T[-1], long, inside))

    def spot_vol(self, S0: float, r: float, q: float = 0.0):
        def sigma(S: np.ndarray, t: float) -> np.ndarray:
            k = np.log(S / S0) - (r - q) * t
            return np.sqrt(np.maximum(self.local_variance(k, t), 0.0))

        return sigma


def calendar_gap(slices: list[svi.SVI], k: ArrayLike) -> float:
    w = np.array([s.w(k) for s in slices])
    return float(np.diff(w, axis=0).min()) if len(slices) > 1 else 0.0


def fit(smiles: list[Smile]) -> SliceSurface:
    smiles = sorted(smiles, key=lambda s: s.T)
    out: list[svi.SVI] = []
    for s in reversed(smiles):
        out.insert(0, svi.fit_smile(s, no_butterfly=True, below=out[0] if out else None))
    return SliceSurface(np.array([s.T for s in smiles]), tuple(out))
