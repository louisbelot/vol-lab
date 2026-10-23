from __future__ import annotations

from dataclasses import astuple, dataclass
from functools import partial

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares
from scipy.special import ndtr

from vollab import fourier
from vollab.iv import solve_normalized
from vollab.surface import Smile, vol_weights


@dataclass(frozen=True)
class Heston:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def cf(self, u: ArrayLike, T: float) -> np.ndarray:
        u = np.asarray(u, dtype=complex)
        kappa, xi = self.kappa, self.xi
        b = kappa - self.rho * xi * 1j * u
        d = np.sqrt(b * b + xi * xi * (1j * u + u * u))
        g = (b - d) / (b + d)
        e = np.exp(-d * T)
        C = kappa * self.theta / xi**2 * ((b - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
        D = (b - d) / xi**2 * (1.0 - e) / (1.0 - g * e)
        return np.exp(C + D * self.v0)

    def integrated_variance(self, T: float) -> float:
        return self.theta * T + (self.v0 - self.theta) * -np.expm1(-self.kappa * T) / self.kappa

    def cumulants(self, T: float) -> tuple[float, float]:
        k, th, v0, xi, rho = self.kappa, self.theta, self.v0, self.xi, self.rho
        E, a = np.exp(-k * T), -np.expm1(-k * T)
        mean_I = self.integrated_variance(T)
        var_I = (
            2.0
            * xi**2
            / k**2
            * (
                0.5 * th * (T - a / k)
                + (v0 - th) * (a / k - T * E)
                + (0.5 * th - v0) * a * a / (2.0 * k)
            )
        )
        cov_IM = rho * xi / k * (th * T + (v0 - 2.0 * th) * a / k - (v0 - th) * T * E)
        return -0.5 * mean_I, 0.25 * var_I + mean_I - cov_IM

    def price(
        self,
        F: float,
        K: ArrayLike,
        T: float,
        D: float = 1.0,
        kind: str = "call",
        N: int | None = None,
        L: float = 12.0,
        tol: float = 1e-11,
    ) -> np.ndarray:
        cf = partial(self.cf, T=T)
        c1, c2 = self.cumulants(T)
        interval = fourier.cos_interval(c1, c2, fourier.fourth_cumulant(cf), L)
        if N is not None:
            return fourier.cos(cf, F, K, interval, D, kind, N)
        prev = fourier.cos(cf, F, K, interval, D, kind, 128)
        for n in 2 ** np.arange(8, 17):
            cur = fourier.cos(cf, F, K, interval, D, kind, int(n))
            if np.max(np.abs(cur - prev)) <= tol * F:
                return cur
            prev = cur
        raise ValueError("COS did not converge with 65536 terms")

    @property
    def feller(self) -> float:
        return 2.0 * self.kappa * self.theta - self.xi**2


BOUNDS = (np.array([1e-4, 1e-2, 1e-4, 1e-2, -0.999]), np.array([1.0, 20.0, 1.0, 5.0, 0.999]))


def model_vols(h: Heston, F: float, K: ArrayLike, T: float, N: int = 256) -> np.ndarray:
    K = np.asarray(K, dtype=float)
    call = h.price(F, K, T, N=N)
    otm = np.where(K >= F, call, call - (F - K))
    s, _ = solve_normalized(-np.abs(np.log(F / K)), otm / np.sqrt(F * K))
    return s / np.sqrt(T)


def calibrate(
    smiles: list[Smile],
    start: Heston | None = None,
    delta: tuple[float, float] = (0.05, 0.95),
    N: int = 256,
) -> Heston:
    data = []
    for s in smiles:
        sd = s.iv * np.sqrt(s.T)
        call_delta = ndtr(-s.k / sd + 0.5 * sd)
        wt = vol_weights(s)
        ok = np.isfinite(wt) & (call_delta >= delta[0]) & (call_delta <= delta[1])
        data.append((s.F, s.K[ok], s.T, s.iv[ok], np.sqrt(wt[ok] / wt[ok].sum())))

    def residuals(x):
        h = Heston(*x)
        return np.concatenate(
            [sc * (np.nan_to_num(model_vols(h, F, K, T, N)) - v) for F, K, T, v, sc in data]
        )

    if start is None:
        short, long = min(smiles, key=lambda s: s.T), max(smiles, key=lambda s: s.T)
        atm = [float(np.interp(0.0, s.k, s.iv)) ** 2 for s in (short, long)]
        start = Heston(atm[0], 2.0, atm[1], 1.0, -0.7)
    x0 = np.clip(astuple(start), *BOUNDS)
    res = least_squares(residuals, x0, bounds=BOUNDS, x_scale="jac", xtol=1e-10, ftol=1e-10)
    return Heston(*res.x)
