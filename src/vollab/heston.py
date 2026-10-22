from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.typing import ArrayLike

from vollab import fourier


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
        N: int = 512,
        L: float = 12.0,
    ) -> np.ndarray:
        cf = partial(self.cf, T=T)
        c1, c2 = self.cumulants(T)
        interval = fourier.cos_interval(c1, c2, fourier.fourth_cumulant(cf), L)
        return fourier.cos(cf, F, K, interval, D, kind, N)

    @property
    def feller(self) -> float:
        return 2.0 * self.kappa * self.theta - self.xi**2
