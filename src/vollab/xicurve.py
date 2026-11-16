from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Exponential:
    xi0: float
    xi_inf: float
    kappa: float

    def __call__(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return self.xi_inf + (self.xi0 - self.xi_inf) * np.exp(-self.kappa * t)

    def W(self, T: ArrayLike) -> np.ndarray:
        T = np.asarray(T, dtype=float)
        return self.xi_inf * T - (self.xi0 - self.xi_inf) * np.expm1(-self.kappa * T) / self.kappa


@dataclass(frozen=True)
class Hump:
    b0: float
    b1: float
    b2: float
    tau1: float
    tau2: float

    def __call__(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        x = t / self.tau2
        return self.b0 + self.b1 * np.exp(-t / self.tau1) + self.b2 * x * np.exp(-x)

    def W(self, T: ArrayLike) -> np.ndarray:
        T = np.asarray(T, dtype=float)
        x = T / self.tau2
        return (
            self.b0 * T
            - self.b1 * self.tau1 * np.expm1(-T / self.tau1)
            + self.b2 * self.tau2 * (1.0 - (1.0 + x) * np.exp(-x))
        )
