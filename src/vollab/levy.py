from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gamma

from vollab import fourier
from vollab.heston import Heston


class Model:
    def exponent(self, u: np.ndarray) -> np.ndarray: ...

    def cf(self, u: ArrayLike, T: float) -> np.ndarray:
        u = np.asarray(u, dtype=complex)
        drift = self.exponent(np.array(-1j))
        return np.exp(T * (self.exponent(u) - 1j * u * drift))

    def price(
        self,
        F: float,
        K: ArrayLike,
        T: float,
        D: float = 1.0,
        kind: str = "call",
        N: int | None = None,
        L: float = 12.0,
    ) -> np.ndarray:
        return fourier.cos_price(partial(self.cf, T=T), F, K, D, kind, N, L)


@dataclass(frozen=True)
class Merton(Model):
    sigma: float
    lam: float
    mu: float
    delta: float

    def exponent(self, u):
        jump = np.exp(1j * u * self.mu - 0.5 * self.delta**2 * u * u) - 1.0
        return -0.5 * self.sigma**2 * u * u + self.lam * jump


@dataclass(frozen=True)
class Kou(Model):
    sigma: float
    lam: float
    p: float
    eta1: float
    eta2: float

    def exponent(self, u):
        up = self.p * self.eta1 / (self.eta1 - 1j * u)
        down = (1.0 - self.p) * self.eta2 / (self.eta2 + 1j * u)
        return -0.5 * self.sigma**2 * u * u + self.lam * (up + down - 1.0)


@dataclass(frozen=True)
class VarianceGamma(Model):
    sigma: float
    theta: float
    nu: float

    def exponent(self, u):
        return (
            -np.log(1.0 - 1j * u * self.theta * self.nu + 0.5 * self.sigma**2 * self.nu * u * u)
            / self.nu
        )


@dataclass(frozen=True)
class CGMY(Model):
    C: float
    G: float
    M: float
    Y: float
    sigma: float = 0.0

    def exponent(self, u):
        G, M, Y = self.G, self.M, self.Y
        levy = self.C * gamma(-Y) * ((M - 1j * u) ** Y - M**Y + (G + 1j * u) ** Y - G**Y)
        return -0.5 * self.sigma**2 * u * u + levy


def jump_variance(lam: float, mu: float, delta: float) -> float:
    return 2.0 * lam * (np.exp(mu + 0.5 * delta**2) - 1.0 - mu)


@dataclass(frozen=True)
class Jumps:
    model: object
    lam: float
    mu: float
    delta: float

    def cf(self, u: ArrayLike, T: float) -> np.ndarray:
        return self.model.cf(u, T) * Merton(0.0, self.lam, self.mu, self.delta).cf(u, T)

    price = Model.price


@dataclass(frozen=True)
class Bates:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float
    lam: float
    mu: float
    delta: float

    def cf(self, u: ArrayLike, T: float) -> np.ndarray:
        h = Heston(self.v0, self.kappa, self.theta, self.xi, self.rho)
        return h.cf(u, T) * Merton(0.0, self.lam, self.mu, self.delta).cf(u, T)

    price = Model.price
