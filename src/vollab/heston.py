from __future__ import annotations

from dataclasses import astuple, dataclass, replace
from functools import partial
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from vollab import fourier
from vollab.bs import payoff_sign
from vollab.calib import fit
from vollab.surface import Smile


@dataclass(frozen=True)
class Heston:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def cd(self, u: ArrayLike, T: float) -> tuple[np.ndarray, np.ndarray]:
        u = np.asarray(u, dtype=complex)
        kappa, xi = self.kappa, self.xi
        b = kappa - self.rho * xi * 1j * u
        d = np.sqrt(b * b + xi * xi * (1j * u + u * u))
        g = (b - d) / (b + d)
        e = np.exp(-d * T)
        C = kappa * self.theta / xi**2 * ((b - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
        D = (b - d) / xi**2 * (1.0 - e) / (1.0 - g * e)
        return C, D

    def exponents(self, u: ArrayLike, T: float) -> tuple[np.ndarray, np.ndarray]:
        C, D = self.cd(u, T)
        return C + D * self.v0, self.xi * D

    def cf(self, u: ArrayLike, T: float) -> np.ndarray:
        return np.exp(self.exponents(u, T)[0])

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
        return fourier.cos_converged(cf, F, K, interval, D, kind, tol)

    @property
    def feller(self) -> float:
        return 2.0 * self.kappa * self.theta - self.xi**2

    def local_variance(self, k: ArrayLike, T: float, n_sd: float = 12.0) -> np.ndarray:
        k = np.asarray(k, dtype=float)
        c1, c2 = self.cumulants(T)
        sd = np.sqrt(c2)
        du = np.pi / (2.0 * (np.abs(k - c1).max(initial=0.0) + n_sd * sd))
        u_max = np.sqrt(64.0 / c2)
        while np.abs(self.cf(u_max, T)) > 1e-14 * u_max:
            u_max *= 2.0
        u = du * (np.arange(int(u_max / du) + 1) + 0.5)
        C, D = self.cd(u, T)
        phi = np.exp(C + D * self.v0)
        b = self.kappa - self.rho * self.xi * 1j * u
        dD = -0.5 * (u * u + 1j * u) - b * D + 0.5 * self.xi**2 * D * D
        psi = -2.0 * phi * (self.kappa * self.theta * D + self.v0 * dD) / (u * u + 1j * u)
        e = np.exp(-1j * np.outer(k.ravel(), u))
        out = (e @ psi).real / (e @ phi).real
        return out.reshape(k.shape)


@dataclass(frozen=True)
class HestonTerm:
    v0: float
    kappa: float
    xi: float
    rho: float
    theta: tuple[float, ...]
    knots: tuple[float, ...]

    @classmethod
    def buckets(cls, h: Heston, theta: ArrayLike, T: float) -> HestonTerm:
        theta = tuple(float(t) for t in np.atleast_1d(theta))
        knots = tuple(T * (j + 1) / len(theta) for j in range(len(theta)))
        return cls(h.v0, h.kappa, h.xi, h.rho, theta, knots)

    def cf(self, u: ArrayLike, T: float) -> np.ndarray:
        unit = Heston(self.v0, self.kappa, 1.0 / self.kappa, self.xi, self.rho)
        _, D = unit.cd(u, T)
        C = np.zeros_like(D)
        lo = 0.0
        for j, th in enumerate(self.theta):
            hi = T if j == len(self.theta) - 1 else min(self.knots[j], T)
            if hi > lo:
                C += th * (unit.cd(u, T - lo)[0] - unit.cd(u, T - hi)[0])
            lo = hi
        return np.exp(self.kappa * C + D * self.v0)

    def price(
        self,
        F: float,
        K: ArrayLike,
        T: float,
        D: float = 1.0,
        kind: str = "call",
        L: float = 12.0,
        tol: float = 1e-11,
    ) -> np.ndarray:
        cf = partial(self.cf, T=T)
        c1, c2, _, c4 = fourier.cumulants(cf)
        interval = fourier.cos_interval(c1, c2, c4, L)
        return fourier.cos_converged(cf, F, K, interval, D, kind, tol)


class StateGreeks(NamedTuple):
    price: np.ndarray
    delta: np.ndarray
    dv: np.ndarray


def state_greeks(
    h: Heston,
    F: ArrayLike,
    v: ArrayLike,
    K: float,
    T: float,
    kind: str = "call",
    D: float = 1.0,
    N: int = 1024,
    L: float = 10.0,
) -> StateGreeks:
    w = payoff_sign(kind)
    F, v = np.broadcast_arrays(np.asarray(F, dtype=float), np.asarray(v, dtype=float))
    lo, hi = replace(h, v0=float(v.min())), replace(h, v0=float(v.max()))
    c1_hi, c2_hi = hi.cumulants(T)
    half = L * np.sqrt(c2_hi + np.sqrt(abs(fourier.fourth_cumulant(partial(hi.cf, T=T)))))
    a, b = c1_hi - half, lo.cumulants(T)[0] + half

    u = np.arange(N) * np.pi / (b - a)
    C, Du = h.cd(u, T)
    phi = np.exp(C - 1j * u * a + v[..., None] * Du)
    phi[..., 0] *= 0.5

    x = np.log(F / K)[..., None]
    start = x + a
    end = np.minimum(0.0, x + b)
    span = end - start
    ud = u * span
    e = np.exp(end)
    chi = (np.cos(ud) * e - np.exp(start) + u * np.sin(ud) * e) / (1.0 + u * u)
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(u > 0, np.sin(ud) / u, span)
    A = np.where(span > 0, 2.0 * K / (b - a), 0.0)
    put = A * (psi - chi)

    price = D * (phi.real * put).sum(axis=-1)
    delta = -D / F * (phi.real * A * chi).sum(axis=-1)
    dv = D * ((phi * Du).real * put).sum(axis=-1)
    if w > 0:
        price, delta = price + D * (F - K), delta + D
    return StateGreeks(price, delta, dv)


BOUNDS = (np.array([1e-4, 1e-2, 1e-4, 1e-2, -0.999]), np.array([1.0, 20.0, 1.0, 5.0, 0.999]))


def calibrate(
    smiles: list[Smile],
    start: Heston | None = None,
    delta: tuple[float, float] = (0.05, 0.95),
    N: int = 256,
) -> Heston:
    if start is None:
        short, long = min(smiles, key=lambda s: s.T), max(smiles, key=lambda s: s.T)
        atm = [float(np.interp(0.0, s.k, s.iv)) ** 2 for s in (short, long)]
        start = Heston(atm[0], 2.0, atm[1], 1.0, -0.7)
    return fit(lambda x: Heston(*x), astuple(start), BOUNDS, smiles, delta, N)
