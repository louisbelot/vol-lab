from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gammaln, hyp1f1

from vollab import fourier
from vollab.heston import Heston
from vollab.iv import implied_vol

Curve = Callable[[np.ndarray], np.ndarray]


def _b(lam, t):
    return -np.expm1(-lam * t) / lam


def sqrt_variance_mean(h: Heston, t: ArrayLike) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    ts = np.maximum(t, 1e-12)
    e = np.exp(-h.kappa * ts)
    c = h.xi**2 * -np.expm1(-h.kappa * ts) / (4.0 * h.kappa)
    d = 4.0 * h.kappa * h.theta / h.xi**2
    nc = h.v0 * e / c
    m = np.sqrt(2.0 * c) * np.exp(gammaln(0.5 * (d + 1.0)) - gammaln(0.5 * d))
    m = m * hyp1f1(-0.5, 0.5 * d, -0.5 * nc)
    return np.where(t > 0.0, m, np.sqrt(h.v0))


@dataclass(frozen=True)
class HullWhite:
    lam: float
    eta: float

    def B(self, tau: ArrayLike) -> np.ndarray:
        return _b(self.lam, np.asarray(tau, dtype=float))

    def integral_variance(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        lam = self.lam
        return (self.eta / lam) ** 2 * (t - 2.0 * _b(lam, t) + _b(2.0 * lam, t))

    def vasicek(self, r0: float, theta: float) -> Curve:
        def P(t):
            t = np.asarray(t, dtype=float)
            B = self.B(t)
            s2 = self.eta**2 / (2.0 * self.lam**2)
            return np.exp(-B * r0 - (theta - s2) * (t - B) - self.eta**2 * B * B / (4.0 * self.lam))

        return P


def flat_curve(r: float) -> Curve:
    def P(t):
        return np.exp(-r * np.asarray(t, dtype=float))

    return P


@dataclass(frozen=True)
class HHW:
    heston: Heston
    rates: HullWhite
    rho_xr: float = 0.0
    rho_vr: float = 0.0

    def __post_init__(self):
        a, b, c = self.heston.rho, self.rho_xr, self.rho_vr
        if 1.0 - a * a - b * b - c * c + 2.0 * a * b * c < 0.0:
            raise ValueError("correlation matrix is not positive semidefinite")

    def _nodes(self, T, n):
        x, w = np.polynomial.legendre.leggauss(n)
        tau = 0.5 * T * (x + 1.0)
        return tau, 0.5 * T * w

    def rate_variance(self, T: float, n: int = 128) -> float:
        tau, w = self._nodes(T, n)
        eta, B = self.rates.eta, self.rates.B(tau)
        phi = sqrt_variance_mean(self.heston, T - tau)
        return float(w @ (eta * eta * B * B + 2.0 * self.rho_xr * eta * B * phi))

    def cf(self, u: ArrayLike, T: float, n: int = 128) -> np.ndarray:
        u = np.asarray(u, dtype=complex)
        h = self.heston
        C, D = h.cd(u, T)
        out = C + D * h.v0 - 0.5 * (u * u + 1j * u) * self.rate_variance(T, n)
        if self.rho_vr != 0.0:
            tau, w = self._nodes(T, n)
            drift = self.rho_vr * h.xi * self.rates.eta * self.rates.B(tau)
            drift = drift * sqrt_variance_mean(h, T - tau)
            _, Ds = h.cd(u[..., None], tau)
            out = out + (1j * u - 1.0) * (Ds @ (w * drift))
        return np.exp(out)

    def price(
        self,
        S: float,
        K: ArrayLike,
        T: float,
        P: float,
        kind: str = "call",
        n_max: int = 65536,
    ) -> np.ndarray:
        cf = partial(self.cf, T=T)
        c1, c2 = self.heston.cumulants(T)
        V = self.rate_variance(T)
        a, b = fourier.cos_interval(c1 - 0.5 * V, c2 + V, fourier.fourth_cumulant(cf))
        N = 64
        with np.errstate(over="ignore", invalid="ignore"):
            while not abs(cf(np.array([N * np.pi / (b - a)]))[0]) <= 1e-15:
                N *= 2
                if N > n_max:
                    raise ValueError("H1-HW characteristic function grows before it decays")
        return fourier.cos(cf, S / P, K, (a, b), P, kind, N)

    def implied_vol(self, S: float, K: ArrayLike, T: float, P: float) -> np.ndarray:
        K = np.asarray(K, dtype=float)
        return implied_vol(self.price(S, K, T, P), S, K, T, -np.log(P) / T)
