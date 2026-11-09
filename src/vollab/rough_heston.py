from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gamma

from vollab import fourier


def riccati_rhs(u, h, lam, nu, rho):
    return -0.5 * (u * u + 1j * u) + (1j * u * rho * nu - lam) * h + 0.5 * nu * nu * h * h


def adams_weights(alpha: float, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.arange(n + 1, dtype=float)
    pred = (d + 1) ** alpha - d**alpha
    corr = (d + 2) ** (alpha + 1) + d ** (alpha + 1) - 2 * (d + 1) ** (alpha + 1)
    first = d ** (alpha + 1) - (d - alpha) * (d + 1) ** alpha
    return pred / gamma(alpha + 1), corr / gamma(alpha + 2), first / gamma(alpha + 2)


def implicit_step(S, c, u, prev, lam, nu, rho):
    a2 = 0.5 * c * nu * nu
    a1 = c * (1j * u * rho * nu - lam) - 1.0
    a0 = S - 0.5 * c * (u * u + 1j * u)
    q = np.sqrt(a1 * a1 - 4.0 * a2 * a0)
    q = np.where((q * np.conj(-a1)).real >= 0, q, -q)
    near = 2.0 * a0 / (q - a1)
    far = (q - a1) / (2.0 * a2)
    return np.where(np.abs(near - prev) <= np.abs(far - prev), near, far)


def fractional_adams(
    u: ArrayLike,
    T: float,
    alpha: float,
    lam: float,
    nu: float,
    rho: float,
    n: int,
    implicit: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    u = np.atleast_1d(np.asarray(u, dtype=complex))
    pred, corr, first = adams_weights(alpha, n)
    step = (T / n) ** alpha
    c = step / gamma(alpha + 2)
    h = np.zeros((u.shape[0], n + 1), dtype=complex)
    f = np.empty_like(h)
    f[:, 0] = riccati_rhs(u, 0.0, lam, nu, rho)
    for k in range(n):
        past = f[:, : k + 1]
        w = corr[k - 1 :: -1] if k > 0 else corr[:0]
        S = step * (past[:, 1:] @ w + first[k] * past[:, 0])
        if implicit:
            h[:, k + 1] = implicit_step(S, c, u, h[:, k], lam, nu, rho)
        else:
            hp = step * past @ pred[k::-1]
            h[:, k + 1] = S + c * riccati_rhs(u, hp, lam, nu, rho)
        f[:, k + 1] = riccati_rhs(u, h[:, k + 1], lam, nu, rho)
    return h, f


def mittag_leffler(z: ArrayLike, alpha: float, beta: float = 1.0, terms: int = 200) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    k = np.arange(terms)
    return np.polynomial.polynomial.polyval(z, 1.0 / gamma(alpha * k + beta))


@dataclass(frozen=True)
class RoughHeston:
    v0: float
    lam: float
    theta: float
    nu: float
    rho: float
    H: float
    n_steps: int = 200

    @property
    def alpha(self) -> float:
        return self.H + 0.5

    def cf(self, u: ArrayLike, T: float) -> np.ndarray:
        u = np.asarray(u, dtype=complex)
        h, f = fractional_adams(u.ravel(), T, self.alpha, self.lam, self.nu, self.rho, self.n_steps)
        dt = T / self.n_steps
        log = self.lam * self.theta * np.trapezoid(h, dx=dt) + self.v0 * np.trapezoid(f, dx=dt)
        return np.exp(log).reshape(u.shape)

    def mean_variance(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return self.theta + (self.v0 - self.theta) * mittag_leffler(
            -self.lam * t**self.alpha, self.alpha
        )

    def integrated_variance(self, T: float) -> float:
        e = mittag_leffler(-self.lam * T**self.alpha, self.alpha, 2.0)
        return float(self.theta * T + (self.v0 - self.theta) * T * e)

    def price(
        self,
        F: float,
        K: ArrayLike,
        T: float,
        D: float = 1.0,
        kind: str = "call",
        N: int | None = 512,
        L: float = 12.0,
    ) -> np.ndarray:
        return fourier.cos_price(partial(self.cf, T=T), F, K, D, kind, N, L)
