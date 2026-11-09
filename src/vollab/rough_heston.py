from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gamma

from vollab import fourier
from vollab.varswap import ForwardVariance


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


def cumtrapz(y: np.ndarray, dt: float) -> np.ndarray:
    out = np.zeros_like(y)
    out[:, 1:] = np.cumsum(0.5 * dt * (y[:, 1:] + y[:, :-1]), axis=1)
    return out


def interp_rows(y: np.ndarray, t: np.ndarray, dt: float) -> np.ndarray:
    pos = np.clip(t / dt, 0.0, y.shape[1] - 1)
    i = np.minimum(pos.astype(int), y.shape[1] - 2)
    w = pos - i
    return y[:, i] * (1 - w) + y[:, i + 1] * w


@dataclass(frozen=True)
class RoughHestonXi:
    xi: ForwardVariance
    lam: float
    nu: float
    rho: float
    H: float
    n_steps: int = 200

    alpha = RoughHeston.alpha

    def cf(self, u: ArrayLike, T: float) -> np.ndarray:
        u = np.asarray(u, dtype=complex)
        h, f = fractional_adams(u.ravel(), T, self.alpha, self.lam, self.nu, self.rho, self.n_steps)
        dt = T / self.n_steps
        C = cumtrapz(f + self.lam * h, dt)
        edges = np.r_[0.0, self.xi.T[self.xi.T < T], T]
        xi = self.xi(0.5 * (edges[1:] + edges[:-1]))
        at = interp_rows(C, T - edges, dt)
        return np.exp((at[:, :-1] - at[:, 1:]) @ xi).reshape(u.shape)

    price = RoughHeston.price


def lift_weights(H: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    alpha = H + 0.5
    r = 1.0 + 10.0 * n**-0.9
    eta = r ** (np.arange(n + 1) - n / 2)
    a, b = eta[:-1], eta[1:]
    c = (b ** (1 - alpha) - a ** (1 - alpha)) / ((1 - alpha) * gamma(alpha) * gamma(1 - alpha))
    x = (
        (1 - alpha)
        / (2 - alpha)
        * (b ** (2 - alpha) - a ** (2 - alpha))
        / (b ** (1 - alpha) - a ** (1 - alpha))
    )
    return c, x


@dataclass(frozen=True)
class LiftedHeston:
    v0: float
    lam: float
    theta: float
    nu: float
    rho: float
    c: np.ndarray = field(repr=False)
    x: np.ndarray = field(repr=False)
    n_steps: int = 400

    @classmethod
    def from_rough(cls, m: RoughHeston, n: int = 20, n_steps: int = 400) -> LiftedHeston:
        c, x = lift_weights(m.H, n)
        return cls(m.v0, m.lam, m.theta, m.nu, m.rho, c, x, n_steps)

    def g0(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)[..., None]
        ramp = np.where(self.x > 0, -np.expm1(-self.x * t) / np.where(self.x > 0, self.x, 1.0), t)
        return self.v0 + self.lam * self.theta * (self.c * ramp).sum(-1)

    def riccati(self, u: ArrayLike, T: float) -> np.ndarray:
        u = np.atleast_1d(np.asarray(u, dtype=complex))
        dt = T / self.n_steps
        z = self.x * dt
        decay = np.exp(-z)
        with np.errstate(divide="ignore", invalid="ignore"):
            phi1 = np.where(z > 0, -np.expm1(-z) / z, 1.0) * dt
            phi2 = np.where(z > 1e-8, (np.expm1(-z) + z) / (z * z), 0.5) * dt
        psi = np.zeros((u.shape[0], self.x.shape[0]), dtype=complex)
        rhs = partial(riccati_rhs, u[:, None], lam=self.lam, nu=self.nu, rho=self.rho)
        out = np.empty((u.shape[0], self.n_steps + 1), dtype=complex)
        out[:, 0] = rhs(0.0)[:, 0]
        for k in range(self.n_steps):
            f = out[:, k : k + 1]
            a = decay * psi + phi1 * f
            psi = a + phi2 * (rhs(a @ self.c[:, None]) - f)
            out[:, k + 1] = rhs(psi @ self.c[:, None])[:, 0]
        return out

    def cf(self, u: ArrayLike, T: float) -> np.ndarray:
        u = np.asarray(u, dtype=complex)
        f = self.riccati(u.ravel(), T)
        g = self.g0(T - np.linspace(0.0, T, self.n_steps + 1))
        log = np.trapezoid(f * g, dx=T / self.n_steps)
        return np.exp(log).reshape(u.shape)

    price = RoughHeston.price

    def simulate(
        self, T: float, n_steps: int, n_paths: int, seed: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        g = self.g0(np.arange(1, n_steps + 1) * dt)
        U = np.zeros((n_paths, self.x.shape[0]))
        V = np.full(n_paths, self.v0)
        X = np.zeros(n_paths)
        for k in range(n_steps):
            z1, z2 = rng.standard_normal((2, n_paths))
            dW = np.sqrt(dt) * z1
            dB = np.sqrt(dt) * (self.rho * z1 + np.sqrt(1 - self.rho**2) * z2)
            vp = np.maximum(V, 0.0)
            X += -0.5 * vp * dt + np.sqrt(vp) * dB
            U = (U + (-self.lam * V * dt + self.nu * np.sqrt(vp) * dW)[:, None]) / (1 + self.x * dt)
            V = g[k] + U @ self.c
        return X, V
