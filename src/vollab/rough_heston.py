from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import cache, partial

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import gamma, gammainc

from vollab import calib, core, fourier, levy
from vollab.surface import Smile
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

    def exponents(self, u: ArrayLike, T: float) -> tuple[np.ndarray, np.ndarray]:
        u = np.asarray(u, dtype=complex)
        h, f = fractional_adams(u.ravel(), T, self.alpha, self.lam, self.nu, self.rho, self.n_steps)
        dt = T / self.n_steps
        log = self.lam * self.theta * np.trapezoid(h, dx=dt) + self.v0 * np.trapezoid(f, dx=dt)
        return log.reshape(u.shape), (self.nu * h[:, -1]).reshape(u.shape)

    def cf(self, u: ArrayLike, T: float) -> np.ndarray:
        return np.exp(self.exponents(u, T)[0])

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

    def exponents(self, u: ArrayLike, T: float) -> tuple[np.ndarray, np.ndarray]:
        u = np.asarray(u, dtype=complex)
        h, f = fractional_adams(u.ravel(), T, self.alpha, self.lam, self.nu, self.rho, self.n_steps)
        dt = T / self.n_steps
        C = cumtrapz(f + self.lam * h, dt)
        edges = np.r_[0.0, self.xi.T[self.xi.T < T], T]
        xi = self.xi(0.5 * (edges[1:] + edges[:-1]))
        at = interp_rows(C, T - edges, dt)
        log = (at[:, :-1] - at[:, 1:]) @ xi
        return log.reshape(u.shape), (self.nu * h[:, -1]).reshape(u.shape)

    cf = RoughHeston.cf
    price = RoughHeston.price


def atm_curve(smiles: list[Smile]) -> ForwardVariance:
    T = np.array([s.T for s in smiles])
    W = np.array([np.interp(0.0, s.k, s.iv) ** 2 * s.T for s in smiles])
    return ForwardVariance(T, np.maximum.accumulate(W))


def calibrate_xi(
    smiles: list[Smile],
    jumps: tuple[float, float, float] | None = None,
    delta: tuple[float, float] = (0.05, 0.95),
    n_steps: int = 100,
    N: int = 256,
    start: RoughHestonXi | None = None,
):
    smiles = sorted(smiles, key=lambda s: s.T)
    base = atm_curve(smiles)
    n = len(smiles)
    x0 = [1.0, 0.5, -0.7, 0.1, *[1.0] * n]
    lo = [0.0, 0.01, -0.999, 0.01, *[0.2] * n]
    hi = [30.0, 5.0, 0.999, 0.49, *[5.0] * n]
    if jumps is not None:
        m = start or calibrate_xi(smiles, None, delta, n_steps, N)
        x0 = [m.lam, m.nu, m.rho, m.H, *jumps, *(m.xi.xi / base.xi)]
        lo[4:4] = [0.0, -0.6, 0.01]
        hi[4:4] = [10.0, 0.2, 0.6]

    def make(x):
        m = RoughHestonXi(base.scaled(x[-n:]), *x[:4], n_steps=n_steps)
        return m if jumps is None else levy.Jumps(m, *x[4:7])

    return calib.fit(make, x0, (lo, hi), smiles, delta, N)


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


def kernel_error(H: float, c: ArrayLike, x: ArrayLike, T: float) -> float:
    alpha = H + 0.5
    c, x = np.asarray(c, dtype=float), np.asarray(x, dtype=float)
    norm = T ** (2 * H) / (2 * H * gamma(alpha) ** 2)
    xs = np.where(x > 0, x, 1.0)
    b = np.where(x > 0, xs**-alpha * gammainc(alpha, x * T), T**alpha / gamma(alpha + 1))
    s = x[:, None] + x[None, :]
    ss = np.where(s > 0, s, 1.0)
    G = np.where(s > 0, -np.expm1(-s * T) / ss, T)
    return float(np.sqrt(max(norm - 2 * c @ b + c @ G @ c, 0.0) / norm))


def ramp(x: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t, x = t[:, None], x[None, :]
    z = x * t
    xs = np.where(x > 0, x, 1.0)
    e = np.exp(-z)
    R = np.where(z > 1e-4, -np.expm1(-z) / xs, t * (1 - z / 2 + z * z / 6))
    dR = np.where(z > 1e-4, (t * e - R) / xs, t * t * (-0.5 + z / 3 - z * z / 8))
    return R, dR


def kernel_roots(H: float, c: np.ndarray, x: np.ndarray, T: float, grid: int = 2000) -> np.ndarray:
    alpha = H + 0.5
    t = T * np.logspace(-14, 0, grid)

    def gap(t):
        return t ** (alpha - 1) / gamma(alpha) - np.exp(-np.outer(t, x)) @ c

    pos = gap(t) >= 0
    i = np.flatnonzero(pos[1:] != pos[:-1])
    lo, hi, up = np.log(t[i]), np.log(t[i + 1]), pos[i]
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        same = (gap(np.exp(mid)) >= 0) == up
        lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
    return np.exp(0.5 * (lo + hi))


def kernel_l1(
    H: float, c: ArrayLike, x: ArrayLike, T: float, grad: bool = False
) -> float | tuple[float, np.ndarray, np.ndarray]:
    alpha = H + 0.5
    c, x = np.asarray(c, dtype=float), np.asarray(x, dtype=float)
    t = np.r_[0.0, kernel_roots(H, c, x, T), T]
    R, dR = ramp(x, t)
    F = t**alpha / gamma(alpha + 1) - R @ c
    norm = T**alpha / gamma(alpha + 1)
    s = np.sign(np.diff(F))
    err = float(s @ np.diff(F) / norm)
    if not grad:
        return err
    return err, -(s @ np.diff(R, axis=0)) / norm, -c * (s @ np.diff(dR, axis=0)) / norm


def grow(solve, n: int, z0: np.ndarray) -> np.ndarray:
    best = solve(z0).x
    for k in range(1, n):
        order = np.argsort(best[k:])
        c, x = best[:k][order], best[k:][order]
        edges = np.r_[x[0] - 2.0, x, x[-1] + 2.0]
        starts = [
            np.r_[c, c.min(), x, 0.5 * (lo + hi)]
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        ]
        if k > 1:
            old, new = np.linspace(0.0, 1.0, k), np.linspace(0.0, 1.0, k + 1)
            starts.append(np.r_[np.interp(new, old, c) - np.log1p(1 / k), np.interp(new, old, x)])
        best = min((solve(z0) for z0 in starts), key=lambda r: r.fun).x
    order = np.argsort(best[n:])
    return np.r_[best[:n][order], best[n:][order]]


def bounded(objective, cap: float | None, jac: bool = False, **options):
    def solve(z0):
        k = len(z0) // 2
        with np.errstate(over="ignore", invalid="ignore"):
            if cap is None:
                return minimize(objective, z0, jac=jac, method="BFGS", options=options)
            hi = np.log(cap)
            z0 = np.r_[z0[:k], np.minimum(z0[k:], hi - 1e-3)]
            bounds = [(None, None)] * k + [(None, hi)] * k
            return minimize(
                objective, z0, jac=jac, method="L-BFGS-B", bounds=bounds, options=options
            )

    return solve


def kernel_fit_l1(H: float, n: int, T: float, x_max: float | None) -> tuple[np.ndarray, np.ndarray]:
    def objective(z):
        k = len(z) // 2
        c, x = np.exp(z[:k]), np.exp(z[k:])
        err, gc, gx = kernel_l1(H, c, x, 1.0, grad=True)
        return err, np.r_[c * gc, x * gx]

    cap = None if x_max is None else x_max * T
    solve = bounded(objective, cap, jac=True, maxiter=5000)
    z = grow(solve, n, np.array([-np.log(gamma(H + 0.5)), 0.0]))
    return np.exp(z[:n]) * T ** (H - 0.5), np.exp(z[n:]) / T


def kernel_fit(
    H: float, n: int, T: float, norm: str = "l2", x_max: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    if norm == "l1":
        return kernel_fit_l1(H, n, T, x_max)
    if norm != "l2":
        raise ValueError(f"norm must be 'l1' or 'l2', got {norm!r}")

    def objective(z):
        k = len(z) // 2
        return kernel_error(H, np.exp(z[:k]), np.exp(z[k:]), T) ** 2

    solve = bounded(objective, x_max, gtol=1e-14, maxiter=5000)
    z = grow(solve, n, np.array([np.log(T ** (H - 0.5) / gamma(H + 0.5)), -np.log(T)]))
    return np.exp(z[:n]), np.exp(z[n:])


def three_point_law(x: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray]:
    A = (6 + np.sqrt(3)) / 4
    r = np.sqrt((3 * x + A * A * z) * z)
    lo, hi = r - 0.75 * z, r + 0.75 * z
    mid, top = (A - 0.75) * z, A * z + r
    y = np.stack([x * ((A - 3) * z + r) / top, x + mid, x + top])
    p = np.stack([(x * z + mid * top) / (2 * r * lo), 2 * x * z / (lo * hi),
                  x * z * ((2.25 - 2 * A) * z + r) / (2 * r * hi * top)])
    return y, p


def three_point(x: np.ndarray, z: float, u: np.ndarray) -> np.ndarray:
    y, p = three_point_law(x, z)
    return np.where(u < p[0], y[0], np.where(u < p[0] + p[1], y[1], y[2]))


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
    def from_rough(
        cls, m: RoughHeston, n: int = 20, n_steps: int = 400, T: float | None = None
    ) -> LiftedHeston:
        c, x = lift_weights(m.H, n) if T is None else kernel_fit(m.H, n, T)
        return cls(m.v0, m.lam, m.theta, m.nu, m.rho, c, x, n_steps)

    def g0(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)[..., None]
        ramp = np.where(self.x > 0, -np.expm1(-self.x * t) / np.where(self.x > 0, self.x, 1.0), t)
        return self.v0 + self.lam * self.theta * (self.c * ramp).sum(-1)

    def riccati(self, u: ArrayLike, T: float) -> tuple[np.ndarray, np.ndarray]:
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
        h = np.zeros_like(out)
        out[:, 0] = rhs(0.0)[:, 0]
        for k in range(self.n_steps):
            f = out[:, k : k + 1]
            a = decay * psi + phi1 * f
            psi = a + phi2 * (rhs(a @ self.c[:, None]) - f)
            h[:, k + 1] = psi @ self.c
            out[:, k + 1] = rhs(h[:, k + 1 : k + 2])[:, 0]
        return out, h

    def exponents(self, u: ArrayLike, T: float) -> tuple[np.ndarray, np.ndarray]:
        u = np.asarray(u, dtype=complex)
        f, h = self.riccati(u.ravel(), T)
        g = self.g0(T - np.linspace(0.0, T, self.n_steps + 1))
        log = np.trapezoid(f * g, dx=T / self.n_steps)
        return log.reshape(u.shape), (self.nu * h[:, -1]).reshape(u.shape)

    cf = RoughHeston.cf

    price = RoughHeston.price

    def step_cov(self, dt: float) -> np.ndarray:
        xs = np.where(self.x > 0, self.x, 1.0)
        s = self.x[:, None] + self.x[None, :]
        C = np.empty((len(self.x) + 1,) * 2)
        C[0, 0] = dt
        C[0, 1:] = C[1:, 0] = np.where(self.x > 0, -np.expm1(-self.x * dt) / xs, dt)
        C[1:, 1:] = np.where(s > 0, -np.expm1(-s * dt) / np.where(s > 0, s, 1.0), dt)
        return C

    def drift_flow(self, h: float) -> tuple[np.ndarray, np.ndarray]:
        n = self.x.shape[0]
        M = np.zeros((n + 1, n + 1))
        M[:n, :n] = -np.diag(self.x) - self.lam * self.c[None, :]
        M[:n, n] = self.lam * (self.theta - self.v0)
        E = expm(M * h)
        return E[:n, :n], E[:n, n]

    def steps(
        self, T: float, n_steps: int, n_paths: int, seed: int = 0, scheme: str = "euler"
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        if scheme == "weak":
            yield from self.weak_steps(T, n_steps, n_paths, seed)
            return
        if scheme not in ("euler", "exact"):
            raise ValueError(f"scheme must be 'euler', 'exact' or 'weak', got {scheme!r}")
        exact = scheme == "exact"
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        n = self.x.shape[0]
        g = self.g0(np.arange(1, n_steps + 1) * dt)
        decay = np.exp(-self.x * dt)
        C = self.step_cov(dt)
        w, Q = np.linalg.eigh(C)
        root = (Q * np.sqrt(np.maximum(w, 0.0))).T
        U = np.zeros((n_paths, n))
        V = np.full(n_paths, self.v0)
        X = np.zeros(n_paths)
        for k in range(n_steps):
            vp = np.maximum(V, 0.0)
            if exact:
                z = rng.standard_normal((n_paths, n + 2))
                G = z[:, : n + 1] @ root
                dW = G[:, 0]
                U = (
                    decay * U
                    + (-self.lam * V)[:, None] * C[0, 1:]
                    + (self.nu * np.sqrt(vp))[:, None] * G[:, 1:]
                )
                z2 = z[:, -1]
            else:
                z1, z2 = rng.standard_normal((2, n_paths))
                dW = np.sqrt(dt) * z1
                U = (U + (-self.lam * V * dt + self.nu * np.sqrt(vp) * dW)[:, None]) / (
                    1 + self.x * dt
                )
            dB = self.rho * dW + np.sqrt(1 - self.rho**2) * np.sqrt(dt) * z2
            X = X - 0.5 * vp * dt + np.sqrt(vp) * dB
            V = g[k] + U @ self.c
            yield X, V

    def weak_steps(
        self, T: float, n_steps: int, n_paths: int, seed: int = 0
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(seed)
        h = T / n_steps
        P, q = self.drift_flow(h / 2)
        cbar = self.c.sum()
        z = (self.nu * cbar) ** 2 * h
        j = int(np.argmin(self.x))
        a = np.sqrt(1 - self.rho**2)
        Z = np.zeros((n_paths, self.x.shape[0]))
        V = np.full(n_paths, self.v0)
        X = np.zeros(n_paths)

        def bs(v, g):
            vp = np.maximum(v, 0.0)
            return a * np.sqrt(vp * h) * g - 0.5 * a * a * vp * h

        for _ in range(n_steps):
            first = rng.random(n_paths) < 0.5
            g = rng.standard_normal(n_paths)
            X = X + np.where(first, bs(V, g), 0.0)
            Y = Z @ P.T + q
            v = self.v0 + Y @ self.c
            Y = Y + ((three_point(np.maximum(v, 0.0), z, rng.random(n_paths)) - v) / cbar)[:, None]
            Z1 = Y @ P.T + q
            V1 = self.v0 + Z1 @ self.c
            iv = 0.5 * (V + V1) * h
            dM = Z1[:, j] - Z[:, j] + self.x[j] * 0.5 * (Z[:, j] + Z1[:, j]) * h
            dM += self.lam * (iv - self.theta * h)
            X = X + self.rho / self.nu * dM - 0.5 * self.rho**2 * iv
            Z, V = Z1, V1
            X = X + np.where(first, 0.0, bs(V, g))
            yield X, V

    def monitored(
        self,
        T: float,
        n_steps: int,
        n_paths: int,
        every: int = 1,
        seed: int = 0,
        backend: str = "numpy",
    ) -> np.ndarray:
        if n_steps % every:
            raise ValueError("n_steps must be a multiple of every")
        if backend == "cpp":
            params = (self.v0, self.lam, self.theta, self.nu, self.rho)
            flow, shift = self.drift_flow(0.5 * T / n_steps)
            return core.lifted_weak(
                params, self.c, self.x, flow, shift, T, n_steps, n_paths, every, seed
            )
        lo, hi = np.zeros(n_paths), np.zeros(n_paths)
        for k, (X, V) in enumerate(self.weak_steps(T, n_steps, n_paths, seed), 1):  # noqa: B007
            if k % every == 0:
                lo, hi = np.minimum(lo, X), np.maximum(hi, X)
        return np.stack([X, lo, hi, V])

    def simulate(
        self, T: float, n_steps: int, n_paths: int, seed: int = 0, scheme: str = "euler"
    ) -> tuple[np.ndarray, np.ndarray]:
        return deque(self.steps(T, n_steps, n_paths, seed, scheme), maxlen=1)[0]


@dataclass(frozen=True)
class LiftedHestonXi:
    xi: Callable[[np.ndarray], np.ndarray]
    lam: float
    nu: float
    rho: float
    H: float
    c: np.ndarray = field(repr=False)
    x: np.ndarray = field(repr=False)
    n_steps: int = 200

    riccati = LiftedHeston.riccati

    def exponents(self, u: ArrayLike, T: float) -> tuple[np.ndarray, np.ndarray]:
        u = np.asarray(u, dtype=complex)
        f, h = self.riccati(u.ravel(), T)
        dt = T / self.n_steps
        C = cumtrapz(f + self.lam * h, dt)
        knots = self.xi.T[self.xi.T < T] if isinstance(self.xi, ForwardVariance) else []
        edges = np.unique(np.r_[np.linspace(0.0, T, self.n_steps + 1), knots])
        at = interp_rows(C, T - edges, dt)
        log = (at[:, :-1] - at[:, 1:]) @ self.xi(0.5 * (edges[1:] + edges[:-1]))
        return log.reshape(u.shape), (self.nu * h[:, -1]).reshape(u.shape)

    cf = RoughHeston.cf
    price = RoughHeston.price


@cache
def kernel_table(n: int, norm: str = "l1", lo: float = 0.01, hi: float = 0.4, m: int = 40):
    H = np.linspace(lo, hi, m)
    z = np.array([np.log(np.concatenate(kernel_fit(h, n, 1.0, norm))) for h in H])
    spline = CubicSpline(H, z)

    def nodes(H: float, T: float) -> tuple[np.ndarray, np.ndarray]:
        c, x = np.exp(spline(H)).reshape(2, n)
        return c * T ** (H - 0.5), x / T

    return nodes
