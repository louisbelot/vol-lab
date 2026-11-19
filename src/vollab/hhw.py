from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gammaln, hyp1f1, ndtr

from vollab import fourier
from vollab.affine import Affine, sym
from vollab.bs import payoff_sign
from vollab.heston import Heston
from vollab.heston_mc import qe_variance
from vollab.iv import implied_vol
from vollab.mc import MCResult, Seed, estimate

Curve = Callable[[np.ndarray], np.ndarray]


def _b(lam, t):
    return -np.expm1(-lam * t) / lam


def sqrt_cir(
    x0: float, kappa: float, theta: float, xi: float, t: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray(t, dtype=float)
    ts = np.maximum(t, 1e-12)
    e = np.exp(-kappa * ts)
    c = xi**2 * -np.expm1(-kappa * ts) / (4.0 * kappa)
    dc = 0.25 * xi**2 * e
    d = 4.0 * kappa * theta / xi**2
    nc = x0 * e / c
    dnc = -nc * (kappa + dc / c)
    g = np.sqrt(2.0 * c) * np.exp(gammaln(0.5 * (d + 1.0)) - gammaln(0.5 * d))
    m = g * hyp1f1(-0.5, 0.5 * d, -0.5 * nc)
    dm = 0.5 * dc / c * m + g * hyp1f1(0.5, 0.5 * d + 1.0, -0.5 * nc) * 0.5 * dnc / d
    mean = theta + (x0 - theta) * e
    dvar = kappa * (theta - mean) - 2.0 * m * dm
    s0 = np.sqrt(x0)
    live = t > 0.0
    return (
        np.where(live, m, s0),
        np.where(live, dm, (kappa * (theta - x0) - 0.25 * xi**2) / (2.0 * s0)),
        np.where(live, np.maximum(dvar, 0.0), 0.25 * xi**2),
    )


def sqrt_variance_mean(h: Heston, t: ArrayLike) -> np.ndarray:
    return sqrt_cir(h.v0, h.kappa, h.theta, h.xi, t)[0]


def check_correlations(a: float, b: float, c: float) -> None:
    if 1.0 - a * a - b * b - c * c + 2.0 * a * b * c < 0.0:
        raise ValueError("correlation matrix is not positive semidefinite")


def shocks(a: float, b: float, c: float) -> tuple[float, float, float, float, float]:
    s = np.sqrt(1.0 - c * c)
    bx = (b - a * c) / s
    return c, s, a, bx, np.sqrt(max(1.0 - a * a - bx * bx, 0.0))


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
        check_correlations(self.heston.rho, self.rho_xr, self.rho_vr)

    def _nodes(self, T, n):
        x, w = np.polynomial.legendre.leggauss(n)
        tau = 0.5 * T * (x + 1.0)
        return tau, 0.5 * T * w

    def rate_variance(self, T: float, n: int = 128) -> float:
        tau, w = self._nodes(T, n)
        eta, B = self.rates.eta, self.rates.B(tau)
        phi = sqrt_variance_mean(self.heston, T - tau)
        return float(w @ (eta * eta * B * B + 2.0 * self.rho_xr * eta * B * phi))

    def cf(self, u: ArrayLike, T: float, n: int = 128, approx: str = "h1") -> np.ndarray:
        u = np.asarray(u, dtype=complex)
        if approx == "h2":
            return self.cf_riccati(u, T)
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

    def affine(self, stochastic: bool = True) -> Affine:
        h, lam, eta = self.heston, self.rates.lam, self.rates.eta
        a, b, c = h.rho, self.rho_xr, self.rho_vr
        n = 4 if stochastic else 3
        K1 = np.zeros((n, n))
        K1[0, 1], K1[0, 2], K1[1, 1], K1[2, 2] = -0.5, 1.0, -h.kappa, -lam
        H1 = np.zeros((n, n, n))
        H1[1, :3, :3] = [[1.0, a * h.xi, 0.0], [a * h.xi, h.xi**2, 0.0], [0.0, 0.0, 0.0]]

        def coefs(t):
            m, dm, ds2 = sqrt_cir(h.v0, h.kappa, h.theta, h.xi, t)
            nt = len(t)
            K0 = np.zeros((nt, n))
            K0[:, 1] = h.kappa * h.theta
            H0 = np.zeros((nt, n, n))
            H0[:, 2, 2] = eta**2
            H = np.repeat(H1[None], nt, axis=0)
            if not stochastic:
                sym(H0, 0, 2, b * eta * m)
                sym(H0, 1, 2, c * h.xi * eta * m)
            else:
                s = np.sqrt(ds2)
                K0[:, 3] = dm
                sym(H0, 2, 3, c * eta * s)
                H0[:, 3, 3] = ds2
                sym(H[:, 3], 0, 2, b * eta)
                sym(H[:, 3], 1, 2, c * h.xi * eta)
                sym(H[:, 3], 0, 3, a * s)
                sym(H[:, 3], 1, 3, h.xi * s)
            return K0, np.broadcast_to(K1, (nt, n, n)), H0, H

        x0 = np.array([0.0, h.v0, 0.0, np.sqrt(h.v0)])[:n]
        return Affine(coefs, np.eye(n)[2], x0)

    def cf_riccati(self, u: ArrayLike, T: float, stochastic: bool = True) -> np.ndarray:
        u = np.asarray(u, dtype=complex)
        h = self.heston
        umax = float(np.max(np.abs(u), initial=0.0))
        steps = int(50 + T * (h.kappa + self.rates.lam + h.xi * umax))
        phi = self.affine(stochastic).cf(u, T, n_steps=steps)
        return np.exp(0.5 * (1j * u - 1.0) * self.rates.integral_variance(T)) * phi

    def price(
        self,
        S: float,
        K: ArrayLike,
        T: float,
        P: float,
        kind: str = "call",
        n_max: int = 65536,
        approx: str = "h1",
    ) -> np.ndarray:
        cf = partial(self.cf, T=T, approx=approx)
        c1, c2 = self.heston.cumulants(T)
        V = self.rate_variance(T)
        a, b = fourier.cos_interval(c1 - 0.5 * V, c2 + V, fourier.fourth_cumulant(cf))
        N = fourier.cos_terms(cf, (a, b), n_max=n_max)
        return fourier.cos(cf, S / P, K, (a, b), P, kind, N)

    def implied_vol(
        self, S: float, K: ArrayLike, T: float, P: float, approx: str = "h1"
    ) -> np.ndarray:
        K = np.asarray(K, dtype=float)
        return implied_vol(self.price(S, K, T, P, approx=approx), S, K, T, -np.log(P) / T)

    def simulate(
        self,
        S: float,
        T: float,
        curve: Curve,
        n_steps: int,
        n_paths: int,
        seed: Seed = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        h, hw = self.heston, self.rates
        lam, eta = hw.lam, hw.eta
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        grid = np.linspace(0.0, T, n_steps + 1)
        alpha = -np.log(curve(grid)) + 0.5 * hw.integral_variance(grid)
        e = np.exp(-lam * dt)
        sx = eta * np.sqrt(_b(2.0 * lam, dt))
        cov = eta**2 / lam * (_b(lam, dt) - _b(2.0 * lam, dt))
        sy = np.sqrt(max(float(hw.integral_variance(dt)) - (cov / sx) ** 2, 0.0))
        rv, sr, a, bx, cx = shocks(h.rho, self.rho_xr, self.rho_vr)

        x = np.zeros(n_paths)
        v = np.full(n_paths, h.v0)
        lnS = np.full(n_paths, np.log(S))
        R = np.zeros(n_paths)
        for k in range(n_steps):
            zv, z2, z3, z4 = rng.standard_normal((4, n_paths))
            vn, _ = qe_variance(h, v, dt, ndtr(zv))
            zr = rv * zv + sr * z2
            y = x * _b(lam, dt) + cov / sx * zr + sy * z4
            x = x * e + sx * zr
            dR = alpha[k + 1] - alpha[k] + y
            vbar = 0.5 * (v + vn)
            dv = (vn - v - h.kappa * (h.theta - vbar) * dt) / h.xi
            lnS += dR - 0.5 * vbar * dt + a * dv + np.sqrt(vbar * dt) * (bx * z2 + cx * z3)
            R += dR
            v = vn
        return np.exp(lnS), np.exp(-R)

    def mc_price(
        self,
        S: float,
        K: ArrayLike,
        T: float,
        curve: Curve,
        n_steps: int,
        n_paths: int,
        kind: str = "call",
        seed: Seed = None,
    ) -> list[MCResult]:
        ST, disc = self.simulate(S, T, curve, n_steps, n_paths, seed)
        w = payoff_sign(kind)
        return [
            estimate(disc * np.maximum(w * (ST - k), 0.0), disc * ST, S)
            for k in np.atleast_1d(np.asarray(K, dtype=float))
        ]
