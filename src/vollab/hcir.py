from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

from vollab import fourier
from vollab.affine import Affine, sym
from vollab.bs import payoff_sign
from vollab.heston import Heston
from vollab.heston_mc import qe_variance
from vollab.hhw import check_correlations, shocks, sqrt_cir
from vollab.iv import implied_vol
from vollab.mc import MCResult, Seed, estimate


@dataclass(frozen=True)
class CIR:
    r0: float
    lam: float
    theta: float
    eta: float

    def bond(self, T: ArrayLike) -> np.ndarray:
        T = np.asarray(T, dtype=float)
        lam, eta = self.lam, self.eta
        g = np.sqrt(lam * lam + 2.0 * eta * eta)
        e = np.expm1(g * T)
        den = (g + lam) * e + 2.0 * g
        lnA = 2.0 * lam * self.theta / eta**2 * (np.log(2.0 * g / den) + 0.5 * (lam + g) * T)
        return np.exp(lnA - 2.0 * e / den * self.r0)

    def sqrt_moments(self, t: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return sqrt_cir(self.r0, self.lam, self.theta, self.eta, t)


@dataclass(frozen=True)
class HCIR:
    heston: Heston
    rates: CIR
    rho_xr: float = 0.0
    rho_vr: float = 0.0

    def __post_init__(self):
        check_correlations(self.heston.rho, self.rho_xr, self.rho_vr)

    def affine(self, approx: str = "h2") -> Affine:
        h, q = self.heston, self.rates
        a, b, c = h.rho, self.rho_xr, self.rho_vr
        xi, eta = h.xi, q.eta
        n = 6 if approx == "h2" else 3
        x, v, r, nu, R, z = range(6)
        K1 = np.zeros((n, n))
        K1[x, v], K1[x, r], K1[v, v], K1[r, r] = -0.5, 1.0, -h.kappa, -q.lam
        base = np.zeros((n, n, n))
        base[v, x, x] = 1.0
        base[v, x, v] = base[v, v, x] = a * xi
        base[v, v, v] = xi * xi
        base[r, r, r] = eta * eta

        def coefs(t):
            mv, dmv, s2v = sqrt_cir(h.v0, h.kappa, h.theta, xi, t)
            mr, dmr, s2r = q.sqrt_moments(t)
            nt = len(t)
            K0 = np.zeros((nt, n))
            K0[:, v], K0[:, r] = h.kappa * h.theta, q.lam * q.theta
            K = np.repeat(K1[None], nt, axis=0)
            H0 = np.zeros((nt, n, n))
            H = np.repeat(base[None], nt, axis=0)
            if approx != "h2":
                sym(H0, x, r, b * eta * mv * mr)
                sym(H0, v, r, c * xi * eta * mv * mr)
                return K0, K, H0, H
            sv, sr = np.sqrt(s2v), np.sqrt(s2r)
            K0[:, nu], K0[:, R], K0[:, z] = dmv, dmr, c * sv * sr
            K[:, z, nu], K[:, z, R] = dmr, dmv
            sym(H0, nu, nu, s2v)
            sym(H0, nu, R, c * sv * sr)
            sym(H0, R, R, s2r)
            _, Hv, Hr, Hn, HR, Hz = (H[:, k] for k in range(6))
            sym(Hz, x, r, b * eta)
            sym(Hn, x, nu, a * sv)
            sym(Hn, x, R, b * sr)
            sym(Hv, x, z, b * sr)
            sym(Hz, x, z, a * sv)
            sym(Hz, v, r, c * xi * eta)
            sym(Hn, v, nu, xi * sv)
            sym(Hn, v, R, c * xi * sr)
            sym(Hv, v, z, c * xi * sr)
            sym(Hz, v, z, xi * sv)
            sym(HR, r, nu, c * eta * sv)
            sym(HR, r, R, eta * sr)
            sym(Hz, r, z, eta * sr)
            sym(Hr, r, z, c * eta * sv)
            sym(Hn, nu, z, c * sv * sr)
            sym(HR, nu, z, s2v)
            sym(Hn, R, z, s2r)
            sym(HR, R, z, c * sr * sv)
            Hv[:, z, z] = s2r
            Hr[:, z, z] = s2v
            Hz[:, z, z] = 2.0 * c * sv * sr
            return K0, K, H0, H

        x0 = np.array([0.0, h.v0, q.r0, np.sqrt(h.v0), np.sqrt(q.r0), np.sqrt(h.v0 * q.r0)])
        return Affine(coefs, np.eye(n)[r], x0[:n])

    def cf(self, u: ArrayLike, T: float, approx: str = "h2") -> np.ndarray:
        u = np.asarray(u, dtype=complex)
        h = self.heston
        umax = float(np.max(np.abs(u), initial=0.0))
        steps = int(50 + T * (h.kappa + self.rates.lam + (h.xi + self.rates.eta) * umax))
        phi = self.affine(approx).cf(u, T, n_steps=steps)
        return phi * self.rates.bond(T) ** (1j * u - 1.0)

    def price(
        self, S: float, K: ArrayLike, T: float, kind: str = "call", approx: str = "h2"
    ) -> np.ndarray:
        cf = partial(self.cf, T=T, approx=approx)
        c1, c2, _, c4 = fourier.cumulants(cf)
        interval = fourier.cos_interval(c1, c2, c4)
        P = float(self.rates.bond(T))
        return fourier.cos(cf, S / P, K, interval, P, kind, fourier.cos_terms(cf, interval))

    def implied_vol(self, S: float, K: ArrayLike, T: float, approx: str = "h2") -> np.ndarray:
        K = np.asarray(K, dtype=float)
        P = float(self.rates.bond(T))
        return implied_vol(self.price(S, K, T, approx=approx), S, K, T, -np.log(P) / T)

    def simulate(
        self, S: float, T: float, n_steps: int, n_paths: int, seed: Seed = None
    ) -> tuple[np.ndarray, np.ndarray]:
        h, q = self.heston, self.rates
        cir = Heston(q.r0, q.lam, q.theta, q.eta, 0.0)
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        rv, sr, a, bx, cx = shocks(h.rho, self.rho_xr, self.rho_vr)

        v = np.full(n_paths, h.v0)
        r = np.full(n_paths, q.r0)
        lnS = np.full(n_paths, np.log(S))
        R = np.zeros(n_paths)
        for _ in range(n_steps):
            zv, z2, z3 = rng.standard_normal((3, n_paths))
            vn, _ = qe_variance(h, v, dt, ndtr(zv))
            rn, _ = qe_variance(cir, r, dt, ndtr(rv * zv + sr * z2))
            dR = 0.5 * (r + rn) * dt
            vbar = 0.5 * (v + vn)
            dv = (vn - v - h.kappa * (h.theta - vbar) * dt) / h.xi
            lnS += dR - 0.5 * vbar * dt + a * dv + np.sqrt(vbar * dt) * (bx * z2 + cx * z3)
            R += dR
            v, r = vn, rn
        return np.exp(lnS), np.exp(-R)

    def mc_price(
        self,
        S: float,
        K: ArrayLike,
        T: float,
        n_steps: int,
        n_paths: int,
        kind: str = "call",
        seed: Seed = None,
    ) -> list[MCResult]:
        ST, disc = self.simulate(S, T, n_steps, n_paths, seed)
        w = payoff_sign(kind)
        return [
            estimate(disc * np.maximum(w * (ST - k), 0.0), disc * ST, S)
            for k in np.atleast_1d(np.asarray(K, dtype=float))
        ]
