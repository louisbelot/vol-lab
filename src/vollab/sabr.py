from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares

from vollab import bs
from vollab.mc import Seed
from vollab.surface import Smile, vol_weights

Formula = Literal["hagan", "obloj"]


def _safe(u, small):
    return np.where(small, 1.0, u)


def z_over_x(z: ArrayLike, rho: float) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    small = np.abs(z) < 1e-7
    zs = _safe(z, small)
    d = zs - rho
    root = np.sqrt(d * d + 1.0 - rho * rho)
    x = np.where(d >= 0.0, np.log((root + d) / (1.0 - rho)), np.log((1.0 + rho) / (root - d)))
    return np.where(small, 1.0 - 0.5 * rho * z + (2.0 - 3.0 * rho * rho) * z * z / 12.0, zs / x)


def _expm1_ratio(u):
    small = u == 0.0
    us = _safe(u, small)
    return np.where(small, 1.0, np.expm1(us) / us)


@dataclass(frozen=True)
class SABR:
    alpha: float
    beta: float
    rho: float
    nu: float

    def correction(self, F: float, K: ArrayLike, T: float) -> np.ndarray:
        a, b, r, n = self.alpha, self.beta, self.rho, self.nu
        fk = (F * np.asarray(K, dtype=float)) ** (0.5 * (1.0 - b))
        return 1.0 + T * (
            (1.0 - b) ** 2 * a * a / (24.0 * fk * fk)
            + r * b * n * a / (4.0 * fk)
            + (2.0 - 3.0 * r * r) * n * n / 24.0
        )

    def vol(self, F: float, K: ArrayLike, T: float, formula: Formula = "hagan") -> np.ndarray:
        a, b, r, n = self.alpha, self.beta, self.rho, self.nu
        K = np.asarray(K, dtype=float)
        lfk = np.log(F / K)
        if formula == "hagan":
            fk = (F * K) ** (0.5 * (1.0 - b))
            l2 = ((1.0 - b) * lfk) ** 2
            lead = a / (fk * (1.0 + l2 / 24.0 + l2 * l2 / 1920.0)) * z_over_x(n / a * fk * lfk, r)
        elif formula == "obloj":
            ratio = K ** (1.0 - b) * _expm1_ratio((1.0 - b) * lfk)
            lead = a / ratio * z_over_x(n / a * ratio * lfk, r)
        else:
            raise ValueError(f"formula must be 'hagan' or 'obloj', got {formula!r}")
        return lead * self.correction(F, K, T)

    def density(
        self, F: float, K: ArrayLike, T: float, formula: Formula = "hagan", h: float = 1e-4
    ) -> np.ndarray:
        K = np.asarray(K, dtype=float)
        put = K < F

        def otm(k):
            vol = self.vol(F, k, T, formula)
            return np.where(put, bs.price(F, k, T, 0, vol, kind="put"), bs.price(F, k, T, 0, vol))

        lo, mid, hi = (otm(k) for k in (K * (1.0 - h), K, K * (1.0 + h)))
        return (lo - 2.0 * mid + hi) / (h * K) ** 2


def alpha_from_atm(F: float, T: float, atm: float, beta: float, rho: float, nu: float) -> float:
    f = F ** (1.0 - beta)
    coeffs = [
        (1.0 - beta) ** 2 * T / (24.0 * f * f),
        rho * beta * nu * T / (4.0 * f),
        1.0 + (2.0 - 3.0 * rho * rho) * nu * nu * T / 24.0,
        -atm * f,
    ]
    roots = np.roots(np.trim_zeros(coeffs, "f"))
    real = roots[(np.abs(roots.imag) < 1e-12) & (roots.real > 0.0)].real
    return float(real.min()) if real.size else np.nan


def arbitrage_strike(
    p: SABR, F: float, T: float, formula: Formula = "hagan", n_sd: float = 6.0, n: int = 2001
) -> float:
    sd = float(p.vol(F, F, T, formula)) * np.sqrt(T)
    K = F * np.exp(np.linspace(-n_sd * sd, 0.0, n))
    bad = K[p.density(F, K, T, formula) < 0.0]
    return float(bad.max()) if bad.size else 0.0


def calibrate(
    s: Smile,
    beta: float = 1.0,
    formula: Formula = "hagan",
    starts: tuple[tuple[float, float], ...] = ((-0.5, 0.5), (-0.5, 2.0), (-0.8, 5.0)),
) -> SABR:
    near = np.argsort(np.abs(s.k))[:3]
    atm = float(np.polyval(np.polyfit(s.k[near], s.iv[near], 2), 0.0))
    wt = vol_weights(s)
    ok = np.isfinite(wt)
    K, iv, sc = s.K[ok], s.iv[ok], np.sqrt(wt[ok] / wt[ok].sum())

    def model(x):
        rho, nu = map(float, x)
        return SABR(alpha_from_atm(s.F, s.T, atm, beta, rho, nu), beta, rho, nu)

    def residuals(x):
        return sc * np.nan_to_num(model(x).vol(s.F, K, s.T, formula) - iv, nan=1.0)

    bounds = ([-0.999, 1e-4], [0.999, 50.0])
    best = min(
        (least_squares(residuals, x0, bounds=bounds, xtol=1e-10, ftol=1e-10) for x0 in starts),
        key=lambda res: res.cost,
    )
    return model(best.x)


def paths(
    p: SABR, F: float, T: float, n_steps: int, n_paths: int, seed: Seed = None
) -> tuple[np.ndarray, np.ndarray]:
    if p.beta != 1.0:
        raise ValueError(f"paths simulates the lognormal case beta = 1, got {p.beta}")
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    z = rng.standard_normal((2, n_steps, n_paths))
    log_a = np.cumsum(p.nu * np.sqrt(dt) * z[0] - 0.5 * p.nu**2 * dt, axis=0)
    alpha = p.alpha * np.exp(np.vstack([np.zeros((1, n_paths)), log_a]))
    iv = 0.5 * (alpha[1:] ** 2 + alpha[:-1] ** 2) * dt
    dx = p.rho / p.nu * np.diff(alpha, axis=0) - 0.5 * iv + np.sqrt((1 - p.rho**2) * iv) * z[1]
    x = np.vstack([np.zeros((1, n_paths)), np.cumsum(dx, axis=0)])
    return F * np.exp(x), alpha
