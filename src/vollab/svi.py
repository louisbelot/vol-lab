from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares, lsq_linear, minimize

from vollab.surface import Smile

_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


@dataclass(frozen=True)
class SVI:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def w(self, k: ArrayLike) -> np.ndarray:
        x = np.asarray(k, dtype=float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma**2))

    def dw(self, k: ArrayLike) -> np.ndarray:
        x = np.asarray(k, dtype=float) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.sigma**2))

    def d2w(self, k: ArrayLike) -> np.ndarray:
        x = np.asarray(k, dtype=float) - self.m
        return self.b * self.sigma**2 / (x * x + self.sigma**2) ** 1.5

    def g(self, k: ArrayLike) -> np.ndarray:
        return butterfly_g(k, self.w(k), self.dw(k), self.d2w(k))

    def density(self, k: ArrayLike) -> np.ndarray:
        return lognormal_density(k, self.w(k), self.g(k))

    @classmethod
    def from_ssvi(cls, theta: float, phi: float, rho: float) -> SVI:
        return cls(
            0.5 * theta * (1.0 - rho**2),
            0.5 * theta * phi,
            rho,
            -rho / phi,
            np.sqrt(1.0 - rho**2) / phi,
        )

    @property
    def min_w(self) -> float:
        return self.a + self.b * self.sigma * np.sqrt(1.0 - self.rho**2)

    @property
    def wings(self) -> tuple[float, float]:
        return self.b * (1.0 - self.rho), self.b * (1.0 + self.rho)


def butterfly_g(k, w, dw, d2w):
    k = np.asarray(k, dtype=float)
    return (1.0 - k * dw / (2.0 * w)) ** 2 - 0.25 * dw**2 * (1.0 / w + 0.25) + 0.5 * d2w


def lognormal_density(k, w, g):
    d2 = -np.asarray(k, dtype=float) / np.sqrt(w) - 0.5 * np.sqrt(w)
    return g * _INV_SQRT_2PI / np.sqrt(w) * np.exp(-0.5 * d2 * d2)


def _inner(k, w, wt, m, sigma, w_max):
    y = (k - m) / sigma
    z = np.sqrt(y * y + 1.0)
    A = np.column_stack([np.ones_like(y), 0.5 * (z + y), 0.5 * (z - y)]) * wt[:, None]
    res = lsq_linear(
        A, w * wt, bounds=([-np.inf, 0.0, 0.0], [w_max, 2.0 * sigma, 2.0 * sigma]), method="bvls"
    )
    a, up, dn = res.x
    b = (up + dn) / (2.0 * sigma)
    rho = (up - dn) / (up + dn) if up + dn > 0 else 0.0
    return SVI(a, b, rho, m, sigma), 2.0 * res.cost


def _to_free(p: SVI) -> np.ndarray:
    lee = 2.0 / (1.0 + abs(p.rho))
    frac = np.clip(p.b / lee, 1e-9, 1.0 - 1e-9)
    return np.array(
        [
            np.log(max(p.min_w, 1e-12)),
            np.log(frac / (1.0 - frac)),
            np.arctanh(np.clip(p.rho, -0.999, 0.999)),
            p.m,
            np.log(p.sigma),
        ]
    )


def _from_free(x) -> SVI:
    rho = np.tanh(x[2])
    b = 2.0 / (1.0 + abs(rho)) / (1.0 + np.exp(-x[1]))
    sigma = np.exp(x[4])
    return SVI(np.exp(x[0]) - b * sigma * np.sqrt(1.0 - rho**2), b, rho, x[3], sigma)


def ssvi_phi_max(theta, rho):
    lim = 4.0 / (theta * (1.0 + np.abs(rho)))
    return np.minimum(lim, np.sqrt(lim))


def _ssvi_slice(k, w, wt):
    theta0 = float(np.interp(0.0, k, w)) if k.min() < 0 < k.max() else float(np.median(w))

    def unpack(x):
        theta, rho = np.exp(x[0]), np.tanh(x[1])
        return SVI.from_ssvi(theta, ssvi_phi_max(theta, rho) / (1.0 + np.exp(-x[2])), rho)

    res = minimize(
        lambda x: np.sum((wt * (unpack(x).w(k) - w)) ** 2),
        [np.log(theta0), -0.5, 0.0],
        method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-14, "maxiter": 4000},
    )
    return unpack(res.x)


def _no_butterfly(k, w, wt, starts, k_check, margin=1e-4):
    def cost(x):
        return np.sum((wt * (_from_free(x).w(k) - w)) ** 2)

    best, best_cost = None, np.inf
    for p in starts:
        x0 = _to_free(p)
        scale = cost(x0)
        with np.errstate(all="ignore"):
            res = minimize(
                lambda x, scale=scale: cost(x) / scale,
                x0,
                method="SLSQP",
                constraints={"type": "ineq", "fun": lambda x: _from_free(x).g(k_check) - margin},
                options={"maxiter": 1000, "ftol": 1e-14},
            )
        q = _from_free(res.x)
        c = cost(res.x)
        if q.g(k_check).min() >= 0 and c < best_cost:
            best, best_cost = q, c
    return best


def _capped(k, w, wt, start, k_check, cap, margin=1e-4, tol=1e-7):
    def gaps(p):
        return np.r_[p.g(k_check) - margin, cap - p.w(k_check)]

    def residuals(x, mu):
        p = _from_free(x)
        return np.r_[wt * (p.w(k) - w), mu * np.minimum(gaps(p), 0.0)]

    x = _to_free(start)
    with np.errstate(all="ignore"):
        for mu in wt.max() * 10.0 ** np.arange(-4, 7):
            x = least_squares(residuals, x, args=(mu,), x_scale="jac").x
            p = _from_free(x)
            if gaps(p).min() >= -tol:
                return p
    return None


def fit(
    k: ArrayLike,
    w: ArrayLike,
    weights: ArrayLike | None = None,
    sigma_bounds: tuple[float, float] = (1e-3, 2.0),
    n_grid: int = 7,
    n_polish: int = 3,
    no_butterfly: bool = False,
    below: SVI | None = None,
) -> SVI:
    k, w = np.asarray(k, dtype=float), np.asarray(w, dtype=float)
    wt = np.ones_like(k) if weights is None else np.asarray(weights, dtype=float)
    order = np.argsort(k)
    k, w, wt = k[order], w[order], wt[order]
    if len(k) < 5:
        raise ValueError("raw SVI has five parameters, need at least five strikes")
    w_max = float(w.max())
    lo, hi = np.log(sigma_bounds[0]), np.log(sigma_bounds[1])
    span = k.max() - k.min()

    def cost(x):
        m, ls = x
        return _inner(k, w, wt, m, np.exp(np.clip(ls, lo, hi)), w_max)[1]

    grid = [
        (m, ls) for m in np.linspace(k.min(), k.max(), n_grid) for ls in np.linspace(lo, hi, n_grid)
    ]
    starts = sorted(grid, key=cost)[:n_polish]
    best = None
    for x0 in starts:
        res = minimize(
            cost,
            x0,
            method="Nelder-Mead",
            options={"xatol": 1e-6 * span, "fatol": 1e-12, "maxiter": 2000},
        )
        if best is None or res.fun < best.fun:
            best = res
    m, ls = best.x
    p = _inner(k, w, wt, m, np.exp(np.clip(ls, lo, hi)), w_max)[0]
    if no_butterfly:
        L = max(3.0, 2.0 * np.abs(k).max())
        k_check = np.linspace(-L, L, 1601)
        if p.g(k_check).min() < 0:
            safe = _ssvi_slice(k, w, wt)
            p = _no_butterfly(k, w, wt, [p, safe], k_check) or safe
    if below is not None:
        L = max(3.0, 2.0 * np.abs(k).max())
        k_check = np.linspace(-L, L, 1601)
        cap = below.w(k_check)
        if np.any(p.w(k_check) > cap) or p.g(k_check).min() < 0:
            p = _capped(k, w, wt, p, k_check, cap) or p
    return p


def smile_weights(s: Smile) -> np.ndarray:
    w_bid = np.nan_to_num(s.iv_bid) ** 2 * s.T
    w_ask = s.iv_ask**2 * s.T
    return 1.0 / (w_ask - w_bid)


def fit_smile(s: Smile, **kwargs) -> SVI:
    wt = smile_weights(s)
    ok = np.isfinite(wt) & np.isfinite(s.w)
    return fit(s.k[ok], s.w[ok], wt[ok], **kwargs)


def inside_spread(s: Smile, p: SVI) -> np.ndarray:
    vol = np.sqrt(p.w(s.k) / s.T)
    return (vol >= np.nan_to_num(s.iv_bid)) & (vol <= s.iv_ask)
