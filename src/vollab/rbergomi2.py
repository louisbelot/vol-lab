from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import cholesky
from scipy.signal import fftconvolve
from scipy.special import ndtr

from vollab import rbergomi as rb
from vollab.bs import norm_pdf
from vollab.core import Backend
from vollab.mc import Seed
from vollab.rbergomi import Estimator, Scheme, SmileMC, Terminal


@dataclass(frozen=True)
class RoughTwoFactor:
    xi: float | Callable[[np.ndarray], np.ndarray]
    nu: float
    eta: float
    rho: float
    chi: float
    H: float
    rho1: float
    rho2: float = 0.0
    H2: float | None = None

    def __post_init__(self):
        if not 0.0 < self.H < 0.5:
            raise ValueError(f"H must lie in (0, 1/2), got {self.H}")
        if self.H2 is not None and not 0.0 < self.H2 < 0.5:
            raise ValueError(f"H2 must lie in (0, 1/2), got {self.H2}")
        if not 0.0 <= self.chi <= 1.0:
            raise ValueError(f"chi must lie in [0, 1], got {self.chi}")
        if abs(self.rho) > 1.0:
            raise ValueError(f"rho must lie in [-1, 1], got {self.rho}")
        if self.rho1**2 + self.rho2**2 > 1.0:
            raise ValueError(f"rho1^2 + rho2^2 must not exceed 1, got {self.rho1}, {self.rho2}")

    @property
    def rhobar(self) -> float:
        return float(np.sqrt(1.0 - self.rho**2))

    @property
    def h2(self) -> float:
        return self.H if self.H2 is None else self.H2

    @property
    def spot_corr(self) -> float:
        return float(np.hypot(self.rho1, self.rho2))

    def forward_variance(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return (
            np.asarray(self.xi(t), dtype=float) if callable(self.xi) else np.full_like(t, self.xi)
        )

    def variance(
        self,
        t: ArrayLike,
        Y1: np.ndarray,
        Y2: np.ndarray,
        var1: ArrayLike,
        var2: ArrayLike | None = None,
    ) -> np.ndarray:
        e1, e2 = self.exponentials(Y1, Y2, var1, var1 if var2 is None else var2)
        return self.forward_variance(t) * (self.chi * e1 + (1.0 - self.chi) * e2)

    def exponentials(self, Y1, Y2, var1, var2) -> tuple[np.ndarray, np.ndarray]:
        var1, var2 = np.asarray(var1, dtype=float), np.asarray(var2, dtype=float)
        w2 = self.rho**2 * var1 + self.rhobar**2 * var2
        e1 = np.exp(self.nu * Y1 - 0.5 * self.nu**2 * var1)
        e2 = np.exp(self.eta * (self.rho * Y1 + self.rhobar * Y2) - 0.5 * self.eta**2 * w2)
        return e1, e2


def one_factor(m: rb.RoughBergomi) -> RoughTwoFactor:
    return RoughTwoFactor(m.xi, nu=m.eta, eta=m.eta, rho=1.0, chi=1.0, H=m.H, rho1=m.rho)


def _terminal(m, T, n_steps, n_paths, antithetic, scheme, rng):
    dt = T / n_steps
    Y1, dW1, var1 = rb.volterra(m.H, T, n_steps, n_paths, scheme, rng)
    Y2, dW2, var2 = rb.volterra(m.h2, T, n_steps, n_paths, scheme, rng)
    dB = np.sqrt((1.0 - m.spot_corr**2) * dt) * rng.standard_normal(dW1.shape)
    t = np.arange(n_steps) * dt
    dM = m.rho1 * dW1 + m.rho2 * dW2
    out = []
    for sign in (1.0, -1.0) if antithetic else (1.0,):
        V = m.variance(t, sign * Y1[:, :-1], sign * Y2[:, :-1], var1[:-1], var2[:-1])
        sv = sign * np.sqrt(V)
        qv = V.sum(axis=1) * dt
        log_s1 = (sv * dM).sum(axis=1) - 0.5 * m.spot_corr**2 * qv
        log_s = (sv * (dM + dB)).sum(axis=1) - 0.5 * qv
        out.append(Terminal(log_s, log_s1, qv))
    return out


def terminal(
    m: RoughTwoFactor,
    T: float,
    n_steps: int,
    n_paths: int,
    antithetic: bool = False,
    scheme: Scheme = "hybrid",
    seed: Seed = None,
    batch: int = 50_000,
) -> Terminal:
    rng = np.random.default_rng(seed)
    n = n_paths // 2 if antithetic else n_paths
    parts = [
        _terminal(m, T, n_steps, min(batch, n - start), antithetic, scheme, rng)
        for start in range(0, n, batch)
    ]
    return Terminal(
        *(np.concatenate([p[j][i] for j in range(len(parts[0])) for p in parts]) for i in range(3))
    )


def smile(
    m: RoughTwoFactor,
    K: ArrayLike,
    T: float,
    n_steps: int,
    n_paths: int,
    scheme: Scheme = "hybrid",
    seed: Seed = None,
    batch: int = 50_000,
    estimator: Estimator = "mixed",
    antithetic: bool = True,
    backend: Backend = "numpy",
    threads: int = 0,
) -> SmileMC:
    if estimator not in ("base", "mixed"):
        raise ValueError(f"estimator must be 'base' or 'mixed', got {estimator!r}")
    K = np.atleast_1d(np.asarray(K, dtype=float))
    k = np.log(K)
    p = terminal(m, T, n_steps, n_paths, antithetic, scheme, seed, batch)
    if estimator == "mixed":
        price, se = rb.mixed_otm(p.log_s1, p.qv, m.spot_corr, k, antithetic, backend, threads)
    else:
        price, se = rb.base_otm(p.log_s, k, antithetic)
    return rb.to_smile(K, T, price, se)


def smooth_iv(
    m: RoughTwoFactor, K: ArrayLike, T: float, n_steps: int, n_paths: int, seed: Seed = None
) -> np.ndarray:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    p = terminal(m, T, n_steps, n_paths, antithetic=True, seed=seed)
    price = rb.conditional_otm(p, m.spot_corr, np.log(K))
    return rb.to_smile(K, T, price, np.zeros_like(price)).iv


PARAMS = ("H", "H2", "nu", "eta", "rho", "chi", "rho1", "rho2")


class SmileGrad(NamedTuple):
    iv: np.ndarray
    dparams: np.ndarray
    dlogxi: np.ndarray


def _hybrid_coeffs(H, dt: float, n: int):
    a = H - 0.5
    c = dt ** (a + 1) / (a + 1)
    L10 = c / np.sqrt(dt)
    L11 = np.sqrt(dt ** (2 * a + 1) / (2 * a + 1) - L10**2)
    g = np.zeros(n + 1, dtype=np.result_type(H, float))
    k = np.arange(2, n + 1, dtype=float)
    g[2:] = (((k ** (a + 1) - (k - 1) ** (a + 1)) / (a + 1)) ** (1 / a) * dt) ** a
    var = np.zeros(n + 1, dtype=g.dtype)
    var[1:] = 2 * H * (dt ** (2 * a + 1) / (2 * a + 1) + dt * np.cumsum(g[1:] ** 2))
    return np.sqrt(2 * H), L10, L11, g, var


def _volterra_dH(H: float, T: float, n: int, n_paths: int, rng: np.random.Generator):
    dt = T / n
    L = cholesky(rb.pair_cov(H, dt), lower=True)
    g = rb.hybrid_kernel(H, dt, n)
    z = rng.standard_normal((2, n_paths, n))
    dW = L[0, 0] * z[0]
    conv = fftconvolve(dW, g[None, :], axes=1)[:, 1 : n + 1]
    s = np.sqrt(2 * H)
    Y = np.zeros((n_paths, n + 1))
    Y[:, 1:] = s * (L[1, 0] * z[0] + L[1, 1] * z[1] + conv)
    h = 1e-30
    ds, dL10, dL11, dg, dvar = (x.imag / h for x in _hybrid_coeffs(H + 1j * h, dt, n))
    dconv = fftconvolve(dW, dg[None, :], axes=1)[:, 1 : n + 1]
    dY = np.zeros_like(Y)
    dY[:, 1:] = ds / s * Y[:, 1:] + s * (dL10 * z[0] + dL11 * z[1] + dconv)
    return Y, dY, dW, rb.hybrid_variance(H, dt, n), dvar


def _black_otm_sens(x: np.ndarray, k: float, w: np.ndarray):
    s = -1.0 if k < 0.0 else 1.0
    sd = np.sqrt(w)
    d1 = (x - k) / sd + 0.5 * sd
    f = np.exp(x)
    price = s * (f * ndtr(s * d1) - np.exp(k) * ndtr(s * (d1 - sd)))
    return price, s * f * ndtr(s * d1), f * norm_pdf(d1) / (2.0 * sd)


def _grad_batch(m: RoughTwoFactor, k: np.ndarray, T: float, n: int, n_paths: int, rng):
    dt = T / n
    Y1, dY1, dW1, v1, dv1 = _volterra_dH(m.H, T, n, n_paths, rng)
    Y2, dY2, dW2, v2, dv2 = _volterra_dH(m.h2, T, n, n_paths, rng)
    rng.standard_normal(dW1.shape)
    t = np.arange(n) * dt
    xi = m.forward_variance(t)
    dM = m.rho1 * dW1 + m.rho2 * dW2
    r2 = m.spot_corr**2
    rb_, drb = m.rhobar, (-m.rho / m.rhobar if m.rhobar > 0.0 else 0.0)
    v1, v2, dv1, dv2 = v1[:-1], v2[:-1], dv1[:-1], dv2[:-1]
    price = np.zeros(len(k))
    dP = np.zeros((len(k), len(PARAMS)))
    dX = np.zeros((len(k), n))
    for sign in (1.0, -1.0):
        y1, y2 = sign * Y1[:, :-1], sign * Y2[:, :-1]
        e1, e2 = m.exponentials(y1, y2, v1, v2)
        a1, a2 = xi * m.chi * e1, xi * (1.0 - m.chi) * e2
        V = a1 + a2
        z2 = m.rho * y1 + rb_ * y2
        dV = [
            a1 * (m.nu * sign * dY1[:, :-1] - 0.5 * m.nu**2 * dv1)
            + a2 * (m.eta * m.rho * sign * dY1[:, :-1] - 0.5 * (m.eta * m.rho) ** 2 * dv1),
            a2 * (m.eta * rb_ * sign * dY2[:, :-1] - 0.5 * (m.eta * rb_) ** 2 * dv2),
            a1 * (y1 - m.nu * v1),
            a2 * (z2 - m.eta * (m.rho**2 * v1 + rb_**2 * v2)),
            a2 * m.eta * (y1 + drb * y2 - m.eta * m.rho * (v1 - v2)),
            xi * (e1 - e2),
        ]
        sv = np.sqrt(V)
        q = sign * dM / (2.0 * sv)
        qv = V.sum(axis=1) * dt
        x = sign * (sv * dM).sum(axis=1) - 0.5 * r2 * qv
        w = (1.0 - r2) * qv
        A = np.column_stack([(d * q).sum(axis=1) for d in dV])
        B = np.column_stack([d.sum(axis=1) * dt for d in dV])
        dx = np.column_stack(
            [
                A - 0.5 * r2 * B,
                sign * (sv * dW1).sum(axis=1) - m.rho1 * qv,
                sign * (sv * dW2).sum(axis=1) - m.rho2 * qv,
            ]
        )
        dw = np.column_stack([(1.0 - r2) * B, -2.0 * m.rho1 * qv, -2.0 * m.rho2 * qv])
        Xx = V * q - 0.5 * r2 * V * dt
        Xw = (1.0 - r2) * V * dt
        for j, kj in enumerate(k):
            p, Dx, Dw = _black_otm_sens(x, kj, w)
            price[j] += p.sum()
            dP[j] += Dx @ dx + Dw @ dw
            dX[j] += Dx @ Xx + Dw @ Xw
    return price, dP, dX


def smooth_grad(
    m: RoughTwoFactor,
    K: ArrayLike,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: Seed = None,
    batch: int = 50_000,
) -> SmileGrad:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    k = np.log(K)
    rng = np.random.default_rng(seed)
    n = n_paths // 2
    price = np.zeros(len(k))
    dP = np.zeros((len(k), len(PARAMS)))
    dX = np.zeros((len(k), n_steps))
    for start in range(0, n, batch):
        p, a, b = _grad_batch(m, k, T, n_steps, min(batch, n - start), rng)
        price, dP, dX = price + p, dP + a, dX + b
    price, dP, dX = price / (2 * n), dP / (2 * n), dX / (2 * n)
    iv = rb.to_smile(K, T, price, np.zeros_like(price)).iv
    vega = rb.vega(K, T, iv)[:, None]
    return SmileGrad(iv, dP / vega, dX / vega)
