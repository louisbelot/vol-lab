from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import trapezoid
from scipy.signal import lfilter
from scipy.special import ndtr, roots_hermitenorm

from vollab import rbergomi as rb
from vollab import rbergomi2 as r2f
from vollab.bergomi2f import EDGE, _ou, _ou_cov, _ramp, _root
from vollab.bs import norm_pdf
from vollab.iv import implied_vol
from vollab.mc import Seed
from vollab.rbergomi import Terminal
from vollab.varswap import ForwardVariance
from vollab.vixmodel import WINDOW, window_nodes

FAST_PARAMS = ("nu", "eta", "rho", "chi", "nu0")


@dataclass(frozen=True, eq=False)
class OUBergomi:
    xi: float | Callable[[np.ndarray], np.ndarray]
    w: np.ndarray
    B: np.ndarray
    k: np.ndarray
    rho: np.ndarray

    def __post_init__(self):
        for name, ndim in (("w", 1), ("B", 2), ("k", 1), ("rho", 1)):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=float))
            if getattr(self, name).ndim != ndim:
                raise ValueError(f"{name} must be {ndim}-dimensional")
        M, N = self.B.shape
        if self.w.shape != (M,) or self.k.shape != (N,) or self.rho.shape != (N,):
            raise ValueError(f"shapes do not match B {self.B.shape}")
        if np.any(self.w < 0.0) or abs(self.w.sum() - 1.0) > 1e-12:
            raise ValueError(f"weights must be non-negative and sum to 1, got {self.w}")
        if np.any(self.k <= 0.0):
            raise ValueError(f"rates must be positive, got {self.k}")
        if self.rho @ self.rho > 1.0 + 1e-12:
            raise ValueError(f"spot correlations must lie in the unit ball, got {self.rho}")

    @property
    def ou(self) -> OUBergomi:
        return self

    @property
    def spot_corr(self) -> float:
        return float(np.sqrt(self.rho @ self.rho))

    def forward_variance(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return (
            np.asarray(self.xi(t), dtype=float) if callable(self.xi) else np.full_like(t, self.xi)
        )

    def factor_var(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)[..., None]
        return -np.expm1(-2 * self.k * t) / (2 * self.k)

    def first_order(self) -> np.ndarray:
        return self.w @ self.B

    def terms(self, t: ArrayLike, X: np.ndarray) -> np.ndarray:
        c = 0.5 * self.factor_var(t) @ (self.B**2).T
        Y = np.tensordot(self.B, X, axes=(1, 0))
        return np.exp(Y - np.moveaxis(c, -1, 0)[:, None])

    def variance(self, t: ArrayLike, X: np.ndarray) -> np.ndarray:
        return self.forward_variance(t) * np.tensordot(self.w, self.terms(t, X), axes=1)


@dataclass(frozen=True)
class FastMixture:
    xi: float | Callable[[np.ndarray], np.ndarray]
    nu: float
    eta: float
    rho: float
    chi: float
    nu0: float
    k0: float
    k1: float
    k2: float
    rho0: float
    rho1: float
    rho2: float = 0.0
    params: ClassVar[tuple[str, ...]] = (*FAST_PARAMS, "rho0", "rho1", "rho2")

    def __post_init__(self):
        if not self.k0 > self.k1 > self.k2 > 0.0:
            raise ValueError(f"need k0 > k1 > k2 > 0, got {self.k0}, {self.k1}, {self.k2}")
        if min(self.nu, self.eta, self.nu0) < 0.0:
            raise ValueError("vols of vol must be non-negative")
        if not 0.0 <= self.chi <= 1.0:
            raise ValueError(f"chi must lie in [0, 1], got {self.chi}")
        if abs(self.rho) > 1.0:
            raise ValueError(f"rho must lie in [-1, 1], got {self.rho}")
        if self.rho0**2 + self.rho1**2 + self.rho2**2 > 1.0 + 1e-12:
            raise ValueError("spot correlations must lie in the unit ball")

    @property
    def rhobar(self) -> float:
        return float(np.sqrt(1.0 - self.rho**2))

    @property
    def ou(self) -> OUBergomi:
        B = [[self.nu0, self.nu, 0.0], [self.nu0, self.eta * self.rho, self.eta * self.rhobar]]
        return OUBergomi(
            self.xi,
            [self.chi, 1.0 - self.chi],
            B,
            [self.k0, self.k1, self.k2],
            [self.rho0, self.rho1, self.rho2],
        )

    @property
    def spot_corr(self) -> float:
        return self.ou.spot_corr

    def loading_jac(self) -> tuple[np.ndarray, np.ndarray]:
        rbar = self.rhobar
        drb = -self.rho / rbar if rbar > 0.0 else 0.0
        dw = np.zeros((2, 5))
        dw[:, 3] = [1.0, -1.0]
        dB = np.zeros((2, 3, 5))
        dB[0, 1, 0] = 1.0
        dB[1, 1:, 1] = self.rho, rbar
        dB[1, 1:, 2] = self.eta, self.eta * drb
        dB[:, 0, 4] = 1.0
        return dw, dB


@dataclass(frozen=True, eq=False)
class Shocked(OUBergomi):
    h: np.ndarray

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "h", np.asarray(self.h, dtype=float))
        if self.h.shape != self.k.shape:
            raise ValueError(f"shock must have shape {self.k.shape}, got {self.h.shape}")

    def terms(self, t: ArrayLike, X: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        shift = self.h[:, None] * np.exp(-np.multiply.outer(self.k, t))
        return super().terms(t, X + shift[:, None])


Model = OUBergomi | FastMixture


def shock(m: Model, h: ArrayLike) -> Shocked:
    ou = m.ou
    return Shocked(ou.xi, ou.w, ou.B, ou.k, ou.rho, h)


def _draws(m: OUBergomi, T: float, n_steps: int, n_paths: int, rng: np.random.Generator):
    dt = T / n_steps
    dW, X = [], []
    for k in m.k:
        R = _root(_ou_cov([0.0, k], dt))
        d, inc = np.moveaxis(rng.standard_normal((n_paths, n_steps, 2)) @ R.T, -1, 0)
        dW.append(d)
        X.append(_ou(k, dt, inc))
    return np.array(dW), np.array(X)


def _terminal(m: OUBergomi, T, n_steps, n_paths, antithetic, rng):
    dt = T / n_steps
    dW, X = _draws(m, T, n_steps, n_paths, rng)
    X = X[:, :, :-1]
    dM = np.tensordot(m.rho, dW, axes=1)
    r2 = m.spot_corr**2
    dB = np.sqrt((1.0 - r2) * dt) * rng.standard_normal(dM.shape)
    t = np.arange(n_steps) * dt
    out = []
    for sign in (1.0, -1.0) if antithetic else (1.0,):
        V = m.variance(t, sign * X)
        sv = sign * np.sqrt(V)
        qv = V.sum(axis=1) * dt
        log_s1 = (sv * dM).sum(axis=1) - 0.5 * r2 * qv
        log_s = (sv * (dM + dB)).sum(axis=1) - 0.5 * qv
        out.append(Terminal(log_s, log_s1, qv))
    return out


def terminal(
    m: Model,
    T: float,
    n_steps: int,
    n_paths: int,
    antithetic: bool = False,
    seed: Seed = None,
    batch: int = 25_000,
) -> Terminal:
    ou = m.ou
    rng = np.random.default_rng(seed)
    n = n_paths // 2 if antithetic else n_paths
    parts = [
        _terminal(ou, T, n_steps, min(batch, n - start), antithetic, rng)
        for start in range(0, n, batch)
    ]
    signs = range(len(parts[0]))
    return Terminal(*(np.concatenate([p[j][i] for j in signs for p in parts]) for i in range(3)))


def smile(
    m: Model, K: ArrayLike, T: float, n_steps: int, n_paths: int, seed: Seed = None
) -> rb.SmileMC:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    p = terminal(m, T, n_steps, n_paths, antithetic=True, seed=seed)
    price, se = rb.mixed_otm(p.log_s1, p.qv, m.spot_corr, np.log(K), antithetic=True)
    return rb.to_smile(K, T, price, se)


def smooth_iv(
    m: Model, K: ArrayLike, T: float, n_steps: int, n_paths: int, seed: Seed = None
) -> np.ndarray:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    p = terminal(m, T, n_steps, n_paths, antithetic=True, seed=seed)
    price = rb.conditional_otm(p, m.spot_corr, np.log(K))
    return rb.to_smile(K, T, price, np.zeros_like(price)).iv


def _grad_batch(m: FastMixture, k: np.ndarray, T: float, n: int, n_paths: int, rng):
    ou = m.ou
    dt = T / n
    dW, X = _draws(ou, T, n, n_paths, rng)
    rng.standard_normal(dW.shape[1:])
    X = X[:, :, :-1]
    t = np.arange(n) * dt
    xi = ou.forward_variance(t)
    v = ou.factor_var(t)
    dw, dB = m.loading_jac()
    dM = np.tensordot(ou.rho, dW, axes=1)
    r2 = ou.spot_corr**2
    P = dw.shape[1]
    price = np.zeros(len(k))
    dP = np.zeros((len(k), P + len(ou.k)))
    dX = np.zeros((len(k), n))
    for sign in (1.0, -1.0):
        sX = sign * X
        E = ou.terms(t, sX)
        a = xi * ou.w[:, None, None] * E
        V = a.sum(axis=0)
        dV = []
        for p in range(P):
            drift = np.tensordot(dB[:, :, p], sX, axes=(1, 0))
            comp = v @ (ou.B * dB[:, :, p]).T
            dV.append((xi * dw[:, p, None, None] * E + a * (drift - comp.T[:, None])).sum(axis=0))
        sv = np.sqrt(V)
        q = sign * dM / (2.0 * sv)
        qv = V.sum(axis=1) * dt
        x = sign * (sv * dM).sum(axis=1) - 0.5 * r2 * qv
        w = (1.0 - r2) * qv
        A = np.column_stack([(d * q).sum(axis=1) for d in dV])
        Bq = np.column_stack([d.sum(axis=1) * dt for d in dV])
        spot = np.column_stack([sign * (sv * d).sum(axis=1) for d in dW]) - qv[:, None] * ou.rho
        dx = np.column_stack([A - 0.5 * r2 * Bq, spot])
        dwv = np.column_stack([(1.0 - r2) * Bq, -2.0 * qv[:, None] * ou.rho])
        Xx = V * q - 0.5 * r2 * V * dt
        Xw = (1.0 - r2) * V * dt
        for j, kj in enumerate(k):
            pr, Dx, Dw = r2f.black_otm_sens(x, kj, w)
            price[j] += pr.sum()
            dP[j] += Dx @ dx + Dw @ dwv
            dX[j] += Dx @ Xx + Dw @ Xw
    return price, dP, dX


def smooth_grad(
    m: FastMixture,
    K: ArrayLike,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: Seed = None,
    batch: int = 20_000,
) -> r2f.SmileGrad:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    k = np.log(K)
    rng = np.random.default_rng(seed)
    n = n_paths // 2
    price = np.zeros(len(k))
    dP = np.zeros((len(k), len(m.params)))
    dX = np.zeros((len(k), n_steps))
    for start in range(0, n, batch):
        p, a, b = _grad_batch(m, k, T, n_steps, min(batch, n - start), rng)
        price, dP, dX = price + p, dP + a, dX + b
    price, dP, dX = price / (2 * n), dP / (2 * n), dX / (2 * n)
    iv = rb.to_smile(K, T, price, np.zeros_like(price)).iv
    vega = rb.vega(K, T, iv)[:, None]
    return r2f.SmileGrad(iv, dP / vega, dX / vega)


def atm_skew(m: Model, T: ArrayLike) -> np.ndarray:
    ou = m.ou
    T = np.asarray(T, dtype=float)
    lr = ou.first_order() * ou.rho
    return sum(c * _ramp(k, T) for c, k in zip(lr, ou.k, strict=True)) / (2 * T * T)


def _first(ou: OUBergomi, T: float, n: int) -> tuple[float, float]:
    u = np.linspace(0.0, T, n + 1)
    h = T / n
    xi = ou.forward_variance(u)
    var = trapezoid(xi, u) / T
    level = ramp = 0.0
    for c, k in zip(ou.first_order() * ou.rho, ou.k, strict=True):
        a = np.exp(-k * h)
        A = -np.expm1(-k * h) / k
        seg = xi[:-1] * A + np.diff(xi) * (A - h * a) / (k * h)
        inner = np.r_[lfilter([1.0], [1.0, -a], seg[::-1])[::-1], 0.0]
        level += c * inner[0]
        ramp += c * trapezoid(np.sqrt(xi) * inner, u)
    beta = level / (2 * T * np.sqrt(var * xi[0]))
    return beta, ramp / (2 * var**1.5 * T * T)


def ssr_first_order(m: Model, T: ArrayLike, n: int = 4096) -> np.ndarray:
    ou = m.ou
    parts = [_first(ou, t, n) for t in np.atleast_1d(np.asarray(T, dtype=float))]
    return np.array([b / s for b, s in parts])


class Ssr(NamedTuple):
    ratio: np.ndarray
    beta: np.ndarray
    skew: np.ndarray
    atm: np.ndarray


def _mc_parts(ou, cv, s0, t, dk, eps, mc):
    K = np.exp([-dk, 0.0, dk])
    lo, atm, hi = smooth_iv(ou, K, t, **mc)
    up, dn = (smooth_iv(shock(ou, e * ou.rho), 1.0, t, **mc)[0] for e in (eps, -eps))
    return np.array([(up - dn) / (2 * eps * s0), (hi - lo - cv[2] + cv[0]) / (2 * dk), atm])


def ssr(
    m: Model,
    T: ArrayLike,
    n_steps: int,
    n_paths: int,
    seed: int = 0,
    eps: float = 1e-3,
    width: float = 0.1,
    small: float = 1e-3,
) -> Ssr:
    ou = m.ou
    flat = OUBergomi(ou.xi, ou.w, np.zeros_like(ou.B), ou.k, ou.rho)
    lin = OUBergomi(ou.xi, ou.w, small * ou.B, ou.k, ou.rho)
    s0 = float(np.sqrt(ou.forward_variance(0.0)))
    mc = dict(n_steps=n_steps, n_paths=n_paths, seed=seed)
    rows = []
    for t in np.atleast_1d(np.asarray(T, dtype=float)):
        dk = width * s0 * np.sqrt(t)
        cv = smooth_iv(flat, np.exp([-dk, 0.0, dk]), t, **mc)
        full = _mc_parts(ou, cv, s0, t, dk, eps, mc)
        part = _mc_parts(lin, cv, s0, t, dk, eps, mc) / small
        beta, skew = full[:2] - part[:2] + _first(ou, t, 4096)
        rows.append((beta / skew, beta, skew, full[2]))
    return Ssr(*map(np.array, zip(*rows, strict=True)))


class VixLaw(NamedTuple):
    A: np.ndarray
    b: np.ndarray
    wz: np.ndarray
    x: np.ndarray
    wx: np.ndarray

    def _sq(self, x: np.ndarray) -> np.ndarray:
        return np.einsum("n...c,nc->n...", np.exp(x[..., None] * self.b), self.A)

    def _bisect(self, lo, hi, rising):
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            up = rising(mid)
            hi, lo = np.where(up, mid, hi), np.where(up, lo, mid)
        return 0.5 * (lo + hi)

    def _newton(self, x: np.ndarray, K2: float, live: np.ndarray) -> np.ndarray:
        for _ in range(200):
            e = np.exp(x[:, None] * self.b) * self.A
            dg = np.where(live, e @ self.b, 1.0)
            step = np.where(live, (e.sum(axis=1) - K2) / dg, 0.0)
            x = x - step
            if np.all(np.abs(step) < 1e-12):
                break
        return x

    def _bottom(self) -> np.ndarray:
        n = len(self.wz)
        lo, hi = np.full(n, -EDGE), np.full(n, EDGE)

        def slope(x):
            return np.einsum("nc,nc->n", np.exp(x[:, None] * self.b) * self.b, self.A)

        m = self._bisect(lo, hi, lambda x: slope(x) > 0.0)
        m = np.where(slope(lo) >= 0.0, -EDGE, m)
        return np.where(slope(hi) <= 0.0, EDGE, m)

    def _cuts(self, K: np.ndarray):
        m = self._bottom()
        edge = np.full(m.shape, EDGE)
        for Ki in K:
            K2 = Ki * Ki
            dip = self._sq(m) < K2
            right = self._newton(edge, K2, dip & (self._sq(edge) > K2))
            left = self._newton(-edge, K2, dip & (self._sq(-edge) > K2))
            yield Ki, np.where(dip, left, m), np.where(dip, right, m)

    def _region(self, left: np.ndarray, right: np.ndarray):
        x, w = [], []
        for a, b in ((right, np.full(right.shape, EDGE)), (np.full(left.shape, -EDGE), left)):
            h = 0.5 * (b - a)
            xs = (a + h)[:, None] + h[:, None] * self.x
            x.append(xs)
            w.append(h[:, None] * self.wx * np.exp(-0.5 * xs * xs) / np.sqrt(2 * np.pi))
        return np.hstack(x), np.hstack(w) * self.wz[:, None]

    def call(self, K: ArrayLike) -> np.ndarray:
        K = np.atleast_1d(np.asarray(K, dtype=float))
        out = []
        for Ki, left, right in self._cuts(K):
            x, w = self._region(left, right)
            out.append(np.sum((np.sqrt(self._sq(x)) - Ki) * w))
        return np.array(out)

    def grad(self, K: ArrayLike, G: np.ndarray, H: np.ndarray):
        K = np.atleast_1d(np.asarray(K, dtype=float))
        out, d = [], []
        for Ki, left, right in self._cuts(K):
            x, w = self._region(left, right)
            E = np.exp(x[..., None] * self.b)
            vix = np.sqrt(np.einsum("nxc,nc->nx", E, self.A))
            dsq = np.einsum("nxc,pnc->pnx", E, G) + np.einsum("nxc,pnc->pnx", E, H) * x
            out.append(np.sum((vix - Ki) * w))
            d.append(np.einsum("pnx,nx->p", dsq, w / (2 * vix)))
        return np.array(out), np.array(d)

    @property
    def future(self) -> float:
        return float(self.call(0.0)[0])

    def smile(self, K: ArrayLike, T: float) -> np.ndarray:
        K = np.atleast_1d(np.asarray(K, dtype=float))
        return _black(self.call(K), self.future, K, T)


def _black(call: np.ndarray, F: float, K: np.ndarray, T: float) -> np.ndarray:
    put = K < F
    px = np.where(put, call - F + K, call)
    return np.where(
        put,
        implied_vol(px, F, K, T, 0.0, 0.0, "put"),
        implied_vol(px, F, K, T, 0.0, 0.0, "call"),
    )


def _axis(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = A @ b
    norm = np.sqrt(d @ d)
    if norm > 0.0 and np.all(b @ d >= 0.0):
        return d / norm
    return np.linalg.eigh(b.T @ (A[:, None] * b))[1][:, -1]


class Parts(NamedTuple):
    law: VixLaw
    u: np.ndarray
    gs: np.ndarray
    b: np.ndarray
    A0: np.ndarray
    outer: np.ndarray
    grid: np.ndarray
    Q: np.ndarray
    d: np.ndarray


def _parts(m: Model, T: float, window: float, n: int, n_outer: int, n_inner: int) -> Parts:
    ou = m.ou
    breaks = ou.xi.T if isinstance(ou.xi, ForwardVariance) else ()
    u, wu = window_nodes(T, window, n, breaks)
    gs = np.exp(-np.multiply.outer(u - T, ou.k)) * np.sqrt(ou.factor_var(T))
    b = (ou.B[:, None, :] * gs).reshape(-1, len(ou.k))
    A0 = np.tile(wu * ou.forward_variance(u) / window, len(ou.w))
    A0 = A0 * np.exp(-0.5 * np.einsum("ci,ci->c", b, b))
    A = np.repeat(ou.w, len(u)) * A0
    d = _axis(A, b)
    Q = np.linalg.svd(d[None, :])[2][1:].T
    z, wz = roots_hermitenorm(n_outer)
    grid = np.stack(np.meshgrid(*[z] * Q.shape[1], indexing="ij"), -1).reshape(-1, Q.shape[1])
    wgrid = np.prod(np.stack(np.meshgrid(*[wz] * Q.shape[1], indexing="ij"), -1), -1).ravel()
    x, wx = np.polynomial.legendre.leggauss(n_inner)
    outer = np.exp(grid @ (b @ Q).T)
    law = VixLaw(A * outer, b @ d, wgrid / wgrid.sum(), x, wx)
    return Parts(law, u, gs, b, A0, outer, grid, Q, d)


def vix_law(
    m: Model,
    T: float,
    window: float = WINDOW,
    n: int = 16,
    n_outer: int = 24,
    n_inner: int = 48,
) -> VixLaw:
    return _parts(m, T, window, n, n_outer, n_inner).law


class VixGrad(NamedTuple):
    future: float
    iv: np.ndarray
    dfuture: np.ndarray
    div: np.ndarray


def vix_grad(
    m: FastMixture,
    T: float,
    K: ArrayLike,
    n_free: int = 0,
    window: float = WINDOW,
    n: int = 16,
    n_outer: int = 24,
    n_inner: int = 48,
) -> VixGrad:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    ou = m.ou
    p = _parts(m, T, window, n, n_outer, n_inner)
    dw, dB = m.loading_jac()
    P = dw.shape[1]
    nu = len(p.u)
    db = (np.moveaxis(dB, -1, 0)[:, :, None, :] * p.gs).reshape(P, -1, ou.B.shape[1])
    A = np.repeat(ou.w, nu) * p.A0
    dA = np.repeat(dw.T, nu, axis=1) * p.A0 - A * np.einsum("ci,pci->pc", p.b, db)
    knots = ou.xi.T if isinstance(ou.xi, ForwardVariance) else np.zeros(1)
    piece = np.minimum(
        np.searchsorted(knots, np.tile(p.u, len(ou.w)), side="right"), len(knots) - 1
    )
    dA = np.vstack([dA, A * (piece == np.arange(n_free)[:, None])])
    db = np.concatenate([db, np.zeros((n_free, *p.b.shape))])
    G = p.outer * (dA[:, None, :] + A * np.einsum("zj,pcj->pzc", p.grid, db @ p.Q))
    H = p.outer * A * (db @ p.d)[:, None, :]
    price, dprice = p.law.grad(np.r_[0.0, K], G, H)
    F, dF = float(price[0]), dprice[0]
    iv = _black(price[1:], F, K, T)
    sd = iv * np.sqrt(T)
    d1 = np.log(F / K) / sd + 0.5 * sd
    div = (dprice[1:] - ndtr(d1)[:, None] * dF) / (F * norm_pdf(d1) * np.sqrt(T))[:, None]
    cols = np.r_[np.arange(P), len(m.params) + np.arange(n_free)]
    dfuture = np.zeros(len(m.params) + n_free)
    dfuture[cols] = dF
    dfull = np.zeros((len(K), len(dfuture)))
    dfull[:, cols] = div
    return VixGrad(F, iv, dfuture, dfull)
