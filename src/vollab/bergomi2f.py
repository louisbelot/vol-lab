from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import lfilter
from scipy.special import roots_hermitenorm

from vollab import rbergomi as rb
from vollab import rbergomi2 as r2f
from vollab.core import Backend
from vollab.iv import implied_vol
from vollab.mc import Seed
from vollab.rbergomi import Estimator, SmileMC, Terminal
from vollab.varswap import ForwardVariance
from vollab.vixmodel import WINDOW, window_nodes

EDGE = 10.0
PARAMS = ("omega", "theta", "rho12", "rho1", "side")
MIXED_PARAMS = ("omega", "omega2", "gamma", "theta", "rho12", "rho1", "side")
OU_PARAMS = ("nu", "eta", "rho", "chi", "rho1", "side")


@dataclass(frozen=True)
class TwoFactorBergomi:
    xi: float | Callable[[np.ndarray], np.ndarray]
    omega: float
    theta: float
    k1: float
    k2: float
    rho12: float
    rho1: float
    rho2: float
    params: ClassVar[tuple[str, ...]] = PARAMS

    def __post_init__(self):
        if self.omega < 0.0:
            raise ValueError(f"omega must be non-negative, got {self.omega}")
        if not 0.0 <= self.theta <= 1.0:
            raise ValueError(f"theta must lie in [0, 1], got {self.theta}")
        if not self.k1 > self.k2 > 0.0:
            raise ValueError(f"need k1 > k2 > 0, got k1={self.k1}, k2={self.k2}")
        if max(abs(self.rho12), abs(self.rho1), abs(self.rho2)) > 1.0:
            raise ValueError("correlations must lie in [-1, 1]")
        if self.side**2 + self.rho1**2 > 1.0 + 1e-12:
            raise ValueError(
                f"correlation matrix of (W1, W2, S) is not positive semi-definite: "
                f"rho12={self.rho12}, rho1={self.rho1}, rho2={self.rho2}"
            )

    @property
    def perp(self) -> float:
        return float(np.sqrt(1.0 - self.rho12**2))

    @property
    def side(self) -> float:
        gap = self.rho2 - self.rho12 * self.rho1
        if self.perp < 1e-12:
            if abs(gap) > 1e-12:
                raise ValueError(f"with |rho12| = 1 rho2 must equal rho12 * rho1, got {self.rho2}")
            return 0.0
        return gap / self.perp

    @property
    def spot_corr(self) -> float:
        return float(np.hypot(self.rho1, self.side))

    @property
    def alpha(self) -> float:
        t = self.theta
        return float(1.0 / np.sqrt((1 - t) ** 2 + t**2 + 2 * self.rho12 * t * (1 - t)))

    def forward_variance(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return (
            np.asarray(self.xi(t), dtype=float) if callable(self.xi) else np.full_like(t, self.xi)
        )

    def first_order(self) -> tuple[float, float]:
        b1, b2 = self.loadings(0.0)
        return float(b1), float(b2)

    def unit_loadings(self, tau: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        tau = np.asarray(tau, dtype=float)
        a, t = self.alpha, self.theta
        return a * (1 - t) * np.exp(-self.k1 * tau), a * t * np.exp(-self.k2 * tau)

    def loadings(self, tau: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        u1, u2 = self.unit_loadings(tau)
        return self.omega * u1, self.omega * u2

    def factor_cov(self, t: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = np.asarray(t, dtype=float)
        k1, k2 = self.k1, self.k2
        v11 = -np.expm1(-2 * k1 * t) / (2 * k1)
        v22 = -np.expm1(-2 * k2 * t) / (2 * k2)
        c12 = self.rho12 * -np.expm1(-(k1 + k2) * t) / (k1 + k2)
        return v11, c12, v22

    def unit_var(self, t: ArrayLike, tau: ArrayLike = 0.0) -> np.ndarray:
        u1, u2 = self.unit_loadings(tau)
        v11, c12, v22 = self.factor_cov(t)
        return u1**2 * v11 + 2 * u1 * u2 * c12 + u2**2 * v22

    def log_var(self, t: ArrayLike, tau: ArrayLike = 0.0) -> np.ndarray:
        return self.omega**2 * self.unit_var(t, tau)

    def variance(self, t: ArrayLike, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        b1, b2 = self.loadings(0.0)
        return self.forward_variance(t) * np.exp(b1 * X1 + b2 * X2 - 0.5 * self.log_var(t))

    def vix_terms(self, T: float, tau: np.ndarray) -> list[tuple[np.ndarray, ...]]:
        b1, b2 = self.loadings(tau)
        return [(np.exp(-0.5 * self.log_var(T, tau)), b1, b2)]

    def grad_terms(self, t, sign, X1, X2, dX2) -> tuple[np.ndarray, list[np.ndarray]]:
        xi = self.forward_variance(t)
        b1, b2 = self.loadings(0.0)
        db, dlv = _partials(self, t)
        V = xi * np.exp(sign * (b1 * X1 + b2 * X2) - 0.5 * self.log_var(t))
        dY = [sign * (d1 * X1 + d2 * X2) for d1, d2 in db]
        dY[2] = dY[2] + sign * b2 * dX2
        return V, [V * (y - 0.5 * d) for y, d in zip(dY, dlv, strict=True)]


@dataclass(frozen=True)
class MixedBergomi:
    xi: float | Callable[[np.ndarray], np.ndarray]
    omega: float
    omega2: float
    gamma: float
    theta: float
    k1: float
    k2: float
    rho12: float
    rho1: float
    rho2: float
    params: ClassVar[tuple[str, ...]] = MIXED_PARAMS

    def __post_init__(self):
        TwoFactorBergomi.__post_init__(self)
        if self.omega2 < 0.0:
            raise ValueError(f"omega2 must be non-negative, got {self.omega2}")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"gamma must lie in [0, 1], got {self.gamma}")

    @property
    def base(self) -> TwoFactorBergomi:
        return TwoFactorBergomi(
            self.xi, 1.0, self.theta, self.k1, self.k2, self.rho12, self.rho1, self.rho2
        )

    @property
    def perp(self) -> float:
        return self.base.perp

    @property
    def side(self) -> float:
        return self.base.side

    @property
    def spot_corr(self) -> float:
        return self.base.spot_corr

    @property
    def omega_bar(self) -> float:
        return (1.0 - self.gamma) * self.omega + self.gamma * self.omega2

    def first_order(self) -> tuple[float, float]:
        u1, u2 = self.unit_loadings(0.0)
        return float(self.omega_bar * u1), float(self.omega_bar * u2)

    def forward_variance(self, t: ArrayLike) -> np.ndarray:
        return self.base.forward_variance(t)

    def factor_cov(self, t: ArrayLike):
        return self.base.factor_cov(t)

    def unit_loadings(self, tau: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        return self.base.unit_loadings(tau)

    def unit_var(self, t: ArrayLike, tau: ArrayLike = 0.0) -> np.ndarray:
        return self.base.unit_var(t, tau)

    def _mix(self, xi, lam, chi):
        e = [np.exp(om * lam - 0.5 * om**2 * chi) for om in (self.omega, self.omega2)]
        a = [xi * (1.0 - self.gamma) * e[0], xi * self.gamma * e[1]]
        return e, a

    def variance(self, t: ArrayLike, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        u1, u2 = self.unit_loadings(0.0)
        _, a = self._mix(self.forward_variance(t), u1 * X1 + u2 * X2, self.unit_var(t))
        return a[0] + a[1]

    def vix_terms(self, T: float, tau: np.ndarray) -> list[tuple[np.ndarray, ...]]:
        u1, u2 = self.unit_loadings(tau)
        chi = self.unit_var(T, tau)
        return [
            (w * np.exp(-0.5 * om**2 * chi), om * u1, om * u2)
            for w, om in ((1.0 - self.gamma, self.omega), (self.gamma, self.omega2))
        ]

    def grad_terms(self, t, sign, X1, X2, dX2) -> tuple[np.ndarray, list[np.ndarray]]:
        xi = self.forward_variance(t)
        u1, u2 = self.unit_loadings(0.0)
        chi = self.unit_var(t)
        (_, (d1t, d2t), (d1r, d2r)), (_, dchi_t, dchi_r) = _partials(self.base, t)
        lam = sign * (u1 * X1 + u2 * X2)
        lam_t = sign * (d1t * X1 + d2t * X2)
        lam_r = sign * (d1r * X1 + d2r * X2 + u2 * dX2)
        e, a = self._mix(xi, lam, chi)
        oms = (self.omega, self.omega2)

        def along(dlam, dchi):
            return sum(aj * (om * dlam - 0.5 * om**2 * dchi) for aj, om in zip(a, oms, strict=True))

        return a[0] + a[1], [
            a[0] * (lam - self.omega * chi),
            a[1] * (lam - self.omega2 * chi),
            xi * (e[1] - e[0]),
            along(lam_t, dchi_t),
            along(lam_r, dchi_r),
        ]


@dataclass(frozen=True)
class OUMixture:
    xi: float | Callable[[np.ndarray], np.ndarray]
    nu: float
    eta: float
    rho: float
    chi: float
    k1: float
    k2: float
    rho1: float
    rho2: float = 0.0
    rho12: ClassVar[float] = 0.0
    perp: ClassVar[float] = 1.0
    params: ClassVar[tuple[str, ...]] = OU_PARAMS

    def __post_init__(self):
        if min(self.k1, self.k2) <= 0.0:
            raise ValueError(f"k1 and k2 must be positive, got {self.k1}, {self.k2}")
        if min(self.nu, self.eta) < 0.0:
            raise ValueError(f"nu and eta must be non-negative, got {self.nu}, {self.eta}")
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
    def side(self) -> float:
        return self.rho2

    @property
    def spot_corr(self) -> float:
        return float(np.hypot(self.rho1, self.rho2))

    def forward_variance(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return (
            np.asarray(self.xi(t), dtype=float) if callable(self.xi) else np.full_like(t, self.xi)
        )

    def first_order(self) -> tuple[float, float]:
        c = 1.0 - self.chi
        return self.chi * self.nu + c * self.eta * self.rho, c * self.eta * self.rhobar

    def factor_cov(self, t: ArrayLike) -> tuple[np.ndarray, float, np.ndarray]:
        t = np.asarray(t, dtype=float)
        v11 = -np.expm1(-2 * self.k1 * t) / (2 * self.k1)
        v22 = -np.expm1(-2 * self.k2 * t) / (2 * self.k2)
        return v11, 0.0, v22

    def _terms(self, t, g1, g2):
        v11, _, v22 = self.factor_cov(t)
        c1, c2 = self.eta * self.rho * g1, self.eta * self.rhobar * g2
        return [
            (self.chi, self.nu * g1, 0.0 * g1, 0.5 * (self.nu * g1) ** 2 * v11),
            (1.0 - self.chi, c1, c2, 0.5 * (c1 * c1 * v11 + c2 * c2 * v22)),
        ]

    def variance(self, t: ArrayLike, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        one = np.ones_like(np.asarray(t, dtype=float))
        return self.forward_variance(t) * sum(
            w * np.exp(b1 * X1 + b2 * X2 - c) for w, b1, b2, c in self._terms(t, one, one)
        )

    def vix_terms(self, T: float, tau: np.ndarray) -> list[tuple[np.ndarray, ...]]:
        g1, g2 = np.exp(-self.k1 * tau), np.exp(-self.k2 * tau)
        return [(w * np.exp(-c), b1, b2) for w, b1, b2, c in self._terms(T, g1, g2)]

    def grad_terms(self, t, sign, X1, X2, dX2) -> tuple[np.ndarray, list[np.ndarray]]:
        xi = self.forward_variance(t)
        v11, _, v22 = self.factor_cov(t)
        x1, x2 = sign * X1, sign * X2
        rb = self.rhobar
        drb = -self.rho / rb if rb > 0.0 else 0.0
        z = self.rho * x1 + rb * x2
        w = self.rho**2 * v11 + rb**2 * v22
        e1 = np.exp(self.nu * x1 - 0.5 * self.nu**2 * v11)
        e2 = np.exp(self.eta * z - 0.5 * self.eta**2 * w)
        a1, a2 = xi * self.chi * e1, xi * (1.0 - self.chi) * e2
        return a1 + a2, [
            a1 * (x1 - self.nu * v11),
            a2 * (z - self.eta * w),
            a2 * self.eta * (x1 + drb * x2 - self.eta * self.rho * (v11 - v22)),
            xi * (e1 - e2),
        ]


Model = TwoFactorBergomi | MixedBergomi | OUMixture


def _ou_cov(rates: ArrayLike, dt: float) -> np.ndarray:
    s = np.add.outer(rates, rates)
    safe = np.where(s > 0.0, s, 1.0)
    return np.where(s > 0.0, -np.expm1(-safe * dt) / safe, dt)


def _root(cov: np.ndarray) -> np.ndarray:
    lam, Q = np.linalg.eigh(cov)
    return (Q * np.sqrt(np.maximum(lam, 0.0))) @ Q.T


def _draws(m: Model, T: float, n_steps: int, n_paths: int, rng: np.random.Generator):
    dt = T / n_steps
    R1 = _root(_ou_cov([0.0, m.k1, m.k2], dt))
    R2 = _root(_ou_cov([0.0, m.k2], dt))
    dW1, I11, I12 = np.moveaxis(rng.standard_normal((n_paths, n_steps, 3)) @ R1.T, -1, 0)
    dWp, Ip2 = np.moveaxis(rng.standard_normal((n_paths, n_steps, 2)) @ R2.T, -1, 0)
    return dW1, I11, I12, dWp, Ip2


def _ou(k: float, dt: float, innovations: np.ndarray) -> np.ndarray:
    X = lfilter([1.0], [1.0, -np.exp(-k * dt)], innovations, axis=1)
    return np.hstack([np.zeros((len(X), 1)), X])


def factors(m: Model, T: float, n_steps: int, n_paths: int, rng: np.random.Generator):
    dt = T / n_steps
    dW1, I11, I12, dWp, Ip2 = _draws(m, T, n_steps, n_paths, rng)
    X1 = _ou(m.k1, dt, I11)
    X2 = _ou(m.k2, dt, m.rho12 * I12 + m.perp * Ip2)
    return (X1[:, :-1], X2[:, :-1]), (X1[:, -1], X2[:, -1]), m.rho1 * dW1 + m.side * dWp


def _terminal(m, T, n_steps, n_paths, antithetic, rng):
    dt = T / n_steps
    (X1, X2), _, dM = factors(m, T, n_steps, n_paths, rng)
    dB = np.sqrt((1.0 - m.spot_corr**2) * dt) * rng.standard_normal(dM.shape)
    t = np.arange(n_steps) * dt
    out = []
    for sign in (1.0, -1.0) if antithetic else (1.0,):
        V = m.variance(t, sign * X1, sign * X2)
        sv = sign * np.sqrt(V)
        qv = V.sum(axis=1) * dt
        log_s1 = (sv * dM).sum(axis=1) - 0.5 * m.spot_corr**2 * qv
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
    batch: int = 50_000,
) -> Terminal:
    rng = np.random.default_rng(seed)
    n = n_paths // 2 if antithetic else n_paths
    parts = [
        _terminal(m, T, n_steps, min(batch, n - start), antithetic, rng)
        for start in range(0, n, batch)
    ]
    return Terminal(
        *(np.concatenate([p[j][i] for j in range(len(parts[0])) for p in parts]) for i in range(3))
    )


def smile(
    m: Model,
    K: ArrayLike,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: Seed = None,
    estimator: Estimator = "mixed",
    antithetic: bool = True,
    backend: Backend = "numpy",
) -> SmileMC:
    if estimator not in ("base", "mixed"):
        raise ValueError(f"estimator must be 'base' or 'mixed', got {estimator!r}")
    K = np.atleast_1d(np.asarray(K, dtype=float))
    k = np.log(K)
    p = terminal(m, T, n_steps, n_paths, antithetic, seed)
    if estimator == "mixed":
        price, se = rb.mixed_otm(p.log_s1, p.qv, m.spot_corr, k, antithetic, backend)
    else:
        price, se = rb.base_otm(p.log_s, k, antithetic)
    return rb.to_smile(K, T, price, se)


def smooth_iv(
    m: Model, K: ArrayLike, T: float, n_steps: int, n_paths: int, seed: Seed = None
) -> np.ndarray:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    p = terminal(m, T, n_steps, n_paths, antithetic=True, seed=seed)
    price = rb.conditional_otm(p, m.spot_corr, np.log(K))
    return rb.to_smile(K, T, price, np.zeros_like(price)).iv


def _partials(m: TwoFactorBergomi, t: np.ndarray):
    om, th, r, a = m.omega, m.theta, m.rho12, m.alpha
    b1, b2 = m.loadings(0.0)
    v11, c12, v22 = m.factor_cov(t)
    f12 = -np.expm1(-(m.k1 + m.k2) * t) / (m.k1 + m.k2)
    da_th = -0.5 * a**3 * (-2 * (1 - th) + 2 * th + 2 * r * (1 - 2 * th))
    da_r = -(a**3) * th * (1 - th)
    db = [
        (a * (1 - th), a * th),
        (om * (da_th * (1 - th) - a), om * (da_th * th + a)),
        (om * da_r * (1 - th), om * da_r * th),
    ]
    dlv = [2 * (b1 * d1 * v11 + (d1 * b2 + b1 * d2) * c12 + b2 * d2 * v22) for d1, d2 in db]
    dlv[2] = dlv[2] + 2 * b1 * b2 * f12
    return db, dlv


def _grad_batch(m: Model, k: np.ndarray, T: float, n: int, n_paths: int, rng):
    dt = T / n
    dW1, I11, I12, dWp, Ip2 = _draws(m, T, n, n_paths, rng)
    rng.standard_normal(dW1.shape)
    X1 = _ou(m.k1, dt, I11)[:, :-1]
    X2 = _ou(m.k2, dt, m.rho12 * I12 + m.perp * Ip2)[:, :-1]
    dX2 = _ou(m.k2, dt, I12 - m.rho12 / m.perp * Ip2)[:, :-1]
    t = np.arange(n) * dt
    dM = m.rho1 * dW1 + m.side * dWp
    r2 = m.spot_corr**2
    price = np.zeros(len(k))
    dP = np.zeros((len(k), len(m.params)))
    dX = np.zeros((len(k), n))
    for sign in (1.0, -1.0):
        V, dV = m.grad_terms(t, sign, X1, X2, dX2)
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
                sign * (sv * dWp).sum(axis=1) - m.side * qv,
            ]
        )
        dw = np.column_stack([(1.0 - r2) * B, -2.0 * m.rho1 * qv, -2.0 * m.side * qv])
        Xx = V * q - 0.5 * r2 * V * dt
        Xw = (1.0 - r2) * V * dt
        for j, kj in enumerate(k):
            p, Dx, Dw = r2f.black_otm_sens(x, kj, w)
            price[j] += p.sum()
            dP[j] += Dx @ dx + Dw @ dw
            dX[j] += Dx @ Xx + Dw @ Xw
    return price, dP, dX


def smooth_grad(
    m: Model,
    K: ArrayLike,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: Seed = None,
    batch: int = 50_000,
) -> r2f.SmileGrad:
    if m.perp == 0.0:
        raise ValueError("the rho12 derivative needs |rho12| < 1")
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


def _ramp(k: float, T: ArrayLike) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    return T / k + np.expm1(-k * T) / k**2


def atm_skew(m: Model, T: ArrayLike) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    l1, l2 = m.first_order()
    return (l1 * m.rho1 * _ramp(m.k1, T) + l2 * m.rho2 * _ramp(m.k2, T)) / (2 * T * T)


class VixLaw(NamedTuple):
    A: np.ndarray
    B1: np.ndarray
    B2: np.ndarray
    z: np.ndarray
    wz: np.ndarray
    x: np.ndarray
    wx: np.ndarray

    def vix(self, z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
        e = np.exp(z1[..., None] * self.B1 + z2[..., None] * self.B2)
        return np.sqrt(e @ self.A)

    def slope(self, z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
        e = np.exp(z1[..., None] * self.B1 + z2[..., None] * self.B2)
        return e @ (self.A * self.B2)

    def _bisect(self, z1, lo, hi, rising):
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            up = rising(z1, mid)
            hi, lo = np.where(up, mid, hi), np.where(up, lo, mid)
        return 0.5 * (lo + hi)

    def _bottom(self, z1: np.ndarray) -> np.ndarray:
        lo, hi = np.full(z1.shape, -EDGE), np.full(z1.shape, EDGE)
        if np.all(self.slope(z1, lo) >= 0.0):
            return lo
        m = self._bisect(z1, lo, hi, lambda z, x: self.slope(z, x) > 0.0)
        m = np.where(self.slope(z1, lo) >= 0.0, -EDGE, m)
        return np.where(self.slope(z1, hi) <= 0.0, EDGE, m)

    def _cuts(self, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z1 = np.broadcast_to(self.z[:, None], (len(self.z), len(K)))
        m = self._bottom(z1)
        dip = self.vix(z1, m) < K
        edge = np.full(z1.shape, EDGE)
        right = self._bisect(z1, m, edge, lambda z, x: self.vix(z, x) > K)
        right = np.where(self.vix(z1, edge) <= K, EDGE, right)
        left = m
        if np.any(m > -EDGE):
            left = self._bisect(z1, -edge, m, lambda z, x: self.vix(z, x) < K)
            left = np.where(self.vix(z1, -edge) <= K, -EDGE, left)
        return np.where(dip, left, m), np.where(dip, right, m)

    def _piece(self, K: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        h = 0.5 * (b - a)
        z2 = (a + h)[..., None] + h[..., None] * self.x
        z1 = np.broadcast_to(self.z[:, None, None], z2.shape)
        f = (self.vix(z1, z2) - K[:, None]) * np.exp(-0.5 * z2 * z2) / np.sqrt(2 * np.pi)
        return h * (f @ self.wx)

    def call(self, K: ArrayLike) -> np.ndarray:
        K = np.atleast_1d(np.asarray(K, dtype=float))
        left, right = self._cuts(K)
        inner = self._piece(K, right, np.full(right.shape, EDGE))
        if np.any(left > -EDGE):
            inner = inner + self._piece(K, np.full(left.shape, -EDGE), left)
        return self.wz @ inner

    @property
    def future(self) -> float:
        return float(self.call(0.0)[0])

    def put(self, K: ArrayLike) -> np.ndarray:
        K = np.atleast_1d(np.asarray(K, dtype=float))
        return self.call(K) - self.future + K

    def smile(self, K: ArrayLike, T: float) -> np.ndarray:
        K = np.atleast_1d(np.asarray(K, dtype=float))
        F = self.future
        put = K < F
        call = self.call(K)
        px = np.where(put, call - F + K, call)
        return np.where(
            put,
            implied_vol(px, F, K, T, 0.0, 0.0, "put"),
            implied_vol(px, F, K, T, 0.0, 0.0, "call"),
        )


def _bisector(B: np.ndarray) -> np.ndarray | None:
    ang = np.sort(np.arctan2(B[:, 1], B[:, 0]))
    gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi])
    i = int(np.argmax(gaps))
    if gaps[i] <= np.pi:
        return None
    mid = ang[i] + 0.5 * gaps[i] + np.pi
    return np.array([np.cos(mid), np.sin(mid)])


def _axis(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    d = A @ B
    if np.any(d) and np.all(B @ d >= 0.0):
        return d / np.hypot(*d)
    live = (A > 0.0) & np.any(B != 0.0, axis=1)
    d = _bisector(B[live]) if np.any(live) else None
    if d is None:
        d = np.linalg.eigh(B.T @ (A[:, None] * B))[1][:, -1]
    return d


def vix_law(
    m: Model,
    T: float,
    window: float = WINDOW,
    n: int = 16,
    n_outer: int = 48,
    n_inner: int = 48,
) -> VixLaw:
    breaks = m.xi.T if isinstance(m.xi, ForwardVariance) else ()
    u, wu = window_nodes(T, window, n, breaks)
    tau = u - T
    terms = m.vix_terms(T, tau)
    b1, b2 = (np.concatenate([term[j] for term in terms]) for j in (1, 2))
    v11, c12, v22 = m.factor_cov(T)
    s1 = np.sqrt(v11)
    c = c12 / s1
    s2 = np.sqrt(max(v22 - c * c, 0.0))
    w = wu * m.forward_variance(u) / window
    A = np.concatenate([w * term[0] for term in terms])
    z, wz = roots_hermitenorm(n_outer)
    x, wx = np.polynomial.legendre.leggauss(n_inner)
    B = np.column_stack([b1 * s1 + b2 * c, b2 * s2])
    d = _axis(A, B)
    B = np.column_stack([B @ [-d[1], d[0]], B @ d])
    return VixLaw(A, B[:, 0], B[:, 1], z, wz / wz.sum(), x, wx)
