from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad_vec
from scipy.linalg import cholesky
from scipy.special import ndtr, ndtri, roots_hermitenorm
from scipy.stats import ncx2, qmc

from vollab.bergomi import Bergomi
from vollab.bs import norm_pdf
from vollab.heston import Heston
from vollab.iv import implied_vol
from vollab.quintic import Quintic
from vollab.rbergomi import RoughBergomi
from vollab.rbergomi2 import RoughTwoFactor
from vollab.varswap import ForwardVariance

WINDOW = 30 / 365


class Law(NamedTuple):
    vix: np.ndarray
    w: np.ndarray

    @property
    def future(self) -> float:
        return float(self.w @ self.vix)

    @property
    def second_moment(self) -> float:
        return float(self.w @ self.vix**2)

    def call(self, K: ArrayLike) -> np.ndarray:
        K = np.atleast_1d(np.asarray(K, dtype=float))
        return np.maximum(self.vix[:, None] - K, 0.0).T @ self.w

    def put(self, K: ArrayLike) -> np.ndarray:
        K = np.atleast_1d(np.asarray(K, dtype=float))
        return np.maximum(K - self.vix[:, None], 0.0).T @ self.w

    def smile(self, K: ArrayLike, T: float) -> np.ndarray:
        K = np.atleast_1d(np.asarray(K, dtype=float))
        F = self.future
        put = K < F
        px = np.where(put, self.put(K), self.call(K))
        return np.where(
            put,
            implied_vol(px, F, K, T, 0.0, 0.0, "put"),
            implied_vol(px, F, K, T, 0.0, 0.0, "call"),
        )


def window_nodes(
    T: float, window: float = WINDOW, n: int = 16, breaks: ArrayLike = ()
) -> tuple[np.ndarray, np.ndarray]:
    inner = [b for b in np.asarray(breaks, dtype=float) if T < b < T + window]
    edges = np.r_[T, inner, T + window]
    x, w = np.polynomial.legendre.leggauss(n)
    h = 0.5 * np.diff(edges)
    u = (edges[:-1] + h)[:, None] + h[:, None] * x
    return u.ravel(), (h[:, None] * w).ravel()


def _breaks(xi: float | Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    return xi.T if isinstance(xi, ForwardVariance) else np.empty(0)


def _xi(xi: float | Callable[[np.ndarray], np.ndarray], u: np.ndarray) -> np.ndarray:
    return np.asarray(xi(u), dtype=float) if callable(xi) else np.full_like(u, xi)


def heston(h: Heston, T: float, window: float = WINDOW, n: int = 4000) -> Law:
    k, th = h.kappa, h.theta
    c = h.xi**2 * -np.expm1(-k * T) / (4.0 * k)
    df, nc = 4.0 * k * th / h.xi**2, h.v0 * np.exp(-k * T) / c
    edges = ncx2.ppf(np.linspace(0.0, 1.0, n + 1), df, nc)
    below = df * ncx2.cdf(edges, df + 2, nc) + nc * ncx2.cdf(edges, df + 4, nc)
    below[-1] = df + nc
    v = c * n * np.diff(below)
    b = -np.expm1(-k * window) / (k * window)
    return Law(np.sqrt(th + (v - th) * b), np.full(n, 1.0 / n))


def volterra_cov(K: Callable[[np.ndarray], np.ndarray], T: float, lag: ArrayLike) -> np.ndarray:
    lag = np.asarray(lag, dtype=float)

    def f(x):
        k = K(lag + x)
        return np.outer(k, k)

    return quad_vec(f, 0.0, T, epsabs=0.0, epsrel=1e-11, limit=400)[0]


def gaussian(
    C: np.ndarray, n_gh: int = 256, n_qmc: int = 2**14, seed: int = 0, tol: float = 1e-12
) -> tuple[np.ndarray, np.ndarray]:
    lam, Q = np.linalg.eigh(C)
    keep = lam > tol * lam.max()
    L = Q[:, keep] * np.sqrt(lam[keep])
    d = int(keep.sum())
    if d <= 2:
        z, w = roots_hermitenorm(n_gh)
        w = w / w.sum()
        Z = np.stack(np.meshgrid(*[z] * d, indexing="ij"), axis=-1).reshape(-1, d)
        W = np.prod(np.stack(np.meshgrid(*[w] * d, indexing="ij"), axis=-1).reshape(-1, d), 1)
        return Z @ L.T, W
    u = qmc.Sobol(d, scramble=True, seed=seed).random(n_qmc)
    Z = ndtri(u) @ L.T
    return np.concatenate([Z, -Z]), np.full(2 * n_qmc, 0.5 / n_qmc)


def volterra(
    xi: float | Callable[[np.ndarray], np.ndarray],
    K: Callable[[np.ndarray], np.ndarray],
    T: float,
    window: float = WINDOW,
    n: int = 16,
    **sampling,
) -> Law:
    u, wu = window_nodes(T, window, n, _breaks(xi))
    C = volterra_cov(K, T, u - T)
    Y, w = gaussian(C, **sampling)
    vix2 = np.exp(Y - 0.5 * np.diag(C)) @ (wu * _xi(xi, u)) / window
    return Law(np.sqrt(vix2), w)


def rough_kernel(eta: float, H: float) -> Callable[[np.ndarray], np.ndarray]:
    def K(t):
        return eta * np.sqrt(2.0 * H) * np.asarray(t) ** (H - 0.5)

    return K


class FutureGrad(NamedTuple):
    price: float
    dH: float
    deta: float
    dxi: np.ndarray


def _unit_factor(
    H: float, T: float, lag: np.ndarray, jitter: float
) -> tuple[np.ndarray, np.ndarray]:
    C = volterra_cov(rough_kernel(1.0, H), T, lag)
    c = np.diag(C).copy()
    C[np.diag_indices_from(C)] += jitter * c.mean()
    return cholesky(C, lower=True), c


class CallGrad(NamedTuple):
    price: np.ndarray
    dH: np.ndarray
    deta: np.ndarray
    dxi: np.ndarray


def rough_calls(
    m: RoughBergomi,
    T: float,
    K: ArrayLike,
    window: float = WINDOW,
    n: int = 8,
    n_qmc: int = 2**13,
    seed: int = 0,
    h: float = 1e-5,
    jitter: float = 1e-10,
) -> CallGrad:
    if not isinstance(m.xi, ForwardVariance):
        raise TypeError("rough_calls needs a stepped ForwardVariance curve")
    K = np.atleast_1d(np.asarray(K, dtype=float))
    knots = m.xi.T
    u, wu = window_nodes(T, window, n, knots)
    piece = np.minimum(np.searchsorted(knots, u, side="right"), len(knots) - 1)
    a = wu * m.xi(u) / window
    z = ndtri(qmc.Sobol(len(u), scramble=True, seed=seed).random(n_qmc))
    Z = np.concatenate([z, -z])

    def vix(H):
        L, c = _unit_factor(H, T, u - T, jitter)
        G = Z @ L.T
        E = np.exp(m.eta * G - 0.5 * m.eta**2 * c)
        return np.sqrt(E @ a), G, E, c

    def calls(v):
        return np.maximum(v[:, None] - K, 0.0).mean(axis=0)

    v, G, E, c = vix(m.H)
    itm = (v[:, None] > K) * (0.5 / (v * len(v)))[:, None]
    deta = itm.T @ ((E * (G - m.eta * c)) @ a)
    dnode = (itm.T @ E) * wu / window
    dxi = dnode @ (piece[:, None] == np.arange(len(knots)))
    dH = (calls(vix(m.H + h)[0]) - calls(vix(m.H - h)[0])) / (2.0 * h)
    return CallGrad(calls(v), dH, deta, dxi)


def rough_future(
    m: RoughBergomi,
    T: float,
    window: float = WINDOW,
    n: int = 8,
    n_qmc: int = 2**13,
    seed: int = 0,
    h: float = 1e-5,
    jitter: float = 1e-10,
) -> FutureGrad:
    g = rough_calls(m, T, 0.0, window, n, n_qmc, seed, h, jitter)
    return FutureGrad(float(g.price[0]), float(g.dH[0]), float(g.deta[0]), g.dxi[0])


class SmileGrad(NamedTuple):
    F: float
    iv: np.ndarray
    jac: np.ndarray
    dF: np.ndarray


def _smile_grad(T: float, K: np.ndarray, price: np.ndarray, full: np.ndarray) -> SmileGrad:
    F = float(price[0])
    put = K < F
    otm = np.where(put, price[1:] - F + K, price[1:])
    iv = np.where(
        put,
        implied_vol(otm, F, K, T, 0.0, 0.0, "put"),
        implied_vol(otm, F, K, T, 0.0, 0.0, "call"),
    )
    sd = iv * np.sqrt(T)
    d1 = np.log(F / K) / sd + 0.5 * sd
    dF = full[0]
    dotm = full[1:] - put[:, None] * dF
    jac = (dotm - (ndtr(d1) - put)[:, None] * dF) / (F * norm_pdf(d1) * np.sqrt(T))[:, None]
    return SmileGrad(F, iv, jac, dF)


def rough_smile(m: RoughBergomi, T: float, K: ArrayLike, **kw) -> SmileGrad:
    K = np.atleast_1d(np.asarray(K, dtype=float))
    g = rough_calls(m, T, np.r_[0.0, K], **kw)
    return _smile_grad(T, K, g.price, np.column_stack([g.dH, g.deta, g.dxi]))


def _two_factor_points(m: RoughTwoFactor, T, window, n, n_qmc, seed, jitter, h=0.0):
    u, wu = window_nodes(T, window, n, _breaks(m.xi))
    z = ndtri(qmc.Sobol(2 * len(u), scramble=True, seed=seed).random(n_qmc))
    z = np.concatenate([z, -z])
    Z1, Z2 = z[:, : len(u)], z[:, len(u) :]
    factors = []
    for H in (m.H, m.h2):
        L, c = _unit_factor(H, T, u - T, jitter)
        if h > 0.0:
            Lu, cu = _unit_factor(H + h, T, u - T, jitter)
            Ld, cd = _unit_factor(H - h, T, u - T, jitter)
            factors.append((L, c, (Lu - Ld) / (2 * h), (cu - cd) / (2 * h)))
        else:
            factors.append((L, c))
    return u, wu, Z1, Z2, factors


def rough_two_factor(
    m: RoughTwoFactor,
    T: float,
    window: float = WINDOW,
    n: int = 8,
    n_qmc: int = 2**13,
    seed: int = 0,
    jitter: float = 1e-10,
) -> Law:
    u, wu, Z1, Z2, ((L1, c1), (L2, c2)) = _two_factor_points(m, T, window, n, n_qmc, seed, jitter)
    vix2 = m.variance(u, Z1 @ L1.T, Z2 @ L2.T, c1, c2) @ wu / window
    return Law(np.sqrt(vix2), np.full(len(Z1), 1.0 / len(Z1)))


def two_factor_smile(
    m: RoughTwoFactor,
    T: float,
    K: ArrayLike,
    window: float = WINDOW,
    n: int = 8,
    n_qmc: int = 2**13,
    seed: int = 0,
    h: float = 1e-5,
    jitter: float = 1e-10,
) -> SmileGrad:
    if not isinstance(m.xi, ForwardVariance):
        raise TypeError("two_factor_smile needs a stepped ForwardVariance curve")
    K = np.atleast_1d(np.asarray(K, dtype=float))
    u, wu, Z1, Z2, ((L1, c1, dL1, dc1), (L2, c2, dL2, dc2)) = _two_factor_points(
        m, T, window, n, n_qmc, seed, jitter, h
    )
    G1, G2 = Z1 @ L1.T, Z2 @ L2.T
    dG1, dG2 = Z1 @ dL1.T, Z2 @ dL2.T
    e1, e2 = m.exponentials(G1, G2, c1, c2)
    a = wu * m.xi(u) / window
    rb_ = m.rhobar
    drb = -m.rho / rb_ if rb_ > 0.0 else 0.0
    b1, b2 = m.chi * e1, (1.0 - m.chi) * e2
    rows = [
        b1 * (m.nu * dG1 - 0.5 * m.nu**2 * dc1)
        + b2 * (m.eta * m.rho * dG1 - 0.5 * (m.eta * m.rho) ** 2 * dc1),
        b2 * (m.eta * rb_ * dG2 - 0.5 * (m.eta * rb_) ** 2 * dc2),
        b1 * (G1 - m.nu * c1),
        b2 * (m.rho * G1 + rb_ * G2 - m.eta * (m.rho**2 * c1 + rb_**2 * c2)),
        b2 * m.eta * (G1 + drb * G2 - m.eta * m.rho * (c1 - c2)),
        e1 - e2,
    ]
    E = b1 + b2
    v = np.sqrt(E @ a)
    knots = m.xi.T
    piece = np.minimum(np.searchsorted(knots, u, side="right"), len(knots) - 1)
    dv = np.column_stack(
        [r @ a for r in rows]
        + [np.zeros((len(v), 2)), (E * a) @ (piece[:, None] == np.arange(len(knots)))]
    ) / (2.0 * v[:, None])
    strikes = np.r_[0.0, K]
    itm = (v[:, None] > strikes) / len(v)
    price = np.maximum(v[:, None] - strikes, 0.0).mean(axis=0)
    return _smile_grad(T, K, price, itm.T @ dv)


def quintic(m: Quintic, T: float, window: float = WINDOW, n: int = 16, n_gh: int = 400) -> Law:
    u, wu = window_nodes(T, window, n, _breaks(m.xi))
    x, wx = roots_hermitenorm(n_gh)
    z, wz = roots_hermitenorm(8)
    X = np.sqrt(m.var(T)) * x
    c = np.exp(-m.decay * (u - T))[:, None, None]
    s = np.sqrt(m.var(u - T))[:, None, None]
    p2 = (m.p(c * X[None, :, None] + s * z) ** 2) @ (wz / wz.sum())
    vix2 = (wu * _xi(m.xi, u) / m.g(u)) @ p2 / window
    return Law(np.sqrt(vix2), wx / wx.sum())


def law(m: Heston | RoughBergomi | RoughTwoFactor | Bergomi | Quintic, T: float, **kw) -> Law:
    match m:
        case Heston():
            return heston(m, T, **kw)
        case RoughBergomi():
            return volterra(m.xi, rough_kernel(m.eta, m.H), T, **kw)
        case RoughTwoFactor():
            return rough_two_factor(m, T, **kw)
        case Bergomi():
            return volterra(m.xi, m.kernel, T, **kw)
        case Quintic():
            return quintic(m, T, **kw)
    raise TypeError(f"no VIX law for {type(m).__name__}")
