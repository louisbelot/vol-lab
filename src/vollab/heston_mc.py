from __future__ import annotations

from collections import deque
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtri

from vollab import core
from vollab.bs import Kind, payoff_sign
from vollab.core import Backend
from vollab.heston import Heston, HestonTerm
from vollab.mc import MCResult, Seed, estimate

Scheme = Literal["qe", "euler"]
Method = Literal["preacc", "aad", "forward", "bump", "lr"]


def variance_moments(h: Heston, v: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    e, a = np.exp(-h.kappa * dt), -np.expm1(-h.kappa * dt)
    m = h.theta + (v - h.theta) * e
    s2 = h.xi**2 / h.kappa * a * (v * e + 0.5 * h.theta * a)
    return m, s2


def qe_variance(
    h: Heston, v: np.ndarray, dt: float, u: np.ndarray, psi_c: float = 1.5, A: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    m, s2 = variance_moments(h, v, dt)
    psi = s2 / (m * m)
    quad = psi <= psi_c
    out = np.empty_like(v)
    log_mgf = np.zeros_like(v)

    t = 2.0 / psi[quad]
    b2 = t - 1.0 + np.sqrt(t * (t - 1.0))
    a = m[quad] / (1.0 + b2)
    out[quad] = a * (np.sqrt(b2) + ndtri(u[quad])) ** 2

    pe = psi[~quad]
    p = (pe - 1.0) / (pe + 1.0)
    beta = (1.0 - p) / m[~quad]
    ue = u[~quad]
    out[~quad] = np.where(ue <= p, 0.0, np.log((1.0 - p) / (1.0 - ue)) / beta)

    if A is not None:
        q = 1.0 - 2.0 * A * a
        if np.any(q <= 0.0) or np.any(beta <= A):
            raise ValueError("martingale correction undefined at this step size, use a smaller dt")
        log_mgf[quad] = A * b2 * a / q - 0.5 * np.log(q)
        log_mgf[~quad] = np.log(p + beta * (1.0 - p) / (beta - A))
    return out, log_mgf


def _qe_step(h, x, v, dt, u, z, psi_c, martingale):
    k, th, xi, rho = h.kappa, h.theta, h.xi, h.rho
    c = 0.5 * dt * (k * rho / xi - 0.5)
    K1, K2 = c - rho / xi, c + rho / xi
    K3 = K4 = 0.5 * dt * (1.0 - rho * rho)
    A = K2 + 0.5 * K4
    vn, log_mgf = qe_variance(h, v, dt, u, psi_c, A if martingale else None)
    K0 = -log_mgf - (K1 + 0.5 * K3) * v if martingale else -rho * k * th / xi * dt
    return x + K0 + K1 * v + K2 * vn + np.sqrt(K3 * v + K4 * vn) * z, vn


def _euler_step(h, x, v, dt, zv, zx):
    vp = np.maximum(v, 0.0)
    sd = np.sqrt(vp * dt)
    x = x - 0.5 * vp * dt + sd * (h.rho * zv + np.sqrt(1.0 - h.rho**2) * zx)
    return x, v + h.kappa * (h.theta - vp) * dt + h.xi * sd * zv


def _walk(h, T, n_steps, n_paths, scheme, martingale, psi_c, antithetic, seed):
    rng = np.random.default_rng(seed)
    n = n_paths // 2 if antithetic else n_paths
    dt = T / n_steps
    x = np.zeros(2 * n if antithetic else n)
    v = np.full_like(x, h.v0)

    def pair(d, flip):
        return np.concatenate([d, flip(d)]) if antithetic else d

    yield x, v
    for _ in range(n_steps):
        if scheme == "qe":
            u = pair(rng.random(n), lambda d: 1.0 - d)
            z = pair(rng.standard_normal(n), np.negative)
            x, v = _qe_step(h, x, v, dt, u, z, psi_c, martingale)
        elif scheme == "euler":
            zv = pair(rng.standard_normal(n), np.negative)
            zx = pair(rng.standard_normal(n), np.negative)
            x, v = _euler_step(h, x, v, dt, zv, zx)
        else:
            raise ValueError(f"scheme must be 'qe' or 'euler', got {scheme!r}")
        yield x, v


def terminal(
    h: Heston,
    F: float,
    T: float,
    n_steps: int,
    n_paths: int,
    scheme: Scheme = "qe",
    martingale: bool = True,
    psi_c: float = 1.5,
    antithetic: bool = False,
    seed: Seed = None,
    backend: Backend = "numpy",
) -> tuple[np.ndarray, np.ndarray]:
    if core.use_cpp(backend):
        if scheme != "qe":
            raise ValueError(f"the C++ core only has the QE scheme, got {scheme!r}")
        return core.heston_qe(h, F, T, n_steps, n_paths, martingale, psi_c, antithetic, seed)
    walk = _walk(h, T, n_steps, n_paths, scheme, martingale, psi_c, antithetic, seed)
    x, v = deque(walk, maxlen=1)[0]
    return F * np.exp(x), v


def paths(
    h: Heston,
    F: float,
    T: float,
    n_steps: int,
    n_paths: int,
    scheme: Scheme = "qe",
    martingale: bool = True,
    psi_c: float = 1.5,
    antithetic: bool = False,
    seed: Seed = None,
) -> tuple[np.ndarray, np.ndarray]:
    walk = _walk(h, T, n_steps, n_paths, scheme, martingale, psi_c, antithetic, seed)
    x, v = map(np.array, zip(*walk, strict=True))
    return F * np.exp(x), v


def european(
    h: Heston,
    F: float,
    K: float,
    T: float,
    D: float = 1.0,
    kind: Kind = "call",
    n_steps: int = 32,
    n_paths: int = 100_000,
    scheme: Scheme = "qe",
    martingale: bool = True,
    antithetic: bool = False,
    control: bool = False,
    seed: Seed = None,
    backend: Backend = "numpy",
) -> MCResult:
    w = payoff_sign(kind)
    ST, _ = terminal(
        h,
        F,
        T,
        n_steps,
        n_paths,
        scheme,
        martingale,
        antithetic=antithetic,
        seed=seed,
        backend=backend,
    )
    y, x = D * np.maximum(w * (ST - K), 0.0), D * ST
    if antithetic:
        half = len(y) // 2
        y, x = 0.5 * (y[:half] + y[half:]), 0.5 * (x[:half] + x[half:])
    return estimate(y, x, D * F) if control else estimate(y)


def even_buckets(h: Heston | HestonTerm, T: float) -> np.ndarray:
    theta = np.atleast_1d(np.asarray(h.theta, dtype=float))
    m = theta.size
    if isinstance(h, HestonTerm) and not np.allclose(h.knots, T * np.arange(1, m + 1) / m):
        raise ValueError("the theta buckets must split [0, T] evenly")
    return theta


class Greeks(NamedTuple):
    price: np.ndarray
    price_se: np.ndarray
    grad: np.ndarray
    grad_se: np.ndarray
    names: tuple[str, ...]
    hess: np.ndarray | None = None
    hess_se: np.ndarray | None = None


def greeks(
    h: Heston | HestonTerm,
    F: float,
    K: ArrayLike,
    T: float,
    n_steps: int = 32,
    n_paths: int = 100_000,
    method: Method = "preacc",
    mixed: bool = False,
    martingale: bool = True,
    psi_c: float = 1.5,
    bump: float = 1e-4,
    seed: Seed = None,
    threads: int = 0,
    second: str | None = None,
    kink: bool = True,
) -> Greeks:
    theta = even_buckets(h, T)
    m = theta.size
    params = (F, h.v0, h.kappa, h.xi, h.rho)
    opts = dict(mixed=mixed, martingale=martingale, psi_c=psi_c, bump=bump, seed=seed)
    buckets = ("theta",) if m == 1 else tuple(f"theta{j + 1}" for j in range(m))
    names = ("F", "v0", "kappa", "xi", "rho", *buckets)
    if second is not None and second not in names:
        raise ValueError(f"second must be one of {names}, got {second!r}")
    row = None if second is None else names.index(second)
    K = np.atleast_1d(K)
    price, price_se, grad, grad_se, *hess = core.heston_qe_greeks(
        params, theta, T, K, n_steps, n_paths, method, threads=threads, row=row, kink=kink, **opts
    )
    return Greeks(price, price_se, grad, grad_se, names, *hess)


class V0Greeks(NamedTuple):
    price: np.ndarray
    price_se: np.ndarray
    dv0: np.ndarray
    dv0_se: np.ndarray
    dv0dv0: np.ndarray
    dv0dv0_se: np.ndarray
    dv0dF: np.ndarray
    dv0dF_se: np.ndarray


def v0_greeks(
    h: Heston | HestonTerm,
    F: float,
    K: ArrayLike,
    T: float,
    n_steps: int = 32,
    n_paths: int = 100_000,
    martingale: bool = True,
    psi_c: float = 1.5,
    seed: Seed = None,
    threads: int = 0,
) -> V0Greeks:
    theta = even_buckets(h, T)
    params = (F, h.v0, h.kappa, h.xi, h.rho)
    price, price_se, s, se = core.heston_qe_v0(
        params, theta, T, np.atleast_1d(K), n_steps, n_paths, martingale, psi_c, seed, threads
    )
    return V0Greeks(price, price_se, *(x[:, i] for i in range(3) for x in (s, se)))
