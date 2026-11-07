from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import exprel, ndtr

from vollab.bs import Kind, payoff_sign
from vollab.pde import PDEResult

_GL_U, _GL_W = np.polynomial.legendre.leggauss(32)


def _black(F: float, K: float, var: float, disc: float, w: float) -> float:
    sd = np.sqrt(var)
    d1 = (np.log(F / K) + 0.5 * var) / sd
    return float(disc * w * (F * ndtr(w * d1) - K * ndtr(w * (d1 - sd))))


def geometric(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    n_fix: int | None = None,
) -> float:
    w = payoff_sign(kind)
    if n_fix is None:
        a1, a2 = 0.5, 1.0 / 3.0
    else:
        n = n_fix
        a1, a2 = (n + 1) / (2 * n), (n + 1) * (2 * n + 1) / (6 * n * n)
    mu = np.log(S) + (r - q - 0.5 * sigma**2) * T * a1
    var = sigma**2 * T * a2
    return _black(np.exp(mu + 0.5 * var), K, var, np.exp(-r * T), w)


def moments(
    S: float, T: float, r: float, sigma: float, q: float = 0.0, n_fix: int | None = None
) -> tuple[float, float]:
    g = r - q
    if n_fix is None:
        u = 0.5 * T * (_GL_U + 1.0)
        f = np.exp(g * u) * u * exprel((g + sigma**2) * u)
        return S * exprel(g * T), float(S * S / T * np.dot(_GL_W, f))
    t = T * np.arange(1, n_fix + 1) / n_fix
    F = S * np.exp(g * t)
    later = np.cumsum(F[::-1])[::-1] - F
    m2 = np.sum(F * np.exp(sigma**2 * t) * (F + 2.0 * later)) / n_fix**2
    return float(F.mean()), float(m2)


def lognormal(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    n_fix: int | None = None,
) -> float:
    m1, m2 = moments(S, T, r, sigma, q, n_fix)
    return _black(m1, K, np.log(m2 / m1**2), np.exp(-r * T), payoff_sign(kind))


def vecer(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    n_fix: int | None = None,
    nz: int = 800,
    nt: int = 400,
    n_sd: float = 4.0,
    rannacher: int = 4,
) -> PDEResult:
    w = payoff_sign(kind)
    if rannacher % 2 or nt < rannacher // 2:
        raise ValueError("rannacher must be an even number of half steps that fits in nt")
    g = r - q
    if n_fix is None:

        def phi(t):
            return (T - t) * exprel(-g * (T - t)) / T

        phi0 = phi(0.0)
    else:
        if nt % n_fix:
            raise ValueError("nt must be a multiple of n_fix")
        c = np.exp(-g * T * (1.0 - np.arange(1, n_fix + 1) / n_fix)) / n_fix
        tail = np.cumsum(c[::-1])[::-1]

        def phi(t):
            return tail[min(int(t * n_fix / T), n_fix - 1)]

        phi0 = tail[0]

    kf = np.exp(-g * T) * K / S
    z0 = phi0 - kf
    lo_edge = min(0.0, phi0 - kf * np.exp(n_sd * sigma * np.sqrt(T)))
    hi_edge = max(phi0, 0.0) + kf
    h = (hi_edge - lo_edge) / nz
    i0 = int(np.ceil((z0 - lo_edge) / h))
    z = z0 + h * (np.arange(nz + 1) - i0)

    a, b = z - 0.5 * h, z + 0.5 * h
    u = w * (np.clip(w * b, 0.0, None) ** 2 - np.clip(w * a, 0.0, None) ** 2) / (2.0 * h)
    u0_edge, un_edge = (0.0, z[-1]) if w > 0 else (-z[0], 0.0)

    m = nz - 1
    dt = T / nt
    steps = [(1.0, 0.5 * dt)] * rannacher + [(0.5, dt)] * (nt - rannacher // 2)
    tau = 0.0
    for theta, k in steps:
        t_mid = T - tau - 0.5 * k
        tau += k
        coef = 0.5 * sigma**2 * (phi(t_mid) - z[1:-1]) ** 2 / h**2
        expl, impl = (1.0 - theta) * k, theta * k
        rhs = u[1:-1] + expl * coef * (u[:-2] - 2.0 * u[1:-1] + u[2:])
        rhs[0] += impl * coef[0] * u0_edge
        rhs[-1] += impl * coef[-1] * un_edge
        ab = np.empty((3, m))
        ab[0, 1:] = -impl * coef[:-1]
        ab[1] = 1.0 + 2.0 * impl * coef
        ab[2, :-1] = -impl * coef[1:]
        ab[0, 0] = ab[2, -1] = 0.0
        u = np.concatenate(([u0_edge], solve_banded((1, 1), ab, rhs), [un_edge]))

    uz = (u[i0 + 1] - u[i0 - 1]) / (2.0 * h)
    uzz = (u[i0 + 1] - 2.0 * u[i0] + u[i0 - 1]) / h**2
    dq = np.exp(-q * T)
    return PDEResult(
        float(S * dq * u[i0]), float(dq * (u[i0] + uz * kf)), float(dq * uzz * kf**2 / S)
    )
