from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.linalg import solve_banded

from vollab import core
from vollab.bs import Kind, payoff_sign
from vollab.core import Backend


class PDEResult(NamedTuple):
    price: float
    delta: float
    gamma: float


def cell_average_payoff(x: np.ndarray, h: float, K: float, kind: Kind) -> np.ndarray:
    k = np.log(K)
    a, b = x - 0.5 * h, x + 0.5 * h
    m = np.clip(k, a, b)
    if payoff_sign(kind) > 0:
        integral = np.exp(b) - np.exp(m) - K * (b - m)
    else:
        integral = K * (m - a) - (np.exp(m) - np.exp(a))
    return integral / h


def brennan_schwartz(a, b, c, d, floor):
    m = len(b)
    bp = np.empty(m)
    dp = np.empty(m)
    bp[-1], dp[-1] = b[-1], d[-1]
    for i in range(m - 2, -1, -1):
        f = c[i] / bp[i + 1]
        bp[i] = b[i] - f * a[i + 1]
        dp[i] = d[i] - f * dp[i + 1]
    v = np.empty(m)
    v[0] = max(dp[0] / bp[0], floor[0])
    for i in range(1, m):
        v[i] = max((dp[i] - a[i] * v[i - 1]) / bp[i], floor[i])
    return v


def price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    american: bool = False,
    nx: int = 400,
    nt: int = 200,
    n_sd: float = 6.0,
    rannacher: int = 4,
    backend: Backend = "numpy",
) -> PDEResult:
    w = payoff_sign(kind)
    if core.use_cpp(backend):
        res = core.pde_price(S, K, T, r, sigma, q, w > 0, american, nx, nt, n_sd, rannacher)
        return PDEResult(*res)
    nx += nx % 2
    if rannacher % 2:
        raise ValueError("rannacher must be an even number of half steps")

    width = n_sd * sigma * np.sqrt(T) + abs(np.log(K / S))
    h = 2.0 * width / nx
    x = np.log(S) + h * (np.arange(nx + 1) - nx // 2)
    S_grid = np.exp(x)
    payoff = np.maximum(w * (S_grid - K), 0.0)
    V = cell_average_payoff(x, h, K, kind)

    alpha = 0.5 * sigma**2 / h**2
    beta = 0.5 * (r - q - 0.5 * sigma**2) / h
    lo, mid, up = alpha - beta, -2.0 * alpha - r, alpha + beta

    def boundary(tau):
        if w > 0:
            hi = S_grid[-1] * np.exp(-q * tau) - K * np.exp(-r * tau)
            if american:
                hi = max(hi, S_grid[-1] - K)
            return 0.0, hi
        low = K * np.exp(-r * tau) - S_grid[0] * np.exp(-q * tau)
        if american:
            low = max(low, K - S_grid[0])
        return low, 0.0

    dt = T / nt
    steps = [(1.0, 0.5 * dt)] * rannacher + [(0.5, dt)] * (nt - rannacher // 2)
    m = nx - 1
    tau = 0.0
    for theta, k in steps:
        tau += k
        v0, vn = boundary(tau)
        expl = (1.0 - theta) * k
        impl = theta * k
        rhs = V[1:-1] + expl * (lo * V[:-2] + mid * V[1:-1] + up * V[2:])
        rhs[0] += impl * lo * v0
        rhs[-1] += impl * up * vn

        sub = np.full(m, -impl * lo)
        diag = np.full(m, 1.0 - impl * mid)
        sup = np.full(m, -impl * up)
        if american:
            if w < 0:
                inner = brennan_schwartz(sub, diag, sup, rhs, payoff[1:-1])
            else:
                inner = brennan_schwartz(
                    sup[::-1], diag[::-1], sub[::-1], rhs[::-1], payoff[-2:0:-1]
                )[::-1]
        else:
            ab = np.vstack([np.r_[0.0, sup[:-1]], diag, np.r_[sub[1:], 0.0]])
            inner = solve_banded((1, 1), ab, rhs)
        V = np.concatenate(([v0], inner, [vn]))

    c = nx // 2
    Vx = (V[c + 1] - V[c - 1]) / (2.0 * h)
    Vxx = (V[c + 1] - 2.0 * V[c] + V[c - 1]) / h**2
    return PDEResult(float(V[c]), float(Vx / S), float((Vxx - Vx) / S**2))
