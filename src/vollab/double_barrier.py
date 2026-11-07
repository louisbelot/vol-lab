from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import log_ndtr

from vollab import bs
from vollab.barrier import BETA
from vollab.bs import Kind, payoff_sign
from vollab.pde import PDEResult, cell_average_payoff

Knock = Literal["out", "in"]
Method = Literal["image", "eigen"]
LocalVol = Callable[[np.ndarray, float], np.ndarray]


def _log_ndiff(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    upper = b > 0.0
    hi = np.where(upper, -b, a)
    lo = np.where(upper, -a, b)
    with np.errstate(divide="ignore"):
        return log_ndtr(hi) + np.log1p(-np.exp(log_ndtr(lo) - log_ndtr(hi)))


def _check(S, L, U):
    if not 0.0 < L < S < U:
        raise ValueError(f"need 0 < L < S < U, got L={L}, S={S}, U={U}")


def _image(S, A, B, L, U, T, r, q, sigma, curv, tol=1e-16, n_max=1000):
    if A >= B:
        return 0.0, 0.0
    cl, cu = curv
    b = r - q
    s2 = sigma * sigma
    vol = sigma * np.sqrt(T)
    lu, ll, ls = np.log(U), np.log(L), np.log(S)
    carry = (b + 0.5 * s2) * T
    edges = np.log([A, B])

    def terms(n):
        mu1 = 2.0 * (b - cl - n * (cu - cl)) / s2 + 1.0
        mu2 = 2.0 * n * (cu - cl) / s2
        mu3 = 2.0 * (b - cl + n * (cu - cl)) / s2 + 1.0
        e1 = ls + 2.0 * n * (lu - ll)
        e3 = 2.0 * (n + 1.0) * ll - 2.0 * n * lu - ls
        d = (e1 - edges + carry) / vol
        d3 = (e3 - edges + carry) / vol
        g1 = n * (lu - ll)
        g3 = (n + 1.0) * ll - n * lu - ls
        a1 = mu1 * g1 + mu2 * (ll - ls)
        a3 = mu3 * g3
        asset = np.exp(a1 + _log_ndiff(d[0], d[1])) - np.exp(a3 + _log_ndiff(d3[0], d3[1]))
        cash = np.exp(a1 - 2.0 * g1 + _log_ndiff(d[0] - vol, d[1] - vol)) - np.exp(
            a3 - 2.0 * g3 + _log_ndiff(d3[0] - vol, d3[1] - vol)
        )
        return float(asset), float(cash)

    asset, cash = terms(0)
    for n in range(1, n_max + 1):
        (ap, cp), (am, cm) = terms(n), terms(-n)
        asset += ap + am
        cash += cp + cm
        if max(abs(ap) + abs(am), abs(cp) + abs(cm)) < tol:
            break
    else:
        raise RuntimeError("image series did not converge")
    return S * np.exp(-q * T) * asset, np.exp(-r * T) * cash


def _eigen(S, A, B, L, U, T, r, q, sigma, n_terms=None):
    if A >= B:
        return 0.0, 0.0
    nu = r - q - 0.5 * sigma**2
    c = nu / sigma**2
    width = np.log(U / L)
    xi = np.log(S / L)
    lo, hi = np.log(A / L), np.log(B / L)
    if n_terms is None:
        n_terms = int(np.ceil(width * np.sqrt(80.0) / (np.pi * sigma * np.sqrt(T)))) + 1
    w = np.pi * np.arange(1, n_terms + 1) / width

    def integral(a):
        def f(y):
            return np.exp(a * y) * (a * np.sin(w * y) - w * np.cos(w * y)) / (a * a + w * w)

        return f(hi) - f(lo)

    kern = np.sin(w * xi) * np.exp(-0.5 * sigma**2 * w * w * T)
    pre = 2.0 / width * np.exp(-c * xi - 0.5 * nu * nu * T / sigma**2 - r * T)
    return pre * L * kern @ integral(c + 1.0), pre * kern @ integral(c)


def _pieces(S, A, B, L, U, T, r, q, sigma, curv, method):
    if method == "image":
        return _image(S, A, B, L, U, T, r, q, sigma, curv)
    if method == "eigen":
        if curv != (0.0, 0.0):
            raise ValueError("the eigenfunction series needs flat barriers")
        return _eigen(S, A, B, L, U, T, r, q, sigma)
    raise ValueError(f"method must be 'image' or 'eigen', got {method!r}")


def price(
    S: float,
    K: float,
    L: float,
    U: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    knock: Knock = "out",
    curv: tuple[float, float] = (0.0, 0.0),
    method: Method = "image",
) -> float:
    w = payoff_sign(kind)
    if knock not in ("out", "in"):
        raise ValueError(f"knock must be 'out' or 'in', got {knock!r}")
    _check(S, L, U)
    E, F = L * np.exp(curv[0] * T), U * np.exp(curv[1] * T)
    A, B = (max(K, E), F) if w > 0 else (E, min(K, F))
    asset, cash = _pieces(S, A, B, L, U, T, r, q, sigma, tuple(curv), method)
    out = w * (asset - K * cash)
    if knock == "out":
        return float(out)
    return float(bs.price(S, K, T, r, sigma, q, kind)) - float(out)


def no_touch(
    S: float,
    L: float,
    U: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    curv: tuple[float, float] = (0.0, 0.0),
    method: Method = "image",
) -> float:
    _check(S, L, U)
    E, F = L * np.exp(curv[0] * T), U * np.exp(curv[1] * T)
    return float(_pieces(S, E, F, L, U, T, r, q, sigma, tuple(curv), method)[1])


def bgk(L: float, U: float, sigma: float, dt: float) -> tuple[float, float]:
    shift = np.exp(BETA * sigma * np.sqrt(dt))
    return L / shift, U * shift


def pde(
    S: float,
    K: float | None,
    L: float,
    U: float,
    T: float,
    r: float,
    sigma: float | LocalVol,
    q: float = 0.0,
    kind: Kind = "call",
    n_mon: int | None = None,
    nx: int = 400,
    nt: int = 400,
    n_sd: float = 5.0,
    rannacher: int = 4,
) -> PDEResult:
    _check(S, L, U)
    if rannacher % 2:
        raise ValueError("rannacher must be an even number of half steps")
    n_int = 1 if n_mon is None else n_mon
    if nt % n_int or nt // n_int < rannacher // 2:
        raise ValueError("nt must be a multiple of n_mon with room for the Rannacher steps")
    xl, xu = np.log(L), np.log(U)
    h = (xu - xl) / nx
    if n_mon is None:
        x = xl + h * np.arange(nx + 1)
        live = np.ones(nx + 1, dtype=bool)
        live[[0, -1]] = False
    else:
        s0 = sigma if np.isscalar(sigma) else float(sigma(np.array([S]), T)[0])
        ext = int(np.ceil(n_sd * s0 * np.sqrt(T) / h))
        x = xl + h * (np.arange(-ext, nx + ext) + 0.5)
        live = (x > xl) & (x < xu)
    S_grid = np.exp(x)
    payoff = np.ones_like(x) if K is None else cell_average_payoff(x, h, K, kind)
    V = np.where(live, payoff, 0.0)

    def coeffs(t):
        s2 = sigma**2 if np.isscalar(sigma) else sigma(S_grid[1:-1], t) ** 2
        alpha = 0.5 * s2 / h**2
        beta = 0.5 * (r - q - 0.5 * s2) / h
        return alpha - beta, -2.0 * alpha - r, alpha + beta

    m = len(x) - 2
    dt = T / nt
    per = nt // n_int
    tau = 0.0
    for interval in range(n_int):
        steps = [(1.0, 0.5 * dt)] * rannacher + [(0.5, dt)] * (per - rannacher // 2)
        for theta, k in steps:
            lo, mid, up = (np.broadcast_to(c, (m,)) for c in coeffs(T - tau - 0.5 * k))
            tau += k
            expl, impl = (1.0 - theta) * k, theta * k
            rhs = V[1:-1] + expl * (lo * V[:-2] + mid * V[1:-1] + up * V[2:])
            ab = np.vstack([-impl * np.roll(up, 1), 1.0 - impl * mid, -impl * np.roll(lo, -1)])
            ab[0, 0] = ab[2, -1] = 0.0
            V = np.concatenate(([0.0], solve_banded((1, 1), ab, rhs), [0.0]))
        if interval < n_int - 1:
            V = np.where(live, V, 0.0)

    xs = np.log(S)
    i = int(np.clip(np.searchsorted(x, xs) - 2, 0, len(x) - 4))
    c = np.polynomial.polynomial.polyfit(x[i : i + 4] - xs, V[i : i + 4], 3)
    Vx, Vxx = c[1], 2.0 * c[2]
    return PDEResult(float(c[0]), float(Vx / S), float((Vxx - Vx) / S**2))
