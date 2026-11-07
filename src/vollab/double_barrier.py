from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.special import log_ndtr

from vollab import bs
from vollab.barrier import BETA
from vollab.bs import Kind, payoff_sign

Knock = Literal["out", "in"]
Method = Literal["image", "eigen"]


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
