from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares

from vollab import dividends as dv
from vollab.chains import Chain
from vollab.core import Backend

Rate = Callable[[np.ndarray], np.ndarray]


class Box(NamedTuple):
    r: float
    F: float
    sd_r: float
    n: int


def box_rate(
    K: ArrayLike, call: ArrayLike, put: ArrayLike, T: float, weights: ArrayLike | None = None
) -> Box:
    K, call, put = (np.asarray(a, dtype=float) for a in (K, call, put))
    if len(K) < 3:
        raise ValueError("need three strikes quoted on both sides")
    w = np.ones_like(K) if weights is None else np.asarray(weights, dtype=float)
    sw = np.sqrt(w)
    A = np.c_[np.ones_like(K), -K] * sw[:, None]
    y = (call - put) * sw
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    cov = (res @ res / (len(K) - 2)) * np.linalg.inv(A.T @ A)
    a, DF = coef
    return Box(float(-np.log(DF) / T), float(a / DF), float(np.sqrt(cov[1, 1]) / (DF * T)), len(K))


def box_rates(
    chain: Chain, min_T: float = 14 / 365, root: str | None = "SPXW"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if root is not None:
        chain = chain.select(chain.root == root)
    rows = []
    for e in chain.expiries():
        c = chain.select(chain.expiry == e)
        T = float(c.T[0])
        if T < min_T:
            continue
        c = c.select((c.bid > 0) & (c.ask > c.bid))
        calls, puts = c.select(c.is_call), c.select(~c.is_call)
        K, ic, ip = np.intersect1d(calls.strike, puts.strike, return_indices=True)
        if len(K) < 3:
            continue
        spread = calls.ask[ic] - calls.bid[ic] + puts.ask[ip] - puts.bid[ip]
        box = box_rate(K, calls.mid[ic], puts.mid[ip], T, spread**-2.0)
        rows.append((T, box.r, box.sd_r))
    T, r, sd = np.array(rows, dtype=float).reshape(-1, 3).T
    return T, r, sd


def _ns_basis(T: np.ndarray, tau: float) -> np.ndarray:
    x = np.maximum(T, 1e-12) / tau
    f1 = -np.expm1(-x) / x
    return np.stack([np.ones_like(x), f1, f1 - np.exp(-x)], axis=-1)


class NelsonSiegel(NamedTuple):
    beta: np.ndarray
    tau: float
    cov: np.ndarray

    def __call__(self, T):
        return _ns_basis(np.asarray(T, dtype=float), self.tau) @ self.beta

    def sd(self, T):
        X = _ns_basis(np.asarray(T, dtype=float), self.tau)
        return np.sqrt(np.einsum("...i,ij,...j->...", X, self.cov, X))


def _ns_solve(T, r, sd, tau):
    X = _ns_basis(T, tau) / sd[:, None]
    beta, *_ = np.linalg.lstsq(X, r / sd, rcond=None)
    sse = float(np.sum((X @ beta - r / sd) ** 2))
    return sse, NelsonSiegel(beta, tau, np.linalg.inv(X.T @ X))


def fit_nelson_siegel(
    T: ArrayLike, r: ArrayLike, sd: ArrayLike, tau: float | None = None
) -> NelsonSiegel:
    T, r, sd = (np.asarray(a, dtype=float) for a in (T, r, sd))
    taus = np.geomspace(0.01, 10.0, 61) if tau is None else [tau]
    return min((_ns_solve(T, r, sd, t) for t in taus), key=lambda x: x[0])[1]


def exposure(t: ArrayLike, knots: ArrayLike) -> np.ndarray:
    t, knots = np.atleast_1d(np.asarray(t, dtype=float)), np.asarray(knots, dtype=float)
    hi = np.r_[knots[1:], np.inf]
    return np.clip(t[:, None] - knots, 0.0, hi - knots)


class ForwardCurve(NamedTuple):
    knots: np.ndarray
    f: np.ndarray
    cov: np.ndarray

    def __call__(self, T):
        T = np.asarray(T, dtype=float)
        L = exposure(np.maximum(T, 1e-12), self.knots)
        return (L @ self.f / np.maximum(T.ravel(), 1e-12)).reshape(T.shape)

    def sd(self, T):
        T = np.atleast_1d(np.asarray(T, dtype=float))
        L = exposure(T, self.knots) / T[:, None]
        return np.sqrt(np.einsum("ij,jk,ik->i", L, self.cov, L))


def fit_forward_curve(
    T: ArrayLike, r: ArrayLike, sd: ArrayLike, knots: Sequence[float]
) -> ForwardCurve:
    T, r, sd = (np.asarray(a, dtype=float) for a in (T, r, sd))
    knots = np.asarray(knots, dtype=float)
    if knots[-1] >= T.max():
        raise ValueError("every forward bucket needs an expiry inside it")
    X = exposure(T, knots) / (sd * T)[:, None]
    f, *_ = np.linalg.lstsq(X, r / sd, rcond=None)
    return ForwardCurve(knots, f, np.linalg.inv(X.T @ X))


def _growth(T, r, t_div, knots, b):
    C_T = r(T) * T - exposure(T, knots) @ b
    C_j = r(t_div) * t_div - exposure(t_div, knots) @ b
    live = t_div[None, :] < T[:, None]
    return C_T, np.where(live, np.exp(C_T[:, None] - C_j[None, :]), 0.0)


def forwards(
    S: float, T: ArrayLike, r: Rate, t_div: ArrayLike, D: ArrayLike, knots: ArrayLike, b: ArrayLike
) -> np.ndarray:
    T, t_div = np.atleast_1d(np.asarray(T, dtype=float)), np.asarray(t_div, dtype=float)
    C_T, G = _growth(T, r, t_div, knots, np.asarray(b, dtype=float))
    return S * np.exp(C_T) - G @ np.asarray(D, dtype=float)


def forward_jacobian(
    S: float, T: ArrayLike, r: Rate, t_div: ArrayLike, D: ArrayLike, knots: ArrayLike, b: ArrayLike
) -> np.ndarray:
    T, t_div = np.atleast_1d(np.asarray(T, dtype=float)), np.asarray(t_div, dtype=float)
    D = np.asarray(D, dtype=float)
    C_T, G = _growth(T, r, t_div, knots, np.asarray(b, dtype=float))
    L_T, L_j = exposure(T, knots), exposure(t_div, knots)
    GD = G * D
    d_b = -(S * np.exp(C_T) - GD.sum(axis=1))[:, None] * L_T - GD @ L_j
    return np.c_[-G, d_b]


def _schedule(t_div, D0, sd_D0):
    return np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (t_div, D0, sd_D0)))


class CarryFit(NamedTuple):
    t_div: np.ndarray
    D: np.ndarray
    sd_D: np.ndarray
    knots: np.ndarray
    b: np.ndarray
    sd_b: np.ndarray
    S: float
    sd_S: float
    cov: np.ndarray
    chi2: float
    n: int

    def borrow(self, T: ArrayLike) -> np.ndarray:
        T = np.atleast_1d(np.asarray(T, dtype=float))
        return exposure(T, self.knots) @ self.b / T

    def dividends(self) -> dv.Dividends:
        return dv.Dividends.of(self.t_div, self.D)


def fit_forwards(
    S: float,
    T: ArrayLike,
    F: ArrayLike,
    sd: ArrayLike,
    r: Rate,
    t_div: ArrayLike,
    D0: ArrayLike,
    sd_D0: ArrayLike,
    knots: Sequence[float] = (0.0,),
    sd_b: float = 0.02,
    sd_S: float | None = None,
) -> CarryFit:
    T, F, sd = (np.asarray(a, dtype=float) for a in (T, F, sd))
    t_div, D0, sd_D0 = _schedule(t_div, D0, sd_D0)
    knots = np.asarray(knots, dtype=float)
    if knots[0] != 0.0 or np.any(np.diff(knots) <= 0.0):
        raise ValueError("borrow knots must start at 0 and increase")
    keep = t_div < T.max()
    t_div, D0, sd_D0 = t_div[keep], D0[keep], sd_D0[keep]
    J, nb = len(t_div), len(knots)
    free = sd_S is not None
    prior = np.r_[1.0 / sd_D0, np.full(nb, 1.0 / sd_b), [1.0 / sd_S] if free else []]

    def unpack(x):
        return x[:J], x[J : J + nb], x[-1] if free else S

    def resid(x):
        D, b, s = unpack(x)
        model = (forwards(s, T, r, t_div, D, knots, b) - F) / sd
        return np.r_[model, np.r_[D - D0, b, [s - S] if free else []] * prior]

    def jac(x):
        D, b, s = unpack(x)
        top = forward_jacobian(s, T, r, t_div, D, knots, b)
        if free:
            top = np.c_[top, forwards(1.0, T, r, t_div, np.zeros(J), knots, b)]
        return np.r_[top / sd[:, None], np.diag(prior)]

    x0 = np.r_[D0, np.zeros(nb), [S] if free else []]
    sol = least_squares(resid, x0, jac=jac, method="lm", xtol=1e-14)
    cov = np.linalg.inv(sol.jac.T @ sol.jac)
    se = np.sqrt(np.diag(cov))
    D, b, s = unpack(sol.x)
    chi2 = float(np.sum(sol.fun[: len(T)] ** 2))
    return CarryFit(
        t_div,
        D,
        se[:J],
        knots,
        b,
        se[J : J + nb],
        float(s),
        se[-1] if free else 0.0,
        cov,
        chi2,
        len(T),
    )


class Slice(NamedTuple):
    T: float
    K: np.ndarray
    call: np.ndarray
    put: np.ndarray
    spread: np.ndarray


def forward_sd(spread: ArrayLike, r: float, T: float) -> float:
    w = np.asarray(spread, dtype=float) ** -2.0
    return float(np.exp(r * T) / np.sqrt(12.0 * w.sum()))


def implied_forward(
    S: float,
    s: Slice,
    r: float,
    divs: dv.Dividends,
    n: int = 200,
    q0: float = 0.0,
    width: float = 0.05,
    backend: Backend = "numpy",
) -> tuple[float, float, float]:
    w = s.spread**-2.0
    q = dv.implied_borrow(S, s.K, s.call, s.put, s.T, r, divs, n, w, backend, q0, width)
    return dv.forward(S, s.T, r, divs, q), forward_sd(s.spread, r, s.T), q


class ChainFit(NamedTuple):
    fit: CarryFit
    T: np.ndarray
    F: np.ndarray
    sd: np.ndarray
    iterations: int


def fit_chain(
    S: float,
    slices: Sequence[Slice],
    r: Rate,
    t_div: ArrayLike,
    D0: ArrayLike,
    sd_D0: ArrayLike,
    knots: Sequence[float] = (0.0,),
    sd_b: float = 0.02,
    sd_S: float | None = None,
    n: int = 200,
    tol: float = 1e-4,
    max_iter: int = 6,
    backend: Backend = "numpy",
) -> ChainFit:
    t_div, D0, sd_D0 = _schedule(t_div, D0, sd_D0)
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    T = np.array([s.T for s in slices])
    D, spot = D0.copy(), S
    q, width = np.zeros(len(slices)), 0.05
    for i in range(1, max_iter + 1):
        divs = dv.Dividends.of(t_div, D)
        F, sd, q = np.array(
            [
                implied_forward(spot, s, float(r(s.T)), divs, n, qi, width, backend)
                for s, qi in zip(slices, q, strict=True)
            ]
        ).T
        width = 0.005
        fit = fit_forwards(S, T, F, sd, r, t_div, D0, sd_D0, knots, sd_b, sd_S)
        new = D0.copy()
        new[t_div < T.max()] = fit.D
        step = max(np.max(np.abs(new - D), initial=0.0), abs(fit.S - spot))
        D, spot = new, fit.S
        if step <= tol or i == max_iter:
            return ChainFit(fit, T, F, sd, i)


def chain_slices(
    chain: Chain,
    min_T: float = 7 / 365,
    max_T: float = 1.5,
    m: int = 8,
    max_rel_spread: float = 0.3,
) -> list[Slice]:
    out = []
    for e in chain.expiries():
        c = chain.select(chain.expiry == e)
        T = float(c.T[0])
        if not min_T <= T <= max_T:
            continue
        c = c.select((c.bid > 0) & (c.ask > c.bid) & (c.ask - c.bid < max_rel_spread * c.mid))
        calls, puts = c.select(c.is_call), c.select(~c.is_call)
        K, ic, ip = np.intersect1d(calls.strike, puts.strike, return_indices=True)
        if len(K) < m:
            continue
        call, put = calls.mid[ic], puts.mid[ip]
        spread = calls.ask[ic] - calls.bid[ic] + puts.ask[ip] - puts.bid[ip]
        i = dv.near_forward(call, put, m)
        out.append(Slice(T, K[i], call[i], put[i], spread[i]))
    return out
