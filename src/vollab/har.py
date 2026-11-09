from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import norm

LAGS = (1, 5, 22)


class Fit(NamedTuple):
    beta: np.ndarray
    se: np.ndarray
    r2: float
    n: int


def trailing(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1 :] = sliding_window_view(x, n).mean(axis=1)
    return out


def ahead(x: np.ndarray, h: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    out[: len(x) - h] = trailing(x, h)[h:]
    return out


def design(x: np.ndarray, lags=LAGS, extra: np.ndarray | None = None) -> np.ndarray:
    cols = [np.ones(len(x))] + [trailing(x, n) for n in lags]
    if extra is not None:
        cols += list(np.asarray(extra, dtype=float).reshape(len(x), -1).T)
    return np.column_stack(cols)


def _hac(X: np.ndarray, u: np.ndarray, lags: int) -> np.ndarray:
    g = X * u[:, None]
    S = g.T @ g
    for j in range(1, lags + 1):
        G = g[j:].T @ g[:-j]
        S += (1.0 - j / (lags + 1)) * (G + G.T)
    return S


def ols(X: np.ndarray, y: np.ndarray, hac: int = 0) -> Fit:
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    X, y = X[ok], y[ok]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ beta
    Q = np.linalg.inv(X.T @ X)
    cov = Q @ _hac(X, u, hac) @ Q
    r2 = 1.0 - u @ u / np.sum((y - y.mean()) ** 2)
    return Fit(beta, np.sqrt(np.diag(cov)), float(r2), len(y))


def long_run_variance(u: np.ndarray, lags: int) -> float:
    u = u - u.mean()
    s = u @ u
    for j in range(1, lags + 1):
        s += 2.0 * (1.0 - j / (lags + 1)) * (u[j:] @ u[:-j])
    return s / len(u)


def fit(
    x: np.ndarray, h: int = 22, lags=LAGS, extra: np.ndarray | None = None, log: bool = False
) -> Fit:
    X, y = design(x, lags, extra), ahead(x, h)
    if log:
        X[:, 1:], y = np.log(X[:, 1:]), np.log(y)
    return ols(X, y, hac=h - 1)


def forecast(
    x: np.ndarray,
    h: int = 22,
    lags=LAGS,
    extra: np.ndarray | None = None,
    log: bool = False,
    min_obs: int = 1000,
    window: int | None = None,
) -> np.ndarray:
    X, y = design(x, lags, extra), ahead(x, h)
    if log:
        X[:, 1:], y = np.log(X[:, 1:]), np.log(y)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    first = np.flatnonzero(ok)[:min_obs]
    scale = np.r_[1.0, np.abs(X[first, 1:]).mean(axis=0)] if len(first) else np.ones(X.shape[1])
    X = X / scale
    Xo = np.where(ok[:, None], X, 0.0)
    yo = np.where(ok, y, 0.0)
    XX = np.cumsum(Xo[:, :, None] * Xo[:, None, :], axis=0)
    Xy = np.cumsum(Xo * yo[:, None], axis=0)
    yy = np.cumsum(yo * yo)
    cnt = np.cumsum(ok)

    out = np.full(len(x), np.nan)
    T = np.arange(h, len(x))
    j = T - h
    A, b, c, m = XX[j], Xy[j], yy[j], cnt[j].astype(float)
    if window is not None:
        k = j - window
        old = k >= 0
        A[old] -= XX[k[old]]
        b[old] -= Xy[k[old]]
        c[old] -= yy[k[old]]
        m[old] -= cnt[k[old]]
    p = X.shape[1]
    live = (m >= max(min_obs, p + 1)) & np.isfinite(X[T]).all(axis=1)
    T, A, b, c, m = T[live], A[live], b[live], c[live], m[live]
    beta = np.linalg.solve(A, b[:, :, None])[:, :, 0]
    f = np.einsum("ij,ij->i", X[T], beta)
    if log:
        sse = c - np.einsum("ij,ij->i", beta, b)
        f = np.exp(f + 0.5 * sse / (m - p))
    out[T] = f
    return out


def mse(y: np.ndarray, f: np.ndarray) -> np.ndarray:
    return (y - f) ** 2


def qlike(y: np.ndarray, f: np.ndarray) -> np.ndarray:
    q = y / f
    return q - np.log(q) - 1.0


def diebold_mariano(l1: np.ndarray, l2: np.ndarray, lags: int) -> tuple[float, float]:
    d = l1 - l2
    d = d[np.isfinite(d)]
    stat = d.mean() / np.sqrt(long_run_variance(d, lags) / len(d))
    return float(stat), float(2.0 * norm.sf(abs(stat)))


def mincer_zarnowitz(y: np.ndarray, f: np.ndarray, hac: int = 0) -> Fit:
    return ols(np.column_stack([np.ones(len(f)), f]), y, hac)
