from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares
from scipy.stats import qmc

from vollab import dml
from vollab import rbergomi as rb
from vollab.core import Backend
from vollab.dml import Model
from vollab.mc import Seed
from vollab.rbergomi import RoughBergomi
from vollab.varswap import ForwardVariance

LO = np.array([0.01, 0.5, -0.95, 0.025, 0.02])
HI = np.array([0.16, 4.0, -0.1, 0.475, 2.0])
X_RANGE = (-3.0, 2.0)


class Labels(NamedTuple):
    u: np.ndarray
    y: np.ndarray
    se: np.ndarray


class Fit(NamedTuple):
    model: RoughBergomi
    iv: np.ndarray
    rmse: float
    nfev: int


def reduce(xi, eta, rho, H, T, k) -> np.ndarray:
    xi, eta, rho, H, T, k = np.broadcast_arrays(xi, eta, rho, H, T, k)
    w = xi * T
    return np.stack([np.log(w), eta * T**H, rho, H, k / np.sqrt(w)], axis=-1)


def sample(n: int, seed: Seed = None) -> np.ndarray:
    u = qmc.Sobol(5, seed=seed).random(n)
    lo, hi = LO.copy(), HI.copy()
    lo[4], hi[4] = np.log(lo[4]), np.log(hi[4])
    p = lo + (hi - lo) * u
    p[:, 4] = np.exp(p[:, 4])
    return p


def unit_smile(
    w: float,
    nu: float,
    rho: float,
    H: float,
    x: ArrayLike,
    n_steps: int = 128,
    n_paths: int = 20_000,
    seed: Seed = None,
    backend: Backend = "numpy",
) -> tuple[np.ndarray, np.ndarray]:
    m = RoughBergomi(xi=w, eta=nu, H=H, rho=rho)
    K = np.exp(np.asarray(x, dtype=float) * np.sqrt(w))
    s = rb.smile(
        m, K, 1.0, n_steps, n_paths, seed=seed, estimator="mixed", antithetic=True, backend=backend
    )
    return s.iv / np.sqrt(w), s.iv_stderr / np.sqrt(w)


def labels(
    params: np.ndarray,
    n_x: int = 16,
    n_steps: int = 128,
    n_paths: int = 20_000,
    seed: Seed = None,
    backend: Backend = "numpy",
) -> Labels:
    rng = np.random.default_rng(seed)
    n = len(params)
    x = np.sort(rng.uniform(*X_RANGE, (n, n_x)), axis=1)
    y, se = np.empty((n, n_x)), np.empty((n, n_x))
    for i, (xi, eta, rho, H, T) in enumerate(params):
        y[i], se[i] = unit_smile(xi * T, eta * T**H, rho, H, x[i], n_steps, n_paths, rng, backend)
    xi, T = params[:, 0, None], params[:, 4, None]
    u = reduce(*(params[:, j, None] for j in range(5)), x * np.sqrt(xi * T))
    return Labels(u.reshape(-1, 5), y.ravel(), se.ravel())


def clean(data: Labels, max_se: float = 0.02) -> Labels:
    ok = np.isfinite(data.y) & (data.y > 0.0) & (data.se < max_se)
    return Labels(data.u[ok], data.y[ok], data.se[ok])


def fit(
    data: Labels,
    hidden: Sequence[int] = (64, 64, 64),
    epochs: int = 100,
    batches: int = 64,
    seed: Seed = None,
) -> Model:
    return dml.fit(data.u, data.y, hidden=hidden, epochs=epochs, batches=batches, seed=seed)


def vols(net: Model, m: RoughBergomi, k: ArrayLike, T: ArrayLike) -> np.ndarray:
    g, _ = dml.predict(net, reduce(m.xi, m.eta, m.rho, m.H, T, k))
    return np.sqrt(m.xi) * g


def vols_jac(net: Model, p: Sequence, k: ArrayLike, T: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    xi, eta, rho, H = p
    k, T = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(T, dtype=float))
    u = reduce(xi, eta, rho, H, T, k)
    g, d = dml.predict(net, u)
    root = np.sqrt(xi)
    scale = T**H
    J = np.column_stack(
        [
            (0.5 * g + d[:, 0] - 0.5 * u[:, 4] * d[:, 4]) / root,
            root * d[:, 1] * scale,
            root * d[:, 2],
            root * (d[:, 3] + d[:, 1] * eta * scale * np.log(T)),
        ]
    )
    return root * g, J


def calibrate(
    net: Model,
    k: ArrayLike,
    T: ArrayLike,
    iv: ArrayLike,
    start: Sequence[float] = (0.04, 1.5, -0.7, 0.15),
    weights: ArrayLike = 1.0,
    term: bool = False,
) -> Fit:
    k, T, iv = (np.asarray(a, dtype=float) for a in (k, T, iv))
    wt = np.broadcast_to(np.asarray(weights, dtype=float), iv.shape)
    Ts, slot = np.unique(T, return_inverse=True) if term else (T[:1], np.zeros(len(T), dtype=int))
    n = len(Ts)
    pick = np.eye(n)[slot]
    lo = np.r_[np.full(n, LO[0]), LO[1:4]]
    hi = np.r_[np.full(n, HI[0]), HI[1:4]]

    def model(p):
        return vols_jac(net, (p[:n][slot], *p[n:]), k, T)

    def jac(p):
        J = model(p)[1]
        return wt[:, None] * np.column_stack([pick * J[:, :1], J[:, 1:]])

    x0 = np.clip(np.r_[np.full(n, start[0]), start[1:]], lo, hi)
    res = least_squares(
        lambda p: wt * (model(p)[0] - iv), x0, jac=jac, bounds=(lo, hi), x_scale="jac"
    )
    fitted = model(res.x)[0]
    eta, rho, H = (float(v) for v in res.x[n:])
    xi = ForwardVariance(Ts, res.x[:n] * Ts) if term else float(res.x[0])
    rmse = float(np.sqrt(np.mean((fitted - iv) ** 2)))
    return Fit(RoughBergomi(xi, eta, H, rho), fitted, rmse, int(res.nfev))
