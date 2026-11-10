from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

from vollab.svi import butterfly_g

TotalVariance = Callable[[np.ndarray, np.ndarray], np.ndarray]

K_GRID = np.linspace(-3.0, 3.0, 1201)


def local_variance(
    w: TotalVariance, k: ArrayLike, T: ArrayLike, dk: float = 1e-3, dT: float = 1e-5
) -> np.ndarray:
    k, T = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(T, dtype=float))
    w0, up, dn = w(k, T), w(k + dk, T), w(k - dk, T)
    dw = (up - dn) / (2.0 * dk)
    d2w = (up - 2.0 * w0 + dn) / dk**2
    dwdT = (w(k, T + dT) - w(k, T - dT)) / (2.0 * dT)
    return dwdT / butterfly_g(k, w0, dw, d2w)


def simulate(
    w: TotalVariance,
    T: float,
    n_pairs: int,
    n_steps: int = 200,
    k_grid: ArrayLike = K_GRID,
    seed: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k_grid = np.asarray(k_grid, dtype=float)
    dt = T / n_steps
    y = np.zeros(2 * n_pairs)
    for i in range(n_steps):
        v = np.interp(y, k_grid, local_variance(w, k_grid, (i + 0.5) * dt))
        z = rng.standard_normal(n_pairs)
        z = np.concatenate([z, -z])
        y += -0.5 * v * dt + np.sqrt(v * dt) * z
    return y


def spot_vol(w: TotalVariance, S0: float, r: float, q: float = 0.0):
    def sigma(S: np.ndarray, t: float) -> np.ndarray:
        k = np.log(S / S0) - (r - q) * t
        return np.sqrt(local_variance(w, k, t))

    return sigma


def price_local_variance(
    call: Callable[[np.ndarray, float], np.ndarray],
    k: ArrayLike,
    T: float,
    dk: float = 2e-3,
    dT: float = 1e-5,
) -> np.ndarray:
    k = np.asarray(k, dtype=float)
    c0, up, dn = call(k, T), call(k + dk, T), call(k - dk, T)
    ck = (up - dn) / (2.0 * dk)
    ckk = (up - 2.0 * c0 + dn) / dk**2
    cT = (call(k, T + dT) - call(k, T - dT)) / (2.0 * dT)
    return 2.0 * cT / (ckk - ck)
