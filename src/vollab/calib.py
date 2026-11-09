from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares

from vollab.iv import solve_normalized
from vollab.surface import Smile, delta_band, vol_weights


def model_vols(m, F: float, K: ArrayLike, T: float, N: int = 256) -> np.ndarray:
    K = np.asarray(K, dtype=float)
    call = m.price(F, K, T, N=N)
    otm = np.where(K >= F, call, call - (F - K))
    s, _ = solve_normalized(-np.abs(np.log(F / K)), otm / np.sqrt(F * K))
    return s / np.sqrt(T)


def fit(
    make: Callable[[np.ndarray], object],
    x0: Sequence[float],
    bounds: tuple[Sequence[float], Sequence[float]],
    smiles: list[Smile],
    delta: tuple[float, float] = (0.05, 0.95),
    N: int = 256,
):
    data = []
    for s in smiles:
        wt = vol_weights(s)
        ok = np.isfinite(wt) & delta_band(s, delta)
        data.append((s.F, s.K[ok], s.T, s.iv[ok], np.sqrt(wt[ok] / wt[ok].sum())))

    def residuals(x):
        m = make(x)
        return np.concatenate(
            [sc * (np.nan_to_num(model_vols(m, F, K, T, N)) - v) for F, K, T, v, sc in data]
        )

    lo, hi = (np.asarray(b, dtype=float) for b in bounds)
    x0 = np.clip(np.asarray(x0, dtype=float), lo, hi)
    res = least_squares(residuals, x0, bounds=(lo, hi), x_scale="jac", xtol=1e-10, ftol=1e-10)
    return make(res.x)
